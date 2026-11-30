"""Vole's keypoint network (needs PyTorch; only training imports this module).

A CSPNeXt backbone (layout of RTMDet/RTMPose, Lyu et al. 2022, arXiv 2212.07784; Jiang et al. 2023,
arXiv 2303.07399) with a light top-down feature pyramid giving one heatmap per point at stride 4.
Written from the papers in plain PyTorch; no code copied from MMPose, DeepLabCut or SLEAP. Tested in
milestone 0: docs/research/feasibility-pose.md.
"""

# ruff: noqa: ANN001, ANN201, ANN204, N806

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, k=1, s=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DWSep(nn.Module):
    def __init__(self, cin, cout, k=5):
        super().__init__()
        self.depthwise_conv = ConvBNAct(cin, cin, k, groups=cin)
        self.pointwise_conv = ConvBNAct(cin, cout, 1)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class CSPNeXtBlock(nn.Module):
    def __init__(self, c, add_identity):
        super().__init__()
        self.conv1 = ConvBNAct(c, c, 3)
        self.conv2 = DWSep(c, c, 5)
        self.add = add_identity

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x + y if self.add else y


class ChannelAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Conv2d(c, c, 1, bias=True)

    def forward(self, x):
        return x * F.hardsigmoid(self.fc(x.mean((2, 3), keepdim=True)))


class CSPLayer(nn.Module):
    def __init__(self, cin, cout, n, add_identity):
        super().__init__()
        mid = cout // 2
        self.main_conv = ConvBNAct(cin, mid, 1)
        self.short_conv = ConvBNAct(cin, mid, 1)
        self.final_conv = ConvBNAct(2 * mid, cout, 1)
        self.blocks = nn.Sequential(*[CSPNeXtBlock(mid, add_identity) for _ in range(n)])
        self.attention = ChannelAttention(2 * mid)

    def forward(self, x):
        y = torch.cat([self.blocks(self.main_conv(x)), self.short_conv(x)], 1)
        return self.final_conv(self.attention(y))


class SPP(nn.Module):
    def __init__(self, c, ks=(5, 9, 13)):
        super().__init__()
        mid = c // 2
        self.conv1 = ConvBNAct(c, mid, 1)
        self.pools = nn.ModuleList([nn.MaxPool2d(k, 1, k // 2) for k in ks])
        self.conv2 = ConvBNAct(mid * (len(ks) + 1), c, 1)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [p(x) for p in self.pools], 1))


class CSPNeXt(nn.Module):
    """CSPNeXt backbone (RTMDet paper, arXiv 2212.07784). widen/deepen as in the s/t variants."""

    def __init__(self, widen=0.5, deepen=0.33, in_ch=1):
        super().__init__()
        ch = [int(c * widen) for c in (64, 128, 256, 512, 1024)]
        nb = [max(round(n * deepen), 1) for n in (3, 6, 6, 3)]
        s0 = ch[0] // 2
        self.stem = nn.Sequential(ConvBNAct(in_ch, s0, 3, 2), ConvBNAct(s0, s0, 3), ConvBNAct(s0, ch[0], 3))
        self.stage1 = nn.Sequential(ConvBNAct(ch[0], ch[1], 3, 2), CSPLayer(ch[1], ch[1], nb[0], True))
        self.stage2 = nn.Sequential(ConvBNAct(ch[1], ch[2], 3, 2), CSPLayer(ch[2], ch[2], nb[1], True))
        self.stage3 = nn.Sequential(ConvBNAct(ch[2], ch[3], 3, 2), CSPLayer(ch[3], ch[3], nb[2], True))
        self.stage4 = nn.Sequential(ConvBNAct(ch[3], ch[4], 3, 2), SPP(ch[4]), CSPLayer(ch[4], ch[4], nb[3], False))
        self.channels = ch[1:]

    def forward(self, x):
        x = self.stem(x)
        c2 = self.stage1(x)   # stride 4
        c3 = self.stage2(c2)  # stride 8
        c4 = self.stage3(c3)  # stride 16
        c5 = self.stage4(c4)  # stride 32
        return c2, c3, c4, c5


class PoseNet(nn.Module):
    """CSPNeXt backbone + light top-down FPN decoder -> K heatmaps at stride 4 (64x64)."""

    def __init__(self, k=4, widen=0.5, deepen=0.33, dec=64, in_ch=1):
        super().__init__()
        # in_ch 3: the picture, then this animal's and the other animals' ellipses (conditioning, P5)
        self.in_ch = in_ch
        self.backbone = CSPNeXt(widen, deepen, in_ch=in_ch)
        chs = self.backbone.channels
        self.lat = nn.ModuleList([ConvBNAct(c, dec, 1) for c in chs])
        self.smooth = nn.ModuleList([DWSep(dec, dec, 5) for _ in chs[:-1]])
        self.out = nn.Conv2d(dec, k, 1)
        nn.init.normal_(self.out.weight, std=0.001)
        nn.init.constant_(self.out.bias, 0.0)
        # grey input normalisation (mean/std of the RGB ImageNet values averaged)
        self.register_buffer("mean", torch.tensor(116.5))
        self.register_buffer("std", torch.tensor(57.6))

    def forward(self, x_uint8_as_float):
        if self.in_ch == 1:
            x = (x_uint8_as_float - self.mean) / self.std
        else:  # condition channels 0/255 scaled to 0/1
            x = torch.cat([(x_uint8_as_float[:, :1] - self.mean) / self.std, x_uint8_as_float[:, 1:] / 255.0], 1)
        feats = self.backbone(x)
        p = self.lat[3](feats[3])
        for i in (2, 1, 0):
            p = F.interpolate(p, scale_factor=2.0, mode="nearest") + self.lat[i](feats[i])
            p = self.smooth[i](p)
        return self.out(p)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
