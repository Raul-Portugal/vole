"""Running a pose model on the graphics card, when PyTorch with a GPU is installed (the training add-on).

The model files are ONNX (exported from PyTorch with the batch norms folded into the convolutions), so
the network is rebuilt in PyTorch without its batch norms and each convolution is given the folded
weights of the ONNX convolution at the same place in the order of computation. The rebuilt network is
used only after it gives the same heatmaps as ONNX Runtime on test crops (to 1e-4 of their range);
otherwise, or without PyTorch or a GPU, the model runs on the processor as before. ``VOLE_DEVICE=cpu``
keeps it on the processor.

Without a PyTorch that can use a GPU (the installed program carries PyTorch's processor build: the CUDA build is
about 4 GB), ONNX Runtime's DirectML build runs the same ONNX file on any DirectX 12 graphics card on Windows
(NVIDIA, AMD, Intel), under the same check against the processor (``from_directml``). Measured on the RTX 4060
laptop GPU (2026-12-03): heatmaps within 1.2e-6 of the processor's range.

Measured on an RTX 4060 laptop GPU (2026-11-21): heatmaps within 1.5e-7 of ONNX Runtime's with TF32 off
(2.6e-4 with it on, so it is turned off); see docs/notes/pose-model-on-the-graphics-card.md for speed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

TOLERANCE = 1e-4  # of the heatmaps' largest value: the GPU network must agree with ONNX Runtime to this


def device_name() -> str:
    """"cuda" or "mps" when PyTorch can use a GPU here (and ``VOLE_DEVICE`` does not say "cpu"), else ""."""
    if os.environ.get("VOLE_DEVICE", "").lower() == "cpu":
        return ""
    try:
        import torch
    except ImportError:
        return ""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return ""


def directml_available() -> bool:
    """True when ONNX Runtime here is the DirectML build (Windows) and ``VOLE_DEVICE`` does not say "cpu"."""
    if os.environ.get("VOLE_DEVICE", "").lower() == "cpu":
        return False
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "DmlExecutionProvider" in ort.get_available_providers()


def gpu_words() -> str:
    """What runs the pose model on this computer, in words for the Run step."""
    dev = device_name()
    if dev == "cuda":
        import torch

        return f"Pose models run on the graphics card ({torch.cuda.get_device_name(0)})."
    if dev == "mps":
        return "Pose models run on the graphics card (Apple)."
    if directml_available():
        return ("Pose models run on the graphics card (through DirectML) when it gives the same points as the "
                "processor; learning (names of look-alike animals, training or adapting a model) uses the processor.")
    try:
        import torch  # noqa: F401
    except ImportError:
        return "Pose models run on the processor (the graphics card needs the training add-on)."
    return "Pose models run on the processor (no graphics card found that Vole can use)."


def _agrees(model, check) -> bool:  # noqa: ANN001 - TorchPose | DirectMLPose, onnxruntime.InferenceSession
    """True when ``model`` gives ``check``'s heatmaps on test crops, to ``TOLERANCE`` of their largest value."""
    shape = check.get_inputs()[0].shape  # (n, C, S, S)
    size = shape[-1] if isinstance(shape[-1], int) else 256
    channels = shape[1] if isinstance(shape[1], int) else 1
    x = (np.random.default_rng(0).random((4, channels, size, size)) * 255).astype(np.float32)
    ref = check.run(None, {"crop": x})[0]
    got = model.heatmaps(x)
    return got.shape == ref.shape and float(np.abs(got - ref).max()) <= TOLERANCE * max(float(np.abs(ref).max()), 1e-6)


class DirectMLPose:
    """The pose network on the graphics card through ONNX Runtime's DirectML build (Windows)."""

    device = "directml"

    def __init__(self, session: Any) -> None:
        self.session = session

    def heatmaps(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"crop": np.ascontiguousarray(x, np.float32)})[0]


def from_directml(onnx_path: str | Path, check: Any) -> DirectMLPose | None:
    """The model of ``onnx_path`` on the graphics card through DirectML, or None when DirectML is not here or the
    card does not reproduce ``check`` (the processor's session of the same file) on test crops."""
    if not directml_available():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False  # DirectML's own rules for its sessions
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess = ort.InferenceSession(str(onnx_path), opts, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        if "DmlExecutionProvider" not in sess.get_providers():
            return None
        model = DirectMLPose(sess)
        return model if _agrees(model, check) else None
    except Exception:  # noqa: BLE001 - a driver without DirectX 12, anything unexpected: the processor
        return None


class TorchPose:
    """The pose network on a GPU, from the ONNX file's own weights."""

    def __init__(self, net: Any, device: str) -> None:
        self.net, self.device = net, device

    def heatmaps(self, x: np.ndarray) -> np.ndarray:
        import torch

        # full 32-bit arithmetic, only while this network runs: the card's faster TF32 convolutions moved
        # the heatmaps by 2e-3 of their range
        kept = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.no_grad():
                out = self.net(torch.from_numpy(np.ascontiguousarray(x)).to(self.device))
            return out.float().cpu().numpy()
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = kept


def from_onnx(onnx_path: str | Path, n_points: int, check: Any, device: str | None = None,
              architecture: dict | None = None) -> TorchPose | None:
    """The model of ``onnx_path`` rebuilt in PyTorch on the GPU, or None when that is not possible or does
    not reproduce ``check`` (an ``onnxruntime.InferenceSession`` of the same file) on test crops."""
    device = device or device_name()
    if not device:
        return None
    try:
        import onnx
        import torch
        from onnx import numpy_helper

        from vole.pose.network import PoseNet

        shape = check.get_inputs()[0].shape  # (n, C, S, S): the crop side the model was exported with
        size = shape[-1] if isinstance(shape[-1], int) else 256
        channels = shape[1] if isinstance(shape[1], int) else 1  # 3 for a conditioned model (P5)
        graph = onnx.load(str(onnx_path)).graph
        weights = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
        convs = [n for n in graph.node if n.op_type == "Conv"]
        arch = dict(architecture or {})
        arch["in_ch"] = channels
        net = PoseNet(k=n_points, **arch).eval()
        order: list = []
        hooks = [m.register_forward_hook(lambda m, i, o: order.append(m)) for m in net.modules()
                 if isinstance(m, torch.nn.Conv2d)]
        with torch.no_grad():
            net(torch.zeros(1, channels, size, size))
        for h in hooks:
            h.remove()
        if len(order) != len(convs):
            return None
        for module in net.modules():  # the batch norms are folded into the convolutions' weights
            for name, child in list(module.named_children()):
                if isinstance(child, torch.nn.BatchNorm2d):
                    setattr(module, name, torch.nn.Identity())
        for conv, node in zip(order, convs, strict=True):
            w = weights[node.input[1]]
            if tuple(w.shape) != tuple(conv.weight.shape):
                return None
            conv.weight.data = torch.from_numpy(w.copy())
            b = weights[node.input[2]] if len(node.input) > 2 else np.zeros(w.shape[0], np.float32)
            conv.bias = torch.nn.Parameter(torch.from_numpy(np.asarray(b, np.float32).copy()))
        net = net.to(device)
        model = TorchPose(net, device)
        return model if _agrees(model, check) else None
    except Exception:  # noqa: BLE001 - anything unexpected: the processor, as before
        return None
