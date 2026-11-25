"""Movement syllables (vole.behaviour.syllables) on drawn keypoints with known regimes."""

from __future__ import annotations

import numpy as np

from vole.behaviour.discover import adjusted_rand
from vole.behaviour.syllables import SyllableInput, SyllableSettings, find_syllables, noise_scale

NAMES = ["nose", "left_ear", "right_ear", "neck", "centre", "left_hip", "right_hip", "tail_base"]
BASE = np.array([[1.0, 0], [0.75, 0.15], [0.75, -0.15], [0.6, 0], [0.0, 0], [-0.3, 0.2], [-0.3, -0.2],
                 [-0.5, 0]])  # body lengths, nose along +x


def _animal(rng: np.random.Generator, n: int, fps: float = 30.0) -> tuple[SyllableInput, np.ndarray]:
    """Three regimes, each lasting 0.5-1.5 s: still; stretching (length breathes at 2 Hz); head swinging (3 Hz)."""
    regime = np.zeros(n, int)
    t = 0
    while t < n:
        dur = int(rng.uniform(0.5, 1.5) * fps)
        regime[t:t + dur] = rng.integers(3)
        t += dur
    pose = np.repeat(BASE[None], n, 0).copy()
    phase = np.cumsum(np.ones(n)) / fps
    stretch = regime == 1
    pose[stretch, :, 0] *= (1 + 0.15 * np.sin(2 * np.pi * 2 * phase[stretch]))[:, None]
    swing = regime == 2
    for k in range(4):  # head points move sideways
        pose[swing, k, 1] += 0.2 * np.sin(2 * np.pi * 3 * phase[swing])
    # walk around, turn, scale to pixels
    heading = np.cumsum(rng.normal(0, 0.02, n))
    centre = np.cumsum(rng.normal(0, 1.0, (n, 2)), 0) + 300
    c, s = np.cos(heading), np.sin(heading)
    px = 60 * np.stack([pose[..., 0] * c[:, None] - pose[..., 1] * s[:, None],
                        pose[..., 0] * s[:, None] + pose[..., 1] * c[:, None]], -1) + centre[:, None]
    px += rng.normal(0, 0.6, px.shape)
    conf = np.full(px.shape[:2], 0.98)
    # tracking mistakes: a point jumps far for one frame, with low confidence
    bad = rng.random(px.shape[:2]) < 0.02
    px[bad] += rng.normal(0, 25, (bad.sum(), 2))
    conf[bad] = 0.1
    return SyllableInput(px, conf, np.arange(n) / fps, NAMES, ["nose", "neck"], ["tail_base"]), regime


def test_noise_scale_follows_keypoint_moseq() -> None:
    assert abs(noise_scale(1.0) - 1.0) < 1e-3 and noise_scale(0.0) > 99


def test_regimes_come_back_and_bad_points_do_not_cut_syllables() -> None:
    rng = np.random.default_rng(0)
    inputs, truth = {}, {}
    for i in range(3):
        inputs[f"m{i}"], truth[f"m{i}"] = _animal(rng, 2400)
    s = SyllableSettings(n_states=8, n_fits=2, max_iter=25, stickiness=16.0, min_usage=0.01, max_dims=6)
    res = find_syllables(inputs, s)
    lab = np.concatenate([res.labels[k] for k in inputs])
    tru = np.concatenate([truth[k] for k in inputs])
    ok = lab >= 0
    assert ok.mean() > 0.95
    assert adjusted_rand(lab[ok], tru[ok]) > 0.6  # 0.79 when written
    # syllables last about as long as the regimes, not one frame between tracking mistakes
    assert res.median_duration_s > 0.2  # 0.27; at stickiness 4 the swings split into 0.17 s phases
    assert res.agreement_between_fits_ari and min(res.agreement_between_fits_ari) > 0.3
    assert res.trajectories.shape[1:] == (12, len(NAMES), 2)
    bouts = res.bouts("m0")
    assert bouts and all(b > a for a, b, _ in bouts)
