"""Training the network that turns a picture of an animal into 8 numbers (needs PyTorch).

Contrastive learning as in idtracker.ai's 2025 method (Torrents, Costa and de Polavieja, bioRxiv
10.1101/2025.05.30.657023; reimplemented from the paper): pairs of pictures from one fragment are pulled
within distance 1 of each other, pairs from two fragments seen at the same moment are pushed beyond
distance 10 (loss of Chopra et al. 2005). Pairs of fragments the network still confuses are drawn more
often. Every few hundred batches the pictures are grouped (k-means) and the grouping scored (silhouette);
training stops once that score is high and no longer improving, and the best network is kept.

The network is small (three convolutions; about 0.13 M weights) so that it trains in minutes on a laptop's
processor; on a GPU (CUDA or Apple) the same training takes well under a minute. The device is recorded.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from .crops import as_float
from .fragments import Fragments, kmeans, silhouette

EMBED_DIM = 8
POS_MARGIN = 1.0
NEG_MARGIN = 10.0


@dataclass
class LearnSettings:
    pairs_per_batch: int = 256  # positive pairs, and as many negative pairs
    network: str = "light"  # "light" (any computer), "wide" or "deep" (meant for a GPU)
    learning_rate: float = 1e-3
    max_batches: int = 4000
    max_seconds: float = 900.0
    check_every: int = 100  # batches between checks of the grouping (at least 5 per animal)
    good_silhouette: float = 0.91  # past this, stop once it no longer improves (idtracker.ai)
    patience_good: int = 2
    patience: int = 12  # checks without improvement before giving up
    device: str = "auto"
    seed: int = 0


def available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


_STATUS: dict | None = None


def status() -> dict:
    """Whether learned identity can run here and on what, in plain words (for the application). Imports
    PyTorch the first time (a second or two); remembered after that."""
    global _STATUS
    if _STATUS is None:
        if not available():
            _STATUS = {"available": False, "gpu": False, "device": "",
                       "words": "Learning what each animal looks like needs the training add-on (PyTorch), "
                                "which is not installed: every contact the software is not sure of is listed "
                                "for you to check."}
        else:
            dev = pick_device("auto")
            gpu = dev.type != "cpu"
            words = (f"Vole tries to learn what each animal looks like from the moments it is alone. Where what "
                     "it learned agrees with the contacts the tracking was sure of, it decides the other contacts; "
                     f"otherwise they are listed for you as usual. This runs on the {device_words(dev)}"
                     + (": it adds a few minutes per video (about 8 for 7 minutes of three mice)." if gpu else
                        ": it adds up to about 15 minutes per video, with a smaller network that tells animals apart "
                        "less well. " + processor_only_words()))
            _STATUS = {"available": True, "gpu": gpu, "device": device_words(dev), "words": words}
    return _STATUS


def out_of_memory(exc: BaseException) -> bool:
    """Whether a PyTorch error says the graphics card ran out of memory."""
    return "out of memory" in str(exc).lower()


def card_fault(exc: BaseException) -> bool:
    """Whether a PyTorch error came from the graphics card itself (a driver reset, an unknown CUDA error)."""
    text = str(exc).lower()
    return any(w in text for w in ("cuda", "cudnn", "cublas", "nvrm", "device-side"))


EMBED_CHUNK = 1024  # pictures through the network at once when embedding all of them
GPU_FREE_MIN_GB = 1.5  # learn on the graphics card only when at least this much of its memory is free


def gpu_has_room(min_gb: float = GPU_FREE_MIN_GB) -> bool:
    """True unless a CUDA graphics card is there with less than ``min_gb`` of its memory free (another program
    using it): learning there would overflow into the computer's memory and crawl."""
    import torch

    if not torch.cuda.is_available():
        return True
    try:
        free, _ = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001 - a driver that cannot say: try the card as before
        return True
    return free >= min_gb * 2**30


def pick_device(name: str = "auto"):  # noqa: ANN201
    import os

    import torch

    name = os.environ.get("VOLE_DEVICE", "") if name == "auto" else name  # e.g. VOLE_DEVICE=cpu to time a laptop
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def processor_build() -> bool:
    """True when this PyTorch is the processor-only build (the installed program's): it never uses a GPU."""
    import torch

    return not torch.version.cuda and not (getattr(torch.backends, "mps", None) is not None
                                           and torch.backends.mps.is_built())


def processor_only_words() -> str:
    """Why learning runs on the processor here, and what would change it, in plain words."""
    if processor_build():  # the installed program: a graphics card in the computer is not used for learning
        return ("This copy of Vole learns on the processor even when the computer has a graphics card (the "
                "graphics-card version of its learning library is about 4 GB); Vole installed from its source with "
                "the training add-on learns on an NVIDIA graphics card, better and faster.")
    return "A computer with an NVIDIA graphics card learns better and faster."


def device_words(dev) -> str:  # noqa: ANN001
    import torch

    if dev.type == "cuda":
        return f"GPU ({torch.cuda.get_device_name(dev)})"
    if dev.type == "mps":
        return "GPU (Apple)"
    import os

    if processor_build():
        return "processor"
    if os.environ.get("VOLE_DEVICE", "").lower() == "cpu":
        return "processor (VOLE_DEVICE=cpu)"
    if torch.cuda.is_available():  # the card was there but in use by another video of the batch, or full
        return "processor (the graphics card was busy)"
    return "processor (no GPU found)"


def _network(kind: str = "light"):  # noqa: ANN202
    from torch import nn

    def block(cin: int, cout: int, k: int, convs: int = 1) -> nn.Sequential:
        layers = []
        for c in range(convs):
            layers += [nn.Conv2d(cin if c == 0 else cout, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout),
                       nn.ReLU()]
        return nn.Sequential(*layers, nn.MaxPool2d(2))

    if kind == "light":
        # three convolutions (16, 32, 64 channels), about 0.13 M weights: 0.4-0.6 s per batch of 1,024 pictures on
        # a laptop's processor, a few ms on a GPU
        body, width = [block(1, 16, 5), block(16, 32, 3), block(32, 64, 3)], 64
    elif kind == "wide":  # the first network (16-64-100, 5x5): 1.6 s per batch on the processor
        body, width = [block(1, 16, 5), block(16, 64, 5), block(64, 100, 5)], 100
    elif kind == "deep":  # two convolutions per stage, 32-64-128: for a GPU
        body, width = [block(1, 32, 3, 2), block(32, 64, 3, 2), block(64, 128, 3, 2)], 128
    else:
        raise ValueError(f"unknown network {kind!r}")
    hidden = 64 if kind == "light" else 128
    return nn.Sequential(*body, nn.AdaptiveAvgPool2d(5), nn.Flatten(), nn.Linear(width * 25, hidden), nn.ReLU(),
                         nn.Linear(hidden, EMBED_DIM, bias=False))


@dataclass
class LearnResult:
    embeddings: np.ndarray  # (N, EMBED_DIM) every picture
    silhouette: float
    batches: int
    seconds: float
    device: str
    stopped: str  # why training ended
    settings: dict
    network: object = None  # the trained network, only when asked for (``keep_network``)

    def record(self) -> dict:
        return {"silhouette": self.silhouette, "batches": self.batches, "seconds": round(self.seconds, 1),
                "device": self.device, "stopped": self.stopped, "settings": self.settings}


def learn_embeddings(pics: np.ndarray, frags: Fragments, n: int, settings: LearnSettings | None = None,
                     progress: Callable[[float], bool | None] | None = None,
                     keep_network: bool = False, augment: bool = False) -> LearnResult:
    """Train on the pictures of the fragments and return every picture's 8 numbers (with ``keep_network``,
    also the network, on the processor, to look at other videos' pictures: ``embed``). With ``augment``, each
    training picture is changed a little (brightness, noise, a slight turn and size): for a look that must hold
    across files filmed at other times (home cage), not only within one video."""
    import torch

    st = settings or LearnSettings()
    torch.manual_seed(st.seed)
    rng = np.random.default_rng(st.seed)
    dev = pick_device(st.device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    net = _network(st.network).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=st.learning_rate)
    data = torch.from_numpy(as_float(pics)[:, None]).to(dev)

    members = [np.flatnonzero(frags.of == f) for f in range(len(frags))]
    pos_frag = np.array([f for f in range(len(frags)) if len(members[f]) >= 2])
    pairs = frags.coexisting()
    if not len(pos_frag) or not pairs:
        raise ValueError("no fragments seen at the same moment: nothing to learn from")
    pos_w = np.array([len(members[f]) for f in pos_frag], float)
    pos_w /= pos_w.sum()
    neg = np.array([(f, g) for f, g, _ in pairs])
    neg_base = np.array([min(len(members[f]), len(members[g])) for f, g in neg], float)
    neg_base /= neg_base.sum()
    neg_loss = np.ones(len(neg))  # recent loss per pair of fragments, for drawing hard pairs more often

    # every fragment's pictures laid end to end, to draw one picture of many fragments at once
    flat = np.concatenate(members) if members else np.zeros(0, int)
    first = np.cumsum([0] + [len(m) for m in members[:-1]])
    count = np.array([len(m) for m in members])

    def one(fs: np.ndarray) -> np.ndarray:
        return flat[first[fs] + (rng.random(len(fs)) * count[fs]).astype(int)]

    def embed_all() -> np.ndarray:
        net.eval()
        out = []
        with torch.no_grad():
            # 1024 at a time: 4096 took 1.6 GB more of the graphics card with the deep network (0.4 GB, and no
            # slower, with 1024). With another program on the card that overflowed its memory into the
            # computer's, and one of the owner's social videos stood still for 10 minutes (2026-12-03)
            for k in range(0, len(data), EMBED_CHUNK):
                out.append(net(data[k:k + EMBED_CHUNK]).float().cpu().numpy())
        net.train()
        return np.concatenate(out) if out else np.zeros((0, EMBED_DIM), np.float32)

    used = np.flatnonzero(frags.of >= 0)
    sample = rng.choice(used, size=min(len(used), 1000 * n), replace=False)
    check_every = max(st.check_every, 5 * n)
    best_sil, best_state, best_batch = -np.inf, None, 0
    since, stopped = 0, "most batches"
    t0 = time.perf_counter()
    told = t0
    b = 0
    P = st.pairs_per_batch
    for b in range(1, st.max_batches + 1):
        pf = pos_frag[rng.choice(len(pos_frag), size=P, p=pos_w)]
        pa, pb = one(pf), one(pf)
        mix = 0.5 * neg_base + 0.5 * neg_loss / neg_loss.sum()
        nk = rng.choice(len(neg), size=P, p=mix)
        na, nb = one(neg[nk, 0]), one(neg[nk, 1])
        idx = torch.from_numpy(np.concatenate([pa, na, pb, nb])).to(dev)
        z = net(_augmented(data[idx], rng) if augment else data[idx])
        za, zb = z[:2 * P], z[2 * P:]
        d = torch.sqrt(((za - zb) ** 2).sum(1) + 1e-9)
        lp = torch.clamp(d[:P] - POS_MARGIN, min=0) ** 2
        ln = torch.clamp(NEG_MARGIN - d[P:], min=0) ** 2
        loss = lp.mean() + ln.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lnn = ln.detach().cpu().numpy()
        neg_loss[nk] = 0.7 * neg_loss[nk] + 0.3 * (lnn > 0)
        neg_loss = np.maximum(neg_loss, 0.02)
        if b % check_every == 0:
            emb = embed_all()[sample]
            _, g = kmeans(emb.astype(np.float64), n, seed=st.seed)
            sil = silhouette(emb.astype(np.float64), g)
            if np.isfinite(sil) and sil > best_sil + 1e-3:
                best_sil, best_batch, since = sil, b, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                since += 1
            if best_sil >= st.good_silhouette and since >= st.patience_good:
                stopped = "grouping good and no longer improving"
                break
            if since >= st.patience:
                stopped = "grouping no longer improving"
                break
        # time limit, progress and Stop every half second, not only at the checks: on a processor a check
        # came every 40-60 s, minutes with four videos at once, and the window took that for a hang
        now = time.perf_counter()
        if now - t0 > st.max_seconds:
            stopped = "time limit"
            break
        if now - told >= 0.5:
            told = now
            if progress is not None and progress(min(b / st.max_batches, 1.0)) is False:
                stopped = "cancelled"
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    emb = embed_all()
    return LearnResult(embeddings=emb, silhouette=float(best_sil), batches=best_batch,
                       seconds=time.perf_counter() - t0, device=device_words(dev), stopped=stopped,
                       settings=asdict(st), network=net.cpu().eval() if keep_network else None)


def _augmented(x, rng: np.random.Generator):  # noqa: ANN001, ANN202
    """Pictures (B, 1, H, W) changed a little: gain 0.7-1.3 and noise inside the animal (0 outside stays 0), a
    turn of up to 10 degrees and a size change of up to 10%."""
    import torch
    import torch.nn.functional as F

    b = x.shape[0]
    dev = x.device
    inside = (x != 0).to(x.dtype)
    gain = torch.from_numpy(rng.uniform(0.7, 1.3, (b, 1, 1, 1)).astype(np.float32)).to(dev)
    x = x * gain + inside * 0.05 * torch.randn_like(x)
    ang = np.radians(rng.uniform(-10, 10, b))
    sc = rng.uniform(0.9, 1.1, b)
    theta = np.zeros((b, 2, 3), np.float32)
    theta[:, 0, 0], theta[:, 0, 1] = np.cos(ang) / sc, -np.sin(ang) / sc
    theta[:, 1, 0], theta[:, 1, 1] = np.sin(ang) / sc, np.cos(ang) / sc
    grid = F.affine_grid(torch.from_numpy(theta).to(dev), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def new_network(kind: str = "light"):  # noqa: ANN201
    """An untrained network of the given kind (to load saved weights into)."""
    return _network(kind)


def embed(net, pics: np.ndarray, device: str = "cpu") -> np.ndarray:  # noqa: ANN001
    """Every picture's 8 numbers from a trained network (``LearnResult.network``)."""
    import torch

    dev = pick_device(device)
    net = net.to(dev).eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(pics), EMBED_CHUNK):
            x = torch.from_numpy(as_float(pics[k:k + EMBED_CHUNK])[:, None]).to(dev)
            out.append(net(x).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, EMBED_DIM), np.float32)
