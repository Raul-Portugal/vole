"""Fragments of tracks between contacts, and giving each fragment an animal from what its pictures look like.

A *fragment* is a run of pictures of one track (the tracker's label) with no contact of that track
and no long gap inside it: one animal for certain. Two fragments of different tracks *coexist* when
they overlap in time: certainly two different animals.

After the network has turned every picture into a point (``embeddings``), :func:`assign_identities`
groups the points into as many groups as there are animals (k-means, started from a moment when every
animal was seen alone if there is one), gives each picture a probability for each group (from its
distance to the group's centre, to the power -7, as idtracker.ai does), and each fragment the group
most of its pictures fall into, surest fragments first, never one already held by a fragment it
coexists with. Every rule here is NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAX_GAP_S = 1.0  # a longer gap between two pictures of one track starts a new fragment
DISTANCE_POWER = 7.0  # a picture's probability for a group falls as distance ** -7 (idtracker.ai)


@dataclass
class Fragments:
    """``of[k]``: the fragment of picture k (-1: none). Per fragment: its track, first and last time,
    and how many pictures."""

    of: np.ndarray
    label: np.ndarray
    start_s: np.ndarray
    stop_s: np.ndarray
    size: np.ndarray

    def __len__(self) -> int:
        return len(self.label)

    def coexisting(self) -> list[tuple[int, int, float]]:
        """Pairs of fragments of different tracks that overlap in time, with the overlap (s)."""
        out = []
        order = np.argsort(self.start_s)
        for x, f in enumerate(order):
            for g in order[x + 1:]:
                if self.start_s[g] > self.stop_s[f]:
                    break
                if self.label[f] != self.label[g]:
                    ov = min(self.stop_s[f], self.stop_s[g]) - max(self.start_s[f], self.start_s[g])
                    if ov >= 0:
                        out.append((int(f), int(g), float(ov)))
        return out


def build_fragments(label: np.ndarray, time_s: np.ndarray, contacts: list[tuple[float, float, list[int]]],
                    min_size: int = 2) -> Fragments:
    """Cut each track's pictures into fragments at every contact of that track (``(start_s, stop_s,
    labels)``) and at gaps longer than MAX_GAP_S. Pictures taken during a contact of their track are left
    out. Fragments with fewer than ``min_size`` pictures are dropped (their pictures get -1)."""
    of = np.full(len(label), -1)
    frag_label, starts, stops, sizes = [], [], [], []
    for lab in np.unique(label):
        idx = np.flatnonzero(label == lab)
        idx = idx[np.argsort(time_s[idx], kind="stable")]
        mine = sorted((s, e) for s, e, who in contacts if lab in who)
        t = time_s[idx]
        inside = np.zeros(len(idx), bool)
        for s, e in mine:
            inside |= (t >= s) & (t <= e)
        current: list[int] = []
        prev_t = None

        def close(run: list[int], lab: int = int(lab)) -> None:
            if len(run) >= min_size:
                k = len(frag_label)
                of[run] = k
                frag_label.append(int(lab))
                starts.append(float(time_s[run[0]]))
                stops.append(float(time_s[run[-1]]))
                sizes.append(len(run))

        for j, k in enumerate(idx):
            if inside[j]:
                close(current)
                current, prev_t = [], None
                continue
            cut = prev_t is not None and (t[j] - prev_t > MAX_GAP_S
                                          or any(prev_t < s <= t[j] or prev_t <= e < t[j] for s, e in mine))
            if cut:
                close(current)
                current = []
            current.append(int(k))
            prev_t = t[j]
        close(current)
    return Fragments(of=of, label=np.array(frag_label, int), start_s=np.array(starts), stop_s=np.array(stops),
                     size=np.array(sizes, int))


# ---------------------------------------------------------------------------------------------- k-means
def kmeans(x: np.ndarray, k: int, init: np.ndarray | None = None, iterations: int = 50,
           seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Centres and the group of each point. Started from ``init`` or by k-means++."""
    rng = np.random.default_rng(seed)
    if init is None:
        centres = [x[rng.integers(len(x))]]
        for _ in range(1, k):
            d = np.min(((x[:, None, :] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            p = d / d.sum() if d.sum() > 0 else None
            centres.append(x[rng.choice(len(x), p=p)])
        c = np.array(centres, np.float64)
    else:
        c = np.array(init, np.float64)
    group = np.zeros(len(x), int)
    for it in range(iterations):
        d = ((x[:, None, :] - c[None]) ** 2).sum(-1)
        new = np.argmin(d, axis=1)
        if it and np.array_equal(new, group):
            break
        group = new
        for j in range(k):
            if np.any(group == j):
                c[j] = x[group == j].mean(0)
    return c, group


def silhouette(x: np.ndarray, group: np.ndarray) -> float:
    """Mean silhouette score (Rousseeuw 1987): near 1 when the groups are tight and far apart."""
    k = int(group.max()) + 1 if len(group) else 0
    if k < 2 or len(x) < 3:
        return float("nan")
    sq = (x * x).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * x @ x.T, 0))
    onehot = np.eye(k)[group]  # (N, k)
    counts = onehot.sum(0)
    sums = d @ onehot  # (N, k): summed distance to each group
    own = counts[group] - 1
    a = np.where(own > 0, sums[np.arange(len(x)), group] / np.maximum(own, 1), 0.0)
    mean_other = np.where(counts[None] > 0, sums / np.maximum(counts[None], 1), np.inf)
    mean_other[np.arange(len(x)), group] = np.inf
    b = mean_other.min(1)
    m = np.maximum(a, b)
    s = np.where((own > 0) & np.isfinite(b) & (m > 0), (b - a) / np.where(m > 0, m, 1), 0.0)
    return float(s.mean())


def picture_probabilities(emb: np.ndarray, centres: np.ndarray) -> np.ndarray:
    d = np.sqrt(((emb[:, None, :] - centres[None]) ** 2).sum(-1))
    w = np.maximum(d, 1e-6) ** -DISTANCE_POWER
    return w / w.sum(1, keepdims=True)


def global_moment(frags: Fragments, n: int) -> list[int] | None:
    """The fragments of the longest moment when all ``n`` tracks were seen alone at once (one fragment
    each), or None."""
    best, best_len = None, 0.0
    for f in range(len(frags)):
        t0 = frags.start_s[f]
        live = [g for g in range(len(frags)) if frags.start_s[g] <= t0 <= frags.stop_s[g]]
        labels = {int(frags.label[g]) for g in live}
        if len(labels) < n:
            continue
        pick = []
        for lab in sorted(labels):
            gs = [g for g in live if frags.label[g] == lab]
            pick.append(max(gs, key=lambda g: frags.stop_s[g]))
        length = min(frags.stop_s[g] for g in pick) - t0
        if length > best_len:
            best, best_len = pick, length
    return best


@dataclass
class IdentityResult:
    """Which animal (group) each fragment is, and how sure."""

    fragment_group: np.ndarray  # (F,) group of each fragment, -1 when none could be given
    fragment_sure: np.ndarray  # (F,) probability of that group (idtracker.ai's P2, from the votes)
    silhouette: float  # how well the pictures fall into groups (1 = perfectly)
    collisions: float  # share of coexisting time where two coexisting fragments voted for one group
    centres: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    connectivity: float = 0.0  # mean number of coexisting fragments / (n - 1) (idtracker.ai's warning)
    # (F,) how clearly the fragment's pictures lie nearer its group's centre than any other (median over its
    # pictures of the difference of distances, in units of the pictures' typical distance to their centre);
    # negative when it was pushed off its nearest group because a coexisting fragment held that group
    fragment_margin: np.ndarray = field(default_factory=lambda: np.zeros(0))


def assign_identities(emb: np.ndarray, frags: Fragments, n: int, seed: int = 0,
                      silhouette_sample: int = 2000) -> IdentityResult:
    """Group the pictures into ``n`` animals and give each fragment one of them (see the module)."""
    use = frags.of >= 0
    x = emb[use].astype(np.float64)
    fid = frags.of[use]
    F = len(frags)
    init = None
    moment = global_moment(frags, n)
    if moment is not None:
        init = np.array([x[fid == f].mean(0) for f in moment])
    centres, group = kmeans(x, n, init=init, seed=seed)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(x), size=min(silhouette_sample, len(x)), replace=False) if len(x) else np.zeros(0, int)
    sil = silhouette(x[pick], group[pick]) if len(pick) > 2 else float("nan")
    prob = picture_probabilities(x, centres)
    votes = np.zeros((F, n))
    np.add.at(votes, (fid, np.argmax(prob, 1)), 1.0)
    # P2 (idtracker.ai 2019): 1 / (1 + sum_j 2 ** (S_j - S_i)) over the other groups j
    diff = votes[:, None, :] - votes[:, :, None]  # [f, i, j] = S_j - S_i
    p2 = 1.0 / np.sum(np.exp2(np.minimum(diff, 60.0)), axis=2)  # includes j = i (2**0 = 1)
    pairs = frags.coexisting()
    neighbours: list[list[int]] = [[] for _ in range(F)]
    for f, g, _ in pairs:
        neighbours[f].append(g)
        neighbours[g].append(f)
    raw = np.argmax(votes, 1)
    total = sum(ov for _, _, ov in pairs)
    clash = sum(ov for f, g, ov in pairs if raw[f] == raw[g])
    out = np.full(F, -1)
    sure = np.zeros(F)
    for f in np.argsort(-p2.max(1), kind="stable"):
        taken = {int(out[g]) for g in neighbours[f] if out[g] >= 0}
        free = [j for j in range(n) if j not in taken]
        if not free:
            continue
        j = max(free, key=lambda j: p2[f, j])
        p = p2[f, free]
        out[f] = j
        sure[f] = float(p2[f, j] / p.sum()) if p.sum() > 0 else 0.0
    conn = float(np.mean([len(v) for v in neighbours]) / max(n - 1, 1)) if F else 0.0
    dist = np.sqrt(((x[:, None, :] - centres[None]) ** 2).sum(-1))
    spread = float(np.median(dist.min(1))) if len(x) else 1.0
    margin = np.full(F, -np.inf)
    for f in range(F):
        g = int(out[f])
        if g < 0 or n < 2:
            continue
        dd = dist[fid == f]
        if len(dd):
            margin[f] = float(np.median(np.delete(dd, g, axis=1).min(1) - dd[:, g])) / max(spread, 1e-9)
    return IdentityResult(fragment_group=out, fragment_sure=sure, silhouette=sil,
                          collisions=clash / total if total > 0 else 0.0, centres=centres, connectivity=conn,
                          fragment_margin=margin)


def chain_exam(frags: Fragments, ident: IdentityResult, certain: list[tuple[float, float, list[int]]],
               contacts: list[tuple[float, float, list[int]]], min_gap_s: float = 20.0) -> tuple[int, int]:
    """The exam of the learned look on stretches far apart in time.

    Each contact in ``certain`` (the frame-to-frame match was certain the names were kept; never used in
    training) joins the fragment of each track just before it to the one just after. Fragments joined
    this way, directly or through a chain, are one animal. For every such chain, each fragment starting
    at least ``min_gap_s`` after the chain's first fragment is compared with it: same group or not.
    Neighbouring fragments share where the animal was, how it stood and the light on it, so a look that
    learned those would pass a test on neighbours; ``min_gap_s`` apart it cannot. Returns (agreed,
    compared)."""
    parent = list(range(len(frags)))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f_in, f_out in contact_links(frags, certain, contacts):
        parent[root(f_in)] = root(f_out)
    chains: dict[int, list[int]] = {}
    for f in range(len(frags)):
        chains.setdefault(root(f), []).append(f)
    agreed = compared = 0
    for members in chains.values():
        if len(members) < 2:
            continue
        first = min(members, key=lambda f: frags.start_s[f])
        for f in members:
            if frags.start_s[f] >= frags.stop_s[first] + min_gap_s and ident.fragment_group[f] >= 0:
                compared += 1
                agreed += int(ident.fragment_group[f] == ident.fragment_group[first])
    return agreed, compared


def contact_links(frags: Fragments, known: list[tuple[float, float, list[int]]],
                  contacts: list[tuple[float, float, list[int]]]) -> list[tuple[int, int]]:
    """Pairs of fragments known to be one animal: for each contact in ``known`` (names known to be kept across
    it: the frame-to-frame match was certain, or the user said so), the last fragment of each of its tracks
    before it and the first after it, when no other contact of that track lies between them."""
    links = []
    for s, e, who in known:
        for lab in who:
            before = np.flatnonzero((frags.label == lab) & (frags.stop_s < s))
            after = np.flatnonzero((frags.label == lab) & (frags.start_s > e))
            if not len(before) or not len(after):
                continue
            f_in = int(before[np.argmax(frags.stop_s[before])])
            f_out = int(after[np.argmin(frags.start_s[after])])
            if any(lab in w and ((frags.stop_s[f_in] < s2 and e2 < s) or (e < s2 and e2 < frags.start_s[f_out]))
                   for s2, e2, w in contacts):
                continue
            links.append((f_in, f_out))
    return links


def pool_chains(emb: np.ndarray, frags: Fragments, ident: IdentityResult, links: list[tuple[int, int]], n: int,
                sure_alone: float = 0.99) -> tuple[IdentityResult, dict]:
    """The look decided over whole chains of fragments instead of fragment by fragment.

    Fragments joined by ``links`` (one animal for certain) form a chain; the chain's pictures vote together
    (idtracker.ai's P2 over the pooled votes), chains are given groups surest first, never one held by a chain
    they coexist with, and each fragment takes its chain's group, certainty and distance margin (median over the
    chain's pictures). A short fragment between two long ones of the same chain then borrows their evidence.
    A chain is not pooled (its fragments stay as ``ident`` has them) when two of its fragments coexist, or when a
    fragment sure on its own (``sure_alone``) votes for another group than the chain: a link is then suspect.
    The exam of the look must be taken on ``ident`` (unpooled): the links are the exam's own material."""
    F = len(frags)
    if F == 0 or not links or ident.centres.size == 0:
        return ident, {"chains": 0, "pooled_fragments": 0, "dissolved": 0}
    use = frags.of >= 0
    x = emb[use].astype(np.float64)
    fid = frags.of[use]
    prob = picture_probabilities(x, ident.centres)
    votes = np.zeros((F, n))
    np.add.at(votes, (fid, np.argmax(prob, 1)), 1.0)
    parent = list(range(F))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in links:
        parent[root(a)] = root(b)
    members: dict[int, list[int]] = {}
    for f in range(F):
        members.setdefault(root(f), []).append(f)
    pairs = frags.coexisting()
    co = {(f, g) for f, g, _ in pairs} | {(g, f) for f, g, _ in pairs}
    own_p2 = _p2(votes)
    dissolved = 0
    chain_of = np.arange(F)
    for r, ms in members.items():
        if len(ms) < 2:
            continue
        bad = any((f, g) in co for i, f in enumerate(ms) for g in ms[i + 1:])
        pooled = votes[ms].sum(0)
        best = int(np.argmax(pooled))
        bad = bad or any(own_p2[f].max() >= sure_alone and int(np.argmax(own_p2[f])) != best for f in ms)
        if bad:
            dissolved += 1
            continue
        chain_of[ms] = r
    chains = sorted(set(chain_of.tolist()))
    cidx = {c: k for k, c in enumerate(chains)}
    C = len(chains)
    cvotes = np.zeros((C, n))
    for f in range(F):
        cvotes[cidx[int(chain_of[f])]] += votes[f]
    p2 = _p2(cvotes)
    neighbours: list[set[int]] = [set() for _ in range(C)]
    for f, g, _ in pairs:
        a, b = cidx[int(chain_of[f])], cidx[int(chain_of[g])]
        if a != b:
            neighbours[a].add(b)
            neighbours[b].add(a)
    out = np.full(C, -1)
    sure = np.zeros(C)
    for c in np.argsort(-p2.max(1), kind="stable"):
        taken = {int(out[d]) for d in neighbours[c] if out[d] >= 0}
        free = [j for j in range(n) if j not in taken]
        if not free:
            continue
        j = max(free, key=lambda j: p2[c, j])
        p = p2[c, free]
        out[c] = j
        sure[c] = float(p2[c, j] / p.sum()) if p.sum() > 0 else 0.0
    dist = np.sqrt(((x[:, None, :] - ident.centres[None]) ** 2).sum(-1))
    spread = float(np.median(dist.min(1))) if len(x) else 1.0
    pic_chain = np.array([cidx[int(chain_of[f])] for f in fid]) if len(fid) else np.zeros(0, int)
    cmargin = np.full(C, -np.inf)
    for c in range(C):
        g = int(out[c])
        dd = dist[pic_chain == c]
        if g >= 0 and n >= 2 and len(dd):
            cmargin[c] = float(np.median(np.delete(dd, g, axis=1).min(1) - dd[:, g])) / max(spread, 1e-9)
    fc = np.array([cidx[int(chain_of[f])] for f in range(F)])
    pooled_n = int(sum(len(ms) for r, ms in members.items() if len(ms) > 1 and chain_of[ms[0]] == r))
    result = IdentityResult(fragment_group=out[fc], fragment_sure=sure[fc], silhouette=ident.silhouette,
                            collisions=ident.collisions, centres=ident.centres, connectivity=ident.connectivity,
                            fragment_margin=cmargin[fc])
    return result, {"chains": int(sum(1 for r, ms in members.items() if len(ms) > 1)),
                    "pooled_fragments": pooled_n, "dissolved": dissolved}


def _p2(votes: np.ndarray) -> np.ndarray:
    """idtracker.ai's P2 (2019): 1 / (1 + sum_j 2 ** (S_j - S_i)) over the other groups j."""
    diff = votes[:, None, :] - votes[:, :, None]
    return 1.0 / np.sum(np.exp2(np.minimum(diff, 60.0)), axis=2)


def contact_verdict(frags: Fragments, ident: IdentityResult, start_s: float, stop_s: float,
                    who: list[int], contacts: list[tuple[float, float, list[int]]] = (), margin: bool = False
                    ) -> tuple:
    """What the learned look says about one contact of tracks ``who``: the exchange (as
    ``ContactEvent.exchange``: who[x] continues as the returned [x]) and how sure (the least sure of the
    fragments entering and leaving it), or (None, 0) when it cannot say. The fragments taken are the
    last one of each track before the contact and the first after it, with no other contact of that
    track (from ``contacts``) in between. With ``margin``, a third value: the smallest distance margin of those
    fragments (``IdentityResult.fragment_margin``)."""
    ins, outs = [], []
    for lab in who:
        before = np.flatnonzero((frags.label == lab) & (frags.stop_s < start_s))
        after = np.flatnonzero((frags.label == lab) & (frags.start_s > stop_s))
        if not len(before) or not len(after):
            return (None, 0.0, -np.inf) if margin else (None, 0.0)
        f_in = int(before[np.argmax(frags.stop_s[before])])
        f_out = int(after[np.argmin(frags.start_s[after])])
        for s, e, w in contacts:
            if lab in w and ((frags.stop_s[f_in] < s and e < start_s)
                             or (stop_s < s and e < frags.start_s[f_out])):
                return (None, 0.0, -np.inf) if margin else (None, 0.0)
        ins.append(f_in)
        outs.append(f_out)
    gin = [int(ident.fragment_group[f]) for f in ins]
    gout = [int(ident.fragment_group[f]) for f in outs]
    if min(gin + gout) < 0 or len(set(gin)) != len(gin) or set(gin) != set(gout):
        return (None, 0.0, -np.inf) if margin else (None, 0.0)
    exchange = [who[gout.index(g)] for g in gin]
    sure = float(min(ident.fragment_sure[f] for f in ins + outs))
    if margin:
        m = float(min(ident.fragment_margin[f] for f in ins + outs)) if len(ident.fragment_margin) else -np.inf
        return exchange, sure, m
    return exchange, sure
