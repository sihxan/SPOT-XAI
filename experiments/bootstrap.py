"""Paired contrasts with recording-level resampling and event-weighted means."""

import hashlib
import json
import math
import collections
import numpy as np

SEED = 20261130
REPS = 100_000
C7_NAMES = ("S_PS", "T_PS", "S_PT", "T_PT", "S_PO", "T_PO")
C7_MATRIX = {
    "tau_E_given_PO": (0, 0, 0, 0, 1, -1),
    "tau_E_given_PS": (1, -1, 0, 0, 0, 0),
    "tau_EP": (1, 0, 0, -1, 0, 0),
    "partner_delete_on_event_sham": (1, 0, -1, 0, 0, 0),
    "increment_1": (0, 1, 0, -1, 0, 0),
    "I_copy": (-1, 1, 1, -1, 0, 0),
    "tau_EP_minus_tau_E_given_PO_reference": (1, 0, 0, -1, -1, 1),
}


def require(x, label):
    if not x:
        raise ValueError(label)


def paired(groups, cols, *, reps=REPS, seed=SEED):
    """One common PCG64 cluster sample for all columns and both units."""
    v = np.asarray(cols, dtype=np.float64)
    require(
        len(groups) > 0
        and v.ndim == 2
        and v.shape[0] == len(groups)
        and bool(np.isfinite(v).all()),
        "PAIRED_SHAPE_OR_NONFINITE",
    )
    by = collections.defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    rows = [by[x] for x in sorted(by)]
    gv = np.array(
        [[math.fsum(float(v[i, j]) for i in ix) for j in range(v.shape[1])] for ix in rows]
    )
    ns = np.array([len(a) for a in rows])
    draws = np.empty((reps, v.shape[1]))
    rng = np.random.Generator(np.random.PCG64(seed))
    draw_sha = hashlib.sha256()
    for lo in range(0, reps, 2048):
        hi = min(lo + 2048, reps)
        x = rng.integers(0, len(rows), size=(hi - lo, len(rows)), dtype=np.int64)
        draw_sha.update(x.astype("<i8", copy=False).tobytes())
        draws[lo:hi] = gv[x].sum(axis=1) / ns[x].sum(axis=1)[:, None]
    pts = [math.fsum(float(x) for x in v[:, j]) / len(v) for j in range(v.shape[1])]
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    hashes = dict(
        seed=seed,
        draws=reps,
        draw_indices_sha256=draw_sha.hexdigest(),
        n=len(v),
        clusters=len(rows),
        group_layout_sha256=hashlib.sha256(
            json.dumps(list(groups), ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest(),
    )
    return [
        dict(mean=p, ci95=[float(ci[0, j]), float(ci[1, j])]) for j, p in enumerate(pts)
    ], hashes


def effect_table(groups, names, columns, vectors, *, reps=REPS):
    a = np.asarray(columns, dtype=np.float64)
    require(a.shape == (len(groups), len(names), 2), "EFFECT_TABLE_SHAPE")
    W = np.asarray(list(vectors.values()), dtype=np.float64)
    require(W.shape == (len(vectors), len(names)), "COEFFICIENT_SHAPE")
    v = np.einsum("nau,ea->neu", a, W).reshape(len(groups), -1)
    stats, receipt = paired(groups, v, reps=reps)
    return {k: dict(nat=stats[2 * i], pp=stats[2 * i + 1]) for i, k in enumerate(vectors)}, receipt
