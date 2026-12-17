"""Paired analyses for the small-object recognition experiments. Run from this directory, on one panel at a time."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from experiments.bootstrap import paired


def margin(logits, token_groups, target):
    """Pool distinct first-token variants within each label. The shared normalizer cancels."""
    candidates = []
    used = set()
    for ids in token_groups:
        ids = set(ids)
        if (
            not ids
            or used & ids
            or not all(isinstance(i, int) and 0 <= i < len(logits) for i in ids)
        ):
            raise ValueError("empty, shared or invalid candidate tokens")
        used.update(ids)
        values = [float(logits[i]) for i in ids]
        if not all(map(math.isfinite, values)):
            raise ValueError("nonfinite logits")
        peak = max(values)
        candidates.append(peak + math.log(math.fsum(math.exp(x - peak) for x in values)))
    if len(candidates) < 2 or not 0 <= target < len(candidates):
        raise ValueError("need a target class and a competitor")
    return candidates[target] - max(v for i, v in enumerate(candidates) if i != target)


def interaction(x, prefix):
    return x[prefix + "44"] - x[prefix + "14"] - x[prefix + "41"] + x[prefix + "11"]


def copy_effect(x, prefix):
    # First letter edits the event, second the physical partner.
    return (x[prefix + "ST"] - x[prefix + "TT"]) - (x[prefix + "SS"] - x[prefix + "TS"])


def contrasts(design, x):
    if design == "phase":
        a, b = (interaction(x, p + "_") for p in ("same", "cross"))
        return dict(
            D_phase=a - b,
            same_I=a,
            cross_I=b,
            joint_vs_native=x["same_44"] - x["same_11"],
            joint_vs_event=x["same_44"] - x["same_41"],
        )
    if design == "zoom":
        s = x["same_P"] - x["same_Q"]
        c = x["cross_P"] - x["cross_Q"]
        return dict(G=(s - c) / 2, same_PQ=s, cross_PQ=c)
    if design == "selective":
        a, b = (copy_effect(x, p + "_") for p in ("same", "cross"))
        return dict(delta_copy=a - b, same_copy=a, cross_copy=b)
    if design == "joint":
        return dict(
            tau_background=x["SS"] - x["TS"],
            tau_person=x["ST"] - x["TT"],
            I_copy=copy_effect(x, ""),
            tau_EP=x["SS"] - x["TT"],
        )
    if design == "exchange":
        a = interaction(x, "same_far_") - interaction(x, "same_marked_")
        b = interaction(x, "cross_marked_") - interaction(x, "cross_far_")
        return dict(same_F_minus_M=a, cross_M_minus_F=b)
    if design == "blank":
        # UVO uses two prompt orders. Pair them before resampling recordings.
        b, r = (
            sum(x[f"{q}_{c}_S"] - x[f"{q}_{c}_T"] for q in ("Q0", "Q2")) / 2 for c in ("B", "R")
        )
        return dict(tau_B=b, tau_R=r, B_minus_R=b - r)
    if design == "stair":
        a, b, r = (x[c + "_S"] - x[c + "_T"] for c in "ABR")
        return dict(tau_A=a, tau_B=b, tau_R=r, A_minus_B=a - b, B_minus_R=b - r)
    if design == "foreign":
        return dict(R_minus_X=x["R"] - x["X"], Xc_minus_X=x["Xc"] - x["X"])
    if design == "paired_zoom":
        e, co = (x[c + "_S"] - x[c + "_T"] for c in ("E", "J"))
        return dict(tau_EP_E=e, tau_EP_J=co, difference=co - e, recall_delta=x["J_O"] - x["E_O"])
    raise ValueError(design)


SCALES = ("11", "41", "14", "44")
EDITS = ("SS", "TS", "ST", "TT")
PLACES = ("same", "cross")
ARMS = {
    "phase": [f"{p}_{z}" for p in PLACES for z in SCALES],
    "zoom": [f"{p}_{side}" for p in PLACES for side in "PQ"],
    "selective": [f"{p}_{e}" for p in PLACES for e in EDITS],
    "joint": list(EDITS),
    "exchange": [f"{p}_{site}_{z}" for p in PLACES for site in ("marked", "far") for z in SCALES],
    "blank": [f"{q}_{c}_{e}" for q in ("Q0", "Q2") for c in "BR" for e in "ST"],
    "stair": [f"{c}_{e}" for c in "ABR" for e in "ST"],
    "foreign": ["R", "X", "Xc"],
    "paired_zoom": [f"{c}_{e}" for c in ("E", "J") for e in "OST"],
}


def analyze(rows, design, draws=100_000, seed=20261130):
    """Each panel must have one endpoint and exactly one value per event × arm."""
    data = defaultdict(dict)
    clusters = {}
    panels = set()
    for row in rows:
        panel, unit, event, group, arm = (
            row[k].strip() for k in ("panel", "unit", "event", "cluster", "arm")
        )
        if not all((panel, event, group)) or unit not in ("nat", "c6", "generated"):
            raise ValueError("missing identifier or unsupported unit")
        panels.add((panel, unit))
        value = float(row["value"])
        if not math.isfinite(value) or (unit != "nat" and value not in (0, 1)):
            raise ValueError("expected finite margin or 0/1 response")
        if (
            arm not in ARMS[design]
            or arm in data[event]
            or clusters.setdefault(event, group) != group
        ):
            raise ValueError("unknown or repeated arm, or changed recording")
        data[event][arm] = value if unit == "nat" else 100 * value
    if len(panels) != 1 or len(set(clusters.values())) < 2 or draws < 1:
        raise ValueError("need one panel, one endpoint, at least two clusters and positive draws")
    events = sorted(data)
    if any(set(data[e]) != set(ARMS[design]) for e in events):
        raise ValueError("incomplete paired cells")
    results = [contrasts(design, data[e]) for e in events]
    stats, audit = paired(
        [clusters[e] for e in events], [list(x.values()) for x in results], reps=draws, seed=seed
    )
    return dict(
        panel=panel,
        endpoint=unit,
        scale="nat" if unit == "nat" else "pp",
        estimates=dict(zip(results[0], stats, strict=True)),
        bootstrap=audit,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", choices=ARMS)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as file:
        print(
            json.dumps(analyze(csv.DictReader(file), args.design, args.draws, args.seed), indent=2)
        )
