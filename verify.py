"""Check method files, sample sizes and arithmetic using the aggregate tables."""

import csv
import hashlib
from pathlib import Path

from analysis import ARMS, contrasts

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / "aggregates" / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(observed, reported, tolerance=0.05001):
    check(abs(observed - float(reported)) <= tolerance, (observed, reported))


def verify():
    with (HERE / "source_index.csv").open(newline="") as f:
        index = list(csv.DictReader(f))
    paths = {
        p.relative_to(HERE).as_posix()
        for p in (HERE / "experiments").rglob("*")
        if p.is_file() and p.suffix in (".py", ".cc")
    }
    check(len(index) == len(paths) and {x["path"] for x in index} == paths, "incomplete index")
    for record in index:
        path = HERE / record["path"]
        raw = path.read_bytes()
        check(hashlib.sha256(raw).hexdigest() == record["distributed_sha256"], str(path))
        if path.suffix == ".py":
            compile(raw, str(path), "exec")
    print(f"Method source hashes and Python compilation OK ({len(index)} sources)")
    devices = rows("table12")
    check(len(devices) == 7, "processor count")
    for r in devices:
        check(
            int(r["rows_per_group"]) * 32 == int(r["frames_per_group"]) * int(r["rows_per_clip"]), r
        )
    phase = rows("table23")
    check(len({(r["dataset"], r["model"]) for r in phase}) == len(phase) == 19, "phase panels")
    for r in phase:
        n = int(r["n"])
        check(n == dict(BDD=95, JAAD=138, VisDrone=94)[r["dataset"]], r)
        counts = {k: int(r[k]) for k in ARMS["phase"]}
        check(all(0 <= v <= n for v in counts.values()), r)
        pp = 100 * contrasts("phase", counts)["D_phase"] / n
        close(pp, r["D_pp"])
        print(f"{r['dataset']:9s} {r['model']:19s} D_phase {pp:6.1f} pp")
    context = {r["model"]: r for r in rows("figure04")}
    native = {r["model"]: r for r in phase if r["dataset"] == "BDD"}
    check(len(rows("table03")) == 7 and len(context) == 3, "native panels")
    for r in rows("table03"):
        ref = native[r["model"]]
        check(r["n"] == ref["n"] and r["R_correct"] == ref["same_11"], r)
        if r["model"] in context:
            group = context[r["model"]]
            close(float(group["A_nat"]), r["A_nat"], 0.00051)
            check(group["edit_n"] == r["edit_n"] == "92" and group["foreign_n"] == "84", r)
            check(
                all(0 <= int(group[k]) <= 84 for k in ["R_correct", "X_correct", "Xc_correct"]), r
            )
    for r in rows("table05"):
        close(100 * (int(r["O"]) - int(r["T"])) / int(r["n"]), r["raw_gap_pp"])
    for r in rows("table18"):
        for q in ["Q0", "Q1", "Q2"]:
            check(float(r[q + "_lo"]) <= float(r[q]) <= float(r[q + "_hi"]), r)
        if r["context"] != "N2":
            check(context["Qwen3.5-9B"][r["context"] + "_nat"] == r["Q0"], r)
    for r in rows("table07"):
        n = int(r["n"])
        close(100 * (int(r["joint"]) - int(r["native"])) / n, r["net_pp"])
        close(100 * (int(r["joint"]) - int(r["event"])) / n, r["joint_vs_event_pp"])
        check(int(r["matched_n"]) == {"BDD": 30, "JAAD": 64}[r["dataset"]], r)
        full = [
            p
            for p in phase
            if p["dataset"] == r["dataset"]
            and p["model"].startswith(
                {"9B": "Qwen3.5-9B", "27B": "Qwen3.5-27B", "Gemma": "Gemma", "GLM": "GLM"}[
                    r["model"]
                ]
            )
        ]
        if full:
            check(
                [full[0]["same_" + s] for s in ("11", "41", "44")]
                == [r[k] for k in ("native", "event", "joint")],
                r,
            )
        else:
            check((r["dataset"], r["model"]) == ("JAAD", "27B"), r)
    for r in rows("table04_16"):
        vals = {k: int(r[k]) for k in ARMS["joint"]}
        close(100 * contrasts("joint", vals)["I_copy"] / int(r["n"]), r["I_pp"], 0.05001)
        close(float(r["tau_person"]) - float(r["tau_background"]), r["I_nat"], 0.00151)
    for r in rows("table14"):
        (match,) = [z for z in phase if z["dataset"] == r["dataset"] and z["model"] == r["model"]]
        for unit, eps in [("pp", 0.10001), ("nat", 0.00151)]:
            check(r["q0_" + unit] == match["D_" + unit], r)
            close(float(r["outline_" + unit]) - float(r["q0_" + unit]), r["change_" + unit], eps)
    matches = rows("table08_09")
    for r in matches:
        check(int(r["net_count"]) == int(r["S"]) - int(r["T"]), r)
    event, joint = [r for r in matches if r["dataset"] == "JAAD"]
    (ref,) = [r for r in rows("table07") if r["dataset"] == "JAAD" and r["model"] == "27B"]
    close(100 * (int(joint["net_count"]) - int(event["net_count"])) / 64, ref["delta_g_EP_pp"])
    close(float(joint["tau_EP_nat"]) - float(event["tau_EP_nat"]), ref["delta_tau_EP_nat"], 0.01501)
    for r in rows("aerial_residual"):
        lo, hi, bound = map(float, (r["lo"], r["hi"], r["tolerance_nat"]))
        check(lo > 0 and not (-bound <= lo <= 0 <= hi <= bound), r)
    for r in rows("table22"):
        check(0 <= int(r["errors_among_passes"]) <= int(r["reader_pass"]) <= int(r["total"]), r)
    for r in rows("table20"):
        check(int(r["best"]) - int(r["base"]) == int(r["gained"]) - int(r["lost"]), r)
    restoration = rows("table21")
    check(
        all(
            int(r["n"]) == int(r["restored_pedestrian"]) + int(r["restored_other"])
            for r in restoration
        ),
        restoration,
    )
    check(sum(int(r["restored_pedestrian"]) for r in restoration) == 35, "restoration")
    zoom = {r["model"]: r for r in rows("figure06")}
    for r in rows("table24"):
        z = zoom[r["model"]]
        counts = {k: int(z[k]) for k in ARMS["zoom"]}
        close(100 * contrasts("zoom", counts)["G"] / int(z["n"]), r["G_gen_pp"])
        close((float(r["SAME_PQ"]) - float(r["CROSS_PQ"])) / 2, r["G_nat"], 0.00101)
    for r in rows("table25"):
        close(float(r["SAME_copy"]) - float(r["CROSS_copy"]), r["diff_nat"], 0.00151)
    for r in rows("table26"):
        close(float(r["B_nat"]) - float(r["R_nat"]), r["diff_nat"], 0.00151)
    check(
        {(r["dataset"], r["n"], r["clusters"]) for r in rows("table27")}
        == {("BDD", "95", "93"), ("JAAD", "138", "138")},
        "exchange denominators",
    )
    print("PASS · aggregate arithmetic and sample checks. Intervals are reported values.")


if __name__ == "__main__":
    verify()
