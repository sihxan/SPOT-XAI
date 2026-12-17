"""Redraw Figures 4, 5 and 6 from printed aggregates only."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from verify import rows


def context_plot():
    data = rows("figure04")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    panels = [
        (
            ["A_nat", "B_nat", "R_nat"],
            ["A · blank", "B · distant", "R · real"],
            "Event deletion sensitivity",
            "S − T in nats · 92 clips",
            3.1,
        ),
        (
            ["R_correct", "X_correct", "Xc_correct"],
            ["R · real", "X · foreign", "Xc · shifted"],
            "Foreign frame placement",
            "Correct responses · 84 clips",
            84,
        ),
    ]
    for ax, (keys, labels, title, xlabel, limit) in zip(axes, panels, strict=True):
        for i, (key, label, color) in enumerate(
            zip(keys, labels, ["#366191", "#925436", "#126858"], strict=True)
        ):
            y = [j + (i - 1) * 0.24 for j in range(len(data))]
            values = [float(r[key]) for r in data]
            ax.barh(y, values, height=0.18, color=color, label=label)
            for position, record in zip(y, data, strict=True):
                ax.text(
                    float(record[key]) + 0.015 * limit,
                    position,
                    record[key],
                    va="center",
                    fontsize=9,
                )
        ax.set(
            yticks=range(len(data)),
            yticklabels=[r["model"] for r in data],
            ylim=(2.55, -0.55),
            xlim=(0, limit),
            title=title,
            xlabel=xlabel,
        )
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9, frameon=False
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("BDD context controls · point estimates only", fontweight="bold")
    return fig


def phase_plot():
    data = rows("table23")
    models = list(dict.fromkeys(r["model"] for r in data))
    lookup = {(r["dataset"], r["model"]): r for r in data}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True, layout="constrained")
    for ax, ds in zip(axes, ["BDD", "JAAD", "VisDrone"]):
        ax.axvline(0, color="#90a4ae", lw=1)
        for i, model in enumerate(models):
            row = lookup.get((ds, model))
            if row is None:
                ax.text(8, i, "not in table", va="center", color="#687887")
                continue
            m, lo, hi = [float(row[k]) for k in ("D_pp", "lo_pp", "hi_pp")]
            color = "#126858" if i < 5 else "#83538f"
            ax.hlines(i, lo, hi, color=color, lw=2)
            ax.scatter(m, i, c=color, s=34)
            ax.text(hi + 3, i, f"{m:.1f}", va="center", fontsize=9)
        ax.set(
            yticks=range(len(models)),
            yticklabels=models,
            ylim=(6.6, -0.6),
            xlim=(-15, 112),
            title=ds,
        )
        ax.grid(axis="y", alpha=0.12)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.supxlabel("Zoom interaction difference (percentage points, paired 95% intervals)")
    fig.suptitle("Grouping effects at matched event and neighbor scales", fontweight="bold")
    return fig


def neighbor_plot():
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.5), sharey=True, layout="constrained")
    for ax, row in zip(axes, rows("figure06"), strict=True):
        for side, color in [("P", "#126858"), ("Q", "#83538f")]:
            y = [int(row[f"{k}_{side}"]) for k in ("same", "cross")]
            ax.plot([0, 1], y, "o-", color=color, lw=2.5)
            for x, count in enumerate(y):
                ax.text(
                    x + (0.08 if x else -0.08),
                    count,
                    f"{side} {count}",
                    color=color,
                    ha="left" if x else "right",
                    va="center",
                )
        ax.set(
            xticks=[0, 1],
            xticklabels=["SAME", "CROSS"],
            yticks=[0, 21, 42, 63, 84],
            xlim=(-0.5, 1.5),
            ylim=(0, 87),
            title=row["model"],
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Generated pedestrian responses / 84")
    fig.suptitle("Which neighbor helps at a fixed four-frame zoom budget?", fontweight="bold")
    fig.supxlabel("P shares the patch in SAME. Q shares it in CROSS.", fontsize=10)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    for name, make in [
        ("figure04", context_plot),
        ("figure05", phase_plot),
        ("figure06", neighbor_plot),
    ]:
        fig = make()
        fig.savefig(out / (name + ".png"), dpi=160)
        plt.close(fig)
