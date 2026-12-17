"""Compare paired analysis with the study functions on synthetic input."""

import numpy as np
from analysis import ARMS, contrasts
from experiments.reductions import equations, columns, measures


def main():
    rng = np.random.default_rng(20261130)

    def panel(design):
        names = ARMS[design]
        return dict(zip(names, rng.normal(size=len(names)), strict=True))

    def check(x, y):
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)

    for _ in range(100):
        x = panel("zoom")
        check(contrasts("zoom", x)["G"], equations(x, "ZOOM")["partner_advantage"])
        x = panel("selective")
        check(
            contrasts("selective", x)["delta_copy"],
            equations(x, "DELETE")["I_copy_same_minus_cross"],
        )
        x = panel("exchange")
        # The baseline terms in measures() cancel in both exchange contrasts.
        values = {
            (z, p, s): np.array([x.get(p + "_" + s + "_" + z.replace("_", ""), 0.0)])
            for z in ("1_1", "1_4", "4_1", "4_4")
            for p in ("same", "cross")
            for s in ("baseline", "marked", "far")
        }
        check(list(contrasts("exchange", x).values()), measures(values)[5:7])
        x = panel("blank")
        bank = {(0, k): [v, v, v] for k, v in x.items()}
        for q in ("Q0", "Q2"):
            for c in ("B", "R"):
                bank[0, q + "_" + c + "_O"] = [0, 0, 0]
        paired = (columns(bank, [0], "Q0") + columns(bank, [0], "Q2")) / 2
        check(list(contrasts("blank", x).values()), paired[0, :9:3])
    print("PASS · 400 synthetic contrasts against the study reducers")


if __name__ == "__main__":
    main()
