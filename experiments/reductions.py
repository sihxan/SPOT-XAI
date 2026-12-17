"""Study reductions for paired neighbors, UVO and decoder-input transfer."""

import numpy as np

ZOOM = ("same_P", "same_Q", "cross_P", "cross_Q")


def equations(v, mode):
    if mode == "ZOOM":
        s = v["same_P"] - v["same_Q"]
        c = v["cross_P"] - v["cross_Q"]
        return {
            **{f"rate_{a}": v[a] for a in ZOOM},
            "P_minus_Q_same": s,
            "P_minus_Q_cross": c,
            "partner_advantage": (s - c) / 2,
        }
    a = v["same_TS"] + v["same_ST"] - v["same_SS"] - v["same_TT"]
    b = v["cross_TS"] + v["cross_ST"] - v["cross_SS"] - v["cross_TT"]
    return {"I_copy_same": a, "I_copy_cross": b, "I_copy_same_minus_cross": a - b}


def columns(bank, rs, form):
    matrices = {}
    for context in ("R", "B"):
        for edit in ("O", "T", "S"):
            matrices[context, edit] = np.array(
                [bank[r, f"{form}_{context}_{edit}"][:3] for r in rs], dtype=float
            )
    t1 = matrices["B", "S"] - matrices["B", "T"]
    t2 = matrices["R", "S"] - matrices["R", "T"]
    return np.column_stack((t1, t2, t1 - t2, matrices["B", "O"] - matrices["R", "O"]))


def measures(data):
    def inter(p, g):
        return data["4_4", p, g] - data["1_4", p, g] - data["4_1", p, g] + data["1_1", p, g]

    d = inter("same", "baseline") - inter("cross", "baseline")
    am = inter("same", "baseline") - inter("same", "marked")
    af = inter("same", "baseline") - inter("same", "far")
    bm = inter("cross", "marked") - inter("cross", "baseline")
    bf = inter("cross", "far") - inter("cross", "baseline")
    a, b = am - af, bm - bf
    contrasts = [
        data[z, "same", "marked"]
        - data[z, "cross", "marked"]
        - data[z, "same", "far"]
        + data[z, "cross", "far"]
        for z in ("1_1", "1_4", "4_1", "4_4")
    ]
    c11, c14, c41, c44 = contrasts
    assert np.allclose(a + b, -c44 + c14 + c41 - c11, rtol=0, atol=1e-10)
    return np.concatenate(
        (
            d,
            am,
            af,
            bm,
            bf,
            a,
            b,
            a + b,
            *contrasts,
            am - 0.5 * d,
            af - 0.5 * d,
            bm - 0.5 * d,
            bf - 0.5 * d,
        )
    )
