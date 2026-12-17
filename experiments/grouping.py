"""Check the two physical neighbors in a prepared 32-slot zoom trace."""


def context_geometry(trace):
    e = trace["original_event_pair"]
    p = trace["original_mates"]
    q = [2 * i - j for i, j in zip(e, p, strict=True)]
    cmp = trace["zoom"]["4_4"]["comparators"]
    reason = []
    if any(not 0 <= i < 32 for i in q):
        reason.append("Q_OUTSIDE_SOURCE_CLIP")
    if set(q) & set(e):
        reason.append("Q_IS_OTHER_EVENT")
    if not reason and len(set(e + q)) != 4:
        reason.append("Q_FOUR_FRAME_DUPLICATE")
    if all(0 <= i < 32 for i in q) and any(
        i not in v["source_slots"] for v in cmp.values() for i in q
    ):
        reason.append("Q_DROPPED_SOURCE_OR_BLANK")
    for place, v in cmp.items():
        slots = v["source_slots"]
        kept = [x for x in slots if x is not None]
        assert len(kept) == 31 and kept == sorted(kept) and len(set(kept)) == 31
        for a, b, c in zip(e, p, q, strict=True):
            assert abs(a - b) == abs(a - c) == 1 and b != c
            assert ((slots.index(a) ^ 1) == slots.index(b)) == (place == "same")
            if not reason:
                assert ((slots.index(a) ^ 1) == slots.index(c)) == (place == "cross")
    return e, p, q, reason


def placements(event, p):
    """Build the report's two padded layouts with zero-based positions in the 31-frame source."""
    event, p = tuple(event), tuple(p)
    if len(event) != 2 or len(p) != 2 or len(set(event + p)) != 4:
        raise ValueError("two events and two distinct neighbors required")
    if any(i not in range(31) for i in event + p) or any(abs(i - j) != 1 for i, j in zip(event, p)):
        raise ValueError("invalid source indices")
    frames = tuple(range(31))
    for same, cross in ((frames + (None,), (None,) + frames), ((None,) + frames, frames + (None,))):
        if all(same[same.index(i) ^ 1] == j for i, j in zip(event, p)):
            return {"same": same, "cross": cross}
    raise ValueError("no common padding direction for both pairs")


def contexts(source_slots, event, foreign):
    """Return Table 1 plans as source IDs. None denotes a blank, including the padding."""
    event = tuple(event)
    if len(source_slots) != 32 or [i for i in source_slots if i is not None] != list(range(31)):
        raise ValueError("expected 31 ordered real frames and one blank")
    if source_slots[0] is not None and source_slots[-1] is not None:
        raise ValueError("padding must be at an end")
    if len(event) != 2 or len(foreign) != 2 or any(i not in range(31) for i in event):
        raise ValueError("two events and two donor frames required")
    loc = [source_slots.index(i) for i in event]
    partner = [i ^ 1 for i in loc]
    other = [2 * i - j for i, j in zip(loc, partner)]
    if len(set(loc + partner + other)) != 6 or any(
        i not in range(32) or source_slots[i] is None for i in partner + other
    ):
        raise ValueError("ineligible for the six-layout comparison")
    r = list(source_slots)
    a = [None] * 32
    b, x, xc = r.copy(), r.copy(), r.copy()
    for i, j, k, donor in zip(loc, partner, other, foreign, strict=True):
        a[i] = r[i]
        b[j] = None
        x[j] = xc[k] = donor
    return dict(N2=list(event), A=a, B=b, R=r, X=x, Xc=xc)
