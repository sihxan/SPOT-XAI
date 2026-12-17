"""Target deletion, matched background edits and fourfold crops for BDD frames."""

import math

import numpy as np

RW, RH = W_RAS, H_RAS = 1152, 640
FILL_PAD, BAND_PX, GAP_MIN = 2, 6, 4
DIRS = ("R", "L", "D", "U")


def pad_rect(r, p):
    x0, y0, x1, y1 = (int(v) for v in r)
    return (max(0, x0 - p), max(0, y0 - p), min(RW, x1 + p), min(RH, y1 + p))


def rect_mask(r):
    m = np.zeros((RH, RW), bool)
    x0, y0, x1, y1 = r
    m[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = True
    return m


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def inside(box, win):
    return win[0] <= box[0] and win[1] <= box[1] and box[2] <= win[2] and box[3] <= win[3]


def band_rgb(arr, fill, exclude=None):
    """Compute the mean RGB of the clipped outer ring, excluding protected pixels."""
    outer = pad_rect(fill, BAND_PX)
    ring = rect_mask(outer) & ~rect_mask(fill)
    if exclude is not None:
        ring = ring & ~exclude
    n = int(ring.sum())
    if n == 0:
        return None, 0
    m = np.asarray(arr)[ring].astype(np.float64).mean(0)
    return np.floor(m + 0.5).astype(np.uint8), n


def marker_mask(p, i):
    """Identify guide pixels by comparing the marked frame with its unmarked copy."""
    return np.any(np.asarray(p["states"]["O"][i]) != np.asarray(p["unmarked"]["O"][i]), axis=-1)


def target_fill(p, i):
    box = p["box_q"] if i == p["q2"] - 1 else p["box_p"]
    assert box is not None
    return pad_rect(box, FILL_PAD)


def deletion_check(p, i):
    """Check the target fill color and verify that the guide and surrounding pixels stayed fixed."""
    O = np.asarray(p["states"]["O"][i])
    T = np.asarray(p["states"]["T"][i])
    M = marker_mask(p, i)
    fill = target_fill(p, i)
    fm = rect_mask(fill)
    rgb, n = band_rgb(O, fill, M)
    keep = ~fm | M
    ok = (
        rgb is not None
        and bool(np.array_equal(T[keep], O[keep]))
        and bool((T[fm & ~M] == rgb).all())
    )
    return bool(ok), fill


def gap_base(fill):
    w = fill[2] - fill[0]
    return max(GAP_MIN, (w + 1) // 2)


def candidate(fill, d, g):
    x0, y0, x1, y1 = fill
    w, h = x1 - x0, y1 - y0
    if d == "R":
        return (x1 + g, y0, x1 + g + w, y1)
    if d == "L":
        return (x0 - g - w, y0, x0 - g, y1)
    if d == "D":
        return (x0, y1 + g, x1, y1 + g + h)
    assert d == "U"
    return (x0, y0 - g - h, x1, y0 - g)


def conditions(rect, fill, M, boxes_all, boxes_person):
    x0, y0, x1, y1 = rect
    c1 = x0 >= 0 and y0 >= 0 and x1 <= RW and y1 <= RH
    c2 = not overlap(rect, fill)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(RW, x1), min(RH, y1)
    c3 = not (cx0 < cx1 and cy0 < cy1 and bool(M[cy0:cy1, cx0:cx1].any()))
    c4 = not any(overlap(rect, b) for b in boxes_all)
    c4p = not any(overlap(rect, b) for b in boxes_person)
    return dict(i=bool(c1), ii=bool(c2), iii=bool(c3), iv=bool(c4), iv_person=bool(c4p))


def place(fill, M, boxes_all, boxes_person):
    """Find a matched background rectangle without changing the guide.

    Try right, left, below and above at one gap, then at twice the gap.
    Require an in-frame rectangle clear of the target, guide and annotated
    objects. Only if all eight placements fail solely on object overlap do
    we repeat the search excluding annotated people alone.
    """
    g0 = gap_base(fill)
    trials = [(d, m, candidate(fill, d, g0 * m)) for m in (1, 2) for d in DIRS]
    conds = [conditions(r, fill, M, boxes_all, boxes_person) for _, _, r in trials]

    def first(relaxed):
        for (d, m, r), c in zip(trials, conds):
            if c["i"] and c["ii"] and c["iii"] and (c["iv_person"] if relaxed else c["iv"]):
                return dict(
                    rect=[int(v) for v in r],
                    dir=d,
                    gap=int(g0 * m),
                    doubled=m == 2,
                    relaxed=relaxed,
                )
        return None

    hit = first(False)
    only_iv = all(c["i"] and c["ii"] and c["iii"] and not c["iv"] for c in conds)
    if hit is None and only_iv:
        hit = first(True)
    broad = None
    if hit is None and any(c["i"] and c["ii"] and c["iii"] for c in conds):
        broad = first(True)
    trail = [
        [d, m, c["i"], c["ii"], c["iii"], c["iv"], c["iv_person"]]
        for (d, m, _), c in zip(trials, conds)
    ]
    return hit, dict(
        gap_base=int(g0),
        trials=trail,
        all_fail_only_iv=bool(only_iv),
        broad_reading_would_place=broad is not None,
    )


def sham_pair(p, rects):
    """Apply each selected background edit and return marked and unmarked frames and fill colors."""
    marked, unmarked, rgbs = [], [], []
    for i in (0, 1):
        O = np.asarray(p["states"]["O"][i], dtype=np.uint8)
        U = np.asarray(p["unmarked"]["O"][i], dtype=np.uint8)
        M = np.any(O != U, axis=-1)
        r = tuple(int(v) for v in rects[i])
        rgb, n = band_rgb(O, r, M)
        assert rgb is not None and n > 0, "sham band empty"
        sm = rect_mask(r)
        assert not (sm & M).any(), "sham rect touches marker pixels"
        s = O.copy()
        s[sm] = rgb
        s[M] = O[M]
        su = U.copy()
        su[sm] = rgb
        marked.append(s)
        unmarked.append(su)
        rgbs.append([int(x) for x in rgb])
    return dict(marked=marked, unmarked=unmarked, rgb=rgbs)


def window_for(box, k):
    ww, wh = W_RAS // k, H_RAS // k
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = min(max(int(math.floor(cx - ww / 2 + 0.5)), 0), W_RAS - ww)
    y0 = min(max(int(math.floor(cy - wh / 2 + 0.5)), 0), H_RAS - wh)
    return (x0, y0, x0 + ww, y0 + wh)


def zoom_box(box, win, k):
    return (
        max(0, int(math.floor((box[0] - win[0]) * k))),
        max(0, int(math.floor((box[1] - win[1]) * k))),
        min(W_RAS, int(math.ceil((box[2] - win[0]) * k))),
        min(H_RAS, int(math.ceil((box[3] - win[1]) * k))),
    )


def mean_rgb_u8(arr):
    """Round each channel mean to the nearest integer, rounding halves up."""
    import numpy as np

    return np.floor(arr.reshape(-1, 3).astype(np.float64).mean(0) + 0.5).astype(np.uint8)


def crop_zoom(arr, win):
    import numpy as np
    from PIL import Image

    im = (
        Image.fromarray(np.ascontiguousarray(arr), "RGB")
        .crop(win)
        .resize((W_RAS, H_RAS), Image.Resampling.BICUBIC)
    )
    return np.asarray(im, dtype=np.uint8)


def blank_frame(q):
    """Create a uniform frame using the mean RGB of the marked query frame."""
    import numpy as np

    o = np.empty((H_RAS, W_RAS, 3), np.uint8)
    o[...] = mean_rgb_u8(q)
    return o


def edited_views(marked, clean, box, boxes_all, boxes_person):
    """Build original, target and background views from one BDD frame with half-open xyxy bounds."""
    if marked.shape != (RH, RW, 3) or marked.shape != clean.shape:
        raise ValueError("expected two aligned BDD rasters")
    if marked.dtype != np.uint8 or clean.dtype != np.uint8:
        raise ValueError("expected uint8 RGB")
    if not (0 <= box[0] < box[2] <= RW and 0 <= box[1] < box[3] <= RH):
        raise ValueError("box outside input")
    marker = (marked != clean).any(axis=-1)
    target = pad_rect(box, FILL_PAD)
    hit, _ = place(target, marker, boxes_all, boxes_person)
    if hit is None:
        raise ValueError("no eligible background box")
    views = {"O": marked.copy()}
    for key, rect in (("T", target), ("S", hit["rect"])):
        rgb, n = band_rgb(marked, rect, marker)
        if not n:
            raise ValueError("no pixels in ring")
        views[key] = marked.copy()
        views[key][rect_mask(rect) & ~marker] = rgb
    return views, hit
