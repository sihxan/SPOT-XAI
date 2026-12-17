"""Build the eight combinations of temporal grouping, event scale and neighbor scale."""

from .edits import window_for, inside, crop_zoom, zoom_box
from .grouping import placements


def zoom_clips(frames, events, neighbors, boxes, marked, blank, draw):
    """Yield (arm, frames, query slot) in Table 23 order.

    frames contains 31 unmarked 1152 x 640 RGB arrays. Supply the original blank
    and a draw(rgb_copy, xyxy) callback implementing the study-specific guide.
    The caller must not mutate yielded frames, which share unchanged arrays.
    """
    if len(frames) != 31 or len(boxes) != 2 or marked not in events:
        raise ValueError("expected 31 frames, two event boxes and a marked event")
    layouts = placements(events, neighbors)
    if any(f.shape != (640, 1152, 3) or f.dtype.name != "uint8" for f in (*frames, blank)):
        raise ValueError("expected 1152 x 640 RGB uint8 frames")
    zoomed = {}
    for event, neighbor, box in zip(events, neighbors, boxes, strict=True):
        win = window_for(box, 4)
        if not inside(box, win) or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("target must fit in the crop")
        for i in (event, neighbor):
            zoomed[i] = crop_zoom(frames[i], win)
        if event == marked:
            guide = {
                1: draw(frames[event].copy(), box),
                4: draw(zoomed[event].copy(), zoom_box(box, win, 4)),
            }
    for place, slots in layouts.items():
        for a, b in ((1, 1), (4, 1), (1, 4), (4, 4)):
            images = list(frames)
            if a == 4:
                for i in events:
                    images[i] = zoomed[i]
            if b == 4:
                for i in neighbors:
                    images[i] = zoomed[i]
            images[marked] = guide[a]
            yield f"{place}_{a}{b}", [
                blank if i is None else images[i] for i in slots
            ], slots.index(marked)
