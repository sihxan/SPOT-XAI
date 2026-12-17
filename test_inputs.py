import unittest

import numpy as np

from experiments.edits import (
    edited_views,
    pad_rect,
    rect_mask,
    place,
    window_for,
    crop_zoom,
    zoom_box,
    blank_frame,
)
from experiments.grouping import context_geometry, placements, contexts
from experiments.labels import category, historic_glm


class InputTests(unittest.TestCase):
    def test_change_of_mate(self):
        event, p = [6, 12], [7, 13]
        order = placements(event, p)
        for seq in order.values():
            self.assertEqual([i for i in seq if i is not None], list(range(31)))
        trace = dict(
            original_event_pair=event,
            original_mates=p,
            zoom={"4_4": {"comparators": {k: dict(source_slots=v) for k, v in order.items()}}},
        )
        self.assertEqual(context_geometry(trace), (event, p, [5, 11], []))
        plan = contexts(order["same"], event, ["u", "v"])
        self.assertEqual(
            [plan[key].count(None) for key in ("N2", "A", "B", "R", "X", "Xc")], [0, 30, 3, 1, 1, 1]
        )
        self.assertEqual([plan["X"][7], plan["Xc"][5], plan["Xc"][7]], ["u", "u", 7])
        jaad = placements([5, 6], [4, 7])
        self.assertEqual(jaad["cross"][jaad["cross"].index(5) ^ 1], 6)
        with self.assertRaises(ValueError):
            contexts(jaad["same"], [5, 6], ["u", "v"])

    def test_matched_fill(self):
        blank = np.full((640, 1152, 3), 17, dtype=np.uint8)
        box = (302, 300, 310, 320)
        clean = blank.copy()
        clean[rect_mask(box)] = 189
        marked = clean.copy()
        marked[299, 301] = [0, 255, 255]
        cells, hit = edited_views(marked, clean, box, [box], [box])
        self.assertEqual(hit["dir"], "R")
        self.assertFalse(hit["relaxed"])
        np.testing.assert_array_equal(cells["T"][rect_mask(box)], 17)
        np.testing.assert_array_equal(cells["S"], marked)
        np.testing.assert_array_equal(cells["T"][299, 301], marked[299, 301])
        target = pad_rect(box, 2)
        self.assertEqual(rect_mask(target).sum(), rect_mask(hit["rect"]).sum())
        mask = np.zeros((640, 1152), bool)
        all_boxes = [(0, 0, 1152, 640)]
        self.assertTrue(place(target, mask, all_boxes, [box])[0]["relaxed"])
        self.assertIsNone(place(target, mask, all_boxes, all_boxes)[0])
        np.testing.assert_array_equal(blank_frame(blank), blank)

    def test_all_eight_inputs(self):
        from experiments.zoom import zoom_clips
        from analysis import ARMS

        frame = np.zeros((640, 1152, 3), dtype=np.uint8)
        frame[0, 0] = 255

        def draw(x, box):
            x[box[1], box[0]] = 99
            return x

        clips = list(
            zoom_clips(
                [frame] * 31,
                [6, 12],
                [7, 13],
                [(300, 200, 306, 210)] * 2,
                6,
                np.full_like(frame, 11),
                draw,
            )
        )
        self.assertEqual([a for a, _, _ in clips], ARMS["phase"])
        for (arm, x, ix), (_, y, iy) in zip(clips[:4], clips[4:]):
            self.assertEqual(iy, ix + 1)
            self.assertTrue(all(left is right for left, right in zip(x[:-1], y[1:])))
            self.assertEqual(x[ix][0, 0, 0], 0 if arm[-2] == "4" else 255)
            self.assertEqual(x[ix + 1][0, 0, 0], 0 if arm[-1] == "4" else 255)
            self.assertEqual(x[ix - 1][0, 0, 0], 255)
            self.assertEqual(np.count_nonzero(x[ix][:, :, 0] == 99), 1)

    def test_crop(self):
        win = window_for((0, 0, 9, 12), 4)
        self.assertEqual(win, (0, 0, 288, 160))
        self.assertEqual(zoom_box((0, 0, 9, 12), win, 4), (0, 0, 36, 48))
        self.assertEqual(window_for((1100, 590, 1152, 640), 4), (864, 480, 1152, 640))
        rgb = np.full((640, 1152, 3), 127, dtype=np.uint8)
        np.testing.assert_array_equal(crop_zoom(rgb, win), rgb)

    def test_parsers(self):
        self.assertEqual(category(" Pedestrian."), "pedestrian")
        self.assertEqual(historic_glm("pedestrian<|end_of_box|>"), "pedestrian")
        self.assertEqual(category("unknown"), "other")
