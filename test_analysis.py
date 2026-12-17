"""Deterministic tests for the paired estimators using synthetic data."""

import csv
import math
import unittest
from pathlib import Path

from analysis import ARMS, analyze, contrasts, margin


class AnalysisTests(unittest.TestCase):
    def test_scores(self):
        self.assertAlmostEqual(margin([0, 0, 0], [[0, 0, 1], [2]], 0), math.log(2))
        self.assertEqual(margin([1000, 1002, 999], [[0], [1], [2]], 1), 2)
        with self.assertRaises(ValueError):
            margin([1, 2], [[0, 1], [1]], 0)

    def test_phase_and_net(self):
        cells = dict(zip(ARMS["phase"], [49, 20, 32, 80, 48, 35, 50, 44], strict=True))
        self.assertEqual(
            contrasts("phase", cells),
            dict(D_phase=70, same_I=77, cross_I=7, joint_vs_native=31, joint_vs_event=60),
        )

    def test_sites_and_signs(self):
        x = dict.fromkeys(ARMS["exchange"], 0)
        x.update(same_far_44=5, same_marked_44=2, cross_far_44=1, cross_marked_44=3)
        self.assertEqual(contrasts("exchange", x), dict(same_F_minus_M=3, cross_M_minus_F=2))
        x = dict.fromkeys(ARMS["selective"], 0)
        x.update(same_ST=10, same_TS=6, same_SS=7, same_TT=2, cross_TS=1)
        self.assertEqual(contrasts("selective", x)["delta_copy"], 6)

    def test_other_designs(self):
        for design, arms in ARMS.items():
            self.assertTrue(all(v == 0 for v in contrasts(design, dict.fromkeys(arms, 5)).values()))
        x = dict.fromkeys(ARMS["blank"], 0)
        x.update(Q0_B_S=2, Q2_B_T=1, Q2_R_T=2)
        self.assertEqual(contrasts("blank", x)["B_minus_R"], 1.5)
        x = dict.fromkeys(ARMS["paired_zoom"], 0)
        x.update(E_T=4, J_T=1)
        self.assertEqual(contrasts("paired_zoom", x)["difference"], 3)

    def test_groups_and_event_weighting(self):
        with Path(__file__).with_name("example_synthetic.csv").open() as f:
            rows = list(csv.DictReader(f))
        result = analyze(rows, "zoom", 1000)
        self.assertEqual(result, analyze(rows[::-1], "zoom", 1000))
        self.assertEqual(result["bootstrap"]["clusters"], 2)
        self.assertEqual(result["estimates"]["G"], dict(mean=1, ci95=[0, 1.5]))
        for bad in [rows[:-1], rows + [rows[0]]] + [
            [dict(rows[0], **change), *rows[1:]]
            for change in [
                dict(panel="x"),
                dict(arm="typo"),
                dict(value="NaN"),
                dict(cluster="x"),
                dict(unit="generated"),
            ]
        ]:
            with self.assertRaises(ValueError):
                analyze(bad, "zoom", 10)

    def test_response_units(self):
        rows = [
            dict(panel="sample", unit="generated", event=i, cluster=i, arm=a, value=int(a == "ST"))
            for i in ["first", "second"]
            for a in ARMS["joint"]
        ]
        self.assertEqual(analyze(rows, "joint", 50)["estimates"]["I_copy"]["mean"], 100)


if __name__ == "__main__":
    unittest.main()
