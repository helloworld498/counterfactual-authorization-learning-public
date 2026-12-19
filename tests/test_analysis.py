import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import analyze


class AnalysisTests(unittest.TestCase):
    def test_frozen_report_and_figure(self):
        self.assertEqual(analyze.report(), (analyze.ROOT / "RESULTS.md").read_text(encoding="utf-8"))
        svg = analyze.main_figure()
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (analyze.ROOT / "main.svg").read_text(encoding="utf-8"))

    def test_primary_counts(self):
        report = analyze.report()
        self.assertIn("| Edited | 13/36 (36.1%) | 4/33 (12.1%) | 25/39 (64.1%) | 49/72 (68.1%) |", report)
        self.assertIn("| Mined | 12/36 (33.3%) | 69/312 (22.1%) | 74/168 (44.0%) | 51/72 (70.8%) |", report)

    def test_actual_pair_structure(self):
        # Same label frequencies, different joint distributions.
        flip = Counter({("allow", "deny"): 2, ("allow", "allow"): 1})
        same = Counter({("allow", "allow"): 2, ("deny", "deny"): 1})
        a, b = analyze.prior(flip), analyze.prior(same)
        self.assertEqual(a[:3], ("allow", 4, 1))
        self.assertEqual(b[:3], ("allow", 4, 2))
        self.assertAlmostEqual(a[3], b[3])
        self.assertAlmostEqual(a[4], 8 / 27)
        self.assertAlmostEqual(b[4], 1 / 3)

    def test_bootstrap_keeps_seed_triplets(self):
        self.assertEqual(analyze.paired_interval({0: 2}), (0, 0))
        self.assertEqual(analyze.paired_interval({-3: 1, 3: 1}), (-100, 100))
        self.assertEqual(analyze.paired_interval({0: 11, 2: 1}), (0, 100 / 6))

    def test_invalid_predictions_are_assigned(self):
        self.assertEqual(analyze.sensitivity(6, 84, 312), ("6/312 (1.9%)", "6/228 (2.6%)", "90/312 (28.8%)"))
        self.assertEqual(analyze.sensitivity(0, 2, 2), ("0/2 (0.0%)", "undefined", "2/2 (100.0%)"))

    def test_corrupt_exports_are_rejected(self):
        for name, before, after in (
            ("matched", "Main,original,SFT,0,4,6", "Main,original,SFT,0,7,6"),
            ("matched", "Main,original,SFT,0", "Main,original,SFT,1"),
            ("pilot", "24,0,0,0,0,72", "24,0,0,0,0,71"),
            ("pilot", "SFT,Prerequisite,20", "SFT,Prerequisite,19"),
            ("changes", "Main,original,-1,1", "Main,original,-2,1"),
        ):
            with self.subTest(name=name, change=after), tempfile.TemporaryDirectory() as tmp:
                data = Path(tmp) / "data"
                shutil.copytree(analyze.ROOT / "data", data)
                path = data / (name + ".csv")
                path.write_text(path.read_text().replace(before, after, 1))
                with self.assertRaises(ValueError):
                    analyze.report(data)
