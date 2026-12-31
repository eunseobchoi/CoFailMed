"""Reproduce the pair groups and fixed-cutoff intervals for Tables 2 and F.2."""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PairStatisticsTest(unittest.TestCase):
    def test_proceedings_rows(self):
        from reproducibility.pair_panel import panel
        from reproducibility.tables import render

        tables = render(ROOT / "reference_results")
        self.assertIn("0.265 [0.217, 0.317]", tables["panel_primary_failures.tex"])
        self.assertIn(r"\cellcolor{TableFocus}2.63 & 11.95", tables["panel_primary_events.tex"])
        self.assertIn(r"\mn0.771 [\mn1.090, \mn0.508]", tables["panel_adaptation.tex"])
        contrasts = panel(ROOT / "pair_results" / "table2_groups.csv")
        self.assertIn(r"\mn9.32 [\mn11.78, \mn6.93]", contrasts)

    def test_published_values(self):
        with tempfile.TemporaryDirectory() as folder:
            groups = Path(folder) / "table2_groups.csv"
            contrasts = Path(folder) / "joint_differences.csv"
            subprocess.run([sys.executable, str(ROOT / "pair_statistics.py"), str(ROOT),
                            "--output", str(groups), "--contrasts", str(contrasts)], check=True)

            def read_rows(path):
                with path.open(newline="") as f:
                    return list(csv.DictReader(f))

            for path in (groups, contrasts):
                out = read_rows(path)
                expected = read_rows(ROOT / "pair_results" / path.name)
                self.assertEqual(len(expected), len(out))
                for row, ref in zip(out, expected):
                    self.assertEqual(row.keys(), ref.keys())
                    for key, value in ref.items():
                        if key in {"task", "group", "unit"}:
                            self.assertEqual(row[key], value)
                        else:
                            self.assertAlmostEqual(float(row[key]), float(value), delta=1e-11)
            data = {(r["task"], r["group"]): r for r in read_rows(groups)}
            self.assertEqual(len(data), 20)
            self.assertEqual(data["riga_disc", "cross"]["phi_pairs"], "784")
            self.assertEqual(data["riga_disc", "cross"]["pairs"], "864")
            rows = read_rows(contrasts)
            self.assertEqual(len(rows), 5)
            for row in rows:
                task = row["task"]
                bs = data[task, "DINOv2_B_x_S"]
                cross = data[task, "cross"]
                self.assertEqual(bs["phi_pairs"], "16")
                delta = float(bs["joint_rate"]) - float(cross["joint_rate"])
                self.assertAlmostEqual(100 * delta, float(row["bs_minus_cross_pp"]), delta=1e-11)
                self.assertEqual(row["unit"], "patient" if task in ("acdc_lv", "brats_wt") else "image")
                self.assertEqual(float(row["ci95_high_pp"]) > 0, task == "riga_cup")
