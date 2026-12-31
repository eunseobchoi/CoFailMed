"""Typeset Table F.2(c) using the group and contrast files from pair_statistics.py."""

import csv
import sys
from math import isclose
from pathlib import Path


def panel(path, contrasts=None):
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    contrasts = Path(contrasts) if contrasts else Path(path).with_name("joint_differences.csv")
    with contrasts.open(newline="") as f:
        intervals = list(csv.DictReader(f))
    tasks = [
        ("kvasir", "Kvasir"),
        ("acdc_lv", "ACDC LV"),
        ("brats_wt", "BraTS FG"),
        ("riga_cup", "RIGA Cup"),
        ("riga_disc", "RIGA Disc"),
    ]
    output = []
    for task, label in tasks:
        data = {r["group"]: r for r in rows if r["task"] == task}
        (result,) = [r for r in intervals if r["task"] == task]
        cells = [label]
        for group in ("same_checkpoint", "DINOv2_B_x_S", "cross"):
            r = data[group]
            assert isclose(float(result["cutoff"]), float(r["cutoff"]), abs_tol=1e-12, rel_tol=0)
            cells.extend(
                [format(float(r["mean_phi"]), ".3f"), format(100 * float(r["joint_rate"]), ".2f")]
            )
        diff = float(data["DINOv2_B_x_S"]["joint_rate"]) - float(data["cross"]["joint_rate"])
        assert isclose(float(result["bs_minus_cross_pp"]), 100 * diff, abs_tol=1e-12, rel_tol=0)
        assert result["unit"] == ("patient" if task in ("acdc_lv", "brats_wt") else "image")
        assert result["draws"] == "2000" and result["seed"] == "0"
        estimate, lo, hi = [
            format(float(result[k]), ".2f").replace("-", r"\mn")
            for k in ("bs_minus_cross_pp", "ci95_low_pp", "ci95_high_pp")
        ]
        cells.append(f"{estimate} [{lo}, {hi}]")
        output.append(" & ".join(cells) + r" \\")
    return "\n".join(output) + "\n"


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(panel(sys.argv[1]))
