"""Generate Tables 2, 3 and D.5 from the release CSVs and the Table F.2(c) pair breakdown."""

import csv
import sys
from math import isclose
from pathlib import Path


def rows(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select(data, **args):
    (row,) = [r for r in data if all(r[k] == v for k, v in args.items())]
    return row


def num(r, k):
    return format(float(r[k]), ".3f").replace("-", r"\mn")


def ci(r, key, ci="_ci95_"):
    return num(r, key) + " [" + num(r, key + ci + "low") + ", " + num(r, key + ci + "high") + "]"


def line(xs):
    return " & ".join(xs) + r" \\"


def pct(r, k):
    return format(100 * float(r[k]), ".2f")


def render(root, groups=None):
    groups = (
        Path(groups)
        if groups
        else Path(__file__).resolve().parents[1] / "pair_results" / "table2_groups.csv"
    )
    with groups.open(newline="", encoding="utf-8") as f:
        breakdown = list(csv.DictReader(f))
    primary = rows(root, "primary_intervals")
    failure = rows(root, "failure_intervals")
    joint = rows(root, "failure_metrics")
    controls = rows(root, "control_intervals")
    eff = rows(root, "effective_size")
    adjustment = rows(root, "item_difficulty")
    means, gaps, panels = [], [], []
    p, q, events = [], [], []
    focus = r"\cellcolor{TableFocus}"
    for t, title in [
        ("kvasir", "Kvasir"),
        ("acdc_lv", "ACDC LV"),
        ("brats_wt", "BraTS FG"),
        ("riga_cup", "RIGA Cup"),
        ("riga_disc", "RIGA Disc"),
    ]:
        a = select(adjustment, task=t)
        for score in ("raw", "residual"):
            difference = float(a[score + "_same"]) - float(a[score + "_cross"])
            assert isclose(difference, float(a[score + "_gap"]), abs_tol=1e-11)
        means.append(line([title] + [num(a, k) for k in (
            "raw_same", "residual_same", "raw_cross", "residual_cross")]))
        gaps.append(line([title] + [ci(a, k) for k in (
            "raw_gap", "residual_gap", "residual_minus_raw", "residual_over_raw")]))
        panels.append(line([
            title, "{n_eligible}/{n_panels} ({n_positive})".format(**a),
            num(a, "residual_panel_min") + "--" + num(a, "residual_panel_max"),
            num(a, "residual_panel_sd"),
            "[" + num(a, "raw_null_q025") + ", " + num(a, "raw_null_q975") + "]",
            num(a, "patient_residual_minus_raw") if a["patient_residual_minus_raw"] else "--",
        ]))
        d = select(primary, panel="primary/" + t)
        z = select(failure, task=t, percentile="33")
        assert d["grouping"] == "release" and d["bootstrap"] == "2000" and z["bootstrap"] == "1000"
        assert (
            d["ci_unit"]
            == z["bootstrap_unit"]
            == ("patient" if t in ["acdc_lv", "brats_wt"] else "case")
        )
        assert isclose(float(d["within"]) - float(d["cross"]), float(d["gap"]), abs_tol=1e-10)
        j = select(joint, task=t)
        assert isclose(float(j["threshold"]), float(z["threshold"]), abs_tol=1e-12)
        assert isclose(
            float(j["double_fault_same"]) / float(j["double_fault_cross"]),
            float(z["joint_fail_rate_ratio"]),
            abs_tol=1e-12,
        )
        bs = select(breakdown, task=t, group="DINOv2_B_x_S")
        assert bs["pairs"] == bs["phi_pairs"] == "16" and bs["n_cases"] == d["n_cases"]
        assert isclose(float(bs["cutoff"]), float(z["threshold"]), rel_tol=0, abs_tol=1e-12)
        for code, tag in [("same_release_combined", "same"), ("cross", "cross")]:
            g = select(breakdown, task=t, group=code)
            assert isclose(float(g["mean_phi"]), float(z[tag + "_fail_phi"]), rel_tol=0, abs_tol=1e-12)
            assert isclose(
                float(g["joint_rate"]), float(j["double_fault_" + tag]), rel_tol=0, abs_tol=1e-12
            )
        p.append(
            line(
                [
                    title,
                    d["retained_K"],
                    format(int(d["n_cases"]), ","),
                    num(d, "within"),
                    num(d, "cross"),
                    ci(d, "gap", "_ci_"),
                    ci(z, "joint_fail_rate_ratio"),
                ]
            )
        )
        events.append(
            line(
                [
                    title,
                    num(z, "same_fail_phi"),
                    focus + num(bs, "mean_phi"),
                    num(z, "cross_fail_phi"),
                    pct(j, "double_fault_same"),
                    focus + pct(bs, "joint_rate"),
                    pct(j, "double_fault_cross"),
                ]
            )
        )
        if t not in ("riga_cup", "kvasir"):
            continue
        if q:
            q.extend([r"\addlinespace[2pt]", r"\midrule"])
        frozen = select(eff, task=t, recipe="frozen")
        for recipe, lr in [
            ("frozen", "Frozen"),
            ("ft_lr1e-4", r"$10^{-4}$"),
            ("ft_lr1e-5", r"$10^{-5}$"),
        ]:
            b = recipe == "frozen"
            model = d if b else select(controls, panel="ft/" + recipe[3:] + "/" + t)
            e = select(eff, task=t, recipe=recipe)
            assert model["retained_K"] == e["n_bundles"] == "11" and model["grouping"] == "release"
            assert e["n_pools"] == e["n_eligible"] == "84480" and e["bootstrap"] == "2000"
            assert isclose(
                float(e["M_eff"]) - float(frozen["M_eff"]), float(e["M_eff_minus_frozen"]), abs_tol=1e-10
            )
            q.append(
                line(
                    [
                        title if b else "",
                        lr,
                        num(model, "within"),
                        focus + num(model, "cross"),
                        num(e, "pooled_P33"),
                        focus + num(e, "M_eff"),
                        "--" if b else ci(e, "M_eff_minus_frozen"),
                    ]
                )
            )
    return {
        "panel_item_correlations.tex": "\n\\addlinespace[1pt]\n".join(means) + "\n",
        "panel_item_effect.tex": "\n\\addlinespace[1pt]\n".join(gaps) + "\n",
        "panel_item_panels.tex": "\n\\addlinespace[1pt]\n".join(panels) + "\n",
        "panel_primary_failures.tex": "\n\\addlinespace[1pt]\n".join(p) + "\n",
        "panel_primary_events.tex": "\n\\addlinespace[1pt]\n".join(events) + "\n",
        "panel_adaptation.tex": "\n".join(q) + "\n",
    }


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("Usage: tables.py RESULTS DESTINATION [TABLE2_GROUPS_CSV]")
    data, dest = map(Path, sys.argv[1:3])
    groups = sys.argv[3] if len(sys.argv) == 4 else None
    for name, tex in render(data, groups).items():
        (dest / name).write_text(tex, encoding="utf-8")
