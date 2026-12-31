"""Compute pair means and the paired joint-failure contrast for Tables 2(b) and F.2(c).

Each task uses one cutoff across all groups. The pair-case counts include
repeated measurements and are not independent sample sizes.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def reference(root, name):
    with (root / "reference_results" / (name + ".csv")).open(newline="") as handle:
        return {r["task"]: r for r in csv.DictReader(handle) if r.get("percentile", "33") == "33"}


def joint_contrast(task, cutoff, clusters, events, left, right, bs, cross):
    """B×S minus cross-bundle, with the observed cutoff and model set held fixed."""
    # d[i] is the difference between the two fractions of pairs failing on case i.
    # Resample the same units in both groups. Each MRI patient contributes every
    # slice, so the denominator can vary from one bootstrap sample to the next.
    def by_case(group):
        return (events[left[group]] * events[right[group]]).mean(axis=0)

    d = by_case(bs) - by_case(cross)
    units, index = np.unique(clusters, return_inverse=True)
    index = index.reshape(-1)
    if len(index) != len(d):
        raise ValueError("Expected one cluster identifier per case")
    is_mri = task in ("acdc_lv", "brats_wt")
    if (len(units) < len(d)) != is_mri:
        raise ValueError("Unexpected resampling units")
    n_draws, seed = 2000, 0
    draws = np.random.default_rng(seed).integers(len(units), size=(n_draws, len(units)))
    totals = np.bincount(index, weights=d)[draws].sum(axis=1)
    sizes = np.bincount(index)[draws].sum(axis=1)
    lo, hi = np.percentile(totals / sizes, [2.5, 97.5])
    return dict(task=task, cutoff=cutoff, unit="patient" if is_mri else "image",
                n_units=len(units), draws=n_draws, seed=seed,
                bs_minus_cross_pp=100 * d.mean(), ci95_low_pp=100 * lo, ci95_high_pp=100 * hi)


def summarise(scores, task, metrics, intervals):
    key = f"primary/{task}/"
    dice, bundles = scores[key + "dice"], scores[key + "bundle"]
    keep = [name for name in np.unique(bundles) if dice[bundles == name].mean() >= 0.30]
    selected = np.isin(bundles, keep)
    dice, bundles = dice[selected], bundles[selected]
    cutoff = np.percentile(dice, 33)
    z = (dice < cutoff).astype(np.int64)
    left, right = np.triu_indices(len(z), 1)
    shared = bundles[left] == bundles[right]
    dino = np.isin(bundles, ["dinov2_vitb14", "dinov2_vits14"])
    bs = dino[left] & dino[right] & ~shared
    if bs.sum() != 16:
        raise ValueError("Expected all 16 B/S head pairs")
    n = z.shape[1]
    both = (z @ z.T)[left, right]
    counts = z.sum(axis=1)
    a, b = counts[left], counts[right]
    denominator = np.sqrt(a * (n - a) * b * (n - b))
    phi = np.divide(n * both - a * b, denominator, out=np.full(a.size, np.nan),
                    where=denominator > 0)
    # Table 2 includes constant indicators for joint frequencies only.
    rows = {}
    for name, mask in (("same_checkpoint", shared), ("DINOv2_B_x_S", bs),
                       ("same_release_combined", shared | bs), ("cross", ~(shared | bs))):
        rows[name] = dict(task=task, group=name, cutoff=cutoff, n_cases=n,
                          pairs=int(mask.sum()), phi_pairs=int(np.isfinite(phi[mask]).sum()),
                          mean_phi=float(np.nanmean(phi[mask])),
                          joint_count=int(both[mask].sum()), pair_cases=int(mask.sum() * n),
                          joint_rate=float(both[mask].mean() / n))
    for group, tag in (("same_release_combined", "same"), ("cross", "cross")):
        r = rows[group]
        for value, expected in ((cutoff, intervals["threshold"]),
                                (r["pairs"], intervals["n_" + tag + "_pairs"]),
                                (r["phi_pairs"], intervals["n_" + tag + "_defined_pairs"]),
                                (r["mean_phi"], intervals[tag + "_fail_phi"]),
                                (r["joint_rate"], metrics["double_fault_" + tag])):
            np.testing.assert_allclose(value, float(expected), rtol=0, atol=1e-12)
    ratio = rows["same_release_combined"]["joint_rate"] / rows["cross"]["joint_rate"]
    np.testing.assert_allclose(ratio, float(intervals["joint_fail_rate_ratio"]), rtol=0, atol=1e-12)
    contrast = joint_contrast(task, cutoff, scores[key + "cluster_ids"], z,
                              left, right, bs, ~(shared | bs))
    diff = rows["DINOv2_B_x_S"]["joint_rate"] - rows["cross"]["joint_rate"]
    np.testing.assert_allclose(contrast["bs_minus_cross_pp"], 100 * diff, rtol=0, atol=1e-12)
    return list(rows.values()), contrast


def write_rows(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, nargs="?", default=Path.cwd())
    parser.add_argument("--output", type=Path, help="Group means CSV (default stdout)")
    parser.add_argument("--contrasts", type=Path, help="Fixed-cutoff differences and intervals CSV")
    args = parser.parse_args()
    if args.output and args.contrasts and args.output.resolve() == args.contrasts.resolve():
        parser.error("Choose distinct output paths")
    root = args.repository
    metrics = reference(root, "failure_metrics")
    intervals = reference(root, "failure_intervals")
    tasks = ("kvasir", "acdc_lv", "brats_wt", "riga_cup", "riga_disc")
    with np.load(root / "data" / "scores.npz", allow_pickle=False) as scores:
        results = [summarise(scores, task, metrics[task], intervals[task]) for task in tasks]
    rows = [row for group, _ in results for row in group]
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as out:
            write_rows(out, rows)
    else:
        write_rows(sys.stdout, rows)
    if args.contrasts:
        with args.contrasts.open("w", newline="", encoding="utf-8") as out:
            write_rows(out, [contrast for _, contrast in results])


if __name__ == "__main__":
    main()
