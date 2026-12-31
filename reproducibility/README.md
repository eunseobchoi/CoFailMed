# Reproducing the SAME tables and figures

Run these commands from the repository root after the [quick start](../README.md#quick-start). The [analysis guide](../REPRODUCING.md) maps each result to its input files, resampling units and calculation. See [case alignment](../data/README.md#case-alignment) before adding a model.

## Tables 2, 3, D.5 and F.2(c)

See the [reference-panel calculation](../REPRODUCING.md#table-d5) for the averaging order in Table D.5. Use the published summaries to generate the LaTeX rows without rerunning the bootstrap.

```bash
mkdir -p results
python3 reproducibility/tables.py reference_results results pair_results/table2_groups.csv
python3 reproducibility/pair_panel.py pair_results/table2_groups.csv results/panel_failure_components.tex
```

| Paper | File in `results/` | Contents |
|---|---|---|
| Table 2(a) | `panel_primary_failures.tex` | Dice correlations, gap and joint-failure ratio |
| Table 2(b) | `panel_primary_events.tex` | Failure correlations and joint-failure rates |
| Table 3 | `panel_adaptation.tex` | Frozen and fine-tuned pools on Kvasir and RIGA Cup |
| Table D.5(a) | `panel_item_correlations.tex` | Pair-group means before and after adjustment |
| Table D.5(b) | `panel_item_effect.tex` | Gaps, differences and ratios with intervals |
| Table D.5(c) | `panel_item_panels.tex` | Panel counts, variation and permutation summaries |
| Table F.2(c) | `panel_failure_components.tex` | Pair groups and the fixed-cutoff difference in percentage points |

These fragments use the manuscript’s `TableFocus` colour and `\mn` minus sign. The last command reads `joint_differences.csv` from the same directory as `table2_groups.csv`.

To start from the released scores, run the [CPU analysis commands](../REPRODUCING.md#commands-and-reference-outputs). Then substitute `results` for both `reference_results` and `pair_results` in the commands above.

## Figure 6

The optional plot uses Matplotlib. It draws both panels of [Figure 6](../assets/pools.png) from the unrounded estimates and intervals. Font metrics can vary by system.

```bash
python3 -m pip install matplotlib==3.10.8
mkdir -p results
python3 reproducibility/plot_pools.py reference_results results/pools.pdf
```

For a fresh run, replace `reference_results` with `results`. Panel (a) averages over supported four-model pools. Panel (b) divides the low-effective-size count by all 200 splits, including unsupported splits.

## Image examples

The [Figure 1 walkthrough](../REPRODUCING.md#figure-1) recovers the five task means, the selected cases and all 15 Dice values. Recreating the images and contours in Figures 1, 4 and C.1 requires [separate access to the original inputs](../REPRODUCING.md#values-outside-this-release). The [error-mask overlap arrays](../data/README.md#error-mask-overlap) suffice for Tables C.3 and C.4.

For Figure C.1, look up `Magrabia/MagrabiFemale/image5.tif` (RIGA Cup C1) and `BraTS-GLI-02193-104_slice112` (BraTS FG C7) in the respective primary `case_ids` arrays. The case selection and crop rules are in Appendix C.3. Figure C.2 uses the per-case Dice scores directly.

For the Kvasir error-mask Dice gaps in Appendix C.4, select `error=err` in `pixel_overlap.csv`. Use `task=kvasir` for the official split and `task=kvasir_grouped` for the content-group split. The ACDC LV patient interval uses `gap_patient_ci95_low` and `gap_patient_ci95_high` on the `acdc_lv` row for the same error type.

## Appendix tables

| Table | Data or source |
| --- | --- |
| B.1, B.3, J.1 | Model configurations, recorded compute and asset terms |
| B.2 | `mask_align.csv` |
| C.1 | `bundle_dice.csv`, `primary_intervals.csv`, `primary_case_intervals.csv`, `hierarchy.csv` |
| C.2 | `per_rater.csv` |
| C.3–C.4 | `pixel_overlap.csv`, computed from `data/pixel_overlap.npz` |
| C.5 | `kvasir_grouped.csv` for the primary, distinct-checkpoint and decoder comparisons |
| D.1 | `primary_intervals.csv`, `sensitivity.csv`, `calibration.csv` |
| D.2–D.3 | `failure_intervals.csv`, `failure_metrics.csv`, `effective_size.csv` |
| D.4–D.5 | `tau_sweep.csv`, `item_difficulty.csv` |
| E.1 | `fixed_threshold.csv`, `effective_size.csv` |
| F.1–F.2 | `vit_diagnostic.csv`, `checkpoints.csv`, `table2_groups.csv`, `joint_differences.csv` |
| G.1–G.5 | `control_intervals.csv`, `control_comparisons.csv`, `unet_nine.csv`, `kvasir_grouped.csv`, `effective_size.csv` |
| G.6–G.8 | `pipeline_metrics.csv`, `amos.csv` |
| H.1–H.2 | `medical_encoders.csv` for the individual RETFound, RAD-DINO and BiomedParse rows in H.2 |
| I.1 | `heldout.csv`, `pool_selection.csv` |

Phikon traces are withheld under the upstream licence. The two medical comparisons in C.5, the four-encoder aggregates in H.1 and the Phikon and pooled medical rows of H.2 require those inputs. Training and image-level inference require access to the source datasets and model weights under their respective terms.

Paths that start with `code/` are relative to the repository root. The [analysis commands](../REPRODUCING.md#commands-and-reference-outputs) write the CSVs to `results/`. The [reference results](../reference_results/) and [pair summaries](../pair_results/) provide the corresponding published estimates.

## Partitions and resampling

**Kvasir (Appendix C.4).** Use the membership lists in `code/data/splits/kvasir_official_split.json` and `code/data/splits/kvasir_grouped_split.json`. The grouped split is implemented in `code/src/fmpool/datasets/kvasir.py`. The loader groups exact image-file matches by SHA-256 and includes one known near-duplicate pair listed in `_KNOWN_NEAR_DUPLICATE_GROUPS`. The 64 × 64 image-correlation and mask-Dice rule also detects this pair. Merge overlapping groups transitively, counting each group once. Include ungrouped images as singletons. Sort the identifiers within each group, join them with commas and prefix the result with `kvasir_grouped_v2:`. Order the groups by the SHA-256 digest of this UTF-8 string. The function `_grouped_split` keeps the first combination for each attainable size up to 120 images and assigns the combination of size 120 to the test set. The rest form the training set.

**Calibration (Table D.1c).** In `diagnostics.py`, `_calibration_split` sorts unique `cluster_ids` by the SHA-256 digest of the UTF-8 string `<task>:<unit>`. Use the task key without the `primary/` prefix. The first `round(0.35 * n_units)` units in Python's rounding convention form the calibration set. Each unit is a patient on ACDC and BraTS and an image on Kvasir and RIGA. Use the remaining units to estimate the correlation gap. The pool-selection analysis in Table I.1b uses separate random half-splits.

**Fine-tuning (Table G.4).** In `effective_size.csv`, use the columns `paired_frozen_M_eff_ci95_low` and `paired_frozen_M_eff_ci95_high` from a fine-tuned row for the frozen interval. They use the same bootstrap samples as the fine-tuned estimate. The paired draws use seed 0 on both tasks. For Table E.1(b), read `M_eff_ci95_low` and `M_eff_ci95_high` from the frozen row. Kvasir uses seed 0 in both tables. RIGA Cup uses seed 300000 in Table E.1(b) and seed 0 in Table G.4.

**ISIC (Appendix I.1).** The [training](https://api.isic-archive.com/collections/63/metadata/) and [test](https://api.isic-archive.com/collections/64/metadata/) metadata were accessed on 25 October 2026. The test metadata cover all 1,000 test-image identifiers. Identify patients with recorded identifiers in both partitions. For their test images, look for matching lesion identifiers in the training set. Missing patient identifiers limit the overlap assessment.

**Correlation gaps (Appendix A).** Use `gap_n_valid` in `heldout.csv` for the number of bootstrap draws with defined means in both groups. All 2,000 draws contribute on each primary task. On MSD Spleen, 1,987 draws contribute.

**Reference panels (Table D.5).** In `item_difficulty.csv`, `raw_gap` and `residual_gap` weight the 70 evaluation panels equally. Table 2 averages pairs within each group over the full pool. On ACDC LV, the two raw gaps are 0.328 and 0.317, respectively.

## Implementations and compute

- **Environments.** See `code/requirements-training.txt` and `code/requirements-pinned.txt` for the frozen encoders, `code/requirements-3d-nnunet.txt` for nnU-Net and `code/requirements-amos-evaluation.txt` for AMOS22.
- **Models.** The data loaders and feature extractors are under `code/src/fmpool/`. DINOv2 uses [revision 7764ea0f](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8). For multilevel inputs and the decoder in Appendix G.1, see `multiscale.py` and `heads_unet.py` in that directory. For nnU-Net, seeds 13 and 37 set the initial network weights. Stochastic augmentation means that repeated training can give different predictions.
- **Metric conventions.** See [MONAI 1.6.0 DiceMetric](https://github.com/Project-MONAI/MONAI/blob/1.6.0/monai/metrics/meandice.py) for the primary empty-mask convention and [error consistency, commit eb53bdb](https://github.com/wichmann-lab/error-consistency/commit/eb53bdb) for the convention when neither model fails.
- **Failure indicators.** Appendix A codes failure as 1. The functions `_metric_matrices` in `diagnostics.py` and `_failure_gaps` in `extensions.py` take a Boolean array with `True` for a pass (Dice at or above the cutoff). Both count joint failures in `n00`, corresponding to the paper’s `n11`. Reversing both indicators leaves Yule’s Q, failure correlation and disagreement unchanged.
- **Table B.3.** Official-split runs include the primary and distinct-checkpoint pools on Kvasir and ACDC, medical encoders on Kvasir, and UNet-skip and randomly initialised models on ACDC. GPU hours include preliminary training on a separate ACDC split, including ten nnU-Net runs. All ACDC results use the official split. The totals use unrounded durations. For non-overlapping GPU hours, take the union of run intervals on each device and use elapsed times where intervals are unavailable. These shared-cluster timings cover entire runs. They cannot serve as estimates of per-image inference latency.

The ViT-B feature levels in Appendix G.1 follow the [MONAI 1.6.0 UNETR implementation](https://github.com/Project-MONAI/MONAI/blob/1.6.0/monai/networks/nets/unetr.py). The code licences cited in Table J.1 are available for [MRSegmentator](https://github.com/hhaentze/MRSegmentator/blob/0ad135b7b22063a6bbfae6a0cab0a4702914fbd2/License.txt) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator/blob/2e0c20058df8acb17acd54a7adf25bf7a0a33c90/LICENSE).
