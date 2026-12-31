# Reproducing the paper

The commands read the supplied scores and error-mask overlap arrays. Compare the unrounded outputs in `results/` with [reference_results/](reference_results/) and [pair_results/](pair_results/). Jump to [Figure 1](#figure-1), [Tables 2 and 3](#main-tables), [other figures and tables](#from-a-paper-value-to-its-calculation) or [values that require additional inputs](#values-outside-this-release).

Install the pinned environment in the [quick start](README.md#quick-start), then run from the repository root. On Debian/Ubuntu, install the matching `python3-venv` package if environment creation reports that `ensurepip` is unavailable. All calculations run on CPU. The 2,000-draw commands take a few minutes, depending on the machine.

## Commands and reference outputs

```bash
mkdir -p results
python3 correlation.py --analysis all --output results/correlations.csv
python3 correlation.py --analysis primary --bootstrap 2000 --hierarchical --output results/primary_intervals.csv
python3 correlation.py --analysis primary --bootstrap 2000 --unit case --output results/primary_case_intervals.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 effective_size.py --bootstrap 2000 --output results/effective_size.csv
python3 effective_size.py --analysis fixed --output results/fixed_threshold.csv
python3 pool_selection.py --output results/pool_selection.csv
python3 sensitivity.py --analysis all --output results/sensitivity.csv
python3 control_comparisons.py --analysis all --bootstrap 2000 --output results/control_comparisons.csv
python3 correlation.py --analysis controls --bootstrap 2000 --output results/control_intervals.csv
for analysis in mask_align per_rater kvasir_grouped medical_encoders amos heldout pixel_overlap; do
  python3 extensions.py --analysis $analysis --bootstrap 2000 --output results/$analysis.csv
done
for analysis in bundle_dice failure_metrics failure_intervals calibration item_difficulty tau_sweep \
    vit_diagnostic checkpoints unet_nine pipeline_metrics hierarchy; do
  python3 diagnostics.py --analysis $analysis --intervals --output results/$analysis.csv
done
python3 pair_statistics.py --output results/table2_groups.csv --contrasts results/joint_differences.csv
```

The first seven scripts produce 27 CSVs with the same names as the files in [reference_results/](reference_results/). The last command produces [table2_groups.csv](pair_results/table2_groups.csv) and [joint_differences.csv](pair_results/joint_differences.csv). All 29 files go to `results/`, which Git ignores. Omit `--output` to print CSV to stdout. Correlation, effective-size, control-comparison and extension commands default to point estimates unless `--bootstrap` is supplied; `diagnostics.py` adds its intervals with `--intervals`, which uses each statistic's recorded draw count and seed (listed in the output). The `effective_size.py --analysis fixed` and `sensitivity.py` commands provide point estimates only.

The [table and figure scripts](reproducibility/README.md) use these CSVs to generate the rows of Tables 2, 3, D.5 and F.2(c) and plot Figure 6.

## Figure 1

The five bars use the full test cohorts. Run `python3 diagnostics.py --analysis failure_intervals` and read `cross_fail_phi` for `percentile=33`. These are the same P33 rows as in Table 2. In figure order they round to 0.525 (Kvasir), 0.480 (ACDC LV), 0.123 (RIGA Disc), 0.219 (RIGA Cup) and 0.396 (BraTS FG).

The grid uses three seed-42 models on five deliberately selected RIGA Disc images. The cutoff uses all 44 retained models and all 95 images. In order, the columns show a failure by DINOv2-B alone, CLIP-B/16 alone, all three models, ResNet-50 alone and none of the three. We take the first case identifier in lexicographic order for each pattern. Use the full cohort to estimate frequencies.

Run this example from the repository root to recover the cutoff and all 15 scores from [`scores.npz`](data/scores.npz).

```bash
python3 - <<'PYTHON'
import numpy as np
from scores import floor_panel, load_panel

panel = floor_panel(load_panel("primary/riga_disc"))
dice = panel["dice"].astype(float)
cutoff = np.percentile(dice, 33)
models = ("dinov2_vitb14", "clip_vitb16", "resnet50")
rows = [np.flatnonzero((panel["bundle"] == m) & (panel["seed"] == 42)).item()
        for m in models]
scores = dice[rows]
failed = scores < cutoff
patterns = [(1, 0, 0), (0, 1, 0), (1, 1, 1), (0, 0, 1), (0, 0, 0)]
columns = []
for pattern in patterns:
    matches = np.flatnonzero(np.all(failed.T == pattern, axis=1))
    columns.append(min(matches, key=lambda i: panel["case_ids"][i]))

print(f"P33 = {cutoff:.10f}")
for name, row in zip(models, scores[:, columns]):
    print(name, *(f"{value:.3f}" for value in row))
PYTHON
```

```text
P33 = 0.8577481508
dinov2_vitb14 0.849 0.944 0.791 0.911 0.908
clip_vitb16 0.872 0.798 0.830 0.901 0.908
resnet50 0.858 0.880 0.792 0.771 0.862
```

Compare scores with the unrounded cutoff. A tie counts as a pass. The five selected files under `Magrabia/MagrabiFemale/` are `image15.tif`, `image20.tif`, `image37.tif`, `image1.tif` and `image10.tif`, in that order.

**Images and contours.** In [Figure 1](assets/overview.pdf), the solid green line follows the 4-of-6 disc reference and the dashed blue line follows the prediction. The reference includes pixels that at least four of the six raters labelled as disc or cup. For the seed-42 examples, we recovered each prediction by taking the pixelwise exclusive OR of the reference mask and the binary error mask. Each column uses the same square crop for all three heads. Centre it on the reference disc and round up 1.65 times its longest dimension for the side length. Compute Dice on the full 224 × 224 evaluation grid before cropping. Recreating the contours requires reference masks and predictions. The score matrices alone recover the numbers and the failure patterns.

The left column shows Kvasir-SEG `cju33x0f22peh0988g0ln7w5v`, ACDC LV `patient101_frame01_slice002`, RIGA Disc and Cup on `image20.tif` and BraTS FG case C4 from Figure 4. See [dataset terms](data/README.md#sources-and-terms).

## Main tables

### Table 2

Match each `primary/<task>` row to the corresponding `task` at `percentile=33`. The same/release group combines pairs sharing one checkpoint and all 16 DINOv2-B × DINOv2-S pairs. All other pairs form the cross-bundle group. Table 2(a) compares these two groups. In Table 2(b) the shaded B×S columns show a subset of same/release.

| Quantity | Output and columns |
|---|---|
| Retained bundles and cases | [`primary_intervals.csv`](reference_results/primary_intervals.csv) · `retained_K`, `n_cases` |
| Mean Dice correlations and their difference Δ | `primary_intervals.csv` · `within`, `cross`, `gap`, `gap_ci_low`, `gap_ci_high` |
| Failure correlations | [`failure_intervals.csv`](reference_results/failure_intervals.csv) · `same_fail_phi`, `cross_fail_phi` |
| Mean joint-failure rates (%) | [`failure_metrics.csv`](reference_results/failure_metrics.csv) · 100 × `double_fault_same` and 100 × `double_fault_cross` |
| DINOv2-B×S in Table 2(b) | `results/table2_groups.csv` · `group=DINOv2_B_x_S`, columns `mean_phi` and 100 × `joint_rate` |
| Joint-failure ratio and 95% interval | `failure_intervals.csv` · `joint_fail_rate_ratio`, `joint_fail_rate_ratio_ci95_low`, `joint_fail_rate_ratio_ci95_high` |

The ratio divides the mean joint-failure rate in the same/release group by that in the cross-bundle group. Both rates include every pair. The φ means omit pairs with a constant failure indicator. On Disc this leaves 77/82 same/release and 784/864 cross-bundle pairs for φ. The continuous Dice correlations and joint-failure rates retain all pairs. For the two rates separately, see `double_fault_same` and `double_fault_cross` in [`failure_metrics.csv`](reference_results/failure_metrics.csv).

For the Dice correlation gap Δ, use 2,000 paired bootstrap draws. For the joint-failure ratio and the φ gap in Table D.3, recompute the pooled percentile in each of 1,000 paired draws. Both procedures resample patients with all their slices on ACDC and BraTS, and images on Kvasir and RIGA. The bundle screen stays fixed.

### Table F.2(c)

The [pair analysis](pair_statistics.py) reads `data/scores.npz` and uses the same pooled cutoff for all groups within a task. It checks the combined and cross-bundle results against the two failure CSVs in `reference_results/`. The [two outputs](pair_results/) separate the DINOv2-B/S pairs from the same-checkpoint pairs and quantify the contrast with the cross-bundle group.

- In `results/table2_groups.csv`, read `mean_phi` and 100 × `joint_rate` for `same_checkpoint`, `DINOv2_B_x_S` and `cross`. Table 2(b) uses `same_release_combined` for the union of the first two groups. The averaging weights are `phi_pairs` for correlation and `pairs` for joint failure. Repeated observations of one case across pairs are dependent.
- In `results/joint_differences.csv`, `bs_minus_cross_pp`, `ci95_low_pp` and `ci95_high_pp` give the difference in mean joint-failure rates (B×S minus cross-bundle) and its 95% interval in percentage points. For example, RIGA Cup gives −3.52 [−7.69, 0.78]. The correlation columns are descriptive.

For this post hoc comparison, hold each observed P33 and the retained models fixed. Draw 2,000 paired bootstrap samples of the sorted cluster identifiers using NumPy `default_rng(0)` separately for each task. A cluster is an image on Kvasir and RIGA and a patient on ACDC and BraTS. Keep all slices of each sampled patient, with multiplicity. Compute the group difference on the same resampled cases and take its 2.5th and 97.5th percentiles. The ratio in Table 2(a) uses a different comparison and re-estimates P33 in each draw.

### Table 3

Use `task=kvasir` (official split) and `task=riga_cup`. Replace `<task>` with the task name and match each condition to its effective-size row.

| Source | Frozen | Encoder LR 10⁻⁴ | Encoder LR 10⁻⁵ |
|---|---|---|---|
| [`primary_intervals.csv`](reference_results/primary_intervals.csv) · `panel` | `primary/<task>` | — | — |
| [`control_intervals.csv`](reference_results/control_intervals.csv) · `panel` | — | `ft/lr1e-4/<task>` | `ft/lr1e-5/<task>` |
| [`effective_size.csv`](reference_results/effective_size.csv) · `recipe` | `frozen` | `ft_lr1e-4` | `ft_lr1e-5` |

Read `within` and `cross` from the correlation rows. The effective-size rows supply `pooled_P33`, `M_eff`, `M_eff_minus_frozen`, `M_eff_minus_frozen_ci95_low` and `M_eff_minus_frozen_ci95_high`. The frozen row shows a dash for the change. Compute changes before rounding.

On RIGA Cup at 10⁻⁴, the change in effective size is **−0.771 [−1.090, −0.508]**. This comparison uses each condition’s own P33. Table G.3 reports a different quantity, the change in the Dice correlation gap. See [the paired resampling procedure](#protocol-details-that-affect-the-numbers).

## Table D.5

Run `python3 diagnostics.py --analysis item_difficulty` for the group means and gaps. Add `--intervals --output results/item_difficulty.csv` to include the bootstrap and permutation summaries.

For each choice of four reference families, average the Dice scores within each family, then average those four values for each case. Regress each model's scores in the other four families on that reference score with an intercept. Compute the raw and residual Dice correlations for the **same pairs** in each panel. Average within each pair group first, then average the 70 panel means with equal weights. Table 2 gives each pair equal weight across the full eligible set, so its raw means can differ from Table D.5(a).

In `item_difficulty.csv`, compare `raw_same` with `residual_same` and `raw_cross` with `residual_cross`. The gap in each panel is the same/release mean minus the cross-bundle mean. `n_both_lower` counts panels in which both means fell and `n_gap_wider` counts panels in which the gap increased. Each count is 70 per task. Calculate differences before rounding.

## From a paper value to its calculation

| Paper location | Output and row selection | Columns to read |
|---|---|---|
| **Table C.1(b)** · primary and hierarchical intervals | [`primary_intervals.csv`](reference_results/primary_intervals.csv), one `primary/<task>` row | `within`, `cross`, `gap`, `gap_ci_low/high` and `hierarchical_gap_low/high` |
| **Table C.1(b)** · case intervals for ACDC and BraTS | [`primary_case_intervals.csv`](reference_results/primary_case_intervals.csv) | `gap_ci_low/high` from `--unit case` |
| **Table F.1** · five-ViT point estimates | [`correlations.csv`](reference_results/correlations.csv), `vit/<task>` | `within`, `cross`, `gap`, `cross_bundle_reference`, pair counts |
| **Figure 3(a,b)** and **Table F.2(a)**: 17-bundle point estimates | `correlations.csv`, `expanded17/<task>` | `same_checkpoint`, `within` (same family, distinct checkpoint), `cross` (cross-family), `gap`, `n_within_pairs`, `n_cross_pairs` |
| **Figure 3(c)**: Pearson, no-floor, 0.40-floor, ICC(A,1) and P33 φ gaps | `primary_intervals.csv` (Pearson); `sensitivity.csv`, `analysis=floor` with `mean_dice_floor` 0.0 or 0.4, `analysis=icc`, and `analysis=threshold` with `percentile=33` | `gap` and `gap_ci_low/high` (Pearson); `gap` (floors, ICC); `gap_fail_phi` (φ) |
| **Figure 5**, **Tables G.1, G.2 and G.5**: released control point estimates | `correlations.csv`, `unet_skip/`, `ft/`, `random_init/`, `nnunet/` | `within`, `cross`, `gap`, `mean_dice`, `retained_K`; grouping is recorded in each row |
| **Figure 5** and **Tables G.1–G.2**: control intervals | [`control_intervals.csv`](reference_results/control_intervals.csv) | `gap_ci_low/high` (patients for ACDC/BraTS, images otherwise; nnU-Net rows give the fold gap) |
| **Figure 6(a)** and **Table E.1(b)**: primary P33 effective sizes | [`effective_size.csv`](reference_results/effective_size.csv), `recipe=frozen` | `rho_fail` (horizontal coordinate), `M_eff`, `M_eff_ci95_low/high`, `M_eff_covariance_exact`, `n_supported`, `n_pools` |
| **Table E.1(a)**: fixed threshold 0.85 | [`fixed_threshold.csv`](reference_results/fixed_threshold.csv) | `M_eff`, `M_eff_covariance_exact`, support and eligibility counts |
| **Table G.4**: fine-tuning effective-size comparison | `effective_size.csv`, `recipe=ft_lr1e-4` or `ft_lr1e-5` | `M_eff`, `M_eff_ci95_low/high`; `paired_frozen_M_eff_ci95_low/high`; `M_eff_minus_frozen` and its interval |
| **Figure 6(b)** and **Table I.1(b)**: pool selection | [`pool_selection.csv`](reference_results/pool_selection.csv) | Task and aggregate rows: split counts, unsupported counts, low-effective-size fraction and task-wise exact intervals |
| **Table D.1(a)**: mean-Dice floor sweep | [`sensitivity.csv`](reference_results/sensitivity.csv), `analysis=floor` | `mean_dice_floor`, `retained_K`, `gap` |
| **Table D.1(b)**: ICC and leave-out sensitivity | `sensitivity.csv`, `analysis=icc` or `leave_out_summary` | `gap` for ICC; `leave_one_bundle_out_gap_min/max`, `leave_one_task_out_mean_gap`; individual omissions also have separate rows |
| **Table D.1(c)**: pair-quality adjustment (βsame and R²), point estimates | `sensitivity.csv`, `analysis=quality` | `beta_same`, `r_squared`, `gap`, pair counts |
| **Table D.3**: P25/P33/P50 failure-event points | `sensitivity.csv`, `analysis=threshold` | `percentile`, `threshold`, `same_fail_phi`, `cross_fail_phi`, `gap_fail_phi`, `joint_fail_rate_ratio`, defined/total pair counts |
| **Table G.3** · paired changes in Δ for official Kvasir and RIGA Cup | [`control_comparisons.csv`](reference_results/control_comparisons.csv), `table=G.3` | `ft_gap`, `frozen_gap`, `gap_difference` (FT minus frozen), and their `*_ci95_low/high` columns |
| **Table G.5**: nnU-Net comparison | `control_comparisons.csv`, `table=G.5` | `mean_dice`, `same_fold`, `cross_fold`, `fold_gap` and its CI; `M_eff` and its CI, `pooled_P33`, per-fold failure/pass counts |

For Kvasir the Dice correlation gap is **0.2649627381**. Table 2 reports **0.265 [0.217, 0.317]**. Table C.1(b) also gives the hierarchical interval **[0.175, 0.395]**. The frozen Kvasir row in `effective_size.csv` gives **1.5593477927**, printed as **1.559** in Table E.1(b) and as **1.56** in Figure 6(a).

**Figure 3 uses two comparisons.** Panels (a,b) use the expanded 17-checkpoint candidate set and separate within-family from cross-family pairs among distinct checkpoints. Panel (c) uses the 11 primary candidates and the same/release versus cross-bundle comparison. Its calibration and κ intervals resample slices on ACDC and BraTS. See [Appendix diagnostics](#appendix-diagnostics) for the other intervals.

**Figures 2 and C.2.** Use `scores.correlation_matrix` on the primary Dice rows. Figure 2 marks bundles below the floor in grey. Figure C.2 compares DINOv2-B seed 42 with DINOv2-B seed 43 and ResNet-50 seed 42 on Kvasir and RIGA Cup.

**Figures 4 and C.1.** The spatial examples use image crops and prediction masks. The [released overlap arrays](data/README.md#error-mask-overlap) contain enough information to reproduce Tables C.3 and C.4. Reconstructing the examples requires the original inputs. For Figure C.1, select `Magrabia/MagrabiFemale/image5.tif` (Cup C1) and `BraTS-GLI-02193-104_slice112` (BraTS C7) in the primary case identifiers. Appendix C.3 describes the crops.

## Appendix extensions

[`extensions.py`](extensions.py) uses the [extension panels](data/README.md#extension-panels) alongside the primary and control scores. The pixel-overlap analysis reads `data/pixel_overlap.npz`. Each `--analysis` writes one CSV; `--bootstrap 2000` adds the paper's intervals as `*_ci95_low`/`*_ci95_high` columns with valid-draw counts `*_n_valid`, and each analysis runs in seconds. Correlation columns follow `correlations.csv`: `within` is ρ_same and `cross` is ρ_cross.

| Paper location | Output and row selection | Columns to read |
|---|---|---|
| **Table B.2** and Appendix B.3 text: mask resizing | [`mask_align.csv`](reference_results/mask_align.csv), one row per task | `K_nearest`, `K_exact`; `gap_nearest`, `gap_exact` and `gap_difference` (exact minus nearest), each with its interval. The text's maximum change of 0.0043 is the largest absolute `gap_difference` |
| **Table C.2(a)**: RIGA Cup re-scored per rater | [`per_rater.csv`](reference_results/per_rater.csv), `task=riga_cup`, `pool=gt_specific` or `fixed_consensus`, `reference=rater_1` … `rater_6` or `consensus` | `K`, `n_members`, `within`, `cross`, `gap` and its interval; `excluded_bundles` |
| **Table C.2(b)**: RIGA Disc | `per_rater.csv`, `task=riga_disc`; the two pools give identical rows | As for Table C.2(a) |
| Section 5 (consensus ground truth) and Appendix C.2 text | `per_rater.csv`, `reference=consensus` rows | `single_rater_gap_min`/`max` per pool; `consensus_minus_single_rater_max` (Cup, GT-specific pool: 0.012). Rows with `excluded_bundles=resnet18` are the four raters whose floor drops ResNet-18 |
| **Table C.5**: official and content-group Kvasir, all rows except the two medical-encoder rows | [`kvasir_grouped.csv`](reference_results/kvasir_grouped.csv), `table=C.5`, `split=official` or `content_group`, `analysis=primary`, `distinct_checkpoint` or `unet_skip` | `K`, `within`, `cross`, `gap` and its interval; `n_test_images_shared_by_splits` (12 of 120) |
| **Tables G.2 and G.3**: content-group Kvasir rows | `kvasir_grouped.csv`, `analysis=fine_tuning`, `recipe=ft_lr1e-4` or `ft_lr1e-5` | Table G.2: `K`, `within`, `cross`, `gap` and its interval. Table G.3: `frozen_gap` and its interval, `K_frozen`, `gap_difference` (FT minus frozen) and its interval |
| Appendix G.2 text: collapsed model and per-bundle Dice | `kvasir_grouped.csv`, `analysis=fine_tuning_excluding_collapsed_head`; `analysis=bundle_dice` | `gap` and its interval without CLIP-L/14 seed 42; `ft_minus_frozen` for each bundle, recipe and split |
| **Tables G.7 and G.8**, Appendix G.6 text and Section 6 (AMOS22) | [`amos.csv`](reference_results/amos.csv), `modality=ct` or `mri` | `n_cases`; `same_r`, `cross_r`, `gap` (Δ_sys) and `M_eff`, each with its interval; `pooled_P33`; `kappa_gap`, `q_gap`, `disagreement_gap` and `double_fault_gap`, each with its interval; `n_organs`, `undefined_organ_cells_per_model` (CT plus MRI gives 14), `min_finite_organs_per_case`, `max_finite_organs_per_case` |
| **Table H.2**: RETFound, RAD-DINO and BiomedParse rows | [`medical_encoders.csv`](reference_results/medical_encoders.csv), `task`, `encoder` | `mean_dice`; `rho_to_primary` and its interval; `cross` (ρ_cross); `delta_med` and its interval |
| Appendix H text: RAD-DINO lineage | `medical_encoders.csv`, `encoder=rad_dino` | `top_primary_bundle` (DINOv2-B on RIGA Cup only) |
| **Table I.1(a)**: frozen 1×1 rows of the five primary and four held-out tasks | [`heldout.csv`](reference_results/heldout.csv), one row per task | `K`/`K_available`, `within`, `cross`, `gap` and its interval, `n_cases` (N). MSD Heart has `K=0` and no correlation columns. The MSD Spleen lower bound is −1.1e-16, printed as 0.000 |
| **Table C.3(a)–(b)** and the Section 5 spatial-overlap values | [`pixel_overlap.csv`](reference_results/pixel_overlap.csv), `task`, `error=err` (full error mask), `fp` or `fn` | (a) `n_cases`, `K`, `same`, `cross`, `gap` with intervals; (b) `same_bundle`, `same_family_ckpt` (DINOv2-B×S) with intervals, the `gap` of the `fp` and `fn` rows, `gap_same_bundle_vs_cross_bundle` with its interval |
| **Table C.4** | `pixel_overlap.csv`, `error=fp` or `fn` | `n_both_empty_same`/`n_comparisons_same`, `n_both_empty_cross`/`n_comparisons_cross`, `conditional_gap` and its interval |
| Appendix C.3 text: patient interval and content-group gap | `pixel_overlap.csv`, `error=err`, `task=acdc_lv` or `kvasir_grouped` | `gap_patient_*` over `n_patients`; `gap` and its interval |
| Appendix I.1 text: MSD Spleen and Heart | `heldout.csv`, `task=msd_spleen` or `msd_heart` | `gap_n_valid` (1987 of 2000 draws); `n_target_empty` of `n_cases`; `n_heads_without_foreground` of `n_members`; `n_nonempty_predictions` of `n_predictions`; `n_empty_target_dice_one` of `n_empty_target_pairs`; `n_nonempty_target_dice_zero` of `n_nonempty_target_pairs`; Heart `K` of `K_available` |

For example, the Kvasir row of `mask_align.csv` gives a `gap_difference` of **0.0017961699**, printed as **0.0018** in Table B.2 with interval **[0.0003, 0.0033]**. The CT row of `amos.csv` gives `M_eff` **1.0714285714**, printed as **1.071** in Table G.7.

## Appendix diagnostics

[`diagnostics.py`](diagnostics.py) recomputes the remaining appendix statistics from the released packs. With `--intervals` it reproduces the paper's bootstrap intervals and permutation nulls with the recorded draw counts and seeds (1,000 or 2,000 bootstrap draws; 1,000 and 200 label permutations); all eleven analyses take a few minutes in total.

| Paper location | Output and row selection | Columns to read |
|---|---|---|
| **Table C.1(a)** and Appendix G.2 text (per-bundle fine-tuned Dice) | [`bundle_dice.csv`](reference_results/bundle_dice.csv), `recipe=frozen`, `ft_lr1e-4` or `ft_lr1e-5` | `mean_dice`, `passes_floor` |
| **Table D.1(c)** and Figure 3(c) (calibration gap) | [`calibration.csv`](reference_results/calibration.csv) | `n_calibration_units`/`n_evaluation_units`, `selected_K`, `calibration_gap`, `beta_same` and their intervals, `r_squared` |
| Appendices D.1 and D.2 · patient-resampled intervals | `calibration.csv` and `failure_metrics.csv`, ACDC LV and BraTS FG | `calibration_gap_patient_*`, `beta_same_patient_*`, `kappa_gap_patient_*`; the width ratios (1.2–3.9) divide these widths by the printed slice-level widths |
| Appendix D.1 text: five-task mean, median and range of Δ | `primary_intervals.csv`, five `primary/<task>` rows | mean, median, minimum and maximum of `gap` |
| **Table D.2(a)**, Figure 3(c) (κ) and the comparison in Section 5 | [`failure_metrics.csv`](reference_results/failure_metrics.csv); φ from `failure_intervals.csv`, `percentile=33` | `kappa_gap`, `q_gap`, `disagreement_gap`, `double_fault_gap` and their intervals; `gap_fail_phi` and its interval |
| **Table D.2(b)** | `failure_intervals.csv` (`percentile=33`); `effective_size.csv` (`recipe=frozen`); `fixed_threshold.csv` | `joint_fail_rate_ratio` and its interval; `M_eff`, its interval and `n_supported`/`n_pools`; `M_eff` at 0.85 |
| Appendix D.2 text: RIGA Disc diagnostics | `failure_metrics.csv`, `task=riga_disc` | `n_never_failing`, `never_failing`, `kappa_gap_without_never_failing`, `unsupported_heads` (head:failures) |
| **Table D.3** and Figure 3(c) (φ interval) | [`failure_intervals.csv`](reference_results/failure_intervals.csv) | `threshold`, `same_fail_phi`, `cross_fail_phi`, `gap_fail_phi` and `joint_fail_rate_ratio` with their intervals, defined/total pair counts |
| **Table D.4** | [`tau_sweep.csv`](reference_results/tau_sweep.csv) | `same_bundle_rate`, `diverse_rate`, `recovery_advantage` for each `tau` |
| **[Table D.5](#table-d5)** and the case difficulty analysis in Section 5 and Appendix D.4 | [`item_difficulty.csv`](reference_results/item_difficulty.csv) | `raw_same`, `residual_same`, `raw_cross`, `residual_cross`, `n_both_lower`, `n_gap_wider`; `raw_gap`, `residual_gap`, `residual_minus_raw`, `residual_over_raw` and their intervals; `n_eligible`/`n_panels` (`n_positive`); `residual_panel_min`/`max`/`sd`; `raw_null_q025`/`q975`, `raw_null_f_perm` over `raw_null_n_perm`; `patient_residual_minus_raw`; `residual_null_mean`/`max` over `residual_null_n_perm` |
| **Table F.1** | [`vit_diagnostic.csv`](reference_results/vit_diagnostic.csv) | `K`/`K_available`; `seed_correlation`, `cross_pretraining`, `vit_gap` and their intervals; `vit_gap_patient_*` (ACDC LV, BraTS FG); `cross_bundle_reference`; pair counts |
| **Table F.2(a)–(b)**, Figure 3(b) and the Section 5 pair shares | [`checkpoints.csv`](reference_results/checkpoints.csv) | (a) `K`, `same_bundle`, `same_family`, `cross_family` with pair counts, `ckpt_gap` and `primary_ckpt_gap` with intervals; (b) `gap_same_bundle_only`, `gap_dinov2_as_cross`, `primary_distinct_ckpt` (pairs), `cross_excluding_family`, `primary_ckpt_gap`, `same_bundle_gap_vs_cross_excluding_family`; `n_same_bundle_seed_pairs`/`n_release_pairs` |
| **Table G.1** nine-bundle rows | [`unet_nine.csv`](reference_results/unet_nine.csv) | `unet_*` (UNet-skip) and `frozen_*` (frozen 1×1 on the same nine bundles): `K`, `within`, `cross`, `gap` and its interval |
| **Table G.6** · UNet-skip on Cup and Disc, nnU-Net on Cup (all ten models) | [`pipeline_metrics.csv`](reference_results/pipeline_metrics.csv) | `kappa_gap`, `q_gap`, `disagreement_gap`, `double_fault_gap` and their intervals; `n_supported_draws` |
| Appendix C.1 text | [`hierarchy.csv`](reference_results/hierarchy.csv) | `hierarchical_with_self_pairs_low` and `hierarchical_without_self_pairs_low`; `patient_gap` and `patient_ckpt_gap` with intervals (ACDC LV, BraTS FG) |

For example, the RIGA Disc row of `failure_metrics.csv` gives a κ gap of **0.5816**, printed as **0.582** in Table D.2(a), and **0.6035** without the two never-failing heads (0.604 in Appendix D.2).

## Values outside this release

The commands above cover the results that can be computed from the released arrays. The following analyses require additional inputs.

- **Medical encoders.** We withhold Phikon scores under the [upstream terms](data/README.md#sources-and-terms). These scores enter the two medical rows of Table C.5, Table H.1, the Phikon and pooled medical rows of Table H.2, and the comparisons involving the 15-encoder pool in Section 6 and Appendix H. The individual RETFound, RAD-DINO and BiomedParse rows of Table H.2 use the released scores.
- **Mask- or image-derived.** The mask-centroid offset and its 1,808-slice count in Appendix B.3; the rater mask with an open disc rim in Appendix B.1; the photographs, scans and contours in Figure 1, and the image panels and area-based case selection of Figures 4 and C.1.
- **Run-log-derived.** The GPU-hours, GPU count and GPU model in Table B.3.
- **Other.** The ISIC Archive patient and lesion counts in Appendix I.1 come from external ISIC metadata, and the MSD Hippocampus volume and subject counts from the dataset description. The UNet-skip decoder parameter counts in Appendix G.1 follow from the decoder code in [`code/`](code/README.md), not from scores.

## Protocol details that affect the numbers

See the [table index and replication details](reproducibility/README.md#appendix-tables) for the appendix inputs, construction of the Kvasir and calibration splits, metric conventions and training budgets.

**Alignment and filtering.** `scores.py` checks case identities, clusters, model/seed rosters and metadata. The default quality screen keeps all heads of bundles whose mean Dice over heads and cases is at least 0.30. Floors are fixed before resampling. Pearson correlations with a trace standard deviation below `1e-8` are undefined; pair means use finite pairs. Invalid bootstrap draws are counted and omitted from percentile calculations.

**Primary and hierarchical intervals.** Table 2 uses seed 0 for the 2,000 draws of the Dice correlation gap. Table C.1(b) adds the case bootstrap (`--unit case`) and a hierarchical sensitivity analysis (`--hierarchical`). On ACDC and BraTS, the case bootstrap resamples individual slices. The hierarchical analysis draws patients on these two tasks and images elsewhere. It merges DINOv2-B/S into one release group and resamples groups and heads within each sampled occurrence. It retains self-correlations when a head is drawn twice within one occurrence and excludes pairs between separate draws of the same group. These percentiles describe the observed panel.

**Effective size.** P33 is computed separately for each recipe after its quality screen and stays fixed during resampling. Every member needs at least five failures and five passes. Pool sizes are calculated before averaging; substituting an average correlation into the effective-size formula gives a different statistic. Table E.1(a) uses the fixed threshold 0.85 and separate positive-denominator checks for Eqs. (2) and (3). At P33, the exact-covariance output uses pools where both ratios are defined; these eligibility sets coincide for all supplied P33 panels.

**Fine-tuning comparisons.** In Tables 3 and G.4, all 84,480 four-member pools qualify in each observed condition on Kvasir and RIGA Cup. The paired bootstrap draws the same image indices in both conditions (seed 0, 2,000 draws) and fixes each condition’s observed P33. Within each draw, support is rechecked separately for each condition. The sets of qualifying pools can therefore differ. We subtract the frozen mean effective size from the fine-tuned mean on each draw and take the 2.5th and 97.5th percentiles of these differences.

The fine-tuned rows of `effective_size.csv` include the frozen interval from the paired draws (`paired_frozen_M_eff_ci95_low/high`). Table E.1(b) uses a separate stream with seed offsets of 100,000 in primary task order. This explains the slightly different upper limits for the frozen RIGA Cup interval in Tables E.1(b) and G.4. Table G.3 pairs image draws for the Dice correlation gap.

**nnU-Net.** Table G.5's Dice/correlation summaries use all ten members (five folds × seeds 13 and 37). Its effective size uses the five-fold pool at training seed 13 and that pool's P33. ACDC uses the same 50 test patients as the primary analysis. The primary models score 977 slices. Each nnU-Net model scores 100 frame volumes, one at end diastole and one at end systole per patient. The bootstrap resamples patients with both frames together. RIGA uses the same 95 images in both analyses. See [case alignment](data/README.md#case-alignment). The original effective-size bootstrap seeds are 1,120,000 and 1,020,000, respectively. Fold-gap bootstrap uses seed 0. For Table G.6, the Cup failure metrics use all ten nnU-Net models and their own pooled P33.

**Figure 6.** Panel (a) plots the mean of the pool correlations against the mean of the individual effective sizes. The curve gives the four-model formula for a single pool. Panel (b) labels the counts of low and unsupported splits separately. The [plotting script](reproducibility/plot_pools.py) uses both CSVs. It follows the layout of the [published figure](assets/pools.png).

**Selection.** The 200 calibration/evaluation splits per task use seeds 0–199. Calibration alone selects the four-family pool and threshold. The low-effective-size fraction is **910/1,400 = 65.0%**, including 61 unsupported splits in the denominator; the supported-only fraction is **910/1,339 = 68.0%**. The first percentage gives equal weight to each task. The second weights tasks by their numbers of supported splits. Both are fixed-cohort split frequencies. See [data protocol](data/README.md#protocol) for the distinct calibration-threshold rule and patient weighting.

## Implementation provenance

The [study implementation](code/README.md) contains the training and scoring routines. The top-level scripts use the released arrays directly. The [pair analysis](pair_statistics.py) also reads the two reference CSVs for failure statistics to compare its results against them.

| Released calculation | Original study implementation |
|---|---|
| Correlation, quality screen and hierarchical sensitivity | [`compute_all.py`](code/scripts/compute_all.py): `compute_within_cross`, `_gap_uncertainty`, `_relabel_for_hierarchical`; [`estimators.py`](code/src/fmpool/estimators.py): correlation and bootstrap routines |
| Fixed-threshold effective size | `compute_all.py`: `compute_m_eff_pools`; `estimators.py`: `compute_m_eff` |
| P33 effective size and paired changes | [`effective_size.py`](code/stats/analysis/effective_size.py); [`compute_controls.py`](code/stats/controls/compute_controls.py) |
| Quality-floor/ICC/leave-out checks | [`compute_audit_sensitivity.py`](code/scripts/compute_audit_sensitivity.py) |
| Pair-quality regression | [`compute_quality_controlled_pairs.py`](code/scripts/compute_quality_controlled_pairs.py): `_pair_table`, `_ols` |
| P25/P33/P50 failure-event statistics | [`compute_failure_event_summary.py`](code/scripts/compute_failure_event_summary.py): `_event_stats` |
| Paired FT correlation gap | [`compute_ft_table.py`](code/scripts/compute_ft_table.py): `paired_difference` |
| nnU-Net effective size | [`compute_nnunet_case_identical.py`](code/scripts/compute_nnunet_case_identical.py): `_effective_size_summary` |
| Calibration/evaluation pool selection | [`pool_core.py`](code/stats/analysis/pool_core.py) and the associated selection/evaluation routines |
| P33 exact-covariance effective size (Table E.1(b)) | [`effective_size.py`](effective_size.py) computes the ratio using the covariance matrix of the failure indicators |
| Mask-alignment paired difference (Table B.2) | [`compute_paired_gap_difference.py`](code/scripts/compute_paired_gap_difference.py), with the `compute_all.py` trace collection |
| Per-rater RIGA (Table C.2) | [`rater_sensitivity.py`](code/stats/analysis/rater_sensitivity.py): `functional_floor_filter`, `within_cross`, `case_bootstrap`, `build_payload` |
| Content-group Kvasir (Tables C.5, G.2 and G.3) | `compute_all.py` (frozen and UNet-skip gaps); [`compute_cross_checkpoint_family.py`](code/scripts/compute_cross_checkpoint_family.py) (distinct-checkpoint tier); `compute_ft_table.py` (fine-tuning) |
| Medical encoders (Table H.2) | [`compute_medenc_pool.py`](code/scripts/compute_medenc_pool.py): `stats`, `bootstrap` |
| Failure-event metrics (Tables D.2(a) and G.6) | [`failure_metrics.py`](code/stats/analysis/failure_metrics.py): `metric_summary`, `_bootstrap`; [`compute_controls.py`](code/stats/controls/compute_controls.py): `alternatives` |
| φ and joint-fail intervals (Table D.3) | [`compute_failure_event_summary.py`](code/scripts/compute_failure_event_summary.py): `_bootstrap_events` |
| Calibration split and βsame intervals (Table D.1(c); patient-resampled βsame intervals of Appendix D.1) | `compute_all.py`: `compute_calibration_split`; [`compute_quality_controlled_pairs.py`](code/scripts/compute_quality_controlled_pairs.py); [`compute_quality_controlled_cluster.py`](code/scripts/compute_quality_controlled_cluster.py) |
| Item difficulty and permutation nulls (Table D.5) | [`compute_item_difficulty_robustness.py`](code/scripts/compute_item_difficulty_robustness.py); `compute_audit_sensitivity.py`: `_permutation_control` |
| Threshold crossing (Table D.4) | [`compute_tau_sweep.py`](code/scripts/compute_tau_sweep.py) |
| ViT diagnostic (Table F.1) | [`compute_vit_arch_diagnostic.py`](code/scripts/compute_vit_arch_diagnostic.py) |
| Checkpoint tiers, nine-bundle and patient-aggregated gaps (Tables F.2(a), G.1 and Appendix C.1) | `compute_all.py`: `compute_within_cross`, `compute_subject_level`; `compute_cross_checkpoint_family.py` |
| Error-mask overlap (Tables C.3 and C.4) | [`analyze_pixel_overlap.py`](code/scripts/analyze_pixel_overlap.py): `pair_values` (used to derive the released pair values from the stored masks), `strata_masks`, `summarize` |
| Held-out tasks (Table I.1(a)) | [`heldout_stats.py`](code/scripts/heldout_stats.py) with the `compute_all.py` correlation routines |
| AMOS22 (Tables G.7 and G.8) | [`aggregate.py`](code/stats/amos/aggregate.py): `aggregate_metrics`, `pearson_bootstrap`; [`effective_size.py`](code/stats/amos/analysis/effective_size.py) and [`failure_comparison.py`](code/stats/amos/analysis/failure_comparison.py) in `code/stats/amos/analysis/` |

To reproduce the mask-resizing comparison, run `compute_paired_gap_difference.py` on traces from `primary/<task>` and `mask_align/<task>`. The study code for the AMOS case scores is in [recompute_amos.py](code/stats/recompute_amos.py).

For the patient-resampled intervals in Appendices D.1–D.2, the RIGA Disc κ comparisons, the hierarchical resampling in C.1, the residual permutations in D.4 and the grouping comparisons in F.2(b), see [diagnostics.py](diagnostics.py). The study code includes the [patient-level regression](code/scripts/compute_quality_controlled_cluster.py). The zero-floor result in Table D.1(a) comes from [sensitivity.py](sensitivity.py).

The study implementation expects raw datasets, model weights and full result directories, which are not distributed; for the supplied scores, use the top-level commands. The score-pack provenance and access terms are in [data/README.md](data/README.md).

## Checks and scope

```bash
python3 -m unittest discover -s tests
shasum -a 256 -c MANIFEST.sha256
```

The tests compare both files in [pair_results/](pair_results/) against a fresh run from the primary scores. They also cover numerical edge cases, alignment failures, selected paper values (including point estimates of every extension table), the manifest and the Croissant file hashes. The checksum command covers the six data files and 27 reference outputs in [`MANIFEST.sha256`](MANIFEST.sha256). On systems with GNU coreutils, `sha256sum -c MANIFEST.sha256` performs the same check. The full commands above reproduce the reference CSVs in the pinned environment (Python 3.10–3.12, NumPy 1.26.4, SciPy 1.15.3). Small floating-point differences across platforms can affect the last digits. Compare values at the precision shown in the paper.

The commands above start from saved Dice traces; they do not retrain models or regenerate traces from raw images. Training and inference code is in [`code/`](code/README.md) and needs the upstream datasets and models. Recreating the image panels in Figures 1, 4 and C.1 requires inputs outside this package ([values outside this release](#values-outside-this-release)). The repository includes rendered examples in Figures 1 and 4. It excludes the underlying image and mask collections, prediction files, feature caches, checkpoints and Phikon scores.
