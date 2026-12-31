<div align="center">

# SAME

### Different Models, <ins>S</ins>hared Failures:<br><ins>A</ins>uditing Frozen-Encoder Pools for <ins>Me</ins>dical Segmentation

**NeurIPS 2026 · Evaluations and Datasets Track**

Eunseob Choi<sup>1</sup> · Kyeonghun Kim<sup>2</sup> · Hyuk-Jae Lee<sup>3</sup> · Nam-Joon Kim<sup>3,✉</sup>

<sup>1</sup> Gwangju Institute of Science and Technology · <sup>2</sup> OUTTA<br>
<sup>3</sup> Seoul National University · <sup>✉</sup> Corresponding author

[Paper (OpenReview)](https://openreview.net/forum?id=sgt45cOBtI) · [Quick start](#quick-start) · [Reproduce paper results](REPRODUCING.md) · [Data](data/README.md) · [Study code](code/README.md) · [Licence](#licence) · [Citation](#citation)

</div>

**Do different models fail on the same cases?** The name **SAME** draws on three words in the title — **S**hared, **A**uditing and **Me**dical.

To measure how often models fail together, we aligned their [Dice scores](data/README.md) by test case. We trained four heads for each of 11 frozen encoders from eight families on five tasks. The five primary matrices contain all 204,688 scores before filtering. Each row represents a model and each column a test case.

[![Figure 1. On five selected optic disc images, each of three models fails twice. All three fail on the third image. Bars show mean cross-bundle failure correlations for five tasks.](assets/overview.png)](assets/overview.pdf)

**Different encoders can fail on the same image.** Each model fails on two of the five selected RIGA Disc photographs. All three fail on the third photograph. Solid green contours show the reference masks and dashed blue contours show predictions. The bars summarise each full test cohort. [Recover the five bars and 15 scores](REPRODUCING.md#figure-1).

We count a failure when Dice falls below the 33rd percentile pooled over retained models and cases within a task. We report both the fraction of cases on which two models fail together and the correlation between their binary failure indicators.

**The task matters even with the same encoders.** Kvasir and RIGA Disc retained the same 11 checkpoints. For distinct-checkpoint pairs other than DINOv2-B/S, mean failure correlation was 0.525 on Kvasir and 0.123 on Disc. Mean joint-failure rates were 21.30% and 11.95%, respectively.

**Higher correlation can accompany fewer joint failures.** DINOv2-B and DINOv2-S share a distillation teacher. On all five tasks, pairs spanning these two checkpoints had higher mean failure correlation and lower mean joint-failure rates than the other distinct-checkpoint pairs. On Disc, the DINOv2-B/S means were 0.280 and 2.63% ([Table 2](REPRODUCING.md#table-2)). In a [post hoc comparison](REPRODUCING.md#table-f2c) at the observed cutoffs, the 95% intervals for the joint-rate difference fell below zero on four tasks and included zero on Cup.

**Effective pool size varied by task.** Among supported pools of four distinct encoders, mean effective size ranged from 1.56 on Kvasir to 2.92 on RIGA Disc. Each model must have at least five failures and five passes. On Disc, 48,384 of 84,480 pools met this criterion.

**Models from different families can still fail together.** Among 17 candidate encoders, distinct checkpoints had higher mean Dice correlations within families than across families on all five tasks. Using the 11 primary candidates, we [selected four models from different families](REPRODUCING.md#protocol-details-that-affect-the-numbers) by calibration Dice. On Kvasir, ACDC and BraTS, effective size was below two on the held-out cases in every split (200 per task). The corresponding counts were 103 of 200 for RIGA Cup and 4 of 200 for RIGA Disc.

**Fine-tuning narrowed the Dice correlation gap in different ways.** At an encoder learning rate of 10⁻⁴, cross-bundle Dice correlation on RIGA Cup rose from 0.310 to 0.657. The same/release mean changed little (0.867 to 0.871). On Kvasir both correlations fell. At each condition’s own cutoff, mean effective size for four-model pools fell from 2.420 to 1.649 on Cup and changed little on Kvasir ([Table 3](REPRODUCING.md#table-3)).

<details>
<summary>How we define a failure and compare models</summary>

- A **bundle** specifies an encoder checkpoint, wrapper, input normalisation and feature extraction path. Each primary model adds one 1×1 segmentation head trained with seed 42, 43, 44 or 45. We retain bundles with a mean Dice of at least 0.30 over all four heads and test cases.
- **Same/release** pairs share a checkpoint or pair DINOv2-B with DINOv2-S. **Cross-bundle** pairs comprise all remaining pairs. We average the per-case Dice correlations within each group and subtract the cross-bundle mean from the same/release mean to obtain Δ.
- **P33** is the 33rd percentile of the pooled scores of all retained models on a task. A model fails on a case if its Dice is strictly below this cutoff. Failure correlation (φ) is the Pearson correlation of two binary failure indicators. The [calibration experiment](data/README.md#protocol) uses a separate cutoff.
- **Effective size** is the reciprocal of the variance of the mean of standardised failure indicators. It measures dependence among failures, not the accuracy of a combined mask. For a pool of four models, it equals 4/(1 + 3ρ̄), where ρ̄ is the mean of the six pairwise failure correlations. We require at least five failures and five passes per member and a positive, numerically stable denominator.

</details>

<details>
<summary>Effective size and selection across 200 splits per task (Figure 6)</summary>

![Figure 6. Mean effective sizes range from 1.56 to 2.92. Selected pools fall below two on 103 of 200 RIGA Cup splits and 4 of 200 RIGA Disc splits.](assets/pools.png)

Panel (a) averages effective sizes over supported pools at each task’s pooled cutoff. Panel (b) uses the best eligible head’s calibration cutoff and counts all 200 splits, including unsupported splits. [Recreate the panels from the scores](reproducibility/README.md).

</details>

## Where errors recur

![Figure 4: (a) three RIGA Cup and (b) three BraTS FG cases comparing spatial errors across shared-checkpoint heads and distinct encoder bundles](assets/shared_failures.png)

**Figure 4. Spatial recurrence of segmentation errors.** For each RIGA Cup and BraTS case, the middle column shows four heads trained on DINOv2-B. The right column shows four distinct encoders at seed 42. Orange and blue intensities count heads with false positives and false negatives at each pixel, respectively. Green outlines the reference mask. [Tables C.3 and C.4](REPRODUCING.md#appendix-extensions) quantify error overlap on four tasks. BraTS contributes examples only.

<details>
<summary>Per-case Dice correlation matrices (Figure 2)</summary>

![Figure 2: per-case Dice correlations on the five primary tasks (a)–(e); rows and columns are bundles A–K, four decoder seeds each](assets/correlations.png)

</details>

## Quick start

The analysis scripts run on CPU with Python 3.10–3.12, NumPy and SciPy. The repository includes all scores needed for Tables 2 and 3.

```bash
git clone https://github.com/eunseobchoi/SAME.git
cd SAME
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

python3 correlation.py --analysis all
python3 diagnostics.py --analysis failure_intervals
mkdir -p results
python3 pair_statistics.py --contrasts results/joint_differences.csv
python3 effective_size.py
python3 pool_selection.py
```

Each script prints CSV. The pair analysis also writes the five fixed-cutoff comparisons to `results/joint_differences.csv`. The [full commands](REPRODUCING.md#commands-and-reference-outputs) regenerate the [27 reference files](reference_results/) and [two pair summaries](pair_results/), including the bootstrap intervals.

### Primary results

| Task | Dice correlation gap Δ | Cross-bundle failure correlation φ | Cross-bundle joint failures | Joint-failure ratio | Mean effective size | Supported pools / total |
|---|---:|---:|---:|---:|---:|---:|
| Kvasir | 0.265 | 0.525 | 21.30% | 1.259 | 1.559 | 84,480 / 84,480 |
| ACDC LV | 0.317 | 0.480 | 19.64% | 1.427 | 1.645 | 53,760 / 53,760 |
| BraTS FG | 0.340 | 0.396 | 17.73% | 1.498 | 1.828 | 53,760 / 53,760 |
| RIGA Cup | 0.557 | 0.219 | 14.57% | 1.800 | 2.420 | 84,480 / 84,480 |
| RIGA Disc | 0.640 | 0.123 | 11.95% | 2.071 | 2.918 | 48,384 / 84,480 |

Table 2 gives the Dice correlation gap, failure correlation, mean joint-failure rate and joint-failure ratio. The joint-failure ratio divides the mean pairwise joint-failure rate in the same/release group by the cross-bundle rate. Each rate averages over all pairs in its group. Each mean φ uses only pairs with two nonconstant failure indicators. Table E.1(b) averages effective size over supported pools of four distinct bundles with one head per bundle.

<details>
<summary>Which script produces each result?</summary>

| Script | Paper results |
|---|---|
| [`correlation.py`](correlation.py) | Dice correlations in Tables 2 and 3, alternative intervals in C.1(b), Figures 3(a,b) and 5, and the five-ViT comparison in F.1 |
| [`diagnostics.py`](diagnostics.py) | Figure 1 bars, Table 2 failure statistics at P33 and diagnostics in Appendices C, D, F and G |
| [`pair_statistics.py`](pair_statistics.py) | [Table 2(b)](REPRODUCING.md#table-2) group means and [Table F.2(c)](REPRODUCING.md#table-f2c) pair groups and differences in joint-failure rates |
| [`effective_size.py`](effective_size.py) | Effective size and paired changes in Tables 3 and G.4, Figure 6(a) and Table E.1 |
| [`pool_selection.py`](pool_selection.py) | Figure 6(b) and Table I.1(b), with 200 calibration/evaluation splits per task |
| [`sensitivity.py`](sensitivity.py) | Floor, ICC and failure-correlation estimates in Figure 3(c), Tables D.1 and D.3 |
| [`control_comparisons.py`](control_comparisons.py) | Changes in the Dice correlation gap in G.3 and the nnU-Net comparison in G.5 |
| [`extensions.py`](extensions.py) | Tables B.2, C.2–C.5, grouped Kvasir in G.2–G.3, G.7–G.8, H.2 excluding Phikon-dependent results, and I.1(a) |

</details>

## Files and interpretation

[`scores.py`](scores.py) loads aligned scores, validates model/case identities and applies the bundle-level mean-Dice floor of 0.30. [`data/`](data/README.md) contains three compressed score packs and an error-mask overlap pack (about 12.6 MB in total), split identifiers and metadata. [`MANIFEST.sha256`](MANIFEST.sha256) lists the SHA-256 of the data files and 27 reference outputs, and [`croissant.json`](croissant.json) describes them in Croissant 1.1. The [pair summaries](pair_results/) are checked separately by the [test suite](REPRODUCING.md#checks-and-scope).

The [table and figure scripts](reproducibility/README.md) turn the CSVs into LaTeX rows for Tables 2, 3, D.5 and F.2(c) and the two panels of Figure 6. The [study implementation](code/README.md) covers preprocessing, feature extraction, training and inference. The [implementation map](REPRODUCING.md#implementation-provenance) links the analysis scripts to those routines. Retraining requires the original datasets and model weights.

## Licence

Project code uses [Apache-2.0](LICENSE). Upstream assets and derived data retain their respective [attribution and use conditions](data/README.md#sources-and-terms). The examples in [Figure 1](assets/overview.pdf) come from Kvasir-SEG, ACDC, RIGA+ and BraTS 2024. [Figure 4](assets/shared_failures.png) uses RIGA+ and BraTS 2024. The source datasets’ terms apply to these images (Table J.1). We exclude Phikon outputs under Owkin’s licence. The [reproduction guide](REPRODUCING.md#values-outside-this-release) identifies the affected results.

## Citation

```bibtex
@inproceedings{choi2026same,
  title     = {{Different Models, Shared Failures: Auditing Frozen-Encoder Pools for Medical Segmentation}},
  author    = {Choi, Eunseob and Kim, Kyeonghun and Lee, Hyuk-Jae and Kim, Nam-Joon},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  note      = {NeurIPS 2026 Evaluations and Datasets Track},
  url       = {https://openreview.net/forum?id=sgt45cOBtI}
}
```

## Acknowledgements

This work was supported by the Artificial intelligence industrial convergence cluster development project funded by the Ministry of Science and ICT (MSIT, Korea) & Gwangju Metropolitan City. Additional support came from the IITP AI Semiconductor Program and the ANCHOR Program, funded by the Korean government and the Seoul Metropolitan Government (IITP-2023-RS-2023-00256081 and 2026-ANCHOR-01-110).

The authors declare no competing interests.

The study code builds on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet), [DINOv2](https://github.com/facebookresearch/dinov2), [open_clip](https://github.com/mlfoundations/open_clip), [timm](https://github.com/huggingface/pytorch-image-models), [MONAI](https://github.com/Project-MONAI/MONAI), [MRSegmentator](https://github.com/hhaentze/MRSegmentator) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator). We thank their authors and maintainers.
