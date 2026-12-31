# Trace and output identifiers

The following names appear in the training scripts, split files and scorer outputs. For nnU-Net, `case_identical` in file and configuration names indicates that all folds and seeds share one held-out set for a task. ACDC uses frame volumes throughout the nnU-Net runs.

| Label | Meaning |
|---|---|
| `fm`, `fmpool`, `FMPOOL_*` | Encoder bundle; the study package and its environment variables |
| `brats_wt` | The paper's BraTS FG task: all annotated foreground (`seg > 0`), including resection cavities, which differs from the BraTS whole-tumour region |
| `grouped_v2` | The content-group Kvasir sensitivity split |
| `architecture_diversity` | The encoder-family pool-selection rule |
| `E1`, `e1_meff_configs` | Effective-size scorer and its outputs |
| `E4`, `e4_nonpearson_configs` | Failure-event metric comparison (κ, Q, disagreement, double fault) across settings |
| `L1A` | κ, Q, disagreement and double-fault metrics |
| `l1b_gate` | Distinct-checkpoint check in the checkpoint statistics |
| `L1D` | Per-rater RIGA rescoring outputs |
| `L2PS` | Pool-selection low-effective-size output |
| `gate0` | Trace validation |
| `phase2_secondary` | AMOS secondary statistics |
| `corrected` | Primary traces used for the reported estimates |
| `MEASURED`, `DERIVED`, `CITED` | Output provenance: estimated from traces, computed from estimated values, or read from an earlier output |
| `results/_merged` | The study's merged results folder; pass its equivalent as `--results-root` |
| `primary/{task}`, `mask_align/{task}` | Score panels for nearest and nearest-exact mask resizing, respectively. The [Table B.2 analysis](../extensions.py) compares the two on the same cases. |
| `primary_locked_880_120_no_selection` | `split_scheme` of the content-group Kvasir split (`kvasir_grouped_split.json`); "locked" means fixed before the analysis. Run records and feature-cache manifests carry this value |
| `gray64_corr>=0.995_and_mask64_dice>=0.95_plus_audit_pair` | `group_rule` of that split: the content rule plus the declared near-duplicate pair |
| "locked Pearson bootstrap" | The AMOS scorer uses a fixed 2,000-draw Pearson bootstrap |

See [training and inference](README.md#training-and-inference) for the corresponding commands.
