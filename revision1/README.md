# Revision 1: analyses added in response to the reviewers

This folder holds what the first revision of the paper added: the analysis
plan, the result files behind every new number, the scripts that produced
them, and the material of the MRUF comparison. Nothing in `score/` or in the
frozen configuration changed; `python -m score.verify_config` still reports
the digest under which the published numbers were produced.

## What is here

| Path | Content |
|:--|:--|
| `ANALYSIS_PLAN_tr.md` | The analysis plan, written on 24 November 2026 before any new run was made. It is reproduced unchanged, in Turkish, as written; an outline in English follows below. Deviations are logged in its Sections 12 and 13 with their dates. |
| `results/` | 36 CSV files, one group per reviewer item (table below). Every number the revision put into the paper is in one of them. |
| `analysis/` | The scripts that write `results/`. |
| `configs/` | The run definitions of the arms added in the revision, in the format of the development code base. |
| `mruf/` | The registered search space, the twelve configurations that were run, their validation results, the selected configuration, the drivers, and the patch applied to the official MRUF code. |

## Result files by reviewer item

| Item | Question | Files in `results/` |
|:--|:--|:--|
| R1.1 | Matching error between gate and target; accuracy of gate decisions; error by severity | `R1_1a_*`, `R1_1b_*`, `R1_1c_*` |
| R1.2, R3.1 | Is the teacher's target closer to a reference, and not only more stable? | `R1_2_tests.csv`, `R1_2_per_seed.csv`, `R1_2_epoch_curves.csv` |
| R1.3 | Paired tests against the gated backbone; a second backbone | `R1_3a_backbone_tests.csv`, `R1_3b_gru_*` |
| R1.4 | Correlation, binary accuracy, F1, seven-class accuracy | `R1_4_metrics.csv` |
| R1 minor | Peak GPU memory during training | `R1_minor_training_memory.csv` |
| R2.1 | How often the teacher reverses the order of two modalities when the third changes | `R2_1_order_reversal.csv`, `R2_1_gate_invariance_check.csv` |
| R2.2, R3.4 | Matching loss by target normalisation; the ranking set | `R2_2_*`, `R3_4_ranking_pairs.csv` |
| R2.3 | Ties, the common subset with a unique top rank, a fixed validation set | `R2_3_tests.csv`, `R2_3_per_seed.csv`, `R2_3_tie_frequency.csv` |
| R2.4 | Disagreement of the contribution and competence targets; three forms of supervision | `R2_4_*` |
| R3.2 | How much the clamp removes | `R3_2_clamping.csv` |
| R3.3 | MRUF after a validation-only search, with best-epoch weights | `R3_3_mruf_*`, and `mruf/` |
| all | Re-run of the submitted arms with recording on | `reproduction_check.csv` (80 of 80 identical) |

Conventions: the unit is the seed (0 to 9); the aggregate is the mean absolute
error over the 58 perturbed conditions; differences are written A − B; tests
are paired t-tests on seeds with a 95% confidence interval and d_z, and Holm
correction is applied within the family each section of the plan names.

## Outline of the analysis plan

1. Common rules: unit, seeds, primary measure, test, sign convention, tie
   tolerance (0.001, the ranking margin of the frozen configuration), and the
   pre-condition that a re-run with recording reproduces the submitted model
   exactly, without which no analysis is written.
2. What every new run records: the teacher's weights at the best epoch, the
   signed and clamped contributions and the target of 512 tracked training
   samples in every epoch, and the same quantities on a fixed replay set (the
   validation split under eight conditions, without augmentation).
3. The list of runs.
4. R1.1: matching error, accuracy of gate decisions against the modality the
   protocol corrupted, error by severity.
5. R2.1: order reversal of a pair when only the third modality changes.
6. R2.3: tie handling, tie frequency, the rank-flip rate on the common subset
   with a unique top rank, and on the fixed replay set.
7. R2.2 and R3.4: the two-by-two comparison of matching loss and target
   normalisation, with five contrasts per corpus.
8. R2.4: disagreement rate of the two targets and the three forms of
   supervision.
9. R1.2 and R3.1: the teacher's and the student's contributions scored
   against the mean contribution of the converged models of the other nine
   seeds. Decision rule: an accuracy gain is claimed only if it appears on
   both corpora.
10. Tables computed from the existing record (R1.3a, R1.4, R1.1c).
11. Training memory.
12. Clarifications and deviations, dated.
13. The two experiments added on 24 November 2026 before their runs: the MRUF
    search (13.1) and the GRU backbone (13.2).
14. What the plan does not cover.

## The MRUF comparison

The official MRUF code is at commit `c43c621` of its authors' repository.
`mruf/mruf_official_c43c621.patch` is everything that was changed in it:

- `num_workers` set to 0, because the data loader's worker processes each
  re-materialise the 4 GB feature file on Windows;
- the `verbose` argument removed from the learning-rate scheduler, which
  current PyTorch no longer accepts;
- one prediction kept only for a logged training metric detached from the
  computation graph, which bounds host memory. This line was added in the
  revision. No value used in training changes; the re-run of the released
  default reproduces the submitted aggregate (0.6758 against 0.6757).

`MRUF_SEARCH_SPACE_PREREGISTRATION.json` is the search space as registered
before submission: 36 points, a budget of twelve, selection on validation
only. `MRUF_SEARCH_TRIALS_REVISION1.json` fixes which twelve were run: the
released default and eleven points drawn with seed 20261124.
`MRUF_SEARCH_RESULTS_REVISION1.csv` gives their validation error and
`MRUF_SELECTED_CONFIG_REVISION1.json` the selected point.

A correction is recorded here as it is in the paper. The driver used for the
submitted version, `mruf/mruf_matched_umcb.py`, evaluated the weights of the
last training epoch, whereas the authors' own script restores the best
validation epoch. `mruf/mruf_tuned.py` evaluates both. With best-epoch weights
the released default reaches 0.6711 and the selected configuration 0.6734;
SCoRe (0.6512) is lower in all ten seeds against both. The submitted contrast
of 0.0245 became 0.0198.

## Running the scripts

The analysis scripts and the MRUF drivers read run directories of the
development code base (`results/…/seedN/`), which are not redistributed: they
contain trained weights and per-sample outputs on corpora whose terms do not
allow redistribution. The scripts are published as the record of how each
number was computed.

The second backbone can be run from this package directly:

```bash
python -m score.train --config configs/score_gru_encoder.yaml --seed 0
```

`configs/score_gru_encoder.yaml` is the frozen configuration with
`model.encoder: gru` and nothing else changed; a test asserts this.
