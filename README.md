# SCoRe: Stabilized Contribution Reliability for Robust Multimodal Fusion

Reference implementation of SCoRe and of the Unified Multimodal Corruption
Benchmark (UMCB), the frozen 59-condition evaluation protocol used in the
accompanying paper.

SCoRe estimates how much each modality contributes to each individual
prediction by leave-one-out counterfactual masking, stabilizes that estimate
with an exponential moving average teacher, and uses it to supervise a dynamic
fusion gate. The gate is therefore trained on predictive *utility* rather than
on predictive uncertainty or input quality.

---

## Why contribution rather than uncertainty

A model can be confident about a modality that contributes nothing to the
decision, and uncertain about one that carries it. SCoRe measures the quantity
a fusion gate actually needs:

```
c[i,m] = v_i(M) - v_i(M \ {m}),     v_i(S) = -L(F_S(x_i), y_i)
```

that is, the change in task utility when modality `m` is withheld from sample
`i`. This costs `M+1` forward passes per step, not the `2^M` coalitions of
exact Shapley valuation. At three modalities the exact estimator doubles the
coalition budget, which the measurements price at 3.9% more time per epoch
because the coalitions of one step share a single encoder pass, and returns no
statistically resolved predictive gain for it.

---

## What the paper reports

All figures are means over ten seeds unless the seed count says otherwise, on
the frozen CMU-MOSEI grid, with the aggregate taken over the 58 perturbed
conditions and the clean condition kept separate.

| | SCoRe | Comparison |
|:--|:--|:--|
| Aggregate UMCB error | **0.6512** | lowest of the 22 evaluated configurations |
| vs TMDC | +0.0157 | 95% CI [0.0064, 0.0250], Holm-adjusted *p* = 0.0042 |
| vs EBMC | +0.0527 | 5 shared seeds, Holm-adjusted *p* = 0.0012 |
| vs MRUF, official code | +0.0198 | Holm-adjusted *p* = 1.4e-5, lower in 10 of 10 |
| Contribution-target drift | −17% to −19% | two corpora, two languages, both resolved |
| Same, on a fixed validation set | −75% to −83% | no augmentation; 10 of 10 seeds on both corpora |
| Same, with GRU encoders | −75% to −88% | the effect recurs with a second encoder |
| Modality rank-flips | −9.5 points | same two corpora |
| Parameters | 1,132,204 | the evaluated contemporary models are 2.5–5.2x larger |

Three things that ordering does **not** say, and that the paper states
explicitly:

- The 22-way ranking is descriptive. Only the three contrasts above were
  tested; the rest of the table is not a set of significance claims.
- MRUF received a registered validation-only search of twelve configurations
  and is reported at the stronger of its released default and the selected
  configuration, with best-validation-epoch weights. The first version of
  the paper evaluated MRUF's last-epoch weights and reported +0.0245; that
  was corrected. Against the selected configuration the difference is
  +0.0221. See `revision1/`.
- The gain of SCoRe over its own gated backbone is **not resolved**: +0.0059
  on CMU-MOSEI (*p* = 0.055), and the backbone is lower by 0.0044 on
  CH-SIMS v2.0 (*p* = 0.39). The same holds with GRU encoders. What resolves
  is the effect on the supervision signal, not a reduction of error over the
  backbone.
- The claims are stated in mean absolute error. TMDC is ahead in correlation,
  binary accuracy and F1; SCoRe has the lowest error and the highest
  seven-class accuracy.
- SCoRe loses **more** accuracy relative to its own clean performance than its
  comparators do — significantly, and in every shared seed. Lowest absolute
  error under corruption and smallest relative degradation are different
  properties, and only the first is claimed.

---

## Installation

```bash
git clone <repository-url>
cd SCoRe
python -m pip install -e .
python -m pytest tests -q
```

Requires Python 3.10+ and PyTorch 2.0+. See `requirements.txt` for pinned
versions. The corpora are not redistributed here; `docs/data.md` states the
archive format and how to build one.

---

## Quick start

Train SCoRe on CMU-MOSEI with the frozen configuration:

```bash
python -m score.train --config configs/score_frozen.yaml --seed 0
```

Evaluate a trained model on the full 59-condition benchmark:

```bash
python -m score.evaluate --checkpoint runs/score_seed0/model.pt --protocol umcb
```

Reproduce the leaderboard across seeds:

```bash
bash scripts/run_umcb.sh
```

---

## The UMCB protocol

UMCB fixes the perturbation so that a robustness difference between two methods
cannot be attributed to preprocessing. It defines 59 conditions on the test
split:

| Family | Count | Definition |
|:--|--:|:--|
| Clean | 1 | No perturbation |
| Missing | 6 | Every non-empty proper subset of {T, A, V} removed |
| Corruption | 36 | 3 modalities x 3 operators x 4 severity levels |
| Mixed | 16 | 4 with all three streams corrupted, 12 with one absent and another corrupted |

Severities are defined relative to a unit per-dimension standard deviation of
the normalised feature tensors, and every condition uses a deterministic seed
derived from its name. Two methods evaluated under UMCB therefore see
byte-identical corrupted inputs.

```python
from score.benchmark import build_conditions

conditions = build_conditions(severities=(0.1, 0.2, 0.4, 0.6))
assert len(conditions) == 59
```

### Compatibility

UMCB perturbs precomputed feature tensors. A method whose text pathway is a
trainable encoder over word-pieces cannot receive the same corrupted input,
because a perturbation defined on continuous embeddings has no faithful image
in word-piece space. `score/benchmark/compatibility.md` documents which method
families can and cannot be evaluated, and why. This is a property of the
protocol, not a judgement about those methods.

---

## Repository layout

```
score/              model, gate, contribution estimation, EMA teacher, losses
score/benchmark/    UMCB conditions, corruption operators, evaluation loop,
                    and the compatibility verdict for every surveyed method
configs/            frozen configuration and ablation variants
revision1/          analysis plan, result files and scripts of the first
                    revision, and the material of the MRUF comparison
scripts/            end-to-end reproduction scripts
tests/              protocol and estimator checks
docs/               protocol specification and data format
```

The load-bearing modules are `score/contribution.py` (coalition evaluation and
the leave-one-out estimator), `score/ema.py` (the teacher), `score/gate.py`
(the fusion gate) and `score/objective.py` (how the two contribution terms are
assembled). `score/benchmark/conditions.py` defines the frozen grid.

---

## Reproducing the published numbers

The frozen configuration is pinned by a SHA-256 digest over its canonical
serialisation:

```bash
python -m score.verify_config configs/score_frozen.yaml
```

`scripts/run_umcb.sh` trains the ten pre-declared seeds and writes a per-seed
results table; `scripts/ablation.sh` runs the component ablation, in which each
configuration differs from the frozen one in exactly one field. Aggregate
figures in the paper are the mean over the 58 perturbed conditions, with the
clean condition reported separately rather than averaged in.

Model selection reads the validation split only, on a fixed set of conditions
declared before any result was seen: clean plus each single missing modality.
The test split is not read during training or selection.

---

## Known limitations

These are documented because a method with known limits is more useful than one
whose limits are undocumented.

- The pairwise ordinal regularizer is **conditional**. Its sign changes across
  the three regression settings and none of the three contrasts resolves
  (*p* = 0.068, 0.122, 0.681), so what is established is the inconsistency and
  not an effect in either direction. `configs/score_no_ranking.yaml` disables
  it.
- The EMA teacher's effect on **target stability** resolves decisively. Its
  separate effect on **predictive error** does not: +0.0059 and +0.0035 MAE on
  the two corpora, at *p* = 0.139 and *p* = 0.374 over ten seeds each. The
  direction agrees; the contrast does not resolve at this seed budget.
- Contribution supervision was **not shown** to fail on discrete intent
  classification, and was not shown to work either. The coalition utility in
  this implementation is an absolute error on the prediction head, and a
  30-way intent label is a nominal class index, so that error is a distance
  between arbitrary integers. The run in the paper's appendix records what was
  implemented; it is not evidence in either direction. A utility the task
  admits — the cross-entropy of a coalition, or its change in log-likelihood —
  would be needed first.
- The gate identifies a corrupted modality only **slightly better than
  chance** (AUROC 0.53 to 0.54), and contribution supervision does not change
  that. The fusion weights are an allocation among the modalities that help;
  they are not a detector of degradation.
- The gate scores each modality from its own embedding, so it cannot follow
  the 5 to 7 per cent of cases in which the contribution order of two
  modalities depends on the third.
- On CH-SIMS v2.0, with its short epochs, the teacher's target is more stable
  than the student's and **further** from a consensus reference; on CMU-MOSEI
  it is both more stable and closer. The decay 0.999 was not adapted.
- UMCB perturbs **features, not raw signals**, and only methods that accept a
  fixed feature space can enter it. Nothing here measures raw-signal
  robustness.
- The cost comparison rests on **parameter count and training time**. Latency
  was measured on a shared GPU, and the paper's two timing scripts use
  different batch sizes, so that column is not matched across methods and no
  conclusion rests on it.

---

## Citation

The paper is under review at Expert Systems with Applications. Until it has a
volume and a DOI, cite it as a submitted manuscript and update the entry once
it appears.

```bibtex
@article{sel2026score,
  title   = {SCoRe: Stabilized Contribution Reliability for Robust Multimodal Fusion},
  author  = {Sel, {\.I}lhami},
  journal = {Expert Systems with Applications},
  note    = {Submitted},
  year    = {2026}
}
```

---

## License

MIT. See `LICENSE`.
