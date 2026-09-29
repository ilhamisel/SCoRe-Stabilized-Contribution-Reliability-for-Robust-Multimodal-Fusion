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
coalition budget without a resolved predictive gain.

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
| Mixed | 16 | One modality absent while another is corrupted |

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
score/benchmark/    UMCB conditions, corruption operators, evaluation loop
configs/            frozen configuration and ablation variants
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

- The pairwise ordinal regularizer is **conditional**. Its sign varies by
  corpus and by text-encoder strength, and it is disabled in
  `configs/score_no_ranking.yaml` for settings where it does not help.
- Contribution supervision **does not transfer** to discrete intent
  classification. On a 30-way intent corpus the whole family placed behind a
  text-only baseline.
- Latency measurements in the paper were taken on a shared GPU; parameter
  counts are exact and carry the cost comparison.

---

## Citation

```bibtex
@article{sel2026score,
  title   = {SCoRe: Stabilized Contribution Reliability for Robust Multimodal Fusion},
  author  = {Sel, {\.I}lhami},
  journal = {[Journal]},
  year    = {2026}
}
```

---

## License

MIT. See `LICENSE`.
