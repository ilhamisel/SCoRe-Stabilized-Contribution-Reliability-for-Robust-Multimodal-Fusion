# The UMCB protocol

UMCB (Unified Multimodal Corruption Benchmark) is a frozen evaluation grid for
multimodal models that must keep working when a stream is missing or degraded.
It exists because robustness numbers in this area are usually not comparable:
each paper defines its own missing-modality rates, its own noise, its own
severity scale, and reports the result as though it were a property of the
method.

---

## 1. Conditions

At three modalities and four severities the grid is 59 conditions.

| Family | Count | Definition |
|:--|--:|:--|
| Clean | 1 | No perturbation |
| Missing | 6 | Every non-empty proper subset of {T, A, V} removed |
| Single-modality corruption | 36 | 3 modalities x 3 operators x 4 severities |
| Mixed | 16 | 4 with all three streams degraded, 12 with one absent and another degraded |

The mixed family is 4 all-corrupt conditions (one per severity) plus 12
absent-and-degraded conditions (3 choices of absent stream x 4 severities).

No condition removes every modality: a model with no input has nothing to be
robust about.

## 2. Operators

Three per modality, chosen so that each acts on the signal differently.

| Modality | Operators |
|:--|:--|
| Text | `token_mask`, `embedding_noise`, `partial_removal` |
| Audio | `gaussian_noise`, `temporal_mask`, `amplitude_degradation` |
| Visual | `feature_noise`, `temporal_mask`, `frame_dropout` |

Masking operators destroy a `severity` fraction of frames; additive noise has a
per-dimension standard deviation of `severity * 2.0` training standard
deviations; amplitude degradation scales by `1 - severity`. Features are
z-scored before perturbation, so a severity means the same thing in every
modality.

Three further operators — `dim_dropout`, `quantise`, `temporal_shuffle` — are
**held out of training entirely**. They act on the feature axis, on the value
resolution and on the temporal order, where every training operator acts on
whole frames or adds Gaussian noise. Evaluating on them separates "learned to
recognise these nine operators" from "learned reliability".

## 3. Severities

`(0.1, 0.2, 0.4, 0.6)`. Fixed. Adding a severity changes what the aggregate
means, so an aggregate computed on a different set is not comparable to a
published one.

## 4. Determinism

Each condition derives its random seed from a SHA-256 of its own name, so:

* two methods see byte-identical corrupted inputs, which is what makes paired
  significance testing across methods legitimate;
* inserting a condition does not change the realisation of the others;
* re-running the benchmark reproduces the same inputs exactly.

## 5. Aggregation

`avg_all` is the mean over the **58 perturbed conditions**. The clean condition
is reported separately and is *not* averaged in: it is one condition against
58, and including it dilutes the quantity the benchmark exists to measure while
rewarding a model that is merely accurate on undamaged input.

Metrics for which higher is better are converted to `1 - value` before
aggregating, so a higher aggregate always means a worse model. Mixing error and
score metrics without this conversion produces a leaderboard that means nothing.

## 6. Model selection

Selection uses the **validation** split on a fixed, pre-declared set of
conditions — clean plus each single missing modality — and the test split is
never read during training or selection. Selecting on the benchmark itself
would turn the benchmark into a training signal.

## 7. What the protocol does not cover

UMCB perturbs precomputed features. Methods whose text branch is a trainable
encoder over word-pieces cannot be evaluated under it at all; see
`score/benchmark/compatibility.md`. Any paper reporting UMCB results should say
how many surveyed methods were evaluable, because that number is part of what
the leaderboard means.

## 8. Extending it

The grid is frozen, so an extension is a *new* protocol rather than a longer
version of this one. If you add conditions:

* keep the existing 59 unchanged and report them separately, so your numbers
  remain comparable to published ones;
* derive every new condition's seed from its name the same way;
* state the aggregation rule explicitly, including whether clean is included.

`build_conditions(severities=..., include_mixed=..., modalities=...)` already
supports a bimodal corpus and a different severity ladder. Both change the
grid, and so change what an aggregate means.
