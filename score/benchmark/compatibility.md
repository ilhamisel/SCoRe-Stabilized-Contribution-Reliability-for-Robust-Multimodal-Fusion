# What can and cannot be evaluated under UMCB

UMCB perturbs **precomputed feature tensors**. That is what makes it a fair
comparison: two methods see byte-identical corrupted inputs, so a robustness
difference between them cannot be a difference in preprocessing.

It is also the protocol's boundary. A method whose text pathway is a trainable
encoder over word-pieces cannot receive the same corrupted input, because a
perturbation defined on continuous 300-dimensional embeddings has no faithful
image in word-piece space. Substituting feature tensors for such a method's own
text encoder would replace the method rather than evaluate it.

This is a property of the protocol, not a judgement about those methods.

---

## The three outcomes

| Status | Meaning |
|:--|:--|
| **Evaluable** | The method consumes precomputed features for every stream. A format bridge may be needed, but it changes the container only, never the values. |
| **Not evaluable** | The method's text branch is a trainable encoder over raw text. The identical-input requirement cannot be met. |
| **No official code** | No implementation was located. Published numbers can be cited, but the method cannot enter a leaderboard whose entries must be measured under one protocol. |

A bridge is permitted to change **only the data format**: array layout,
container type, file naming. It may not touch a model, an optimiser, a
hyperparameter, or a feature value. A method evaluated through a bridge is
still that method.

## What a reimplementation would and would not license

If a method has no official code, a reimplementation may be written and
compared — but it must be named as a reimplementation. Entering it under the
original method's name attributes to the authors a number their code did not
produce.

---

## How to determine the status of a new method

The status is read from the method's own source, not from its paper:

1. Find the data loader and the tensor it hands the text branch.
2. If it reads a precomputed array of shape `(T, D)` or `(D,)`, the method is
   **evaluable**: write a bridge to that container.
3. If it reads token ids, an attention mask and segment ids, or calls a
   tokenizer on raw transcripts, the method is **not evaluable** — unless the
   repository exposes a switch to a precomputed-text path, in which case it is
   evaluable through that switch.
4. Record the file and symbol that settled it. A compatibility claim without a
   source citation is not checkable.

---

## Recording a verdict

Add a row to `benchmark/feasibility.csv` with these fields:

```
method, venue, official_code, code_commit, text_interface,
evidence, bridge_required, bridge_completed, umcb_compatible, why
```

`evidence` is the file and symbol; `code_commit` pins the version inspected, so
a later reader can check the claim against the same code.

---

## Consequence for reported results

A leaderboard built under UMCB is a leaderboard of the methods a fixed-feature
corruption protocol can host. It is not a ranking of the field. A paper using
this protocol should report how many surveyed methods were evaluable and why
the others were not, because that ratio is itself a finding about how the field
is converging on trainable text encoders.
