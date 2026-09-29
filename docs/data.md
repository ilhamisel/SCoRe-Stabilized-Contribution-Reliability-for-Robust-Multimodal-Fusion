# Preparing the feature archives

Everything in this repository reads one `.npz` per corpus. The archives are not
redistributed here: CMU-MOSEI, CH-SIMS v2.0 and MIntRec2.0 each carry their own
licence, and two of them require an access request that a script must not route
around.

## Expected contents

For each split in `{train, valid, test}` and each modality `m` in
`{text, audio, visual}`:

| Key | Type | Shape | Meaning |
|:--|:--|:--|:--|
| `{split}_{m}` | float32 | `(N, T, D_m)` | left-padded feature sequence |
| `{split}_len` | int64 | `(N,)` | number of valid frames per sample |
| `{split}_label` | float32 | `(N,)` | regression target |
| `{split}_label_cls` | int64 | `(N,)` | discrete target |
| `stat_{m}_mean` | float32 | `(D_m,)` | training-split mean |
| `stat_{m}_std` | float32 | `(D_m,)` | training-split standard deviation |

Two details are load-bearing:

**Left padding.** `{split}_len` counts valid frames at the *end* of the
sequence. Frame-level corruption operators restrict themselves to that suffix,
so a right-padded archive would let them destroy padding instead of signal.

**Statistics from the training split only.** `stat_*` must be computed on
`train` and applied to all three splits. Computing them per split leaks test
statistics into normalisation, and because severities are expressed in units of
the training standard deviation, it would also change what a severity means.

**`{split}_label_cls` is required for a classification corpus.** For sentiment
regression it is optional: if absent it is derived by rounding the intensity
into seven levels. For a corpus whose task *is* classification, deriving it that
way silently replaces the label set — write it explicitly.

## Building one

```python
import numpy as np

out = {}
for split in ("train", "valid", "test"):
    for m in ("text", "audio", "visual"):
        out[f"{split}_{m}"] = features[split][m].astype(np.float32)
    out[f"{split}_len"] = lengths[split].astype(np.int64)
    out[f"{split}_label"] = labels[split].astype(np.float32)
    out[f"{split}_label_cls"] = label_classes[split].astype(np.int64)

for m in ("text", "audio", "visual"):
    x = out[f"train_{m}"]
    valid = np.arange(x.shape[1])[None, :] >= (x.shape[1] - out["train_len"][:, None])
    flat = x[valid]
    out[f"stat_{m}_mean"] = flat.mean(0).astype(np.float32)
    out[f"stat_{m}_std"] = np.maximum(flat.std(0), 1e-6).astype(np.float32)

np.savez(f"data/processed/{name}.npz", **out)
```

Statistics are computed over valid frames only; padding would otherwise pull
every mean towards zero in proportion to how much of the corpus is short.

## Feature dimensions used in the paper

| Corpus | Text | Audio | Visual | Max frames |
|:--|--:|--:|--:|--:|
| CMU-MOSEI | 300 | 74 | 35 | 50 |
| CH-SIMS v2.0 | 768 | 25 | 177 | 50 |

The text row for CMU-MOSEI is the standard aligned GloVe release. A BERT-word
variant is also reported in the paper as a backbone control; it changes `D_text`
only, and the protocol is otherwise unchanged.

## A sanity check worth running

After building an archive, confirm that the discrete labels are what you think
they are:

```python
z = np.load("data/processed/<name>.npz")
counts = np.bincount(z["test_label_cls"])
print(counts / counts.sum())
```

A majority class far above what the corpus documents means the label field was
derived rather than read — an error that produces plausible-looking accuracy on
the wrong task.
