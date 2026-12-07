# Tabular Selective Attention (TSA)

Official implementation of **Tabular Selective Attention (TSA)**, a drop-in attention mechanism for in-context learning (ICL) in tabular foundation models (TFMs). This repository builds TSA on top of [TabICLv2](https://github.com/soda-inria/tabicl).

<p align="center">
  <img src="docs/figures/tsa/tsa_overview.png" width="900" alt="TSA overview">
</p>

> **Left:** Training rows attend to each other, and test rows attend only to training rows. TSA lets a test row suppress individual uninformative training rows (dashed). **Right:** Temperature scaling suppresses the uninformative row but also distorts the relative weights of the informative ones. TSA suppresses only the uninformative row.

## Overview

A TFM predicts each test row by attending over labelled training rows. As the context grows, softmax attention flattens (*attention fading*), so TFMs need some form of **context curation** to scale to larger tables. Existing methods either:

- **sharpen attention with a temperature** (SSMax, QASSMax). We prove that this is a fundamental trade-off: one key-independent scalar cannot suppress the uninformative tail without also taking mass away from weakly informative rows.
- **shrink the context with nearest-neighbour retrieval**. This needs a separate forward pass per test row and uses row *similarity* as a proxy for what the model would actually attend to.

TSA instead learns a non-negative, **key-dependent** suppression score for every test/training-row pair, in every head, and subtracts it from the attention logits:

$$
F^{(h)} = \mathrm{ReLU}\left(\frac{Q_{\text{test}} W^{(h)} K_{\text{train}}^\top}{\sqrt{d_k}}\right), \qquad
\mathrm{TSA}_h(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} - F^{(h)}\right) V
$$

When the score is zero on the informative rows, the uninformative tail is suppressed and the relative weights of the informative rows stay unchanged. Training-to-training attention is left untouched. Each head adds only a $d_k \times d_k$ matrix (≈0.39M parameters in TabICLv2).

Because the scores are non-negative, they also rank training rows by how droppable they are. This gives a **row-pruning rule** that shrinks the context during the forward pass.

## Results

**TabICLv2 backbone, 38 TabArena classification datasets.** All variants are pre-trained from scratch under identical conditions.

| Attention | Improvability (↓) | Avg. rank (↓) | Elo (↑) | Win rate vs. Vanilla (↑) |
|-----------|:-----------------:|:-------------:|:-------:|:------------------------:|
| **TSA**   | **14.6%**         | **21.2**      | **1540** | **66.1%**               |
| QASSMax   | 17.6%             | 31.8          | 1405    | 31.9%                    |
| SSMax     | 17.5%             | 30.6          | 1419    | 37.9%                    |
| Vanilla   | 15.3%             | 23.7          | 1505    | –                        |

**TabDPT backbone, TabArena classification datasets with more than 10K training rows.** TSA uses the full training set as context.

| Attention              | Context   | Improvability (↓) | Avg. rank (↓) | Elo (↑) |
|------------------------|-----------|:-----------------:|:-------------:|:-------:|
| **TSA**                | full      | **3.55%**         | **1.90**      | **1271** |
| Vanilla                | full      | 4.40%             | 3.00          | 1125    |
| Vanilla + train. ret.  | full      | 6.96%             | 3.80          | 1026    |
| Vanilla                | retrieval | 4.18%             | 3.10          | 1100    |
| Vanilla + train. ret.  | retrieval | 4.24%             | 3.20          | 1088    |

### TSA suppresses the tail without giving up coverage

On a synthetic dataset where the informative set $R$ is known, temperature scaling (QASSMax) trades coverage over $R$ for tail suppression. TSA reduces tail mass while keeping or improving coverage in most heads.

<p align="center">
  <img src="docs/figures/tsa/coverage_vs_tail.png" width="850" alt="Tail mass vs. coverage">
</p>

### TSA is sparse, deeper layers use it more, and it behaves the same at every table size

<p align="center">
  <img src="docs/figures/tsa/layerwise.png" width="850" alt="Layer-wise behaviour of TSA">
</p>

### Suppression-guided row dropping

<p align="center">
  <img src="docs/figures/tsa/row_dropping.png" width="850" alt="Row dropping speedup and ROC-AUC change">
</p>

## Installation

```bash
git clone https://github.com/daniallegue/Tabular-Selective-Attention.git
cd Tabular-Selective-Attention
pip install -e .
```

Inference on CUDA uses a fused Triton kernel for the suppression bias when `triton` is installed. Without it, TSA falls back to plain PyTorch.

## Usage

### Inference with a TSA checkpoint

TSA checkpoints load through the standard scikit-learn interface of TabICL:

```python
from tabicl import TabICLClassifier

clf = TabICLClassifier(
    model_path="path/to/tsa_checkpoint.ckpt",  # a TSA-pretrained TabICLv2 checkpoint
    allow_auto_download=False,
    # icl_chunk_size=1024,  # optional: lower it if very large training sets run out of GPU memory
)
clf.fit(X_train, y_train)   # stores the training set as context
proba = clf.predict_proba(X_test)
```

### Row dropping (experimental)

At inference, TSA's suppression scores can be used to evict the most suppressed training rows after each TSA block, so later blocks run on a smaller context:

```python
clf.fit(X_train, y_train)
clf.model_.icl_predictor.tf_icl.drop_pct = 0.25   # fraction of positively-scored rows dropped per block
proba = clf.predict_proba(X_test)

# (block index, original indices of dropped training rows) for the last forward pass
print(clf.model_.icl_predictor.tf_icl.eviction_log)
```

Row dropping only takes effect without the KV cache (`kv_cache=False`, the default). As the paper shows, it pays off mainly on larger tables.

### Pre-training

TSA is selected through the ICL attention-modulation flags. The three-stage TabICLv2 curriculum with TSA is in [scripts/](scripts/) (`train_tabiclv2_clf_stage{1,2,3}.sh`). It sets these attention flags:

```bash
--col_ssmax False \
--icl_ssmax True \
--ssmax_type selective-attention \
--icl_chunk_size 2048
```

TSA is applied only in the ICL predictor. The column embedder uses plain attention, because it has no train/test split. The other values of `--ssmax_type` (`ssmax`, `qassmax-mlp-elementwise`, …) reproduce the baselines.

### Code pointers

- [src/tabicl/_model/ssmax.py](src/tabicl/_model/ssmax.py): `SelectiveMask`, the TSA module (per-head bilinear weights and the suppression scores used for row dropping).
- [src/tabicl/_model/attention.py](src/tabicl/_model/attention.py): `selective_attention`, which applies the bias to test-row queries only, in chunks.
- [src/tabicl/_model/selective_bias.py](src/tabicl/_model/selective_bias.py): fused Triton kernel for `-ReLU(Q W Kᵀ / √d)`.
- [src/tabicl/_model/encoders.py](src/tabicl/_model/encoders.py): inference-time progressive row dropping.
- [tests/test_selective_attention.py](tests/test_selective_attention.py): tests.

## Citation

Coming soon (arXiv).

## Acknowledgements

This code is built on [TabICL / TabICLv2](https://github.com/soda-inria/tabicl) by the Soda team at Inria, released under the BSD 3-Clause License (see [LICENSE](LICENSE)).
