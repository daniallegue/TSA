# Tabular Selective Attention (TSA)

Official implementation of **Tabular Selective Attention (TSA)**, a drop-in attention mechanism for in-context learning (ICL) in tabular foundation models (TFMs). This repository builds TSA on top of [TabICLv2](https://github.com/soda-inria/tabicl).

<p align="center">
  <img src="docs/figures/tsa/tsa_overview.png" width="900" alt="TSA overview">
</p>

> **Left:** Training rows attend to each other, and test rows attend only to training rows. TSA lets a test row suppress individual uninformative training rows (dashed). **Right:** Temperature scaling suppresses the uninformative row but also distorts the relative weights of the informative ones. TSA suppresses only the uninformative row.

## How TSA works

TSA is not tied to TabICLv2. It is a change to one attention operation that most tabular foundation models share, so it can be added to any of them. This section explains the mechanism without reference to a specific model. [TSA in this repository](#tsa-in-this-repository-tabiclv2) then shows where each step lives in TabICLv2.

### The problem: attention fading

TFMs such as TabPFN, TabICL and TabDPT make predictions by in-context learning over rows. The labelled training rows are the context. Each test row is a query that attends over the training rows, and its prediction is a weighted mix of what it reads from them.

Usually only a few training rows are useful for a given test row. Softmax still gives every row some weight, and that weight adds up as the table grows. With enough rows, the uninformative tail takes most of the attention and the useful rows are drowned out (*attention fading*). TFMs therefore need some form of **context curation** to scale to large tables. Existing approaches have drawbacks:

- **Sharpening attention with a temperature** (SSMax, QASSMax) multiplies all logits of a query by one scalar. We prove that this is a fundamental trade-off. A scalar that does not depend on the key cannot suppress the uninformative tail without also changing the relative weights of the informative rows and taking mass away from the weakly informative ones.
- **Shrinking the context with nearest-neighbour retrieval** needs a separate forward pass for each test row. It also chooses rows by feature *similarity*, which is only a proxy for what the model would actually attend to.

### The fix: a learned, key-dependent suppression bias

TSA gives every head a small learned matrix $W^{(h)} \in \mathbb{R}^{d_k \times d_k}$. From it, each head computes a non-negative suppression score for every (test row, training row) pair and subtracts it from the attention logits before the softmax:

$$
F^{(h)} = \mathrm{ReLU}\left(\frac{Q_{\text{test}} W^{(h)} K_{\text{train}}^\top}{\sqrt{d_k}}\right), \qquad
\mathrm{TSA}_h(Q, K, V) = \mathrm{softmax}\left(\frac{Q_{\text{test}} K_{\text{train}}^\top}{\sqrt{d_k}} - F^{(h)}\right) V_{\text{train}}
$$

The design has these properties:

- **It suppresses individual rows, not the whole distribution.** The score depends on the key, so the model can push down one training row and leave the others alone. Rows with a score of zero keep exactly the relative weights they would have under plain attention. This is what temperature scaling cannot do.
- **It only removes weight.** The ReLU keeps the bias at zero or below, so TSA can mute rows but never boost them. A model that does not need suppression learns $F = 0$ and falls back to plain attention.
- **It only touches test-row queries.** Training rows attending to other training rows use plain attention. Only the test-to-train attention, where the model chooses which rows to read from, gets the bias.
- **It is cheap.** Each head adds one $d_k \times d_k$ matrix, about 0.39M parameters in total for TabICLv2. The bias has the same shape as the attention matrix, so on large contexts it is computed in chunks of test rows.
- **The scores can be used to prune the context.** Because the scores are non-negative, averaging them over test rows and heads ranks training rows by how much the model wants to ignore them. At inference you can drop the most-suppressed rows after a layer, so later layers run on a smaller context, in the same forward pass and without a separate retrieval step.

### Adding TSA to your own model

The requirement is that the model has attention layers in which test rows attend over training rows. That holds for TabPFN-style, TabICL-style and TabDPT-style models. Layers without a train/test split over rows, such as attention across columns or features, are left unchanged.

Here is a minimal PyTorch version, independent of this codebase:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class TSABias(nn.Module):
    """Per-head suppression bias -ReLU(Q_test W_h K_train^T / sqrt(d))."""

    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_heads, head_dim, head_dim) * head_dim**-0.5)

    def forward(self, q_test, k_train):
        # q_test: (B, H, n_test, d), k_train: (B, H, n_train, d) -> (B, H, n_test, n_train)
        scale = q_test.size(-1) ** -0.5
        return -F.relu((q_test @ self.weight) @ k_train.transpose(-2, -1) * scale)


def icl_attention_with_tsa(q, k, v, n_train: int, tsa: TSABias):
    """q, k, v: (B, H, N, d). The first n_train positions are training rows, the rest are test rows."""
    k_tr, v_tr = k[..., :n_train, :], v[..., :n_train, :]

    # Training rows: plain attention over the training rows.
    out_train = F.scaled_dot_product_attention(q[..., :n_train, :], k_tr, v_tr)

    # Test rows: attention over the training rows, with the TSA bias added to the logits.
    q_te = q[..., n_train:, :]
    out_test = F.scaled_dot_product_attention(q_te, k_tr, v_tr, attn_mask=tsa(q_te, k_tr))

    return torch.cat([out_train, out_test], dim=-2)
```

To use it in an existing model:

1. **Find the attention layers that run over rows.** In each one, create a `TSABias(num_heads, head_dim)` next to the Q/K/V projections.
2. **Split the queries into training and test rows** after the Q/K/V projection (and after RoPE or any other positional transform, if the model has one). Run plain attention for the training-row queries and biased attention for the test-row queries, as above. If your model already separates the two, as most TFMs do, add the bias to the test-row branch only.
3. **Keep any existing masks.** If the model already uses an additive attention mask, add it to the TSA bias. If test rows in your model can also attend to themselves or to other test rows, apply the bias only to the columns for training-row keys.
4. **Train $W^{(h)}$.** TSA adds new parameters, which you can train in either of two ways:
   - **Pre-train from scratch with TSA.** This is how the TabICLv2 results below were produced.
   - **Fine-tune only the mask on an existing checkpoint.** Load the pre-trained weights, add the TSA modules, freeze every other parameter and train just $W^{(h)}$ for a few steps. The backbone is unchanged, so this is a cheap way to add TSA to a model you already have:

     ```python
     model.requires_grad_(False)          # freeze the pre-trained backbone
     for m in model.modules():
         if isinstance(m, TSABias):
             m.weight.requires_grad_(True)    # train only W^(h)
     optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
     ```

     Keep the small random initialisation of $W^{(h)}$ rather than setting it to zero. At $W = 0$ the ReLU input is exactly zero, so no gradient reaches $W$ and it never learns.
5. **Bound memory on large contexts.** The bias is an `(n_test, n_train)` tensor per head. Process test rows in chunks, and during training use gradient checkpointing on each chunk.
6. **Optional: row pruning at inference.** Average `-bias` over heads and test rows to get one score per training row. Between layers, remove the top fraction of rows with a positive score from the training context.

## TSA in this repository (TabICLv2)

This repository implements the steps above in TabICLv2:

| Step | Where |
|------|-------|
| Per-head bias module ($W^{(h)}$, `compute_bias`, suppression scores) | `SelectiveMask` in [src/tabicl/_model/ssmax.py](src/tabicl/_model/ssmax.py) |
| Plain attention for training rows, chunked biased attention for test rows, checkpointing during training | `selective_attention` in [src/tabicl/_model/attention.py](src/tabicl/_model/attention.py) |
| Fused Triton kernel for `-ReLU(Q W Kᵀ / √d)` (CUDA inference only) | [src/tabicl/_model/selective_bias.py](src/tabicl/_model/selective_bias.py) |
| Inference-time row pruning between blocks | `Encoder.forward` / `_drop_rows` in [src/tabicl/_model/encoders.py](src/tabicl/_model/encoders.py) |
| Tests | [tests/test_selective_attention.py](tests/test_selective_attention.py) |

TSA is applied only in the ICL predictor, where test rows attend to training rows. The column embedder and row interaction use plain attention, because they have no train/test split over rows.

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

`--icl_ssmax True` turns TSA on in the ICL predictor only (see [TSA in this repository](#tsa-in-this-repository-tabiclv2)). The other values of `--ssmax_type` (`ssmax`, `qassmax-mlp-elementwise`, …) reproduce the baselines.

## Citation

Coming soon (arXiv).

## Acknowledgements

This code is built on [TabICL / TabICLv2](https://github.com/soda-inria/tabicl) by the Soda team at Inria, released under the BSD 3-Clause License (see [LICENSE](LICENSE)).
