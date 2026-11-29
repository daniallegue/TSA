import pytest
import torch
import torch.nn.functional as F

from tabicl._model.attention import selective_attention
from tabicl._model.encoders import Encoder
from tabicl._model.kv_cache import KVCache
from tabicl._model.ssmax import SelectiveMask
from tabicl._model.tabicl import TabICL
from tabicl._model.selective_bias import HAS_TRITON, selective_bilinear_bias

NH, HD = 4, 16


def _qkv(batch=2, tgt=24, src=10, device="cpu", dtype=torch.float32):
    """Random (q, k, v) in the model's layout: contiguous (B, L, H, hd) transposed to (B, H, L, hd)."""
    g = torch.Generator().manual_seed(0)

    def make(length):
        return torch.randn(batch, length, NH, HD, generator=g).to(device, dtype).transpose(1, 2)

    return make(tgt), make(src), make(src)


def _reference(q, k, v, mask, train_size):
    """Unchunked selective attention: train-row queries unbiased, the rest biased."""
    bias = mask.compute_bias(q, k)
    bias[..., :train_size, :] = 0
    return F.scaled_dot_product_attention(q, k, v, bias)


@pytest.mark.parametrize("chunk_size", [0, 5, 64])
def test_selective_attention_matches_reference(chunk_size):
    torch.manual_seed(0)
    mask = SelectiveMask(NH, HD, chunk_size=chunk_size)
    q, k, v = _qkv()
    out = selective_attention(q, k, v, mask, train_size=10)
    torch.testing.assert_close(out, _reference(q, k, v, mask, 10))


def test_selective_attention_train_rows_unbiased():
    mask = SelectiveMask(NH, HD)
    q, k, v = _qkv()
    out = selective_attention(q, k, v, mask, train_size=10)
    torch.testing.assert_close(out[..., :10, :], F.scaled_dot_product_attention(q[..., :10, :], k, v))


def test_selective_attention_gradients_with_checkpointing():
    torch.manual_seed(0)
    mask = SelectiveMask(NH, HD, chunk_size=4)
    q, k, v = (t.detach().requires_grad_() for t in _qkv())
    selective_attention(q, k, v, mask, training=True, train_size=10).square().sum().backward()
    grad_chunked = mask.weight.grad.clone()

    mask.weight.grad = None
    _reference(q, k, v, mask, 10).square().sum().backward()
    torch.testing.assert_close(grad_chunked, mask.weight.grad)


def _encoder():
    torch.manual_seed(0)
    enc = Encoder(num_blocks=2, d_model=NH * HD, nhead=NH, dim_feedforward=32, ssmax="selective-attention", zero_init=False)
    return enc.eval()


@torch.no_grad()
def test_kv_cache_matches_full_forward():
    enc = _encoder()
    src = torch.randn(2, 30, NH * HD)
    full = enc(src, train_size=20)

    cache = KVCache()
    enc.forward_with_cache(src[:, :20], cache, train_size=20, store_cache=True)
    test_out = enc.forward_with_cache(src[:, 20:], cache, use_cache=True, store_cache=False)
    torch.testing.assert_close(test_out, full[:, 20:])


@torch.no_grad()
def test_row_dropping():
    enc = _encoder()
    src = torch.randn(1, 30, NH * HD)

    enc(src, train_size=20)
    assert enc.eviction_log == []
    assert all(b.attn.ssmax_layer.last_suppression is None for b in enc.blocks)

    enc.drop_pct = 0.5
    out = enc(src, train_size=20)
    assert out.shape == src.shape
    assert enc.eviction_log, "expected some rows to be dropped"
    dropped = [j for _, rows in enc.eviction_log for j in rows]
    assert len(dropped) == len(set(dropped)) and all(0 <= j < 20 for j in dropped)


def test_from_config_ignores_removed_keys():
    model = TabICL.from_config(
        {"icl_ssmax": "selective-attention", "icl_accumulator": "min", "icl_negate": True, "icl_num_blocks": 1},
        icl_chunk_size=7,
    )
    masks = [m for m in model.modules() if isinstance(m, SelectiveMask)]
    assert masks and all(m.chunk_size == 7 for m in masks)


@pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="requires CUDA and Triton")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(2, 37, 65), (1, 1, 300), (2, 128, 1000)])
def test_triton_bias_matches_eager(dtype, shape):
    batch, tgt, src = shape
    q, k, _ = _qkv(batch, tgt, src, device="cuda", dtype=dtype)
    weight = torch.randn(NH, HD, HD, device="cuda") * HD**-0.5

    out = selective_bilinear_bias(q, k, weight, HD**-0.5)
    ref = -F.relu((q.float() @ weight) @ k.float().transpose(-2, -1) * HD**-0.5)
    assert out.dtype == dtype and out.shape == (batch, NH, tgt, src)
    assert (out < 0).any()
    torch.testing.assert_close(out.float(), ref, atol=3e-2, rtol=3e-2)
