from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": 64, "BLOCK_S": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_T": 64, "BLOCK_S": 128}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_T": 128, "BLOCK_S": 64}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_T": 128, "BLOCK_S": 128}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_T": 64, "BLOCK_S": 256}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_T": 32, "BLOCK_S": 128}, num_warps=4, num_stages=2),
        ],
        key=["HD", "T_BUCKET", "S_BUCKET"],
    )
    @triton.jit
    def _selective_bias_kernel(
        q_ptr, k_ptr, w_ptr, out_ptr,
        sq_b, sq_h, sq_t, sq_d,
        sk_b, sk_h, sk_s, sk_d,
        sw_h, sw_d0, sw_d1,
        so_b, so_h, so_t, so_s,
        H, T, S, HD, scale,
        T_BUCKET, S_BUCKET,
        BLOCK_T: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_s = tl.program_id(2)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, BLOCK_D)
        d_ok = offs_d < HD

        q_ptrs = q_ptr + b * sq_b + h * sq_h + offs_t[:, None] * sq_t + offs_d[None, :] * sq_d
        q = tl.load(q_ptrs, mask=(offs_t[:, None] < T) & d_ok[None, :], other=0.0)

        w_ptrs = w_ptr + h * sw_h + offs_d[:, None] * sw_d0 + offs_d[None, :] * sw_d1
        w = tl.load(w_ptrs, mask=d_ok[:, None] & d_ok[None, :], other=0.0)

        # (q @ W_h) stays in registers; cast back so the second dot matches eager precision.
        qw = tl.dot(q, w).to(q.dtype)

        k_ptrs = k_ptr + b * sk_b + h * sk_h + offs_d[:, None] * sk_d + offs_s[None, :] * sk_s
        k_t = tl.load(k_ptrs, mask=d_ok[:, None] & (offs_s[None, :] < S), other=0.0)

        bias = -tl.maximum(tl.dot(qw, k_t) * scale, 0.0)

        o_ptrs = out_ptr + b * so_b + h * so_h + offs_t[:, None] * so_t + offs_s[None, :] * so_s
        o_mask = (offs_t[:, None] < T) & (offs_s[None, :] < S)
        tl.store(o_ptrs, bias.to(out_ptr.dtype.element_ty), mask=o_mask)


def _bucket(n: int) -> int:
    """Power-of-two bucket of ``n`` used as an autotune key, so new sequence lengths reuse tuned configs."""
    return min(triton.next_power_of_2(n), 1 << 16)


def selective_bilinear_bias(q: Tensor, k: Tensor, weight: Tensor, scale: float) -> Tensor:
    """Fused forward-only ``-relu(scale * (q @ weight) @ k^T)`` on CUDA.

    Parameters
    ----------
    q : Tensor
        Queries of shape ``(..., H, T, hd)``; any strides.
    k : Tensor
        Keys of shape ``(..., H, S, hd)``; any strides.
    weight : Tensor
        Per-head bilinear weights of shape ``(H, hd, hd)``.
    scale : float
        Multiplier applied to the bilinear scores.

    Returns
    -------
    Tensor
        Bias of shape ``(..., H, T, S)`` in ``q.dtype``.
    """
    *outer, H, T, hd = q.shape
    S = k.shape[-2]
    assert q.is_cuda and HAS_TRITON, "selective_bilinear_bias requires CUDA and Triton"
    assert k.shape[:-2] == q.shape[:-2] and k.shape[-1] == hd, f"q {tuple(q.shape)} / k {tuple(k.shape)} mismatch"
    assert weight.shape == (H, hd, hd), f"weight should be ({H}, {hd}, {hd}), got {tuple(weight.shape)}"

    q4 = q.reshape(-1, H, T, hd)
    k4 = k.reshape(-1, H, S, hd).to(q.dtype)
    w = weight.to(q.dtype)
    B = q4.shape[0]
    out = torch.empty((B, H, T, S), device=q.device, dtype=q.dtype)

    grid = lambda meta: (B * H, triton.cdiv(T, meta["BLOCK_T"]), triton.cdiv(S, meta["BLOCK_S"]))  # noqa: E731
    _selective_bias_kernel[grid](
        q4, k4, w, out,
        *q4.stride(), *k4.stride(), *w.stride(), *out.stride(),
        H, T, S, hd, float(scale),
        _bucket(T), _bucket(S),
        BLOCK_D=max(16, triton.next_power_of_2(hd)),
    )
    return out.view(*outer, H, T, S)
