from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .selective_bias import HAS_TRITON, selective_bilinear_bias


def _logn(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Compute :math:`\\log(n)` safely, avoiding fp16 overflow for large ``n``."""
    return torch.tensor(math.log(max(n, 1)), device=device, dtype=dtype)


class AttnModulation(nn.Module):
    """Base attention modulation: optional query rescaling and optional additive key bias."""

    def scale_query(self, q: Tensor, n: int) -> Tensor:
        """Rescale queries before SDPA; identity by default.

        Parameters
        ----------
        q : Tensor
            Projected queries of shape ``(bs, n_heads, seq_len, head_dim)``.
        n : int
            Source sequence length.

        Returns
        -------
        Tensor
            Queries of the same shape as ``q``.
        """
        return q

    def compute_bias(self, q: Tensor, k: Tensor) -> Optional[Tensor]:
        """Additive attention-logit bias; ``None`` by default.

        Parameters
        ----------
        q : Tensor
            Queries of shape ``(..., n_heads, tgt_len, head_dim)``.
        k : Tensor
            Keys of shape ``(..., n_heads, src_len, head_dim)``.

        Returns
        -------
        Optional[Tensor]
            Bias broadcastable to ``(..., n_heads, tgt_len, src_len)``, or ``None``.
        """
        return None


class SSMax(AttnModulation):
    """Scalable Softmax with learnable per-head scaling factors.

    Applies scaling to queries:
    :math:`q_{\\text{scaled}} = q \\cdot (s \\cdot \\log n)`,
    where :math:`s` is a learnable per-head parameter.

    Parameters
    ----------
    num_heads : int
        Number of attention heads.
    """

    def __init__(self, num_heads: int):
        super().__init__()
        self.scales = nn.Parameter(torch.ones(num_heads))

    def scale_query(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Apply SSMax scaling to queries.

        Parameters
        ----------
        q : torch.Tensor
            Query tensor after projection, shape ``(bs, n_heads, seq_len, head_dim)``.

        n : int
            Source sequence length.

        Returns
        -------
        torch.Tensor
            Scaled query tensor, same shape as ``q``.
        """
        logn = _logn(n, q.device, q.dtype)
        scales = self.scales.view(1, -1, 1, 1) * logn
        return q * scales


class SSMaxMLP(AttnModulation):
    """Scalable Softmax using an MLP to compute scaling factors.

    Applies scaling to queries:
    :math:`q_{\\text{scaled}} = q \\cdot \\text{mlp}(\\log n)`,
    where the MLP learns to map sequence length to scaling factors.

    Parameters
    ----------
    num_heads : int
        Number of attention heads.

    n_hidden : int, default=64
        Number of hidden units in the MLP.

    elementwise : bool, default=False
        If True, apply elementwise scaling per head dimension, allowing
        different scaling for each element in the head dimension.

    head_dim : int, optional
        Dimension of each attention head. Required if ``elementwise=True``.
    """

    def __init__(
        self,
        num_heads: int,
        n_hidden: int = 64,
        elementwise: bool = False,
        head_dim: int = None,
    ):
        super().__init__()
        self.elementwise = elementwise
        if elementwise:
            if head_dim is None:
                raise ValueError("head_dim must be provided when elementwise=True")
            out_dim = num_heads * head_dim
        else:
            out_dim = num_heads
        self.mlp = nn.Sequential(nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, out_dim))
        self.num_heads = num_heads

    def scale_query(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Apply SSMax scaling to queries.

        Parameters
        ----------
        q : torch.Tensor
            Query tensor after projection, shape ``(bs, n_heads, seq_len, head_dim)``.

        n : int
            Source sequence length.

        Returns
        -------
        torch.Tensor
            Scaled query tensor, same shape as ``q``.
        """
        logn = _logn(n, q.device, q.dtype).reshape(1, 1)
        scales = self.mlp(logn)
        if self.elementwise:
            # scales: (1, num_heads * head_dim) -> (1, num_heads, 1, head_dim)
            head_dim = q.shape[-1]
            scales = scales.view(1, self.num_heads, 1, head_dim)
        else:
            scales = scales.view(1, self.num_heads, 1, 1)
        return q * scales


class QASSMaxMLP(AttnModulation):
    """Query-Aware Scalable Softmax using MLPs to compute scaling factors.

    Applies scaling to queries:

    .. math::

        q_{\\text{scaled}} = q \\cdot \\text{base\\_mlp}(\\log n)
        \\cdot \\bigl(1 + \\tanh(\\text{query\\_mlp}(q))\\bigr)

    where the base MLP learns length-dependent scaling and the query MLP
    learns query-dependent modulation.

    Parameters
    ----------
    num_heads : int
        Number of attention heads.

    head_dim : int
        Dimension of each attention head.

    n_hidden : int, default=64
        Number of hidden units in the MLPs.

    elementwise : bool, default=False
        If True, apply elementwise scaling per head dimension, allowing
        different scaling for each element in the head dimension.
    """

    def __init__(self, num_heads: int, head_dim: int, n_hidden: int = 64, elementwise: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.elementwise = elementwise

        if elementwise:
            base_out_dim = num_heads * head_dim
            query_out_dim = head_dim
        else:
            base_out_dim = num_heads
            query_out_dim = 1

        self.base_mlp = nn.Sequential(nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, base_out_dim))
        self.query_mlp = nn.Sequential(nn.Linear(head_dim, n_hidden), nn.GELU(), nn.Linear(n_hidden, query_out_dim))

        # ensures initial modulation is zero
        nn.init.zeros_(self.query_mlp[-1].weight)
        nn.init.zeros_(self.query_mlp[-1].bias)

    def scale_query(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Apply QASSMax scaling to queries.

        Parameters
        ----------
        q : torch.Tensor
            Query tensor after projection, shape ``(bs, n_heads, seq_len, head_dim)``.

        n : int
            Source sequence length.

        Returns
        -------
        torch.Tensor
            Scaled query tensor, same shape as ``q``.
        """
        logn = _logn(n, q.device, q.dtype).reshape(1, 1)

        if self.elementwise:
            # base_scales: (1, num_heads * head_dim) -> (1, num_heads, 1, head_dim)
            base_scales = self.base_mlp(logn).view(1, self.num_heads, 1, self.head_dim)
            modulation = 1 + torch.tanh(self.query_mlp(q))  # (bs, n_heads, seq_len, head_dim)
        else:
            base_scales = self.base_mlp(logn).view(1, self.num_heads, 1, 1)
            modulation = 1 + torch.tanh(self.query_mlp(q))  # (bs, n_heads, seq_len, 1)

        scales = base_scales * modulation

        return q * scales

class QASSMaxMLP_Ablated(AttnModulation):
    """Query-Aware Scalable Softmax using MLPs to compute scaling factors.

    Applies scaling to queries:

    .. math::

        q_{\\text{scaled}} = q \\cdot \\text{base\\_mlp}(\\log n)

    where the base MLP learns length-dependent scaling and the query MLP
    learns query-dependent modulation.

    Parameters
    ----------
    num_heads : int
        Number of attention heads.

    head_dim : int
        Dimension of each attention head.

    n_hidden : int, default=64
        Number of hidden units in the MLPs.

    elementwise : bool, default=False
        If True, apply elementwise scaling per head dimension, allowing
        different scaling for each element in the head dimension.
    """

    def __init__(self, num_heads: int, head_dim: int, n_hidden: int = 64, elementwise: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.elementwise = elementwise

        if elementwise:
            base_out_dim = num_heads * head_dim
        else:
            base_out_dim = num_heads

        self.base_mlp = nn.Sequential(nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, base_out_dim))

    def scale_query(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Apply QASSMax scaling to queries.

        Parameters
        ----------
        q : torch.Tensor
            Query tensor after projection, shape ``(bs, n_heads, seq_len, head_dim)``.

        n : int
            Source sequence length.

        Returns
        -------
        torch.Tensor
            Scaled query tensor, same shape as ``q``.
        """
        logn = _logn(n, q.device, q.dtype).reshape(1, 1)

        if self.elementwise:
            # base_scales: (1, num_heads * head_dim) -> (1, num_heads, 1, head_dim)
            base_scales = self.base_mlp(logn).view(1, self.num_heads, 1, self.head_dim)
        else:
            base_scales = self.base_mlp(logn).view(1, self.num_heads, 1, 1)

        scales = base_scales

        return q * scales


class SelectiveMask(AttnModulation):
    """Learnable per-head suppression bias ``-relu(Q W_h K^T / sqrt(head_dim))`` for test-row queries.

    Parameters
    ----------
    num_heads : int
        Number of attention heads.
    head_dim : int
        Dimension of each attention head.
    chunk_size : int, default=2048
        Test queries per bias chunk in ``selective_attention``; ``0`` disables chunking.
    """

    def __init__(self, num_heads: int, head_dim: int, chunk_size: int = 2048):
        super().__init__()
        self.chunk_size = chunk_size
        self.weight = nn.Parameter(torch.empty(num_heads, head_dim, head_dim))
        nn.init.normal_(self.weight, mean=0.0, std=head_dim**-0.5)

        # Runtime state for inference-time progressive row dropping (see ``Encoder.forward``).
        self.record_suppression: bool = False
        self.last_suppression: Optional[Tensor] = None

    def compute_bias(self, q: Tensor, k: Tensor) -> Tensor:
        """Per-head suppression bias, using the fused Triton kernel when no gradient is needed.

        Parameters
        ----------
        q : Tensor
            Queries of shape ``(..., nh, tgt_len, hd)``.
        k : Tensor
            Keys of shape ``(..., nh, src_len, hd)``.

        Returns
        -------
        Tensor
            Non-positive bias of shape ``(..., nh, tgt_len, src_len)``.
        """
        scale = q.size(-1) ** -0.5
        if HAS_TRITON and q.is_cuda and not torch.is_grad_enabled():
            return selective_bilinear_bias(q, k, self.weight, scale)
        return -F.relu((q @ self.weight) @ k.transpose(-2, -1) * scale)

    @torch.no_grad()
    def compute_suppression(self, q: Tensor, k: Tensor) -> Tensor:
        """Mean suppression per key over all heads, batches and queries, computed in chunks.

        Parameters
        ----------
        q : Tensor
            Test-row queries of shape ``(..., nh, test_len, hd)``.
        k : Tensor
            Keys of shape ``(..., nh, src_len, hd)``.

        Returns
        -------
        Tensor
            Non-negative float32 scores of shape ``(src_len,)``.
        """
        n_queries = q.size(-2)
        step = self.chunk_size or n_queries
        total = None
        for start in range(0, n_queries, step):
            bias = self.compute_bias(q[..., start : start + step, :], k)
            part = -bias.sum(dim=tuple(range(bias.dim() - 1)), dtype=torch.float32)
            total = part if total is None else total + part
        return total / (q[..., 0, 0].numel() * n_queries)


def create_ssmax_layer(ssmax_type: str, num_heads: int, embed_dim: int, chunk_size: int = 2048):
    """Create the attention-modulation layer for ``ssmax_type``.

    Parameters
    ----------
    ssmax_type : str
        Modulation type, e.g. ``"none"``, ``"qassmax-mlp-elementwise"`` or ``"selective-attention"``.
    num_heads : int
        Number of attention heads.
    embed_dim : int
        Model dimension.
    chunk_size : int, default=2048
        Query chunk size; only used by ``"selective-attention"``.

    Returns
    -------
    Optional[AttnModulation]
        The layer, or ``None`` for ``"none"``.
    """

    if ssmax_type == "none":
        return None
    elif ssmax_type == "ssmax":
        return SSMax(num_heads)
    elif ssmax_type == "ssmax-mlp":
        return SSMaxMLP(num_heads)
    elif ssmax_type == "ssmax-mlp-elementwise":
        return SSMaxMLP(num_heads, head_dim=embed_dim // num_heads, elementwise=True)
    elif ssmax_type == "qassmax-mlp":
        return QASSMaxMLP(num_heads, embed_dim // num_heads)
    elif ssmax_type == "qassmax-mlp-ablated":
         return QASSMaxMLP_Ablated(num_heads, embed_dim // num_heads)
    elif ssmax_type == "qassmax-mlp-elementwise":
        return QASSMaxMLP(num_heads, embed_dim // num_heads, elementwise=True)
    elif ssmax_type == "qassmax-mlp-elementwise-ablated":
        return QASSMaxMLP_Ablated(num_heads, embed_dim // num_heads, elementwise=True)
    elif ssmax_type == "selective-attention":
        return SelectiveMask(num_heads, embed_dim // num_heads, chunk_size=chunk_size)
    else:
        raise ValueError(f"Unknown {ssmax_type=}")
