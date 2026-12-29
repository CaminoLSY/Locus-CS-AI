"""Fixed-state recurrent memory mechanisms under a shared two-layer wrapper.

State convention
----------------
Every mechanism keeps a matrix state ``S`` of shape ``(B, d, d)`` where rows index
the value dimension and columns index the key dimension.  A query key ``q`` is read
as ``o = S @ q`` (a matrix-vector product).  Consequently an outer product
``v.unsqueeze(-1) * k.unsqueeze(-2)`` stores the association ``k -> v``: on a zero
state with a unit key ``k`` it satisfies ``((v k^T) @ k) = v (k^T k) = v``.

The four canonical update rules are:

``linear_additive``
    ``S_t = S_{t-1} + beta_t (v_t k_t^T)``
``gla_decay``
    ``S_t = g_t S_{t-1} + v_t k_t^T``
``delta_rule``
    ``r_t = S_{t-1} k_t``; ``S_t = S_{t-1} + beta_t (v_t - r_t) k_t^T``
``gated_delta``
    ``S_decay = g_t S_{t-1}``; ``r_t = S_decay k_t``;
    ``S_t = S_decay + beta_t (v_t - r_t) k_t^T``

Expanding ``gated_delta`` gives ``S_t = g_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T``,
the Gated DeltaNet recurrence (Yang et al., 2025) written in the value-by-key state
convention with ``o = S q``.  Setting ``g_t = 1`` reduces it to ``delta_rule`` and
setting ``beta_t = 0`` reduces it to pure scalar decay ``g_t S_{t-1}``.

All mechanisms share an identical wrapper: ``n_layers`` residual blocks, each with
LayerNorm, linear projections ``W_q, W_k, W_v`` (no bias), two scalar gate heads
``w_g, w_b`` (so parameter counts match across mechanisms; each rule uses only the
gates intrinsic to its update), and no feed-forward MLP.  Keys are L2-normalized.
A final LayerNorm feeds a linear classifier ``d -> V_val``.

Implementation note: every update rule is an affine recurrence in the state,
``S_t = S_{t-1} A_t + B_t`` with ``S_0 = 0`` (for ``linear_additive`` and
``gla_decay``, ``A_t`` is a scalar multiple of the identity).  The wrapper evaluates
the same recurrence with a chunked associative prefix scan for speed on long
sequences; ``state_step`` is the canonical one-step primitive.  Unit tests verify
that the scan matches the sequential ``state_step`` loop in ``float64``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_KINDS = ("linear_additive", "gla_decay", "delta_rule", "gated_delta")


def _scalar_to_broadcast(
    value: torch.Tensor | float | int,
    batch: int,
    reference: torch.Tensor,
    name: str,
) -> torch.Tensor:
    """Convert a scalar or per-batch tensor to shape ``(B, 1, 1)``."""
    if isinstance(value, torch.Tensor):
        if value.device != reference.device:
            raise ValueError(f"{name} must be on the same device as the state")
        if value.numel() == 1:
            return value.reshape(1, 1, 1).to(dtype=reference.dtype)
        if value.numel() == batch:
            return value.reshape(batch, 1, 1).to(dtype=reference.dtype)
        raise ValueError(
            f"{name} must be a scalar or have batch size {batch}, got shape {tuple(value.shape)}"
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a float or a tensor, got {type(value).__name__}")
    return torch.as_tensor(float(value), dtype=reference.dtype, device=reference.device).reshape(1, 1, 1)


def _validate_state_inputs(S: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[int, int]:
    if S.ndim != 3 or S.shape[1] != S.shape[2]:
        raise ValueError(f"S must have shape (B, d, d), got {tuple(S.shape)}")
    batch, d, _ = S.shape
    if k.shape != (batch, d):
        raise ValueError(f"k must have shape ({batch}, {d}), got {tuple(k.shape)}")
    if v.shape != (batch, d):
        raise ValueError(f"v must have shape ({batch}, {d}), got {tuple(v.shape)}")
    if k.device != S.device or v.device != S.device:
        raise ValueError("S, k, and v must be on the same device")
    if k.dtype != S.dtype or v.dtype != S.dtype:
        raise ValueError("S, k, and v must share the same dtype")
    return batch, d


def state_step(
    kind: str,
    S: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor | float = 1.0,
    gate: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """Apply one state-update step for ``kind`` and return ``S_new``.

    Parameters
    ----------
    kind:
        One of ``linear_additive``, ``gla_decay``, ``delta_rule``, ``gated_delta``.
    S:
        Matrix state of shape ``(B, d, d)`` (row = value dim, col = key dim).
    k, v:
        Key and value batches of shape ``(B, d)``.  Keys are expected to be
        L2-normalized by the caller; the algebra is exact for unit keys.
    beta:
        Scalar or per-batch write strength (``(B,)``, ``(B, 1, 1)``, or float).
        Used by ``linear_additive``, ``delta_rule``, and ``gated_delta``.
    gate:
        Scalar or per-batch decay factor (``(B,)``, ``(B, 1, 1)``, or float).
        Used by ``gla_decay`` and ``gated_delta``.

    The function is pure and differentiable with respect to ``S, k, v, beta, gate``.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"Unknown state update kind: {kind!r}; expected one of {MODEL_KINDS}")
    batch, _ = _validate_state_inputs(S, k, v)
    b = _scalar_to_broadcast(beta, batch, S, "beta")
    g = _scalar_to_broadcast(gate, batch, S, "gate")

    k_col = k.unsqueeze(-2)  # (B, 1, d)
    v_row = v.unsqueeze(-1)  # (B, d, 1)

    if kind == "linear_additive":
        return S + (b * v_row) * k_col

    if kind == "gla_decay":
        return g * S + v_row * k_col

    if kind == "delta_rule":
        read = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)  # (B, d) = S @ k
        error = v - read
        return S + (b * error.unsqueeze(-1)) * k_col

    # gated_delta: decay, then delta correction measured against the decayed state.
    decayed = g * S
    read = torch.bmm(decayed, k.unsqueeze(-1)).squeeze(-1)
    error = v - read
    return decayed + (b * error.unsqueeze(-1)) * k_col


_SCALAR_SCAN_CHUNK = 27
_MATRIX_SCAN_CHUNK = 12


def _scalar_affine_scan(decay: torch.Tensor, write: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Inclusive prefix states of ``S_t = decay_t * S_{t-1} + write_t`` (``S_0 = 0``).

    ``decay`` has shape ``(B, T)`` and ``write`` has shape ``(B, T, d, d)``.  Uses a
    chunked Hillis-Steele scan over affine maps ``S -> a S + b``.
    """
    if decay.ndim != 2 or write.ndim != 4:
        raise ValueError("decay must have shape (B, T) and write must have shape (B, T, d, d)")
    batch, seq_len = decay.shape
    if write.shape[0] != batch or write.shape[1] != seq_len or write.shape[2] != write.shape[3]:
        raise ValueError("decay and write shapes are inconsistent")
    if seq_len < 1 or int(chunk_size) < 1:
        raise ValueError("seq_len and chunk_size must be >= 1")
    dim = write.shape[-1]
    state_prev = write.new_zeros(batch, dim, dim)
    chunks = []
    for start in range(0, seq_len, int(chunk_size)):
        a_s = decay[:, start : start + int(chunk_size)]
        b_s = write[:, start : start + int(chunk_size)]
        length = a_s.shape[1]
        offset = 1
        while offset < length:
            a_left, a_right = a_s[:, :-offset], a_s[:, offset:]
            b_left, b_right = b_s[:, :-offset], b_s[:, offset:]
            a_s = torch.cat([a_s[:, :offset], a_left * a_right], dim=1)
            b_s = torch.cat(
                [b_s[:, :offset], b_left * a_right.unsqueeze(-1).unsqueeze(-1) + b_right], dim=1
            )
            offset *= 2
        chunk_states = state_prev.unsqueeze(1) * a_s.unsqueeze(-1).unsqueeze(-1) + b_s
        chunks.append(chunk_states)
        state_prev = chunk_states[:, -1]
    return torch.cat(chunks, dim=1)


def _matrix_affine_scan(transition: torch.Tensor, write: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Inclusive prefix states of ``S_t = S_{t-1} @ transition_t + write_t`` (``S_0 = 0``).

    ``transition`` and ``write`` have shape ``(B, T, d, d)``.  Composition of two
    affine maps (earlier ``l`` then later ``r``) is
    ``(A_l, B_l) o (A_r, B_r) = (A_l A_r, B_l A_r + B_r)``; the chunked scan applies
    this associative product in ``O(log chunk)`` batched matrix multiplies.
    """
    if transition.ndim != 4 or write.ndim != 4:
        raise ValueError("transition and write must have shape (B, T, d, d)")
    if transition.shape != write.shape:
        raise ValueError("transition and write must have identical shapes")
    batch, seq_len, dim, _ = transition.shape
    if dim != write.shape[-1] or batch < 1 or seq_len < 1 or int(chunk_size) < 1:
        raise ValueError("invalid transition/write shapes or chunk_size")
    state_prev = write.new_zeros(batch, dim, dim)
    chunks = []
    for start in range(0, seq_len, int(chunk_size)):
        a_s = transition[:, start : start + int(chunk_size)]
        b_s = write[:, start : start + int(chunk_size)]
        length = a_s.shape[1]
        offset = 1
        while offset < length:
            a_left, a_right = a_s[:, :-offset], a_s[:, offset:]
            b_left, b_right = b_s[:, :-offset], b_s[:, offset:]
            span = length - offset
            a_prod = torch.bmm(
                a_left.reshape(batch * span, dim, dim), a_right.reshape(batch * span, dim, dim)
            ).reshape(batch, span, dim, dim)
            b_prod = torch.bmm(
                b_left.reshape(batch * span, dim, dim), a_right.reshape(batch * span, dim, dim)
            ).reshape(batch, span, dim, dim) + b_right
            a_s = torch.cat([a_s[:, :offset], a_prod], dim=1)
            b_s = torch.cat([b_s[:, :offset], b_prod], dim=1)
            offset *= 2
        prev_expanded = state_prev.unsqueeze(1).expand(-1, length, -1, -1)
        chunk_states = torch.bmm(
            prev_expanded.reshape(batch * length, dim, dim), a_s.reshape(batch * length, dim, dim)
        ).reshape(batch, length, dim, dim) + b_s
        chunks.append(chunk_states)
        state_prev = chunk_states[:, -1]
    return torch.cat(chunks, dim=1)


class MemoryBlock(nn.Module):
    """LayerNorm + key/query/value projections + scalar gates + one state recurrence."""

    def __init__(self, d: int, kind: str) -> None:
        super().__init__()
        if kind not in MODEL_KINDS:
            raise ValueError(f"Unknown state update kind: {kind!r}; expected one of {MODEL_KINDS}")
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        self.kind = kind
        self.d = d
        self.norm = nn.LayerNorm(d)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.w_g = nn.Linear(d, 1)
        self.w_b = nn.Linear(d, 1)
        # Start the decay gate near 0.95 so memories survive long enough to learn;
        # write gates start at sigmoid(0) = 0.5 and are adapted per token.
        nn.init.constant_(self.w_g.bias, 3.0)
        nn.init.constant_(self.w_b.bias, 0.0)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.ndim != 3 or h.shape[-1] != self.d:
            raise ValueError(f"Expected input of shape (B, T, {self.d}), got {tuple(h.shape)}")
        u = self.norm(h)
        q = self.w_q(u)
        k = F.normalize(self.w_k(u), dim=-1, eps=1e-8)
        v = self.w_v(u)
        gate = torch.sigmoid(self.w_g(u)).squeeze(-1)
        beta = torch.sigmoid(self.w_b(u)).squeeze(-1)

        batch, seq_len, dim = h.shape
        vk = v.unsqueeze(-1) * k.unsqueeze(-2)  # (B, T, d, d): v_t k_t^T
        if self.kind == "linear_additive":
            beta4 = beta.view(batch, seq_len, 1, 1)
            states = torch.cumsum(beta4 * vk, dim=1)
        elif self.kind == "gla_decay":
            states = _scalar_affine_scan(gate, vk, _SCALAR_SCAN_CHUNK)
        else:
            eye = torch.eye(dim, dtype=h.dtype, device=h.device)
            kk = k.unsqueeze(-1) * k.unsqueeze(-2)
            beta4 = beta.view(batch, seq_len, 1, 1)
            write = beta4 * vk
            if self.kind == "delta_rule":
                transition = eye - beta4 * kk
            else:  # gated_delta
                transition = gate.view(batch, seq_len, 1, 1) * (eye - beta4 * kk)
            states = _matrix_affine_scan(transition, write, _MATRIX_SCAN_CHUNK)
        reads = torch.bmm(
            states.reshape(batch * seq_len, dim, dim), q.reshape(batch * seq_len, dim, 1)
        ).reshape(batch, seq_len, dim)
        return h + reads


class MemoryModel(nn.Module):
    """Shared wrapper around a chosen state-update rule.

    Inputs are continuous token embeddings of shape ``(B, T, d)`` (fixed orthonormal
    key/value/role basis combinations in this study).  Each block applies
    ``h <- h + read`` where reads come from that block's matrix state; states start
    at zero for every sequence.  There is no MLP, so differences between mechanisms
    come only from the state-update rule.
    """

    def __init__(self, kind: str, d: int, n_values: int, n_layers: int = 2) -> None:
        super().__init__()
        if kind not in MODEL_KINDS:
            raise ValueError(f"Unknown state update kind: {kind!r}; expected one of {MODEL_KINDS}")
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if n_values < 2:
            raise ValueError(f"V_val (n_values) must be >= 2, got {n_values}")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        self.kind = kind
        self.d = d
        self.n_values = n_values
        self.n_layers = n_layers
        self.blocks = nn.ModuleList([MemoryBlock(d, kind) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_values)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.d:
            raise ValueError(f"Expected inputs of shape (B, T, {self.d}), got {tuple(inputs.shape)}")
        h = inputs
        for block in self.blocks:
            h = block(h)
        return self.head(self.final_norm(h))


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(kind: str, d: int, n_values: int, n_layers: int = 2) -> MemoryModel:
    """Factory used by tests and scripts."""
    return MemoryModel(kind=kind, d=d, n_values=n_values, n_layers=n_layers)
