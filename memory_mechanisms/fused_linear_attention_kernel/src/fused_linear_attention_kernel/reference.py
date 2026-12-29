"""Pure PyTorch reference for gated linear attention (GLA).

Recurrence for each batch/head pair, with ``DK`` key channels and ``DV`` value
channels::

    S_0 = 0                                    (DK, DV)
    S_t = diag(g_t) @ S_{t-1} + k_t v_t^T      g_t in (0, 1)^DK
    o_t = S_t^T q_t                            (DV,)

``q, k, g`` have shape ``(B, H, T, DK)`` and ``v`` has shape ``(B, H, T, DV)``.
The reference runs unchanged on CPU or CUDA and is used both as the numerical
oracle and as the CPU-only implementation.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch


def validate_gla_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    v: torch.Tensor,
    *,
    supported_dk_dv: Iterable[tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate dtype/shape/device and return contiguous float32 tensors.

    Non-contiguous inputs are accepted and made contiguous. Raises ``TypeError``
    for non-tensors and ``ValueError`` for any shape, dtype, device, or channel
    mismatch.
    """
    names = ("q", "k", "g", "v")
    tensors = (q, k, g, v)
    for name, tensor in zip(names, tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.ndim != 4:
            raise ValueError(f"{name} must be 4-D (B, H, T, D), got shape {tuple(tensor.shape)}")
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {tensor.dtype}")
    if not (q.shape == k.shape == g.shape):
        raise ValueError(
            "q, k, g must share shape (B, H, T, DK); "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, g={tuple(g.shape)}"
        )
    b, h, t, dk = q.shape
    if v.shape[:3] != (b, h, t):
        raise ValueError(
            f"v must have shape (B, H, T, DV) with (B, H, T)={(b, h, t)}, got {tuple(v.shape)}"
        )
    dv = v.shape[3]
    for name, tensor in zip(names, tensors):
        if tensor.device != q.device:
            raise ValueError(
                f"all inputs must be on the same device; {name} is on {tensor.device}, q is on {q.device}"
            )
    if supported_dk_dv is not None:
        supported = set(supported_dk_dv)
        if (dk, dv) not in supported:
            raise ValueError(f"unsupported (DK, DV)=({dk}, {dv}); supported: {sorted(supported)}")
    return q.contiguous(), k.contiguous(), g.contiguous(), v.contiguous()


def gla_loop(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Straightforward timestep loop without input validation (eager/compiled baseline)."""
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    if t == 0:
        return torch.zeros((b, h, 0, dv), dtype=q.dtype, device=q.device)
    state = torch.zeros((b, h, dk, dv), dtype=q.dtype, device=q.device)
    outputs = []
    for step in range(t):
        k_t = k[:, :, step, :].unsqueeze(-1)
        g_t = g[:, :, step, :].unsqueeze(-1)
        v_t = v[:, :, step, :].unsqueeze(-2)
        state = g_t * state + k_t * v_t
        q_t = q[:, :, step, :].unsqueeze(-2)
        outputs.append(torch.matmul(q_t, state).squeeze(-2))
    return torch.stack(outputs, dim=2)


def gla_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Validated PyTorch reference implementation of gated linear attention."""
    q, k, g, v = validate_gla_inputs(q, k, g, v)
    return gla_loop(q, k, g, v)


def make_gla_inputs(
    b: int,
    h: int,
    t: int,
    dk: int,
    dv: int,
    *,
    device: str | torch.device = "cpu",
    seed: int = 0,
    gate_shift: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic synthetic ``(q, k, g, v)`` inputs for tests and benchmarks.

    ``q`` and ``k`` are scaled by ``DK ** -0.5``, ``g = sigmoid(randn + gate_shift)``
    so decay lies in ``(0, 1)``, and ``v`` is standard normal. Values are drawn on
    CPU so the same seed yields identical tensors on every device.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    scale = 1.0 / math.sqrt(dk)
    q = torch.randn((b, h, t, dk), generator=gen) * scale
    k = torch.randn((b, h, t, dk), generator=gen) * scale
    g = torch.sigmoid(torch.randn((b, h, t, dk), generator=gen) + gate_shift)
    v = torch.randn((b, h, t, dv), generator=gen)
    q, k, g, v = (x.to(device=device, dtype=torch.float32).contiguous() for x in (q, k, g, v))
    return q, k, g, v
