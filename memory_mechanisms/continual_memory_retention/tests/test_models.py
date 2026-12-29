from __future__ import annotations

import pytest
import torch
from continual_memory_retention.models import (
    MODEL_KINDS,
    MemoryModel,
    _matrix_affine_scan,
    _scalar_affine_scan,
    build_model,
    count_parameters,
    state_step,
)


def _sequential_wrapper_forward(model: MemoryModel, x: torch.Tensor) -> torch.Tensor:
    """Reference forward using the canonical one-step primitive inside every block."""
    batch, seq_len, dim = x.shape
    h = x
    for block in model.blocks:
        u = block.norm(h)
        q = block.w_q(u)
        k = torch.nn.functional.normalize(block.w_k(u), dim=-1, eps=1e-8)
        v = block.w_v(u)
        gate = torch.sigmoid(block.w_g(u)).squeeze(-1)
        beta = torch.sigmoid(block.w_b(u)).squeeze(-1)
        state = h.new_zeros(batch, dim, dim)
        ones = h.new_ones(batch)
        use_gate = block.kind in ("gla_decay", "gated_delta")
        use_beta = block.kind in ("linear_additive", "delta_rule", "gated_delta")
        reads = []
        for t in range(seq_len):
            state = state_step(
                block.kind,
                state,
                k[:, t],
                v[:, t],
                beta=beta[:, t] if use_beta else ones,
                gate=gate[:, t] if use_gate else ones,
            )
            reads.append(torch.bmm(state, q[:, t].unsqueeze(-1)).squeeze(-1))
        h = h + torch.stack(reads, dim=1)
    return model.head(model.final_norm(h))


def _random_inputs(batch: int = 3, d: int = 5, seed: int = 0) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    S = torch.randn(batch, d, d, generator=generator, dtype=torch.float64)
    k = torch.randn(batch, d, generator=generator, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn(batch, d, generator=generator, dtype=torch.float64)
    return S, k, v


def test_linear_additive_exact_formula_and_beta() -> None:
    S, k, v = _random_inputs()
    beta = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float64)
    out = state_step("linear_additive", S, k, v, beta=beta)
    expected = S + beta.view(-1, 1, 1) * v.unsqueeze(-1) * k.unsqueeze(-2)
    assert torch.allclose(out, expected, atol=1e-12, rtol=0)
    default = state_step("linear_additive", S, k, v)
    assert torch.allclose(default, S + v.unsqueeze(-1) * k.unsqueeze(-2), atol=1e-12, rtol=0)
    zero = torch.zeros_like(S)
    fresh = state_step("linear_additive", zero, k, v)
    retrieved = torch.bmm(fresh, k.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(retrieved, v, atol=1e-12, rtol=0)


def test_gla_decay_exact_formula() -> None:
    S, k, v = _random_inputs(seed=1)
    gate = torch.tensor([0.2, 0.7, 0.95], dtype=torch.float64)
    out = state_step("gla_decay", S, k, v, gate=gate)
    expected = gate.view(-1, 1, 1) * S + v.unsqueeze(-1) * k.unsqueeze(-2)
    assert torch.allclose(out, expected, atol=1e-12, rtol=0)
    # beta is accepted uniformly but does not enter the GLA update.
    out_beta = state_step("gla_decay", S, k, v, beta=torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64), gate=gate)
    assert torch.allclose(out_beta, expected, atol=1e-12, rtol=0)


def test_delta_rule_exact_identity_and_one_step_write() -> None:
    S, k, v = _random_inputs(seed=2)
    beta = torch.tensor([0.3, 0.7, 1.0], dtype=torch.float64)
    out = state_step("delta_rule", S, k, v, beta=beta)
    read = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
    expected = S + beta.view(-1, 1, 1) * (v - read).unsqueeze(-1) * k.unsqueeze(-2)
    assert torch.allclose(out, expected, atol=1e-12, rtol=0)

    eye = torch.eye(5, dtype=torch.float64).expand(3, 5, 5)
    kk = k.unsqueeze(-1) * k.unsqueeze(-2)
    outer = v.unsqueeze(-1) * k.unsqueeze(-2)
    matrix_form = torch.bmm(S, eye - kk) + outer  # beta = 1 for the first batch item below
    first = state_step("delta_rule", S[:1], k[:1], v[:1], beta=1.0)
    assert torch.allclose(first, matrix_form[:1], atol=1e-12, rtol=0)

    zero = torch.zeros_like(S)
    fresh = state_step("delta_rule", zero, k, v, beta=1.0)
    retrieved = torch.bmm(fresh, k.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(retrieved, v, atol=1e-12, rtol=0)
    half = state_step("delta_rule", zero, k, v, beta=0.5)
    half_retrieved = torch.bmm(half, k.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(half_retrieved, 0.5 * v, atol=1e-12, rtol=0)


def test_orthogonal_non_interference_theorem() -> None:
    generator = torch.Generator().manual_seed(3)
    batch, d = 2, 6
    q, _ = torch.linalg.qr(torch.randn(batch, d, 2, generator=generator, dtype=torch.float64))
    k_old = q[:, :, 0]
    k_new = q[:, :, 1]
    assert torch.allclose(k_old.norm(dim=-1), torch.ones(batch, dtype=torch.float64), atol=1e-12)
    assert torch.allclose((k_old * k_new).sum(dim=-1), torch.zeros(batch, dtype=torch.float64), atol=1e-12)
    S = torch.randn(batch, d, d, generator=generator, dtype=torch.float64)
    v_new = torch.randn(batch, d, generator=generator, dtype=torch.float64)
    read_old = torch.bmm(S, k_old.unsqueeze(-1)).squeeze(-1)

    delta_out = state_step("delta_rule", S, k_new, v_new, beta=1.0)
    linear_out = state_step("linear_additive", S, k_new, v_new, beta=1.0)
    gla_out = state_step("gla_decay", S, k_new, v_new, gate=0.5)
    gated_delta_out = state_step("gated_delta", S, k_new, v_new, beta=1.0, gate=0.5)

    assert torch.allclose(torch.bmm(delta_out, k_old.unsqueeze(-1)).squeeze(-1), read_old, atol=1e-12, rtol=0)
    assert torch.allclose(torch.bmm(linear_out, k_old.unsqueeze(-1)).squeeze(-1), read_old, atol=1e-12, rtol=0)
    assert torch.allclose(
        torch.bmm(gla_out, k_old.unsqueeze(-1)).squeeze(-1), 0.5 * read_old, atol=1e-12, rtol=0
    )
    assert torch.allclose(
        torch.bmm(gated_delta_out, k_old.unsqueeze(-1)).squeeze(-1), 0.5 * read_old, atol=1e-12, rtol=0
    )


def test_gated_delta_exact_formula_and_limits() -> None:
    S, k, v = _random_inputs(seed=4)
    beta = torch.tensor([0.2, 0.6, 1.0], dtype=torch.float64)
    gate = torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)
    out = state_step("gated_delta", S, k, v, beta=beta, gate=gate)
    decayed = gate.view(-1, 1, 1) * S
    read = torch.bmm(decayed, k.unsqueeze(-1)).squeeze(-1)
    expected = decayed + beta.view(-1, 1, 1) * (v - read).unsqueeze(-1) * k.unsqueeze(-2)
    assert torch.allclose(out, expected, atol=1e-12, rtol=0)

    eye = torch.eye(5, dtype=torch.float64).expand(3, 5, 5)
    kk = k.unsqueeze(-1) * k.unsqueeze(-2)
    expanded = gate.view(-1, 1, 1) * torch.bmm(S, eye - beta.view(-1, 1, 1) * kk) + (
        beta.view(-1, 1, 1) * v.unsqueeze(-1) * k.unsqueeze(-2)
    )
    assert torch.allclose(out, expanded, atol=1e-12, rtol=0)

    ones = torch.ones(3, dtype=torch.float64)
    delta_only = state_step("delta_rule", S, k, v, beta=beta)
    gated_with_g1 = state_step("gated_delta", S, k, v, beta=beta, gate=ones)
    assert torch.allclose(gated_with_g1, delta_only, atol=1e-12, rtol=0)
    zero_beta = state_step("gated_delta", S, k, v, beta=0.0, gate=gate)
    assert torch.allclose(zero_beta, gate.view(-1, 1, 1) * S, atol=1e-12, rtol=0)


def test_chunked_affine_scans_match_sequential_prefix() -> None:
    torch.manual_seed(10)
    batch, seq_len, dim = 2, 7, 4
    decay = torch.rand(batch, seq_len, dtype=torch.float64)
    write = torch.randn(batch, seq_len, dim, dim, dtype=torch.float64)
    state = torch.zeros(batch, dim, dim, dtype=torch.float64)
    reference = []
    for t in range(seq_len):
        state = decay[:, t].view(batch, 1, 1) * state + write[:, t]
        reference.append(state)
    reference_tensor = torch.stack(reference, dim=1)
    for chunk in (1, 3, 5, 10):
        result = _scalar_affine_scan(decay, write, chunk)
        assert torch.allclose(result, reference_tensor, atol=1e-12, rtol=0)

    generator = torch.Generator().manual_seed(11)
    transition = torch.eye(dim, dtype=torch.float64).expand(batch, seq_len, dim, dim) + 0.1 * torch.randn(
        batch, seq_len, dim, dim, generator=generator, dtype=torch.float64
    )
    state = torch.zeros(batch, dim, dim, dtype=torch.float64)
    reference = []
    for t in range(seq_len):
        state = torch.bmm(state, transition[:, t]) + write[:, t]
        reference.append(state)
    reference_tensor = torch.stack(reference, dim=1)
    for chunk in (1, 3, 5, 10):
        result = _matrix_affine_scan(transition, write, chunk)
        assert torch.allclose(result, reference_tensor, atol=1e-11, rtol=0)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_wrapper_matches_sequential_state_step_reference(kind: str) -> None:
    torch.manual_seed(12)
    model = MemoryModel(kind, d=8, n_values=5, n_layers=2).double()
    x = torch.randn(2, 7, 8, dtype=torch.float64, requires_grad=True)
    scan_out = model(x)
    reference = _sequential_wrapper_forward(model, x)
    assert torch.allclose(scan_out, reference, atol=1e-9, rtol=1e-9)
    (grad_scan,) = torch.autograd.grad(scan_out.square().sum(), x, retain_graph=True)
    (grad_ref,) = torch.autograd.grad(reference.square().sum(), x)
    assert torch.allclose(grad_scan, grad_ref, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_state_step_gradcheck(kind: str) -> None:
    torch.manual_seed(5)
    batch, d = 2, 5
    S = torch.randn(batch, d, d, dtype=torch.float64, requires_grad=True)
    k = torch.randn(batch, d, dtype=torch.float64, requires_grad=True)
    v = torch.randn(batch, d, dtype=torch.float64, requires_grad=True)
    beta = torch.rand(batch, dtype=torch.float64, requires_grad=True)
    gate = torch.rand(batch, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda s, kk, vv, bb, gg: state_step(kind, s, kk, vv, beta=bb, gate=gg),
        (S, k, v, beta, gate),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_memory_model_wrapper_gradcheck(kind: str) -> None:
    torch.manual_seed(6)
    model = MemoryModel(kind, d=5, n_values=3, n_layers=1).double()
    x = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda inp: model(inp), (x,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_memory_model_shapes_parameter_counts_and_backward() -> None:
    d, n_layers = 16, 2
    expected_small = n_layers * (2 * d + 3 * d * d + 2 * (d + 1)) + 2 * d + d * 5 + 5
    counts = {}
    for kind in MODEL_KINDS:
        model = build_model(kind, d=d, n_values=5, n_layers=n_layers)
        counts[kind] = count_parameters(model)
        assert counts[kind] == expected_small
        x = torch.randn(4, 7, d)
        logits = model(x)
        assert logits.shape == (4, 7, 5)
        loss = logits[:, -1].logsumexp(dim=-1).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(float(g.abs().sum()) > 0 for g in grads)
    assert len(set(counts.values())) == 1
    assert count_parameters(MemoryModel("delta_rule", d=64, n_values=16, n_layers=2)) == 26260
    assert count_parameters(MemoryModel("gated_delta", d=64, n_values=8, n_layers=2)) == 25740


def test_memory_model_determinism_and_invalid_inputs() -> None:
    x = torch.randn(2, 5, 12)
    torch.manual_seed(11)
    first = MemoryModel("gated_delta", d=12, n_values=4, n_layers=2)
    torch.manual_seed(11)
    second = MemoryModel("gated_delta", d=12, n_values=4, n_layers=2)
    out_first = first(x)
    out_second = second(x)
    assert torch.equal(out_first, out_second)
    assert torch.equal(out_first, first(x))

    with pytest.raises(ValueError):
        MemoryModel("unknown_rule", d=12, n_values=4, n_layers=2)
    with pytest.raises(ValueError):
        MemoryModel("delta_rule", d=0, n_values=4, n_layers=2)
    with pytest.raises(ValueError):
        MemoryModel("delta_rule", d=12, n_values=1, n_layers=2)
    with pytest.raises(ValueError):
        MemoryModel("delta_rule", d=12, n_values=4, n_layers=0)
    with pytest.raises(ValueError):
        first(torch.randn(2, 5, 11))

    S, k, v = _random_inputs(batch=2, d=5, seed=7)
    with pytest.raises(ValueError):
        state_step("bogus", S, k, v)
    with pytest.raises(ValueError):
        state_step("delta_rule", S, k[:, :4], v)
    with pytest.raises(ValueError):
        state_step("delta_rule", S, k, v[:, :4])
    with pytest.raises(ValueError):
        state_step("delta_rule", S[0], k, v)
    with pytest.raises(ValueError):
        state_step("delta_rule", S, k, v, beta=torch.ones(2, 2, 2, dtype=torch.float64) * 0.5)
    with pytest.raises(ValueError):
        state_step("delta_rule", S, k.float(), v.float())
    with pytest.raises(ValueError):
        state_step("delta_rule", S, k, v, beta=True)
