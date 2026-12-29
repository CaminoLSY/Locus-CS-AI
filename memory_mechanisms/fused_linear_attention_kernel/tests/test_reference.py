"""CPU tests for the PyTorch GLA reference: identities, limits, and validation."""
import pytest
import torch
from fused_linear_attention_kernel.reference import (
    gla_loop,
    gla_reference,
    make_gla_inputs,
    validate_gla_inputs,
)


def _manual_gla_float64(q, k, g, v):
    """Literal scalar-loop GLA in float64 for tiny tensors."""
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    out = torch.zeros((b, h, t, dv), dtype=torch.float64)
    for bi in range(b):
        for hi in range(h):
            state = [[0.0] * dv for _ in range(dk)]
            for step in range(t):
                for i in range(dk):
                    gi = float(g[bi, hi, step, i])
                    ki = float(k[bi, hi, step, i])
                    for j in range(dv):
                        state[i][j] = gi * state[i][j] + ki * float(v[bi, hi, step, j])
                for j in range(dv):
                    out[bi, hi, step, j] = sum(
                        float(q[bi, hi, step, i]) * state[i][j] for i in range(dk)
                    )
    return out


def test_zero_gate_matches_last_step_outer_product():
    """With g = 0 the state resets every step: o_t = (q_t . k_t) * v_t."""
    q, k, _, v = make_gla_inputs(2, 3, 9, 16, 8, seed=1)
    g = torch.zeros_like(q)
    out = gla_reference(q, k, g, v)
    expected = (q * k).sum(dim=-1, keepdim=True) * v
    assert out.shape == (2, 3, 9, 8)
    assert out.dtype == torch.float32
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)


def test_unit_gate_accumulates_full_sums():
    """With g = 1 the state is a running sum of outer products: o_t = sum_{s<=t} (q_t . k_s) v_s."""
    q, k, _, v = make_gla_inputs(2, 2, 7, 6, 5, seed=2)
    g = torch.ones_like(q)
    out = gla_reference(q, k, g, v)
    q64, k64, v64 = q.double(), k.double(), v.double()
    outer = k64.unsqueeze(-1) * v64.unsqueeze(-2)  # (B, H, T, DK, DV)
    prefix = outer.cumsum(dim=2)
    expected = torch.matmul(q64.unsqueeze(-2), prefix).squeeze(-2).float()
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)


def test_one_hot_query_selects_state_entries():
    """A one-hot query at channel j selects the row S_t[j, :] of the state matrix."""
    b, h, t, dk, dv = 1, 2, 6, 4, 3
    q, k, g, v = make_gla_inputs(b, h, t, dk, dv, seed=3)
    channel = 2
    q = torch.nn.functional.one_hot(torch.full((b, h, t), channel), num_classes=dk).float()
    out = gla_reference(q, k, g, v)
    # Analytic scalar recurrence for the selected key channel.
    expected = torch.zeros((b, h, t, dv), dtype=torch.float64)
    for bi in range(b):
        for hi in range(h):
            running = [0.0] * dv
            for step in range(t):
                gi = float(g[bi, hi, step, channel])
                ki = float(k[bi, hi, step, channel])
                for j in range(dv):
                    running[j] = gi * running[j] + ki * float(v[bi, hi, step, j])
                    expected[bi, hi, step, j] = running[j]
    assert torch.allclose(out, expected.float(), atol=1e-6, rtol=1e-6)


def test_first_step_and_empty_sequence():
    """S_0 = 0 makes the first output (q_0 . k_0) v_0 regardless of g_0; T = 0 is empty."""
    q, k, _, v = make_gla_inputs(2, 2, 1, 5, 4, seed=4)
    for gate_value in (0.0, 0.5, 1.0):
        g = torch.full_like(q, gate_value)
        out = gla_reference(q, k, g, v)
        expected = (q * k).sum(dim=-1, keepdim=True) * v
        assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)

    q0, k0, g0, v0 = make_gla_inputs(2, 3, 0, 8, 4, seed=5)
    out0 = gla_reference(q0, k0, g0, v0)
    assert out0.shape == (2, 3, 0, 4)
    assert out0.dtype == torch.float32
    assert out0.numel() == 0


def test_matches_literal_scalar_loop():
    """Random small inputs agree with an independent scalar-index recurrence."""
    q, k, g, v = make_gla_inputs(2, 2, 5, 4, 3, seed=6)
    out = gla_reference(q, k, g, v)
    expected = _manual_gla_float64(q, k, g, v).float()
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)


def test_reference_is_linear_in_q():
    """Property: the readout is linear in q, so scaling q by 2 scales the output by 2."""
    q, k, g, v = make_gla_inputs(2, 2, 11, 12, 7, seed=7)
    base = gla_reference(q, k, g, v)
    scaled = gla_reference(q * 2.0, k, g, v)
    assert torch.allclose(scaled, base * 2.0, atol=1e-5, rtol=1e-5)


def test_non_contiguous_inputs_match_contiguous():
    """Non-contiguous slices are accepted and give the same result as contiguous copies."""
    q_big, k_big, g_big, v_big = make_gla_inputs(2, 6, 12, 8, 6, seed=8)
    q = q_big[:, ::2, ::2, :]
    k = k_big[:, ::2, ::2, :]
    g = g_big[:, ::2, ::2, :]
    v = v_big[:, ::2, ::2, :]
    assert not q.is_contiguous()
    assert not v.is_contiguous()
    out = gla_reference(q, k, g, v)
    out_contig = gla_reference(q.contiguous(), k.contiguous(), g.contiguous(), v.contiguous())
    assert out.is_contiguous()
    assert out.shape == (2, 3, 6, 6)
    assert torch.equal(out, out_contig)

    qc, kc, gc, vc = validate_gla_inputs(q, k, g, v)
    assert all(t.is_contiguous() for t in (qc, kc, gc, vc))


def test_validation_rejects_mismatched_dk():
    """Exception: q/k/g must share the key-channel dimension."""
    q, k, g, v = make_gla_inputs(1, 2, 3, 8, 4, seed=9)
    k_bad = torch.zeros((1, 2, 3, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="share shape"):
        validate_gla_inputs(q, k_bad, g, v)
    with pytest.raises(ValueError, match="share shape"):
        gla_reference(q, k_bad, g, v)


def test_validation_rejects_wrong_shape_dtype_and_ndim():
    """Exception: bad v shape, unsupported dtype, wrong rank, and non-tensors fail cleanly."""
    q, k, g, v = make_gla_inputs(1, 2, 3, 8, 4, seed=10)
    with pytest.raises(ValueError, match="v must have shape"):
        validate_gla_inputs(q, k, g, v[:, :, :2, :])
    with pytest.raises(ValueError, match="float32"):
        validate_gla_inputs(q.double(), k, g, v)
    with pytest.raises(ValueError, match="4-D"):
        validate_gla_inputs(q[0], k, g, v)
    with pytest.raises(TypeError, match="torch.Tensor"):
        validate_gla_inputs(q, k, g, None)  # type: ignore[arg-type]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_reference_mixed_precision_accumulates_in_float32(dtype):
    """bfloat16/float16 reference equals the fp32-accumulated result cast to the storage dtype."""
    q, k, g, v = make_gla_inputs(2, 2, 9, 8, 6, seed=21, dtype=dtype)
    out = gla_reference(q, k, g, v)
    assert out.dtype == dtype
    expected = gla_loop(q.float(), k.float(), g.float(), v.float()).to(dtype)
    assert torch.equal(out, expected)
    # Casting back from float32 matches calling the float32 reference on promoted inputs.
    assert torch.equal(out, gla_reference(q.float(), k.float(), g.float(), v.float()).to(dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_validation_accepts_mixed_precision_and_rejects_mixed_dtypes(dtype):
    """All four inputs may share bf16/fp16; mixing dtypes raises a clear ValueError."""
    q, k, g, v = make_gla_inputs(1, 2, 5, 8, 4, seed=22, dtype=dtype)
    qc, kc, gc, vc = validate_gla_inputs(q, k, g, v)
    assert all(t.dtype == dtype and t.is_contiguous() for t in (qc, kc, gc, vc))
    with pytest.raises(ValueError, match="share one dtype"):
        validate_gla_inputs(q.float(), k, g, v)
    with pytest.raises(ValueError, match="share one dtype"):
        gla_reference(q, k, g, v.half() if dtype == torch.bfloat16 else v.bfloat16())


def test_make_gla_inputs_dtype_cast_is_seeded():
    """Same seed gives identical values across dtypes up to the cast."""
    q32, k32, g32, v32 = make_gla_inputs(1, 2, 5, 8, 4, seed=23)
    for dtype in (torch.bfloat16, torch.float16):
        q, k, g, v = make_gla_inputs(1, 2, 5, 8, 4, seed=23, dtype=dtype)
        assert q.dtype == dtype
        assert torch.equal(q, q32.to(dtype))
        assert torch.equal(v, v32.to(dtype))
