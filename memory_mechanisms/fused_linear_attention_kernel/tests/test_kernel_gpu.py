"""GPU tests: CUDA kernel parity with the reference, properties, streams, and invalid inputs."""
import os

import pytest
import torch
from fused_linear_attention_kernel.kernel import SUPPORTED_SHAPES, gla_cuda
from fused_linear_attention_kernel.reference import gla_loop, gla_reference, make_gla_inputs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

ATOL = 1e-4
RTOL = 1e-4
MIXED_PRECISION_TOLERANCES = {
    torch.bfloat16: (1e-2, 1e-2),
    torch.float16: (1e-3, 1e-3),
}


def _max_abs_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out - ref).abs().max().item())


@pytest.mark.parametrize("t", [1, 7, 128, 513])
@pytest.mark.parametrize("dk,dv", sorted(SUPPORTED_SHAPES))
def test_parity_with_reference(dk, dv, t):
    """Kernel matches the PyTorch reference across channel dims and sequence lengths."""
    q, k, g, v = make_gla_inputs(2, 3, t, dk, dv, device="cuda", seed=1000 * dk + 10 * dv + t)
    ref = gla_reference(q, k, g, v)
    out = gla_cuda(q, k, g, v)
    assert out.shape == ref.shape
    assert out.dtype == torch.float32
    assert out.is_contiguous()
    err = _max_abs_err(out, ref)
    assert err < ATOL, f"max_abs_err={err:.3e} for DK={dk}, DV={dv}, T={t}"
    assert torch.allclose(out, ref, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize(
    "b,h,t,dk,dv",
    [(1, 1, 300, 64, 128), (3, 5, 65, 128, 64), (1, 7, 33, 128, 128)],
)
def test_parity_non_multiple_batch_and_head_dims(b, h, t, dk, dv):
    """Non-power-of-two and single batch/head counts run without padding assumptions."""
    q, k, g, v = make_gla_inputs(b, h, t, dk, dv, device="cuda", seed=b * 97 + h * 13 + t)
    ref = gla_reference(q, k, g, v)
    out = gla_cuda(q, k, g, v)
    err = _max_abs_err(out, ref)
    assert err < ATOL, f"max_abs_err={err:.3e}"
    assert torch.allclose(out, ref, atol=ATOL, rtol=RTOL)


def test_parity_non_contiguous_slices():
    """Non-contiguous input slices are made contiguous and match the reference."""
    q_big, k_big, g_big, v_big = make_gla_inputs(3, 8, 192, 64, 128, device="cuda", seed=42)
    q = q_big[:, ::2, ::2, :]
    k = k_big[:, ::2, ::2, :]
    g = g_big[:, ::2, ::2, :]
    v = v_big[:, ::2, ::2, :64]
    for tensor in (q, k, g, v):
        assert not tensor.is_contiguous()
    assert q.shape == (3, 4, 96, 64)
    assert v.shape == (3, 4, 96, 64)
    ref = gla_reference(q, k, g, v)
    out = gla_cuda(q, k, g, v)
    assert out.is_contiguous()
    assert out.shape == (3, 4, 96, 64)
    err = _max_abs_err(out, ref)
    assert err < ATOL, f"max_abs_err={err:.3e}"
    assert torch.allclose(out, ref, atol=ATOL, rtol=RTOL)


def test_empty_sequence_and_empty_batch():
    """T = 0 and B = 0 are guarded cleanly in the C launcher and the wrapper."""
    q, k, g, v = make_gla_inputs(2, 2, 0, 64, 64, device="cuda", seed=11)
    out = gla_cuda(q, k, g, v)
    ref = gla_reference(q, k, g, v)
    assert out.shape == (2, 2, 0, 64)
    assert out.numel() == 0
    assert out.shape == ref.shape

    q, k, g, v = make_gla_inputs(0, 2, 4, 64, 64, device="cuda", seed=12)
    out = gla_cuda(q, k, g, v)
    assert out.shape == (0, 2, 4, 64)


def test_non_default_cuda_stream_ordering():
    """The kernel launches on the current PyTorch stream and sees preceding stream work."""
    q, k, g, v = make_gla_inputs(2, 2, 64, 64, 64, device="cuda", seed=13)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q_scaled = q * 2.0
        out = gla_cuda(q_scaled, k, g, v)
    stream.synchronize()
    expected = gla_reference(q_scaled, k, g, v)
    err = _max_abs_err(out, expected)
    assert err < ATOL, f"max_abs_err={err:.3e}"
    assert torch.allclose(out, expected, atol=ATOL, rtol=RTOL)


def test_linearity_in_q_gpu():
    """Property: scaling q by 2 scales the kernel output by 2 (and matches the reference)."""
    q, k, g, v = make_gla_inputs(2, 2, 40, 128, 64, device="cuda", seed=14)
    base = gla_cuda(q, k, g, v)
    scaled = gla_cuda(q * 2.0, k, g, v)
    assert torch.allclose(scaled, base * 2.0, atol=ATOL, rtol=RTOL)
    assert torch.allclose(scaled, gla_reference(q * 2.0, k, g, v), atol=ATOL, rtol=RTOL)


def test_zero_gate_residual_identity_gpu():
    """Property: with g = 0 the kernel output is exactly (q_t . k_t) v_t per step."""
    q, k, _, v = make_gla_inputs(2, 2, 48, 64, 128, device="cuda", seed=15)
    g = torch.zeros_like(q)
    out = gla_cuda(q, k, g, v)
    expected = (q * k).sum(dim=-1, keepdim=True) * v
    assert torch.allclose(out, expected, atol=ATOL, rtol=RTOL)


def test_unit_gate_full_sum_identity_gpu():
    """Property: with g = 1 the kernel output equals sum_{s<=t} (q_t . k_s) v_s."""
    b, h, t, dk, dv = 1, 2, 24, 64, 64
    q, k, _, v = make_gla_inputs(b, h, t, dk, dv, device="cuda", seed=16)
    g = torch.ones_like(q)
    out = gla_cuda(q, k, g, v)
    q64, k64, v64 = q.double(), k.double(), v.double()
    prefix = (k64.unsqueeze(-1) * v64.unsqueeze(-2)).cumsum(dim=2)
    expected = torch.matmul(q64.unsqueeze(-2), prefix).squeeze(-2).float()
    assert torch.allclose(out, expected, atol=ATOL, rtol=RTOL)


def test_cuda_graph_baseline_helper_matches_reference():
    """CUDA Graph baseline: capture small eager loop, replay into static output, match reference."""
    from fused_linear_attention_kernel.benchmark import CudaGraphGlaRunner

    b, h, t, dk, dv = 1, 2, 32, 64, 64
    q, k, g, v = make_gla_inputs(b, h, t, dk, dv, device="cuda", seed=21)
    runner = CudaGraphGlaRunner.capture((q, k, g, v), warmup_runs=3)
    out = runner.run_device_resident()
    torch.cuda.synchronize()
    assert out.shape == (b, h, t, dv)
    ref = gla_reference(q, k, g, v)
    err = _max_abs_err(out, ref)
    assert err < ATOL, f"max_abs_err={err:.3e}"
    assert torch.allclose(out, ref, atol=ATOL, rtol=RTOL)

    # end-to-end helper: CPU inputs -> static GPU buffers -> replay -> preallocated CPU output
    cpu_inputs = tuple(tensor.cpu() for tensor in (q, k, g, v))
    out_cpu = runner.run_end_to_end(cpu_inputs)
    assert out_cpu.device.type == "cpu"
    assert _max_abs_err(out_cpu, ref.cpu()) < ATOL
    assert torch.allclose(out_cpu, ref.cpu(), atol=ATOL, rtol=RTOL)

    # replay must read the updated static input buffers, not stale captured values
    q2, k2, g2, v2 = make_gla_inputs(b, h, t, dk, dv, device="cuda", seed=22)
    out_cpu2 = runner.run_end_to_end(tuple(tensor.cpu() for tensor in (q2, k2, g2, v2)))
    ref2 = gla_reference(q2, k2, g2, v2).cpu()
    assert _max_abs_err(out_cpu2, ref2) < ATOL
    assert torch.allclose(out_cpu2, ref2, atol=ATOL, rtol=RTOL)


def test_invalid_inputs_raise_value_error():
    """Exception: mismatched DK, unsupported channels, and wrong dtypes raise ValueError."""
    q, k, g, v = make_gla_inputs(1, 2, 8, 64, 64, device="cuda", seed=17)
    k_bad = torch.zeros((1, 2, 8, 128), dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="share shape"):
        gla_cuda(q, k_bad, g, v)

    q96, k96, g96, v96 = make_gla_inputs(1, 1, 4, 96, 64, device="cuda", seed=18)
    with pytest.raises(ValueError, match="unsupported"):
        gla_cuda(q96, k96, g96, v96)

    with pytest.raises(ValueError, match="float32"):
        gla_cuda(q.double(), k, g, v)

    with pytest.raises(ValueError, match="v must have shape"):
        gla_cuda(q, k, g, v[:, :, :4, :])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("t", [1, 37, 257])
@pytest.mark.parametrize("dk,dv", sorted(SUPPORTED_SHAPES))
def test_mixed_precision_parity_with_reference(dtype, dk, dv, t):
    """bfloat16/float16 inputs keep an fp32 accumulator and match the reference within dtype tolerance."""
    atol, rtol = MIXED_PRECISION_TOLERANCES[dtype]
    q, k, g, v = make_gla_inputs(2, 3, t, dk, dv, device="cuda", seed=1000 * dk + 10 * dv + t, dtype=dtype)
    ref = gla_reference(q, k, g, v)
    out = gla_cuda(q, k, g, v)
    assert out.shape == ref.shape == v.shape
    assert out.dtype == dtype
    assert out.is_contiguous()
    err = _max_abs_err(out, ref)
    assert err <= atol, f"max_abs_err={err:.3e} for {dtype} DK={dk}, DV={dv}, T={t}"
    assert torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol)
    # The storage-dtype eager loop differs only within the same mixed-precision tolerance.
    loop = gla_loop(q, k, g, v)
    assert torch.allclose(out.float(), loop.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_mixed_precision_non_contiguous_slices(dtype):
    """Non-contiguous bf16/fp16 slices are copied by PyTorch and match the fp32-accumulated reference."""
    atol, rtol = MIXED_PRECISION_TOLERANCES[dtype]
    q_big, k_big, g_big, v_big = make_gla_inputs(3, 8, 192, 64, 128, device="cuda", seed=42, dtype=dtype)
    q = q_big[:, ::2, ::2, :]
    k = k_big[:, ::2, ::2, :]
    g = g_big[:, ::2, ::2, :]
    v = v_big[:, ::2, ::2, :64]
    for tensor in (q, k, g, v):
        assert not tensor.is_contiguous()
    ref = gla_reference(q, k, g, v)
    out = gla_cuda(q, k, g, v)
    assert out.dtype == dtype and out.is_contiguous()
    assert out.shape == (3, 4, 96, 64)
    assert torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_mixed_precision_non_default_cuda_stream_ordering(dtype):
    """Mixed-precision launches follow the current PyTorch CUDA stream."""
    atol, rtol = MIXED_PRECISION_TOLERANCES[dtype]
    q, k, g, v = make_gla_inputs(2, 2, 64, 64, 64, device="cuda", seed=43, dtype=dtype)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q_scaled = q * 2.0
        out = gla_cuda(q_scaled, k, g, v)
    stream.synchronize()
    expected = gla_reference(q_scaled, k, g, v)
    assert out.dtype == dtype
    assert torch.allclose(out.float(), expected.float(), atol=atol, rtol=rtol)


def test_mixed_precision_empty_sequence_and_batch():
    """T = 0 and B = 0 return correctly shaped empty bf16/fp16 outputs without launching."""
    for dtype in (torch.bfloat16, torch.float16):
        q, k, g, v = make_gla_inputs(2, 2, 0, 64, 64, device="cuda", seed=44, dtype=dtype)
        out = gla_cuda(q, k, g, v)
        assert out.shape == (2, 2, 0, 64) and out.dtype == dtype
        q, k, g, v = make_gla_inputs(0, 2, 4, 64, 64, device="cuda", seed=45, dtype=dtype)
        out = gla_cuda(q, k, g, v)
        assert out.shape == (0, 2, 4, 64) and out.dtype == dtype


def test_mixed_precision_dtype_mismatch_raises_value_error():
    """Mixing float32, bfloat16, and float16 inputs raises ValueError before any launch."""
    q, k, g, v = make_gla_inputs(1, 2, 8, 64, 64, device="cuda", seed=46, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="share one dtype"):
        gla_cuda(q, k.float(), g, v)
    with pytest.raises(ValueError, match="share one dtype"):
        gla_cuda(q.float(), k.float(), g.float(), v)
    with pytest.raises(ValueError, match="share one dtype"):
        gla_cuda(q, k, g.half(), v)


def test_fatbin_loads_on_device_and_report_matches_embedded_targets():
    """The cached multi-arch fatbin runs on the current device and embeds the default targets."""
    from fused_linear_attention_kernel.fatbin_check import generate_report

    report = generate_report()
    assert report["cuobjdump_verified"] is True
    assert report["ptx_embedded"] is True
    assert {"sm_80", "sm_89", "sm_90"} <= set(report["embedded_elf_targets"])
    major, minor = torch.cuda.get_device_capability(0)
    current = f"sm_{major}{minor}"
    assert current in report["embedded_elf_targets"]
    assert report["device_tested"] is not None and report["device_tested"].startswith(current)
    q, k, g, v = make_gla_inputs(1, 2, 8, 64, 64, device="cuda", seed=47)
    out = gla_cuda(q, k, g, v)
    assert torch.allclose(out, gla_reference(q, k, g, v), atol=ATOL, rtol=RTOL)


@pytest.mark.skipif(
    os.environ.get("LOCUS_RUN_SANITIZER_TESTS") != "1",
    reason="set LOCUS_RUN_SANITIZER_TESTS=1 to run compute-sanitizer under pytest",
)
def test_compute_sanitizer_memcheck_opt_in():
    """Opt-in GPU check: the sanitizer worker passes memcheck with zero errors."""
    from fused_linear_attention_kernel.sanitizer_check import generate_report

    report = generate_report(tools=("memcheck",))
    assert len(report["tools"]) == 1
    assert report["tools"][0]["tool"] == "memcheck"
    assert report["tools"][0]["passed"] is True
    assert report["tools"][0]["errors_reported"] == 0
