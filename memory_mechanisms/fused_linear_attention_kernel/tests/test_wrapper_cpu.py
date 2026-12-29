"""CPU-safe wrapper tests: validation fails cleanly before any CUDA build is attempted."""
import pytest
import torch
from fused_linear_attention_kernel.kernel import SUPPORTED_SHAPES, gla_cuda
from fused_linear_attention_kernel.reference import make_gla_inputs


def test_supported_shapes_cover_all_64_128_combinations():
    assert SUPPORTED_SHAPES == {(64, 64), (64, 128), (128, 64), (128, 128)}


def test_gla_cuda_rejects_cpu_tensors_before_loading_kernel():
    q, k, g, v = make_gla_inputs(1, 1, 4, 64, 64, device="cpu", seed=0)
    with pytest.raises(ValueError, match="CUDA tensors"):
        gla_cuda(q, k, g, v)


def test_gla_cuda_rejects_bad_shape_dtype_and_channels_on_cpu():
    q, k, g, v = make_gla_inputs(1, 1, 4, 64, 64, device="cpu", seed=1)
    with pytest.raises(ValueError, match="unsupported"):
        gla_cuda(q, k, g, v[..., :32])
    with pytest.raises(ValueError, match="float32"):
        gla_cuda(q.half(), k, g, v)
    with pytest.raises(ValueError, match="float32"):
        gla_cuda(q, k, g, torch.zeros(1, 1, 4, 64, dtype=torch.float64))
    with pytest.raises(TypeError, match="torch.Tensor"):
        gla_cuda(q, k, g, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="share shape"):
        gla_cuda(q, torch.zeros_like(g)[..., :32], g, v)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_gla_cuda_accepts_consistent_mixed_precision_before_cuda_check(dtype):
    q, k, g, v = make_gla_inputs(1, 1, 4, 64, 64, device="cpu", seed=2, dtype=dtype)
    with pytest.raises(ValueError, match="CUDA tensors"):
        gla_cuda(q, k, g, v)


def test_gla_cuda_rejects_mixed_precision_mismatch_on_cpu():
    q, k, g, v = make_gla_inputs(1, 1, 4, 64, 64, device="cpu", seed=3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="share one dtype"):
        gla_cuda(q, k.float(), g, v)
    with pytest.raises(ValueError, match="share one dtype"):
        gla_cuda(q, k, g, v.half())


def test_cuda_arches_defaults_env_overrides_and_flags(monkeypatch):
    from fused_linear_attention_kernel import kernel as kernel_mod

    monkeypatch.delenv(kernel_mod.ARCHES_ENV_VAR, raising=False)
    monkeypatch.delenv(kernel_mod.ARCH_ENV_VAR, raising=False)
    assert kernel_mod.cuda_arches() == ["80", "89", "90"]
    flags = " ".join(kernel_mod._build_flags(kernel_mod.cuda_arches()))
    for arch in ("80", "89", "90"):
        assert f"arch=compute_{arch},code=sm_{arch}" in flags
    assert "arch=compute_90,code=compute_90" in flags

    # Legacy single-arch variable still works when the multi-arch variable is unset.
    monkeypatch.setenv(kernel_mod.ARCH_ENV_VAR, "89")
    assert kernel_mod.cuda_arches() == ["89"]
    assert "arch=compute_89,code=compute_89" in " ".join(kernel_mod._build_flags(kernel_mod.cuda_arches()))

    # Multi-arch variable takes precedence, strips spaces, and dedupes in order.
    monkeypatch.setenv(kernel_mod.ARCHES_ENV_VAR, "80, 90")
    assert kernel_mod.cuda_arches() == ["80", "90"]
    assert "arch=compute_90,code=compute_90" in " ".join(kernel_mod._build_flags(kernel_mod.cuda_arches()))
    monkeypatch.setenv(kernel_mod.ARCHES_ENV_VAR, "90,80,90")
    assert kernel_mod.cuda_arches() == ["90", "80"]

    monkeypatch.setenv(kernel_mod.ARCHES_ENV_VAR, "bad")
    with pytest.raises(RuntimeError, match="CUDA arch"):
        kernel_mod.cuda_arches()


def test_cache_key_includes_arches_and_nvcc_version():
    from fused_linear_attention_kernel import kernel as kernel_mod

    flags = kernel_mod._build_flags(["89"])
    base = kernel_mod._cache_key(b"source", flags, "nvcc-A", ["89"])
    assert base == kernel_mod._cache_key(b"source", flags, "nvcc-A", ["89"])
    assert base != kernel_mod._cache_key(b"source", flags, "nvcc-B", ["89"])
    assert base != kernel_mod._cache_key(b"source", flags, "nvcc-A", ["80", "89"])
    assert base != kernel_mod._cache_key(b"other", flags, "nvcc-A", ["89"])
