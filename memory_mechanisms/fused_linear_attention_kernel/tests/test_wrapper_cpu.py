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
