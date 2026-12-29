"""Fused CUDA gated linear attention kernel study."""
from .kernel import gla_cuda, kernel_available
from .reference import gla_loop, gla_reference, make_gla_inputs, validate_gla_inputs

__version__ = "0.1.0"

__all__ = [
    "gla_cuda",
    "gla_loop",
    "gla_reference",
    "kernel_available",
    "make_gla_inputs",
    "validate_gla_inputs",
]
