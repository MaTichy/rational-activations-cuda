"""PyTorch references and a lazily compiled CUDA implementation."""

from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable


def _check(x: Tensor, a: Tensor, b: Tensor) -> None:
    if a.shape != (5,) or b.shape != (4,):
        raise ValueError("Expected five numerator and four denominator coefficients")
    if not (x.device == a.device == b.device):
        raise ValueError("All tensors must be on the same device")
    if not (
        x.dtype == a.dtype == b.dtype and x.dtype in (torch.float32, torch.float64)
    ):
        raise TypeError("Use matching float32 or float64 tensors")
    if any(t.layout != torch.strided for t in (x, a, b)):
        raise ValueError("Expected strided tensors")


def powers(x: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Explicit powers and two projections, following the original reference."""
    _check(x, a, b)
    basis = x.unsqueeze(-1).pow(torch.arange(5, device=x.device))
    return (basis @ a) / (1 + (basis[..., 1:] @ b).abs())


def horner(x: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Evaluate the same curve using only ordinary PyTorch operations."""
    _check(x, a, b)
    numerator, denominator = a[4], b[3]
    for i in range(3, -1, -1):
        numerator = numerator * x + a[i]
        denominator = denominator * x
        if i:
            denominator = denominator + b[i - 1]
    return numerator / (1 + denominator.abs())


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load

    src = Path(__file__).parent / "csrc"
    return load(
        name="rational_cuda_5_4",
        sources=[str(src / f) for f in ("bindings.cpp", "kernels.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
    )


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b):
        ctx.save_for_backward(x, a, b)
        return _extension().forward(x, a, b)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return tuple(_extension().backward(grad.contiguous(), *ctx.saved_tensors))


def fused(x: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Run the custom FP32 kernels. The first call compiles the extension."""
    _check(x, a, b)
    if not x.is_cuda or x.dtype != torch.float32:
        raise ValueError("The fused backend requires CUDA float32 tensors")
    return _Fused.apply(x.contiguous(), a.contiguous(), b.contiguous())


class Rational(nn.Module):
    """Near identity. A nonzero denominator coefficient avoids a zero subgradient everywhere."""

    def __init__(self, *, backend: str = "horner"):
        super().__init__()
        if backend not in ("horner", "fused", "powers"):
            raise ValueError("Choose horner, fused or powers")
        self.backend = backend
        self.numerator = nn.Parameter(torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]))
        self.denominator = nn.Parameter(torch.tensor([1e-2, 0.0, 0.0, 0.0]))

    def forward(self, x: Tensor) -> Tensor:
        fn = {"horner": horner, "powers": powers, "fused": fused}[self.backend]
        return fn(x, self.numerator, self.denominator)

    def extra_repr(self) -> str:
        return f"backend={self.backend!r}"
