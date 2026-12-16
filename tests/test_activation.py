import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from rational_cuda import Rational, fused, horner, powers

ROOT = Path(__file__).resolve().parents[1]


def inputs(dtype=torch.float64, device="cpu"):
    return tuple(
        torch.tensor(values, dtype=dtype, device=device, requires_grad=True)
        for values in (
            [-2.0, -0.75, -0.01, 0.0, 0.125, 0.5, 1.0, 1.5],
            [0.4, 0.7, -0.1, 0.08, 0.01],
            [0.3, 0.1, 0.04, 0.006],
        )
    )


def evaluate(fn, x, a, b, grad):
    y = fn(x, a, b)
    return (y, *torch.autograd.grad(y, (x, a, b), grad))


class References(unittest.TestCase):
    def test_explicit_powers_and_horner(self):
        for dtype in (torch.float32, torch.float64):
            x, a, b = inputs(dtype)
            for view in (x, x[0], x[:0], x.view(2, 4).T):
                grad = torch.cos(view.detach())
                expected = evaluate(powers, view, a, b, grad)
                actual = evaluate(horner, view, a, b, grad)
                for lhs, rhs in zip(actual, expected, strict=True):
                    torch.testing.assert_close(lhs, rhs)

    def test_finite_differences_away_from_cusp(self):
        x, a, b = inputs()
        self.assertTrue(torch.autograd.gradcheck(horner, (x[x != 0], a, b)))

    def test_zero_denominator_polynomial(self):
        x, a, b = inputs()
        b = torch.zeros_like(b, requires_grad=True)
        _, dx, _, db = evaluate(horner, x, a, b, torch.ones_like(x))
        torch.testing.assert_close(db, torch.zeros_like(b))
        torch.testing.assert_close(dx[x == 0], a[1:2])

    def test_training_step(self):
        net = Rational().double()
        optim = torch.optim.SGD(net.parameters(), lr=0.01)
        before = [p.detach().clone() for p in net.parameters()]
        net(torch.linspace(-1, 1, 31, dtype=torch.float64)).square().mean().backward()
        optim.step()
        for p, original in zip(net.parameters(), before, strict=True):
            self.assertTrue(torch.isfinite(p).all())
            self.assertFalse(torch.equal(p, original))

    def test_guards(self):
        x, a, b = inputs()
        with self.assertRaises(ValueError):
            horner(x, a[:-1], b)
        with self.assertRaises(ValueError):
            powers(x, a, b.view(2, 2))
        with self.assertRaises(TypeError):
            powers(x.float(), a, b)
        with self.assertRaises(ValueError):
            fused(x, a, b)
        with self.assertRaises(ValueError):
            Rational(backend="unknown")


@unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
class NativeMath(unittest.TestCase):
    def test_kernel_arithmetic_against_autograd(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / "check"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    ROOT / "rational_cuda/csrc",
                    ROOT / "tests/native.cpp",
                    "-o",
                    binary,
                ],
                check=True,
            )
            for dtype in (torch.float64, torch.float32):
                _, a, original = inputs(dtype)
                generator = torch.Generator().manual_seed(42)
                x = torch.linspace(-1.5, 1.5, 513, dtype=dtype, requires_grad=True)
                g = torch.randn(x.shape, dtype=dtype, generator=generator)
                for values in (original.tolist(), [0, 0, 0, 0], [1, -1, 0, 0]):
                    b = torch.tensor(values, dtype=dtype, requires_grad=True)
                    data = (
                        a.tolist()
                        + b.tolist()
                        + torch.stack([x, g], 1).flatten().tolist()
                    )
                    result = subprocess.run(
                        [binary] + (["float"] if dtype == torch.float32 else []),
                        input=" ".join(map(str, data)),
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    raw = torch.tensor(
                        list(map(float, result.stdout.split())), dtype=dtype
                    )
                    y, dx = raw[:-9].reshape(-1, 2).unbind(1)
                    actual = (y, dx, raw[-9:-4], raw[-4:])
                    expected = evaluate(powers, x, a, b, g)
                    tol = 1e-4 if dtype == torch.float32 else 1e-11
                    for native, reference in zip(actual, expected, strict=True):
                        torch.testing.assert_close(
                            native, reference, rtol=tol, atol=tol
                        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
class CUDAParity(unittest.TestCase):
    def test_forward_and_gradients(self):
        _, a, b = inputs(torch.float32, "cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for size in (0, 1, 255, 256, 257, 1025):
                x = torch.linspace(-1, 1, size, device="cuda").requires_grad_()
                for v in (x, x.expand(3, size).T):
                    g = torch.cos(v.detach())
                    out = evaluate(fused, v, a, b, g)
                    ref = evaluate(powers, v, a, b, g)
                    for left, right in zip(out, ref, strict=True):
                        torch.testing.assert_close(left, right, rtol=2e-4, atol=3e-4)
        stream.synchronize()

    def test_cusp_and_coefficients(self):
        x, a, b = inputs(torch.float32, "cuda")
        b = torch.zeros_like(b, requires_grad=True)
        actual = evaluate(fused, x, a, b, x.detach().cos())
        ref = evaluate(horner, x, a, b, x.detach().cos())
        for left, right in zip(actual, ref, strict=True):
            torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            fused(x.double(), a.double(), b.double())


if __name__ == "__main__":
    unittest.main()
