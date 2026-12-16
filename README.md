# Rational Activations in CUDA

**Matthias Tichy · TU Darmstadt AI/ML Lab · 2024**

[Original 2024 CUDA kernels](original/cuda/hulk_boost_rationals_kernel.cu) · [Original PyTorch binding](original/cuda/hulk_boost_rationals.cpp) · [Experimental records](benchmarks/README.md) · [Run the checks](#run-the-checks)

At TU Darmstadt’s AI/ML Lab, I wrote CUDA forward and backward kernels to make the lab’s learnable rational activations more efficient to use across PyTorch models. The activation is based on [Padé Activation Units](https://arxiv.org/abs/1907.06732) by Molina, Schramowski and Kersting.

![PyTorch takes 23.436 seconds per training epoch and CUDA takes 12.668 seconds, a 45.9% reduction. Each epoch has 282 batches and 28 optimizer calls.](assets/epoch-times.svg)

[View the plotting script](figures/plot.py)

In this [October 2024 comparison](benchmarks/README.md#october-2024), a training epoch took **12.668 seconds with CUDA** and **23.436 seconds with PyTorch**. Both profiles recorded 282 batches and 28 optimizer calls. The complete training epoch took **45.9% less time**.

## CUDA computation

The model learns nine coefficients shared across the input tensor. The numerator has five coefficients and the polynomial inside the denominator has four.

```math
R(x) = \frac{a_0 + a_1x + a_2x^2 + a_3x^3 + a_4x^4}{1 + \left|b_1x + b_2x^2 + b_3x^3 + b_4x^4\right|}
```

The PyTorch reference materialized a tensor of input powers and used two matrix multiplications. My [CUDA forward kernel](original/cuda/hulk_boost_rationals_kernel.cu#L52-L107) evaluated both polynomials per element using Horner’s method, without storing the powers tensor. It loaded the coefficients once per block into shared memory.

My [backward kernel](original/cuda/hulk_boost_rationals_kernel.cu#L109-L259) computed each input gradient and accumulated partial sums per thread for the nine shared coefficient gradients. It reduced those sums in shared memory, then issued one global atomic addition per coefficient per block.

## What did the experiments show?

| 2024 measurement | PyTorch rational | CUDA rational |
| :--- | ---: | ---: |
| July · Mean training step | 3.962 ms | 3.855 ms |
| July · Mean validation step | 3.030 ms | 3.469 ms |
| September · Training epoch | 34.857 s | 18.232 s |
| October · Training epoch | 23.436 s | 12.668 s |

In July the validation step took longer with CUDA. The September runs used different numbers of optimizer calls. The October pair gives a more comparable view of epoch time. [All 22 fit profiles, source notes and gradient checks](benchmarks/README.md) are available alongside the summary.

The archived [gradient checks](benchmarks/README.md#did-the-gradients-agree) passed for both implementations on a 3 × 3 FP32 input.

## Run the checks

This repository provides [two PyTorch references](rational_cuda/activation.py), a [standalone CUDA extension](rational_cuda/csrc/kernels.cu) and a [benchmark](benchmark.py). The timings above come from the original lab experiments.

From the repository root with Python 3.10+ and PyTorch, run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [tests](tests/test_activation.py) compare both PyTorch references and check finite differences. With a C++17 compiler they also compile the scalar arithmetic used in the kernels and compare its outputs and gradients against PyTorch autograd. The two CUDA tests require an NVIDIA GPU and the build tools below.

```python
import torch
from rational_cuda import Rational

activation = Rational(backend="horner")
x = torch.linspace(-1, 1, 257, requires_grad=True)
activation(x).square().mean().backward()
print(activation.numerator.grad, activation.denominator.grad)
```

### CUDA

Use CUDA-enabled PyTorch, a matching CUDA toolkit with `nvcc`, a compatible C++ compiler and Ninja. Create the module with `Rational(backend="fused").cuda()`. Passing the first CUDA input builds the extension. The fused implementation requires FP32 tensors and supports first derivatives.

```sh
python -m pip install ninja
python -m unittest discover -s tests -v
python benchmark.py --elements 1048576 --warmup 10 --steps 50 --repeats 5
```

[Benchmark protocol and implementation changes](benchmarks/README.md#standalone-extension-notes) · [Attribution](ACKNOWLEDGMENTS.md)
