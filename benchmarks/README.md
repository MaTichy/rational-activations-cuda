# Experimental records

[Project overview](../README.md) · TU Darmstadt AI/ML Lab · 2024

I used two implementations of the same kind of learnable activation. The PyTorch reference appears as `RationalsModel` in the logs. The archived custom CUDA variant appears as `hulk_boost_rationals`. The table entries below retain the original measurement units or convert seconds to milliseconds.

## July 2024

On July 4, 2024, same-day logs recorded 50 iterations per version. Mean reported training steps were 3.855 ms for CUDA and 3.962 ms for PyTorch. Validation steps were 3.469 ms and 3.030 ms respectively.

| Mean of 50 recorded iterations | PyTorch | CUDA |
| :--- | ---: | ---: |
| Training step | 3.962 ms | 3.855 ms |
| Validation step | 3.030 ms | 3.469 ms |

[Step measurements in seconds](data/july-steps.csv) · The first 50-iteration series on 4 July in `statistics_pytorch_rationals.rtf` and `statistics_cuda_rationals.rtf`. Each row is an iteration mean. Later sessions in the same files are excluded.

## September 2024

The comparison notebook recorded four activation variants. Each profile included one epoch of 282 training batches.

| Notebook label | Epoch | Mean batch | Optimizer calls |
| :--- | ---: | ---: | ---: |
| ERAs | 18.546 s | 40.517 ms | 282 |
| GELU | 23.002 s | 42.959 ms | 282 |
| Optimised CUDA | 18.232 s | 35.379 ms | 282 |
| Rationals Model | 34.857 s | 112.810 ms | 564 |

[Notebook measurements](data/september-profiles.csv) · `Activations_compare_notebook.ipynb` and `BenchmarkBob Results.rtf`. The optimizer call counts differ, so the two rational runs cannot isolate the kernel’s contribution.

## October 2024

The first page of `CUDAvsPytorch.pdf` records a comparison that also appears in the fit profiler files. The [full export](data/fit-profiles.csv) uses the file’s implementation name and a one-based report index in file order.

| Profiler field | RationalsModel · 7 | hulk_boost_rationals · 5 |
| :--- | ---: | ---: |
| Fit total | 25.325 s | 14.952 s |
| Training epoch | 23.436 s | 12.668 s |
| Mean training batch | 75.652 ms | 36.241 ms |
| Mean training step | 75.237 ms | 35.960 ms |
| Mean optimizer call | 22.733 ms | 7.8775 ms |
| Training batches | 282 | 282 |
| Optimizer calls | 28 | 28 |

**Epoch time ratio** · `23.436 / 12.668 ≈ 1.85`

**Time saved per epoch** · `1 − 12.668 / 23.436 ≈ 45.9%`

Profiler fields can overlap. Adding their durations would count some work twice. These are training measurements and provide no estimate of inference latency. The archive does not establish hardware parity, a build hash or repeated runs under identical conditions.

I retained summary fields from all 22 fit reports, separated by file and index. They include different optimizer call counts and code paths. I do not pool their measurements or infer chronological progress from file order. The source files are `fit-RationalsModel_profiler.txt.txt`, `fit-hulk_boost_rationals_profiler.txt.txt`, `fit-HulkBoostInline_profiler.txt.txt` and `fit-gelu_profiler.txt.txt`.

### Did the gradients agree?

The [historical gradient summaries](data/gradient-summary.csv) come from `gradient_compare_rationals.pdf`, also included on pages 2–4 of `CUDAvsPytorch.pdf`. These copies describe the same checks.

| Gradient | PyTorch mean | CUDA mean |
| :--- | ---: | ---: |
| Input | −0.01362858 | −0.01362858 |
| Numerator coefficients | −0.20567258 | −0.20567261 |
| Denominator coefficients | −1.16614079 | −1.16614103 |

Both implementations passed the recorded gradient check on a 3 × 3 FP32 input. Similar means can hide elementwise differences. The [current tests](../tests/test_activation.py) compare outputs and all three gradient tensors directly.

## Standalone extension notes

[Original 2024 project code as preserved in Git](../original/cuda/hulk_boost_rationals_kernel.cu) · [Current CUDA implementation](../rational_cuda/csrc/kernels.cu)

The standalone extension preserves Horner’s method for evaluating the polynomials and block reductions for the shared coefficient gradients. It validates input shapes and types, uses PyTorch’s current CUDA stream and combines all nine reduction sums in a single loop across reduction strides in shared memory.

At `Q(x) = 0`, `|Q|` has no unique derivative with respect to Q. The [archived kernel](../original/cuda/hulk_boost_rationals_kernel.cu#L174) chose a +1 subgradient at zero, while the [standalone extension](../rational_cuda/csrc/curve.h) uses 0 to match PyTorch. This convention can affect gradients at zero but leaves forward values unchanged.

The standalone extension’s scalar code was checked on CPU against PyTorch. GPU compilation and tests for this package remain unverified. The original timing records do not identify the exact kernel revision used.

- **Scalar arithmetic.** [curve.h](../rational_cuda/csrc/curve.h) shares the polynomial and derivative code between C++ tests and the CUDA kernels.
- **Reduction.** Each 256-thread block reduces nine partial sums in shared memory. The order of floating-point atomic additions across blocks can vary. Tests allow a numerical tolerance.
- **Precision.** The PyTorch references accept FP32 and FP64. The fused backend requires CUDA FP32 and supports first derivatives. It raises an error if requested on CPU.
- **Initialization.** The demonstration module starts near the identity, with `P(x) = x` and `Q(x) = 0.01x`. A nonzero starting denominator coefficient avoids taking the zero subgradient everywhere.

### Benchmark protocol

The optional CUDA benchmark checks results and first derivatives before timing. It uses warmed CUDA events with the same input, coefficients and upstream gradient. It measures forward and forward plus backward for PyTorch eager powers, PyTorch Horner and custom CUDA. It excludes optimizer steps, data loading and model training. [benchmark.py](../benchmark.py) reports median milliseconds per call, individual samples, device name and software versions. The first call compiles the extension before timed iterations begin.

The benchmark uses a flat FP32 input sampled uniformly from −1 to 1 with seed 42. All three methods use the same fixed coefficient vectors. Use these measurements to compare the activation implementations on one device. The historical full training runs include additional work.
