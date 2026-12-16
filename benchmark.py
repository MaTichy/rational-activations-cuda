"""Check parity, then time activation calls on a single CUDA device."""

import argparse
import json
import math
import statistics

import torch

from rational_cuda import fused, horner, powers


def trial(fn, tensors, grad):
    y = fn(*tensors)
    if grad is None:
        return (y,)
    return (y, *torch.autograd.grad(y, tensors, grad))


def timed(fn, tensors, grad, warmup, steps, repeats):
    for _ in range(warmup):
        trial(fn, tensors, grad)
    torch.cuda.synchronize()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(repeats):
        start.record()
        for _ in range(steps):
            trial(fn, tensors, grad)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / steps)
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=2**20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error("All counts must be positive")
    if not torch.cuda.is_available():
        parser.error("This benchmark requires a CUDA device and CUDA-enabled PyTorch")

    torch.manual_seed(42)
    tensors = (
        torch.empty(args.elements, device="cuda").uniform_(-1, 1).requires_grad_(),
        torch.tensor([0.4, 0.7, -0.1, 0.08, 0.01], device="cuda", requires_grad=True),
        torch.tensor([0.3, 0.1, 0.04, 0.006], device="cuda", requires_grad=True),
    )
    grad = torch.randn_like(tensors[0]) / math.sqrt(args.elements)
    methods = (powers, horner, fused)
    reference = trial(powers, tensors, grad)
    for fn in methods[1:]:
        for actual, expected in zip(trial(fn, tensors, grad), reference, strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=3e-4)

    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dtype": "float32",
        "seed": 42,
        **vars(args),
    }
    for name, upstream in (("forward", None), ("forward_backward", grad)):
        with torch.set_grad_enabled(upstream is not None):
            report[name] = {
                f.__name__: timed(
                    f, tensors, upstream, args.warmup, args.steps, args.repeats
                )
                for f in methods
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
