# Acknowledgments

## Learnable rational activation

Alejandro Molina, Patrick Schramowski and Kristian Kersting · [Padé Activation Units](https://arxiv.org/abs/1907.06732)

## CUDA implementation

Matthias Tichy · TU Darmstadt AI/ML Lab · 2024

[Original forward and backward kernels](original/cuda/hulk_boost_rationals_kernel.cu) · [Original PyTorch binding](original/cuda/hulk_boost_rationals.cpp)

The original 2024 CUDA source files remain unchanged under `original/cuda`. See [Standalone extension](benchmarks/README.md#standalone-extension-notes) for technical differences in the current package.

### [License notice from the source repository](original/LICENSE)

```text
MIT License

Copyright (c) 2023 Matthias Tichy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```
