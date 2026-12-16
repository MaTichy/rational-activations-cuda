#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>

#include <vector>

#include "curve.h"

using at::Tensor;

Tensor forward_cuda(const Tensor& x, const Tensor& a, const Tensor& b);
std::vector<Tensor> backward_cuda(const Tensor& grad, const Tensor& x,
                                  const Tensor& a, const Tensor& b);

namespace {

void check(const Tensor& t, const Tensor& x) {
    TORCH_CHECK(t.is_cuda() && t.device() == x.device(), "Expected the same CUDA device");
    TORCH_CHECK(t.scalar_type() == at::kFloat, "Expected float32");
    TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous(),
                "Expected contiguous strided storage");
}

void validate(const Tensor& x, const Tensor& a, const Tensor& b) {
    check(x, x);
    check(a, x);
    check(b, x);
    TORCH_CHECK(a.dim() == 1 && a.numel() == rational::numerator_size,
                "Invalid numerator coefficients");
    TORCH_CHECK(b.dim() == 1 && b.numel() == rational::denominator_size,
                "Invalid denominator coefficients");
}

Tensor run_forward(const Tensor& x, const Tensor& a, const Tensor& b) {
    validate(x, a, b);
    return forward_cuda(x, a, b);
}

std::vector<Tensor> run_backward(const Tensor& grad, const Tensor& x,
                                 const Tensor& a, const Tensor& b) {
    validate(x, a, b);
    check(grad, x);
    TORCH_CHECK(grad.sizes() == x.sizes(), "Mismatched upstream gradient");
    return backward_cuda(grad, x, a, b);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &run_forward);
    m.def("backward", &run_backward);
}
