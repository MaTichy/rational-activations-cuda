// Adapted from the 2024 hulk_boost_rationals kernels.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "curve.h"

using at::Tensor;

namespace {

constexpr int threads = 256;
constexpr int max_blocks = 4096;
static_assert((threads & (threads - 1)) == 0, "Reduction requires a power of two");

int blocks_for(int64_t n) {
    return static_cast<int>(std::min<int64_t>(1 + (n - 1) / threads, max_blocks));
}

__device__ __forceinline__ void stage(const float* a, const float* b, float* coeff) {
    const int t = threadIdx.x;
    if (t < rational::numerator_size) coeff[t] = a[t];
    if (t < rational::denominator_size) coeff[rational::numerator_size + t] = b[t];
    __syncthreads();
}

__global__ void rational_forward(const float* x, const float* a, const float* b,
                                 float* y, int64_t n) {
    __shared__ float coeff[rational::count];
    stage(a, b, coeff);
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        y[i] = rational::evaluate(x[i], coeff, coeff + rational::numerator_size);
    }
}

__global__ void rational_backward(const float* grad, const float* x, const float* a,
                                  const float* b, float* dx, float* da, float* db,
                                  int64_t n) {
    __shared__ float coeff[rational::count];
    __shared__ float partial[rational::count][threads];
    stage(a, b, coeff);
    const int t = threadIdx.x;
    float local[rational::count] = {};
    for (int64_t i = blockIdx.x * blockDim.x + t; i < n; i += gridDim.x * blockDim.x) {
        dx[i] = rational::accumulate(x[i], grad[i], coeff,
                                     coeff + rational::numerator_size, local);
    }

    // Even lanes without an input must contribute zeros and reach each barrier.
    #pragma unroll
    for (int k = 0; k < rational::count; ++k) partial[k][t] = local[k];
    __syncthreads();
    for (int offset = threads / 2; offset > 0; offset /= 2) {
        if (t < offset) {
            #pragma unroll
            for (int k = 0; k < rational::count; ++k) {
                partial[k][t] += partial[k][t + offset];
            }
        }
        __syncthreads();
    }
    if (t < rational::numerator_size) atomicAdd(da + t, partial[t][0]);
    if (t < rational::denominator_size) {
        atomicAdd(db + t, partial[rational::numerator_size + t][0]);
    }
}

}  // namespace

Tensor forward_cuda(const Tensor& x, const Tensor& a, const Tensor& b) {
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty_like(x);
    if (x.numel() == 0) return y;
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    rational_forward<<<blocks_for(x.numel()), threads, 0, stream.stream()>>>(
        x.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(),
        y.data_ptr<float>(), x.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::vector<Tensor> backward_cuda(const Tensor& grad, const Tensor& x,
                                  const Tensor& a, const Tensor& b) {
    const c10::cuda::CUDAGuard guard(x.device());
    auto dx = at::empty_like(x);
    auto da = at::zeros_like(a);
    auto db = at::zeros_like(b);
    if (x.numel() == 0) return {dx, da, db};
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    rational_backward<<<blocks_for(x.numel()), threads, 0, stream.stream()>>>(
        grad.data_ptr<float>(), x.data_ptr<float>(), a.data_ptr<float>(),
        b.data_ptr<float>(), dx.data_ptr<float>(), da.data_ptr<float>(),
        db.data_ptr<float>(), x.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, da, db};
}
