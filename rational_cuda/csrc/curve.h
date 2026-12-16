#pragma once

// The same scalar arithmetic is compiled for the native tests and for CUDA.
#ifdef __CUDACC__
#define RATIONAL_INLINE __host__ __device__ __forceinline__
#else
#define RATIONAL_INLINE inline
#endif

namespace rational {

constexpr int numerator_size = 5;
constexpr int denominator_size = 4;
constexpr int count = numerator_size + denominator_size;

template <class T>
RATIONAL_INLINE T magnitude(T q) {
    return q < T(0) ? -q : q;
}

// Coefficients are in ascending order. Q has no constant coefficient.
template <class T>
RATIONAL_INLINE T evaluate(T x, const T* a, const T* b) {
    T p = a[4];
    T q = b[3];
    for (int i = 3; i > 0; --i) {
        p = p * x + a[i];
        q = q * x + b[i - 1];
    }
    return (p * x + a[0]) / (T(1) + magnitude(q * x));
}

// Return the input gradient and add this element's contributions to the
// caller's local buffer [da_0, ..., da_4, db_1, ..., db_4].
template <class T>
RATIONAL_INLINE T accumulate(T x, T upstream, const T* a, const T* b, T* sums) {
    T p = a[4], dp = T(0);
    T q = b[3], dq = T(0);
    for (int i = 3; i >= 0; --i) {
        dp = dp * x + p;
        p = p * x + a[i];
        dq = dq * x + q;
        q = q * x + (i == 0 ? T(0) : b[i - 1]);
    }

    const T inv = T(1) / (T(1) + magnitude(q));
    const T sign = T((q > T(0)) - (q < T(0)));
    const T grad_p = upstream * inv;
    const T grad_q = -grad_p * (p * inv) * sign;

    T power = T(1);
    sums[0] += grad_p;
    for (int i = 1; i < numerator_size; ++i) {
        power *= x;
        sums[i] += grad_p * power;
        sums[numerator_size + i - 1] += grad_q * power;
    }
    return grad_p * dp + grad_q * dq;
}

}  // namespace rational
#undef RATIONAL_INLINE
