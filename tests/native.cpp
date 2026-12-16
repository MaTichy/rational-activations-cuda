// Run the same per-element arithmetic as the CUDA kernels on the host.
#include <iomanip>
#include <iostream>
#include <limits>
#include "curve.h"

template <class T>
int run() {
    T a[rational::numerator_size], b[rational::denominator_size];
    T sums[rational::count] = {};
    for (auto& v : a) if (!(std::cin >> v)) return 1;
    for (auto& v : b) if (!(std::cin >> v)) return 1;
    std::cout << std::setprecision(std::numeric_limits<T>::max_digits10);
    T x, g;
    while (std::cin >> x >> g) {
        std::cout << rational::evaluate(x, a, b) << ' '
                  << rational::accumulate(x, g, a, b, sums) << '\n';
    }
    for (auto v : sums) std::cout << v << ' ';
    std::cout << '\n';
    return 0;
}

int main(int argc, char**) {
    return argc == 1 ? run<double>() : run<float>();
}
