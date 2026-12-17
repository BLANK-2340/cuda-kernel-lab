#include "kernel_lab/reference.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    const std::vector<std::size_t> sizes = {
        0, 1, 2, 31, 32, 33, 255, 256, 257, 511, 512, 513,
        1023, 1024, 1025, 65535, 65536, 65537, 1000003};
    for (const std::size_t n : sizes) {
        std::vector<float> values(n);
        double expected = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const int numerator = static_cast<int>((i * 37 + 11) % 257) - 128;
            values[i] = static_cast<float>(numerator) / 16.0f;
            expected += static_cast<double>(numerator) / 16.0;
        }
        require(kernel_lab::reduce_sum(values) == expected, "dyadic reduction mismatch");
    }

    require(kernel_lab::reduce_sum({16777216.f, 1.f, -16777216.f}) == 1.0,
            "double accumulator lost cancellation residual");
    const float large = std::numeric_limits<float>::max();
    require(kernel_lab::reduce_sum({large, 1.0f, -large}) == 1.0,
            "reference lost unit residual between opposing maximum floats");

    // The two extreme inputs cancel exactly, so the remaining term is an
    // independent oracle, including when it is a float subnormal.
    const float tiny = std::numeric_limits<float>::denorm_min();
    for (const float residual : {-1.0f, -tiny, tiny, 1.0f}) {
        std::vector<float> terms{-large, residual, large};
        do {
            const auto before = terms;
            const double result = kernel_lab::reduce_sum(terms);
            require(result == static_cast<double>(residual),
                    "permuted extreme cancellation residual mismatch");
            require(terms == before, "reduction modified input terms");
            require(kernel_lab::reduce_sum(terms) == result,
                    "reduction was not repeatable for the same input order");
        } while (std::next_permutation(terms.begin(), terms.end()));
    }

    // All large terms cancel. The exact count of small terms sets the sum.
    const std::size_t blocks = 4097;
    std::vector<float> grouped(blocks, large);
    grouped.insert(grouped.end(), blocks, -0.125f);
    grouped.insert(grouped.end(), blocks, -large);
    require(kernel_lab::reduce_sum(grouped) == -512.125,
            "grouped cancellation lost small terms");

    require(std::isinf(kernel_lab::reduce_sum({1.0f, INFINITY})),
            "positive infinity was not propagated");
    require(std::isnan(kernel_lab::reduce_sum({1.0f, NAN})),
            "NaN was not propagated");
    const double inf = std::numeric_limits<double>::infinity();
    require(kernel_lab::reduce_sum({INFINITY, 2.0f, INFINITY}) == inf,
            "same-sign positive infinities were not preserved");
    require(kernel_lab::reduce_sum({-INFINITY, 2.0f, -INFINITY}) == -inf,
            "same-sign negative infinities were not preserved");
    require(std::isnan(kernel_lab::reduce_sum({INFINITY, -INFINITY})),
            "opposing infinities did not produce NaN");
    require(std::isnan(kernel_lab::reduce_sum({-INFINITY, NAN, large})),
            "NaN did not propagate after infinity");
    std::cout << "PASS: 19 reduction sizes, 24 cancellation permutations, "
                 "grouped cancellation and special values\n";
}
