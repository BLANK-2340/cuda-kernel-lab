#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace kernel_lab {
inline std::vector<float> vector_add(const std::vector<float>& a,
                                     const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::invalid_argument("vector sizes differ");
    std::vector<float> out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
    return out;
}
// Neumaier-style compensated double sum; one pass and constant extra space.
inline double reduce_sum(const std::vector<float>& a) {
    double sum = 0.0;
    double correction = 0.0;
    for (float x : a) {
        const double term = static_cast<double>(x);
        const double next = sum + term;
        // Do not subtract infinities when tracking rounding error. Continue
        // ordinary addition so +inf followed by -inf still becomes NaN.
        if (std::isfinite(next)) {
            correction += std::abs(sum) >= std::abs(term)
                              ? (sum - next) + term
                              : (term - next) + sum;
        }
        sum = next;
    }
    return sum + correction;
}

inline std::size_t checked_matrix_size(std::size_t rows, std::size_t columns) {
    if (columns != 0 && rows > std::numeric_limits<std::size_t>::max() / columns)
        throw std::length_error("matrix dimensions overflow");
    return rows * columns;
}

// Row-major MxK by KxN reference. Double accumulation makes this a useful
// oracle for float GPU kernels without claiming exact real-number arithmetic.
inline std::vector<float> matrix_multiply(const std::vector<float>& lhs,
                                          const std::vector<float>& rhs,
                                          std::size_t m,
                                          std::size_t k,
                                          std::size_t n) {
    const std::size_t lhs_size = checked_matrix_size(m, k);
    const std::size_t rhs_size = checked_matrix_size(k, n);
    const std::size_t output_size = checked_matrix_size(m, n);
    if (lhs.size() != lhs_size || rhs.size() != rhs_size)
        throw std::invalid_argument("matrix storage does not match dimensions");
    std::vector<float> output(output_size, 0.0f);
    // Empty output is valid even when m is very large. Do not traverse rows
    // that cannot contain any output elements (including in debug builds).
    if (output_size == 0) return output;
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t column = 0; column < n; ++column) {
            double sum = 0.0;
            double correction = 0.0;
            for (std::size_t inner = 0; inner < k; ++inner) {
                const double term = static_cast<double>(lhs[row * k + inner]) *
                                    static_cast<double>(rhs[inner * n + column]);
                const double next = sum + term;
                if (std::isfinite(next))
                    correction += std::abs(sum) >= std::abs(term)
                                      ? (sum - next) + term : (term - next) + sum;
                sum = next;
            }
            output[row * n + column] = static_cast<float>(sum + correction);
        }
    }
    return output;
}
} // namespace kernel_lab
