#pragma once

#include "kernel_lab/reference.hpp"

namespace kernel_lab {

// Successful calls neither allocate nor resize. Exact input/output aliasing is
// safe for elementwise addition; owning std::vectors cannot partially overlap.
inline void vector_add_into(const std::vector<float>& lhs,
                            const std::vector<float>& rhs,
                            std::vector<float>& output) {
    if (lhs.size() != rhs.size() || output.size() != lhs.size())
        throw std::invalid_argument("vector storage sizes differ");
    for (std::size_t index = 0; index < lhs.size(); ++index)
        output[index] = lhs[index] + rhs[index];
}

// Row-major MxK by KxN, double accumulation. Reject aliasing and validate every
// dimension/storage constraint before writing, including for empty matrices.
inline void matrix_multiply_into(const std::vector<float>& lhs,
                                 const std::vector<float>& rhs,
                                 std::vector<float>& output,
                                 std::size_t m, std::size_t k, std::size_t n) {
    const auto lhs_size = checked_matrix_size(m, k);
    const auto rhs_size = checked_matrix_size(k, n);
    const auto output_size = checked_matrix_size(m, n);
    if (lhs.size() != lhs_size || rhs.size() != rhs_size ||
        output.size() != output_size)
        throw std::invalid_argument("matrix storage does not match dimensions");
    if (&output == &lhs || &output == &rhs)
        throw std::invalid_argument("matrix output aliases input");
    // Preserve all validation above, but never iterate an empty output shape.
    if (output_size == 0) return;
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
}

} // namespace kernel_lab
