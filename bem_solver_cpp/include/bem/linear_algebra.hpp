#pragma once

/**
 * @file linear_algebra.hpp
 * @brief Self-contained dense complex linear system solver (LU factorization with
 *        partial pivoting), replacing MATLAB's `A \ B`.
 *
 * Why complex LU?
 *   - For real-valued symmetry groups (C_1, C_s, D_n), matrices have zero imaginary part
 *     and complex LU solves them identically to real LU.
 *   - For cyclic rotational groups C_n (n >= 3), the 1D irreps are complex roots of unity
 *     exp(i * 2*pi*k*m/n), so the reduced BEM matrices are complex-valued.
 *   - Separating `factorize()` from `solve()` allows a 2D irrep system (e.g., E in D_3)
 *     to be factorized ONCE and solved for both right-hand sides (p = 0, 1) in O(N^2).
 */

#include "bem/types.hpp"

#include <cstddef>
#include <vector>

namespace bem {

/**
 * @brief Dense square complex matrix in row-major storage.
 */
struct ComplexMatrix {
    std::size_t n = 0;
    std::vector<Complex> data;

    ComplexMatrix() = default;
    explicit ComplexMatrix(std::size_t n_) : n(n_), data(n_ * n_, Complex(0.0, 0.0)) {}

    Complex& operator()(std::size_t r, std::size_t c) { return data[r * n + c]; }
    const Complex& operator()(std::size_t r, std::size_t c) const { return data[r * n + c]; }
};

/**
 * @brief LU factorization with partial pivoting: P * A = L * U.
 */
struct LUFactorization {
    std::size_t n = 0;
    ComplexMatrix lu;            ///< Combined L (unit diagonal) and U factors
    std::vector<std::size_t> piv; ///< Row permutation indices

    /// Factorizes square matrix A. Throws std::runtime_error if A is singular.
    static LUFactorization factorize(const ComplexMatrix& A);

    /// Solves A * x = b using the precomputed LU factors.
    std::vector<Complex> solve(const std::vector<Complex>& b) const;
};

}  // namespace bem
