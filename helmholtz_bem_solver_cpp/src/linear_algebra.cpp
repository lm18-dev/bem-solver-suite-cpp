#include "bem/linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bem {

LUFactorization LUFactorization::factorize(const ComplexMatrix& A) {
    LUFactorization fac;
    fac.n = A.n;
    fac.lu = A;
    fac.piv.resize(A.n);
    for (std::size_t i = 0; i < A.n; ++i) {
        fac.piv[i] = i;
    }

    const std::size_t n = A.n;
    for (std::size_t k = 0; k < n; ++k) {
        // Partial pivoting: select row p >= k maximizing |lu(p, k)|.
        std::size_t p = k;
        double max_abs = std::abs(fac.lu(k, k));
        for (std::size_t i = k + 1; i < n; ++i) {
            const double val = std::abs(fac.lu(i, k));
            if (val > max_abs) {
                max_abs = val;
                p = i;
            }
        }

        if (max_abs < 1e-14) {
            throw std::runtime_error(
                "LUFactorization::factorize: matrix is singular or nearly singular "
                "(check for pure Neumann BCs without a constraint or duplicate nodes).");
        }

        // Swap row k with pivot row p.
        if (p != k) {
            std::swap(fac.piv[k], fac.piv[p]);
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(fac.lu(k, j), fac.lu(p, j));
            }
        }

        // Gaussian elimination below pivot (k, k).
        const Complex pivot = fac.lu(k, k);
        for (std::size_t i = k + 1; i < n; ++i) {
            const Complex factor = fac.lu(i, k) / pivot;
            fac.lu(i, k) = factor;  // Store L(i, k) in lower triangle
            for (std::size_t j = k + 1; j < n; ++j) {
                fac.lu(i, j) -= factor * fac.lu(k, j);
            }
        }
    }

    return fac;
}

std::vector<Complex> LUFactorization::solve(const std::vector<Complex>& b) const {
    if (b.size() != n) {
        throw std::invalid_argument("LUFactorization::solve: RHS size mismatch.");
    }

    // Step 1: Apply row permutation P * b.
    std::vector<Complex> y(n);
    for (std::size_t i = 0; i < n; ++i) {
        y[i] = b[piv[i]];
    }

    // Step 2: Forward substitution L * y = P * b (L has unit diagonal).
    for (std::size_t i = 0; i < n; ++i) {
        Complex sum = y[i];
        for (std::size_t j = 0; j < i; ++j) {
            sum -= lu(i, j) * y[j];
        }
        y[i] = sum;
    }

    // Step 3: Back substitution U * x = y.
    std::vector<Complex> x(n);
    for (std::size_t i = n; i-- > 0;) {
        Complex sum = y[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            sum -= lu(i, j) * x[j];
        }
        x[i] = sum / lu(i, i);
    }

    return x;
}

}  // namespace bem
