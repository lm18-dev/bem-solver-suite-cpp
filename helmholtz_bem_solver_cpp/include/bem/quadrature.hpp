#pragma once

/**
 * @file quadrature.hpp
 * @brief High-accuracy numerical integration rules for BEM element integrals.
 *
 * Provides:
 *   1. Arbitrary-order Gauss-Legendre quadrature on [-1, 1] (for smooth integrands).
 *   2. High-precision logarithmic-singularity quadrature for integrals of the form
 *        integral_0^1 g(u) * ln(u) du
 *      used in the exact singularity-split evaluation of singular quadratic G integrals.
 */

#include <functional>
#include <vector>

namespace bem {

/**
 * @brief Nodes and weights of a 1D quadrature rule on [-1, 1].
 */
struct GaussRule {
    std::vector<double> nodes;
    std::vector<double> weights;
};

/**
 * @brief Returns (and caches) an n-point Gauss-Legendre quadrature rule on [-1, 1].
 *
 * Nodes are the roots of the Legendre polynomial P_n(x), computed to machine precision
 * (~1e-16) via Newton-Raphson iteration. Exact for polynomials of degree <= 2n - 1.
 */
const GaussRule& gauss_legendre(int n);

/**
 * @brief Evaluates integral_0^1 g(u) * ln(u) du to near-machine precision (~1e-15).
 *
 * Method (analytic leading subtraction + cubic Duffy regularization):
 *   1. Subtract the constant g(0) and integrate it analytically:
 *        integral_0^1 g(0) * ln(u) du = -g(0).
 *   2. On the remainder integral_0^1 [g(u) - g(0)] * ln(u) du, substitute u = s^3
 *      (du = 3*s^2 ds, ln(u) = 3*ln(s)):
 *        = 9 * integral_0^1 [g(s^3) - g(0)] * s^2 * ln(s) ds.
 *      Since g(s^3) - g(0) = O(s^3), the integrand behaves as O(s^5 * ln(s)) near s = 0,
 *      which is C^4 smooth and integrated to ~1e-16 by Gauss-Legendre quadrature!
 */
double integrate_log_01(const std::function<double(double)>& g, int n_gl = 24);

}  // namespace bem
