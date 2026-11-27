#pragma once

/**
 * @file kernels.hpp
 * @brief 2D Laplace fundamental-solution kernels and single-element BEM integrals
 *        (regular, near-singular, and singular for both linear and quadratic elements).
 *
 * Ports, unifies, and fixes the original MATLAB kernel/integration files:
 *   - `intG.m` / `intG_sym.m`      -> `kernel_G()`
 *   - `intH.m`                     -> `kernel_H()`
 *   - `findG_lin_s.m`              -> `findG_lin_singular()` (now exact for BOTH self and adjacent nodes!)
 *   - `findG_par_s.m`              -> `findG_quad_singular()` (exact split, works for all c in {1,2,3}!)
 *   - (missing) `findG.m`/`findH.m`-> `integrate_element_G()` / `integrate_element_H()`
 *
 * Sign convention (identical to the MATLAB BIE):
 *   Single-layer kernel: K_G(r)    = +(1 / (2*pi)) * ln(|r|)             [= -u*]
 *   Double-layer kernel: K_H(r, n) = +(1 / (2*pi)) * (r . n) / |r|^2     [= -q*]
 *   Boundary Integral Equation:
 *       -c(xi) * u(xi) + PV int_Gamma u(x) K_H(x - xi, n(x)) dGamma
 *                      =    int_Gamma q(x) K_G(x - xi)       dGamma
 *   Interior evaluation (c(xi) = 1):
 *       u(xi) = int_Gamma u(x) K_H dGamma - int_Gamma q(x) K_G dGamma
 */

#include "bem/symmetry.hpp"
#include "bem/types.hpp"

namespace bem {

/// Evaluates the scaled single-layer logarithmic kernel K_G(r) = (1 / 2*pi) * ln(|r| / r_scale).
/// Choosing r_scale > diam(Omega) eliminates the classic 2D Gamma-contour singularity
/// (where unscaled ln|r| becomes non-invertible on domains of unit logarithmic capacity,
/// such as the unit circle R = 1), while leaving the BIE mathematically unchanged since
/// int_Gamma q dGamma = 0 for all harmonic functions.
double kernel_G(const Vec2& r, double r_scale = 1.0);

/// Evaluates the double-layer normal-derivative kernel K_H(r, n) = (1 / 2*pi) * (r.n)/|r|^2.
/// Replaces the original MATLAB `cos(angle(n_c) - angle(r_c)) / abs(r_c)` with an exact,
/// faster, and more accurate dot-product formula.
double kernel_H(const Vec2& r, const Vec2& n);

/**
 * @brief Evaluates Lobry & Broche's (1994, p. 235) pointwise symmetrized single-layer kernel:
 *        w^(nu)_{l,m,i}(x) = P^(nu)_{l,m} w_i(x)
 *                          = (d_nu / n_G) * sum_{g in G} conj(D^(nu)_{l,m}(g)) * K_G(g^{-1}*x - xi).
 *
 * IMPORTANT (fixing the MATLAB author's misreading of Lobry & Broche Eq. 9):
 *   In Eq. (9), this projected kernel appears CONJUGATED and MULTIPLIED by (n_G / d_nu):
 *       (n_G / d_nu) * conj(w^(nu)_{l,m,i}(x)) = sum_{g in G} D^(nu)_{l,m}(g) * K_G(g^{-1}*x - xi)
 *                                              = sum_{s in G} conj(D^(nu)_{m,l}(s)) * K_G(s*x - xi).
 */
Complex symmetrized_kernel_G(const Vec2& xi,
                             const Vec2& x,
                             const SymmetryGroup& group,
                             const Irrep& irrep,
                             int l,
                             int m,
                             double r_scale = 1.0);

/**
 * @brief Evaluates Lobry & Broche's (1994, p. 235) pointwise symmetrized double-layer kernel:
 *        dw^(nu)_{l,m,i}/dn(x) = (d_nu / n_G) * sum_{g in G} conj(D^(nu)_{l,m}(g)) *
 *                                K_H(g^{-1}*x - xi, n_out(g^{-1}*x)).
 *
 * Properly maps the outward unit normal `n_at_x` by g^{-1} (which preserves outwardness
 * for BOTH rotations and reflections, fixing the MATLAB reflection-normal inversion bug!).
 */
Complex symmetrized_kernel_H(const Vec2& xi,
                             const Vec2& x,
                             const Vec2& n_at_x,
                             const SymmetryGroup& group,
                             const Irrep& irrep,
                             int l,
                             int m);

/**
 * @brief Exact analytical singular G-integral on a straight linear element:
 *        integral_{-1}^{+1} N_c(t) * (1 / 2*pi) * ln(|x(t) - x(t0)| / r_scale) * |J(t)| dt.
 *
 *   - When `c == singular_node`:     L / (4*pi) * (ln(L / r_scale) - 1.5)
 *   - When `c != singular_node`:     L / (4*pi) * (ln(L / r_scale) - 0.5)
 */
double findG_lin_singular(const ElementGeometry& elem,
                          LocalNode c,
                          LocalNode singular_node,
                          double r_scale = 1.0);

/**
 * @brief High-accuracy singular G-integral on a curved quadratic element:
 *        integral_{-1}^{+1} N_c(t) * (1 / 2*pi) * ln(|p(t) - p(t0)| / r_scale) * |J(t)| dt.
 *
 * Uses the exact quadratic factorization:
 *     p(t) - p(t0) = (t - t0) * q(t),   q(t) = p'(t0) + 0.5*(t - t0)*p''
 * so ln(|p(t) - p(t0)| / r_scale) = ln|t - t0| + ln(|q(t)| / r_scale).
 */
double findG_quad_singular(const ElementGeometry& elem,
                           LocalNode c,
                           LocalNode singular_node,
                           int n_gl = 20,
                           double r_scale = 1.0);

/**
 * @brief Exact singular H-integral on a curved quadratic element:
 *        PV integral_{-1}^{+1} N_c(t) * K_H(p(t) - p(t0), n(t)) * |J(t)| dt.
 *
 * Key mathematical identity (cancelling 0/0 analytically!):
 *   Since n(t) . p'(t) = 0, expanding p(t) - p(t0) around t0 yields:
 *       (p(t) - p(t0)) . n(t) = -0.5 * (t - t0)^2 * (n(t) . p'')
 *   and |p(t) - p(t0)|^2 = (t - t0)^2 * |q(t)|^2.
 *   Therefore the (t - t0)^2 factors cancel EXACTLY:
 *       K_H(t) = -(1 / (4*pi)) * (n(t) . p'') / |q(t)|^2,
 *   which is completely smooth and finite everywhere on [-1, 1] (zero for straight lines)!
 */
double findH_quad_singular(const ElementGeometry& elem,
                           LocalNode c,
                           LocalNode singular_node,
                           double orientation_sign = 1.0,
                           int n_gl = 16);

/**
 * @brief Computes the BEM single-layer element integral:
 *        integral_{-1}^{+1} N_c(t) * K_G(x(t) - xi) * |J(t)| dt.
 *
 * Automatically detects whether `xi` coincides with a node of `elem` (singular case),
 * lies close to `elem` (near-singular adaptive subdivision), or is well-separated
 * (standard Gauss-Legendre quadrature).
 */
double integrate_element_G(ElementType met,
                           LocalNode c,
                           const Vec2& xi,
                           const ElementGeometry& elem,
                           int n_gl = 16,
                           double r_scale = 1.0);

/**
 * @brief Computes the BEM double-layer element integral:
 *        integral_{-1}^{+1} N_c(t) * K_H(x(t) - xi, n(t)) * |J(t)| dt.
 *
 * Automatically dispatches to the exact singular formula (0 for linear, curvature-factored
 * smooth integral for curved quadratic), adaptive subdivision for near-singular points,
 * or standard Gauss-Legendre quadrature.
 *
 * `orientation_sign` MUST be +1.0 for original/rotated elements and -1.0 for reflected elements.
 */
double integrate_element_H(ElementType met,
                           LocalNode c,
                           const Vec2& xi,
                           const ElementGeometry& elem,
                           double orientation_sign = 1.0,
                           int n_gl = 16);

/**
 * @brief Computes the total unweighted double-layer integral over a single element:
 *        integral_{-1}^{+1} K_H(x(t) - xi, n(t)) * |J(t)| dt.
 *
 * Used to compute the exact geometric free-term coefficient c(xi) = alpha / (2*pi)
 * by summing over the full closed boundary Gamma = U_{g in G} g(Gamma_0).
 */
double integrate_element_H_unit(ElementType met,
                                const Vec2& xi,
                                const ElementGeometry& elem,
                                double orientation_sign = 1.0,
                                int n_gl = 16);

}  // namespace bem
