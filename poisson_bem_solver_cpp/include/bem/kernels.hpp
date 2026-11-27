#pragma once

/**
 * @file kernels.hpp
 * @brief 2D Laplace and Poisson fundamental-solution kernels and single-element BEM
 *        integrals (regular, near-singular, and singular for linear & quadratic elements).
 *
 * Sign convention (aligned with J. Lobry & C. Broche, 1994, Eq. 6 & Eq. 9):
 *   Laplace kernels (u* = -K_G, q* = -K_H):
 *     K_G(r)    = +(1 / 2*pi) * ln(|r| / R_0)
 *     K_H(r, n) = +(1 / 2*pi) * (r . n) / |r|^2
 *
 *   Poisson biharmonic kernels (nabla^2 v* = u*, Lobry & Broche Eq. 6):
 *     K_V(r)    = v*(r)      = (|r|^2 / 8*pi) * (1 - ln(|r| / R_0))
 *     K_W(r, n) = d(v*)/dn   = ((r . n) / 8*pi) * (1 - 2 * ln(|r| / R_0))
 *
 *   Poisson BIE for nabla^2 u = f (when nabla^2 f = 0):
 *     -c(xi) * u(xi) + PV int_Gamma u * K_H dGamma - int_Gamma q * K_G dGamma
 *       = int_Gamma (f * K_W - (df/dn) * K_V) dGamma
 *
 *   Interior evaluation (c(xi) = 1):
 *     u(xi) = int_Gamma (u * K_H - q * K_G) dGamma
 *           - int_Gamma (f * K_W - (df/dn) * K_V) dGamma
 */

#include "bem/symmetry.hpp"
#include "bem/types.hpp"

namespace bem {

// =============================================================================
// 1. Pointwise Laplace & Poisson Fundamental Kernels
// =============================================================================

/// Single-layer Laplace kernel K_G(r) = (1 / 2*pi) * ln(|r| / r_scale).
double kernel_G(const Vec2& r, double r_scale = 1.0);

/// Double-layer Laplace kernel K_H(r, n) = (1 / 2*pi) * (r . n) / |r|^2.
double kernel_H(const Vec2& r, const Vec2& n);

/// Poisson biharmonic kernel K_V(r) = v*(r) = (|r|^2 / 8*pi) * (1 - ln(|r| / r_scale)).
/// Satisfies nabla^2 K_V = -K_G = u* everywhere (including with arbitrary R_0 scaling!).
double kernel_V(const Vec2& r, double r_scale = 1.0);

/// Normal derivative of Poisson biharmonic kernel:
/// K_W(r, n) = dv*/dn = ((r . n) / 8*pi) * (1 - 2 * ln(|r| / r_scale)).
double kernel_W(const Vec2& r, const Vec2& n, double r_scale = 1.0);

// =============================================================================
// 2. Lobry & Broche (1994, p. 235) Pointwise Symmetrized Kernels
// =============================================================================

Complex symmetrized_kernel_G(const Vec2& xi, const Vec2& x,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale = 1.0);

Complex symmetrized_kernel_H(const Vec2& xi, const Vec2& x, const Vec2& n_at_x,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m);

Complex symmetrized_kernel_V(const Vec2& xi, const Vec2& x,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale = 1.0);

Complex symmetrized_kernel_W(const Vec2& xi, const Vec2& x, const Vec2& n_at_x,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale = 1.0);

// =============================================================================
// 3. Singular Element Integrals (Linear Analytical & Quadratic Factored)
// =============================================================================

double findG_lin_singular(const ElementGeometry& elem, LocalNode c,
                          LocalNode singular_node, double r_scale = 1.0);

double findG_quad_singular(const ElementGeometry& elem, LocalNode c,
                           LocalNode singular_node, int n_gl = 20, double r_scale = 1.0);

double findH_quad_singular(const ElementGeometry& elem, LocalNode c,
                           LocalNode singular_node, double orientation_sign = 1.0, int n_gl = 16);

/// Exact analytical singular K_V integral on a straight linear element of length L:
///   - Self node (c == singular_node):  L^3 / (96*pi) * (19/12 - ln(L / r_scale))
///   - Adj  node (c != singular_node):  L^3 / (32*pi) * ( 5/4  - ln(L / r_scale))
double findV_lin_singular(const ElementGeometry& elem, LocalNode c,
                          LocalNode singular_node, double r_scale = 1.0);

/// High-accuracy singular K_V integral on a curved quadratic element via exact r = (t-t0)*q(t) split.
double findV_quad_singular(const ElementGeometry& elem, LocalNode c,
                           LocalNode singular_node, int n_gl = 20, double r_scale = 1.0);

/// High-accuracy singular K_W integral on a curved quadratic element via exact r.n factorization.
double findW_quad_singular(const ElementGeometry& elem, LocalNode c,
                           LocalNode singular_node, double orientation_sign = 1.0,
                           int n_gl = 20, double r_scale = 1.0);

// =============================================================================
// 4. Unified Single-Element Integrators (Auto Singular / Adaptive Near-Singular / Regular)
// =============================================================================

double integrate_element_G(ElementType met, LocalNode c, const Vec2& xi,
                           const ElementGeometry& elem, int n_gl = 16, double r_scale = 1.0);

double integrate_element_H(ElementType met, LocalNode c, const Vec2& xi,
                           const ElementGeometry& elem, double orientation_sign = 1.0, int n_gl = 16);

double integrate_element_V(ElementType met, LocalNode c, const Vec2& xi,
                           const ElementGeometry& elem, int n_gl = 16, double r_scale = 1.0);

double integrate_element_W(ElementType met, LocalNode c, const Vec2& xi,
                           const ElementGeometry& elem, double orientation_sign = 1.0,
                           int n_gl = 16, double r_scale = 1.0);

}  // namespace bem
