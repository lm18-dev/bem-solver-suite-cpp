#pragma once

/**
 * @file kernels.hpp
 * @brief 2D Inhomogeneous Helmholtz fundamental-solution kernels and single-element BEM
 *        integrals (regular, near-singular/high-k adaptive, and all-order log-factored
 *        singular for linear & quadratic isoparametric elements).
 *
 * Sign convention (aligned with J. Lobry & C. Broche, 1994, Eq. 6 & Eq. 9):
 *   Helmholtz fundamental solution:
 *     (nabla^2 + k^2) u_k*(r) + delta(r) = 0,   u_k*(r) = (i / 4) * H_0^(1)(k * r)
 *
 *   BEM kernels (K_G = -u_k*, K_H = -q_k*):
 *     K_G^(k)(r)    = -(i / 4) * H_0^(1)(k * |r|)
 *     K_H^(k)(r, n) = +(i * k / 4) * H_1^(1)(k * |r|) * (r . n) / |r|
 *
 *   Resonant meta-Helmholtz forcing kernels ((nabla^2 + k^2) K_V^(k) = u_k*):
 *     K_V^(k)(r)    = +(i * |r| / 8*k) * H_1^(1)(k * |r|)
 *     K_W^(k)(r, n) = +(i / 8) * H_0^(1)(k * |r|) * (r . n)
 *
 *   Inhomogeneous Helmholtz BIE:
 *     -c(xi) * u(xi) + PV int_Gamma u * K_H^(k) dGamma - int_Gamma q * K_G^(k) dGamma
 *       = int_Omega u_k*(x - xi) f(x) dOmega
 *
 *   When (nabla^2 + k^2) f = 0 (resonant boundary-only forcing), the RHS becomes:
 *     int_Gamma (f * K_W^(k) - (df/dn) * K_V^(k)) dGamma.
 *
 *   In the k -> 0 limit, all four kernels reduce smoothly to the R_0-scaled 2D Laplace
 *   and Poisson biharmonic kernels!
 */

#include "bem/symmetry.hpp"
#include "bem/types.hpp"

namespace bem {

// =============================================================================
// 1. Pointwise Helmholtz & Laplace Fundamental Kernels
// =============================================================================

/// Single-layer Helmholtz kernel K_G^(k)(r) = -(i / 4) * H_0^(1)(k * |r|).
/// Reduces to (1 / 2*pi) * ln(|r| / r_scale) when |k| == 0.
Complex kernel_G(const Vec2& r, Complex k, double r_scale = 1.0);

/// Double-layer Helmholtz kernel K_H^(k)(r, n) = (i * k / 4) * H_1^(1)(k * |r|) * (r . n) / |r|.
/// Reduces to (1 / 2*pi) * (r . n) / |r|^2 when |k| == 0.
Complex kernel_H(const Vec2& r, const Vec2& n, Complex k);

/// Resonant meta-Helmholtz kernel K_V^(k)(r) = (i * |r| / 8*k) * H_1^(1)(k * |r|).
/// Satisfies (nabla^2 + k^2) K_V^(k) = u_k* everywhere (reduces to biharmonic v* at k == 0).
Complex kernel_V(const Vec2& r, Complex k, double r_scale = 1.0);

/// Normal derivative of resonant meta-Helmholtz kernel:
/// K_W^(k)(r, n) = (i / 8) * H_0^(1)(k * |r|) * (r . n).
Complex kernel_W(const Vec2& r, const Vec2& n, Complex k, double r_scale = 1.0);

/// Pure Laplace double-layer kernel K_H^(0)(r, n) = (1 / 2*pi) * (r . n) / |r|^2,
/// used to evaluate the exact geometric free-term solid angle c_i = alpha_i / (2*pi).
double kernel_H_laplace(const Vec2& r, const Vec2& n);

// =============================================================================
// 2. Lobry & Broche (1994, p. 235) Pointwise Symmetrized Helmholtz Kernels
// =============================================================================

Complex symmetrized_kernel_G(const Vec2& xi, const Vec2& x, Complex k,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale = 1.0);

Complex symmetrized_kernel_H(const Vec2& xi, const Vec2& x, const Vec2& n_at_x, Complex k,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m);

Complex symmetrized_kernel_V(const Vec2& xi, const Vec2& x, Complex k,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale = 1.0);

Complex symmetrized_kernel_W(const Vec2& xi, const Vec2& x, const Vec2& n_at_x, Complex k,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale = 1.0);

// =============================================================================
// 3. Unified Single-Element Integrators (All-Order Log-Factored Singular / Adaptive Regular)
// =============================================================================

Complex integrate_element_G(ElementType met, LocalNode c, const Vec2& xi,
                            const ElementGeometry& elem, Complex k,
                            int n_gl = 16, double r_scale = 1.0);

Complex integrate_element_H(ElementType met, LocalNode c, const Vec2& xi,
                            const ElementGeometry& elem, Complex k,
                            double orientation_sign = 1.0, int n_gl = 16);

Complex integrate_element_V(ElementType met, LocalNode c, const Vec2& xi,
                            const ElementGeometry& elem, Complex k,
                            int n_gl = 16, double r_scale = 1.0);

Complex integrate_element_W(ElementType met, LocalNode c, const Vec2& xi,
                            const ElementGeometry& elem, Complex k,
                            double orientation_sign = 1.0, int n_gl = 16,
                            double r_scale = 1.0);

/// Pure Laplace double-layer element integral (for exact geometric solid angle c_i).
double integrate_element_H_laplace(ElementType met, LocalNode c, const Vec2& xi,
                                   const ElementGeometry& elem,
                                   double orientation_sign = 1.0, int n_gl = 16);

}  // namespace bem
