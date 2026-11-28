#pragma once

/**
 * @file bessel.hpp
 * @brief Zero-dependency, 15-digit accurate complex Bessel and Hankel functions
 *        J_0(z), J_1(z), Y_0(z), Y_1(z), H_0^(1)(z), H_1^(1)(z) for 2D Helmholtz BEM.
 *
 * Supports the entire complex wavenumber domain:
 *   - Real k > 0          (oscillatory acoustic / electromagnetic Helmholtz)
 *   - Purely imaginary    k = i * kappa (modified / screened Helmholtz: K_0, K_1)
 *   - Damped complex      k = k_r + i * k_i (k_i > 0)
 *
 * Also provides exact log-singularity-subtracted regular parts S_G(k, r) and S_H_rad(k, r)
 * for machine-precision singular BEM element integration on linear and curved quadratic elements.
 */

#include "bem/types.hpp"

namespace bem {

/// Normalizes a wavenumber k so that Im(k) >= 0 (and if Im(k) == 0, Re(k) >= 0),
/// preserving k^2 identically while ensuring H_nu^(1)(kr) decays (never blows up).
Complex normalize_wavenumber(Complex k);

/// Hankel function of the first kind H_0^(1)(z) = J_0(z) + i * Y_0(z) for Im(z) >= 0, z != 0.
Complex hankel_H0_1(Complex z);

/// Hankel function of the first kind H_1^(1)(z) = J_1(z) + i * Y_1(z) for Im(z) >= 0, z != 0.
Complex hankel_H1_1(Complex z);

/// Bessel function of the first kind J_0(z) for arbitrary complex z.
Complex bessel_J0(Complex z);

/// Bessel function of the first kind J_1(z) for arbitrary complex z.
Complex bessel_J1(Complex z);

/// Bessel function of the second kind (Neumann) Y_0(z) for Im(z) >= 0, z != 0.
Complex bessel_Y0(Complex z);

/// Bessel function of the second kind (Neumann) Y_1(z) for Im(z) >= 0, z != 0.
Complex bessel_Y1(Complex z);

/**
 * @brief Exact smooth remainder of the Helmholtz single-layer kernel after subtracting
 *        ALL logarithmic singularities:
 *
 *     K_G^(k)(r) = -(i / 4) * H_0^(1)(k * r)
 *                = (1 / 2*pi) * J_0(k * r) * ln(r) + helmholtz_G_smooth(k, r)
 *
 * Because Y_0(z) = (2/pi)*(ln(z/2) + gamma)*J_0(z) + Y_0_tilde(z) with Y_0_tilde entire,
 * `helmholtz_G_smooth(k, r)` is C^infinity entire analytic in r^2 at r = 0!
 */
Complex helmholtz_G_smooth(Complex k, double r);

/**
 * @brief Exact smooth radial factor of the Helmholtz double-layer kernel after subtracting
 *        BOTH the Laplace 1/r Cauchy singularity AND all r^(2m+1) ln(r) singularities:
 *
 *     K_H^(k)(r, n) = (i * k / 4) * H_1^(1)(k * r) * (r . n) / r
 *                   = (1 / 2*pi) * (r . n) / r^2
 *                   - (k / 2*pi) * (J_1(k*r) / r) * (r . n) * ln(r)
 *                   + helmholtz_H_smooth_factor(k, r) * (r . n)
 *
 * `helmholtz_H_smooth_factor(k, r)` is C^infinity entire analytic in r^2 at r = 0, with
 * finite limit at r = 0 equal to (k^2 / 4) * (i/2 - (1/pi)*(ln(k/2) + gamma - 1/2)).
 */
Complex helmholtz_H_smooth_factor(Complex k, double r);

/**
 * @brief Exact smooth evaluation of J_1(k * r) / r, finite at r = 0 with limit k / 2.
 */
Complex bessel_J1_over_r(Complex k, double r);

/**
 * @brief Exact smooth remainder of the resonant meta-Helmholtz kernel K_V^(k)(r):
 *
 *     K_V^(k)(r) = (i * r / 8*k) * H_1^(1)(k * r)
 *                = -(r / 4*pi*k) * J_1(k * r) * ln(r) + helmholtz_V_smooth(k, r)
 *
 * `helmholtz_V_smooth(k, r)` is C^infinity entire analytic in r^2 at r = 0, with finite
 * limit at r = 0 equal to 1 / (4 * pi * k^2).
 */
Complex helmholtz_V_smooth(Complex k, double r);

}  // namespace bem
