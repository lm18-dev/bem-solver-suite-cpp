#pragma once

/**
 * @file forcing.hpp
 * @brief Meshless Particular Solution (MPS / Dual Reciprocity Method) engine for
 *        arbitrary inhomogeneous Helmholtz forcing f(x, y) in (nabla^2 + k^2) u = f,
 *        with full Lobry & Broche (1994) group-theoretic symmetry reduction!
 *
 * Mathematical principle (Muleshkov, Golberg & Chen 1999 + Lobry & Broche 1994):
 *   We interpolate f(x, y) on M scattered collocation centers {c_k} (boundary nodes +
 *   interior points, NO volume mesh needed!) using Quartic Thin-Plate Splines augmented
 *   with quadratic polynomials:
 *
 *     f(x) approx sum_{k=1}^M alpha_k * psi(|x - c_k|)
 *               + a_0 + a_1*x + a_2*y + a_3*x^2 + a_4*x*y + a_5*y^2
 *
 *   where psi(r) = r^4 * ln(r) has the EXACT analytical Helmholtz particular solution
 *   (nabla^2 + k^2) u_hat_2(r; k) = r^4 * ln(r):
 *     - Small/moderate |k*r|: zero-cancellation telescoping power series
 *         u_hat_2(r; k) = r^6 * sum_{j=0}^inf (-1)^j / ((j+3)!)^2 * (k*r/2)^{2j} * (ln r + 3/2 - H_{j+3})
 *       which reduces smoothly to (r^6 / 36) * (ln r - 1/3) as k -> 0!
 *     - Larger |k*r|: exact closed form in terms of J_0(kr), Y_0(kr) (or decaying H_0^(1)(kr)
 *       when Im(k) > 0, preventing exponential overflow in modified/damped Helmholtz!).
 *   Every augmenting polynomial p_r in span{1, x, y, x^2, xy, y^2} likewise has an exact
 *   closed-form Helmholtz particular solution.
 *
 * Group-theoretic symmetry reduction (`HelmholtzParticularSolution::fit_symmetric`):
 *   Because psi(|g*x - g*y|) = psi(|x - y|) and P_2 is G-invariant, the augmented RBF
 *   saddle-point system block-diagonalizes into independent irrep blocks (A_1, A_2, E, ...)
 *   on ONLY the fundamental-cell centers Omega_0, delivering the full O(n_G^3 / sum d_nu^3)
 *   factorization speedup!
 */

#include "bem/symmetry.hpp"
#include "bem/types.hpp"

#include <functional>
#include <utility>
#include <vector>

namespace bem {

/**
 * @brief Fitted meshless RBF particular solution u_p(x) satisfying
 *        (nabla^2 + k^2) u_p(x) approx f(x).
 */
struct HelmholtzParticularSolution {
    std::vector<Vec2> centers;       ///< Unique full-domain RBF collocation centers c_k
    std::vector<Complex> weights;    ///< RBF weights alpha_k
    std::vector<Complex> poly_coeff; ///< Polynomial coefficients [a0..a5] (or [a0..a2])
    Complex wavenumber = Complex(0.0, 0.0); ///< Normalized wavenumber k (Im(k) >= 0)
    bool quartic_tps = true;         ///< true: r^4*ln(r) + deg-2 poly; false: r^2*ln(r) + deg-1 poly
    bool use_hankel_basis = false;   ///< true for strongly damped/modified Helmholtz (Im(k)*R > 2.5)
    bool use_small_k_poly = false;   ///< true when |k|*R < 0.5 (smooth k -> 0 polynomial branch)

    /// Standard full-domain RBF fit (no symmetry assumption on `centers_in`).
    static HelmholtzParticularSolution fit(
        const std::vector<Vec2>& centers_in,
        Complex wavenumber,
        const std::function<Complex(const Vec2&)>& f_func);

    /**
     * @brief Group-theoretically symmetry-reduced RBF fit using ONLY fundamental-cell
     *        centers `cell_centers` in Omega_0!
     *
     * Solves decoupled irrep saddle-point blocks (one LU factorization per irrep nu)
     * following Lobry & Broche (1994), matching `fit()` on U_g g(cell_centers) to ~1e-13!
     */
    static HelmholtzParticularSolution fit_symmetric(
        const std::vector<Vec2>& cell_centers,
        const SymmetryGroup& group,
        Complex wavenumber,
        const std::function<Complex(const Vec2&)>& f_func);

    /// Evaluates the interpolated forcing approximation f_approx(x).
    Complex eval_forcing(const Vec2& x) const;

    /// Evaluates the exact analytical Helmholtz particular potential u_p(x).
    Complex eval_u(const Vec2& x) const;

    /// Evaluates the exact analytical gradient (du_p/dx, du_p/dy) at x.
    std::pair<Complex, Complex> eval_grad_u(const Vec2& x) const;

    /// Evaluates the outward normal flux q_p(x) = grad(u_p)(x) . n.
    Complex eval_q(const Vec2& x, const Vec2& outward_normal) const;
};

/// Evaluates the exact analytical Helmholtz particular solution u_hat_2(r; k)
/// satisfying (nabla^2 + k^2) u_hat_2 = r^4 * ln(r) and its radial gradient factor
/// (1/r) * d(u_hat_2)/dr. Exposed for unit testing and diagnostics.
std::pair<Complex, Complex> eval_quartic_tps_helmholtz_basis(double r, Complex k,
                                                             bool use_hankel_basis);

/// Evaluates the exact analytical Helmholtz particular solution u_hat_1(r; k)
/// satisfying (nabla^2 + k^2) u_hat_1 = r^2 * ln(r) and its radial gradient factor
/// (1/r) * d(u_hat_1)/dr. Exposed for unit testing and diagnostics.
std::pair<Complex, Complex> eval_quadratic_tps_helmholtz_basis(double r, Complex k,
                                                               bool use_hankel_basis);

/// Generates interior collocation points ONLY inside the fundamental sector Omega_0.
std::vector<Vec2> generate_cell_interior_points(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group,
                                                int num_rings = 4);

/// Generates full-domain interior collocation points (orbit union of cell interior points).
std::vector<Vec2> generate_interior_points(const BoundaryMesh& mesh,
                                           const SymmetryGroup& group,
                                           int num_rings = 4);

/// Computes outward unit normals at every unique node of `mesh`.
std::vector<Vec2> compute_nodal_outward_normals(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group = SymmetryGroup::None());

}  // namespace bem
