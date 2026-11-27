#pragma once

/**
 * @file forcing.hpp
 * @brief Meshless Particular Solution (MPS / Dual Reciprocity Method) engine for
 *        arbitrary NON-HARMONIC Poisson forcing functions f(x, y) in nabla^2 u = f,
 *        with full Lobry & Broche (1994) group-theoretic symmetry reduction!
 *
 * Mathematical principle:
 *   We interpolate f(x, y) on M scattered collocation centers {c_k} (boundary nodes +
 *   interior points, NO volume mesh needed!) using Quartic Thin-Plate Spline (TPS) radial
 *   basis functions augmented with quadratic polynomials:
 *
 *     f(x) approx sum_{k=1}^M alpha_k * psi(|x - c_k|)
 *               + a_0 + a_1*x + a_2*y + a_3*x^2 + a_4*x*y + a_5*y^2
 *
 *   where psi(r) = r^4 * ln(r) has the EXACT analytical particular solution:
 *     u_hat(r)     = (r^6 / 36) * (ln(r) - 1/3)         [nabla^2 u_hat = r^4 * ln(r)]
 *     grad u_hat   = (r^4 / 36) * (6*ln(r) - 1) * r_vec.
 *
 * Group-theoretic symmetry reduction (`ParticularSolution::fit_symmetric`):
 *   Because the RBF kernel psi(|x - y|) is O(2)-isometry invariant (psi(|gx - gy|) = psi(|x - y|))
 *   and the degree-2 polynomial space P_2 = span{1, x, y, x^2, xy, y^2} is G-invariant,
 *   the augmented RBF saddle-point system block-diagonalizes into independent irrep blocks
 *   (A1, A2, E, ...) on ONLY the fundamental-cell centers Omega_0, with stabilizer projection
 *   handling mirror-axis points and the origin (0, 0)!
 *   This delivers the exact same O(n_G^3 / sum d_nu^3) factorization speedup for the
 *   Poisson particular solution step as for the Laplace BEM step!
 */

#include "bem/symmetry.hpp"
#include "bem/types.hpp"

#include <functional>
#include <utility>
#include <vector>

namespace bem {

/**
 * @brief Fitted RBF particular solution u_p(x) satisfying nabla^2 u_p(x) approx f(x).
 *
 * Supports both real and complex forcing functions f : R^2 -> C.
 */
struct ParticularSolution {
    std::vector<Vec2> centers;       ///< Unique full-domain RBF collocation centers c_k
    std::vector<Complex> weights;    ///< RBF weights alpha_k
    std::vector<Complex> poly_coeff; ///< Polynomial coefficients [a0..a5] (or [a0..a2])
    bool quartic_tps = true;         ///< true: r^4*ln(r) + deg-2 poly; false: r^2*ln(r) + deg-1 poly

    /// Standard full-domain RBF fit (no symmetry assumption on `centers_in`).
    static ParticularSolution fit(const std::vector<Vec2>& centers_in,
                                  const std::function<Complex(const Vec2&)>& f_func);

    /**
     * @brief Group-theoretically symmetry-reduced RBF fit using ONLY fundamental-cell
     *        centers `cell_centers` in Omega_0!
     *
     * Solves decoupled irrep saddle-point blocks (one LU factorization per irrep nu)
     * following Lobry & Broche (1994), and reconstructs the exact full-domain RBF weights
     * and polynomial coefficients (matching `fit()` on U_g g(cell_centers) to machine precision!).
     */
    static ParticularSolution fit_symmetric(const std::vector<Vec2>& cell_centers,
                                            const SymmetryGroup& group,
                                            const std::function<Complex(const Vec2&)>& f_func);

    /// Evaluates the interpolated forcing approximation f_approx(x).
    Complex eval_forcing(const Vec2& x) const;

    /// Evaluates the analytical particular potential u_p(x).
    Complex eval_u(const Vec2& x) const;

    /// Evaluates the analytical gradient (du_p/dx, du_p/dy) at x.
    std::pair<Complex, Complex> eval_grad_u(const Vec2& x) const;

    /// Evaluates the outward normal flux q_p(x) = grad(u_p)(x) . n.
    Complex eval_q(const Vec2& x, const Vec2& outward_normal) const;
};

/**
 * @brief Generates interior collocation points ONLY inside the fundamental sector Omega_0
 *        (including the origin and shrunken rings of the fundamental boundary cell Gamma_0).
 *
 * The full symmetric interior point cloud is U_{g in G} g(cell_interior_pts).
 */
std::vector<Vec2> generate_cell_interior_points(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group,
                                                int num_rings = 4);

/**
 * @brief Generates full-domain interior collocation points (orbit union of cell interior points).
 */
std::vector<Vec2> generate_interior_points(const BoundaryMesh& mesh,
                                           const SymmetryGroup& group,
                                           int num_rings = 4);

/**
 * @brief Computes outward unit normals at every unique node of `mesh` by averaging
 *        analytical element normals across incident elements.
 */
std::vector<Vec2> compute_nodal_outward_normals(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group = SymmetryGroup::None());

}  // namespace bem
