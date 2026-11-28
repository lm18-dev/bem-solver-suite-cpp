#pragma once

/**
 * @file solver.hpp
 * @brief High-level 2D Inhomogeneous Helmholtz BEM solver with Lobry & Broche (1994)
 *        group-theoretic symmetry reduction (C_1, C_s, C_n, D_n).
 *
 * Solves (nabla^2 + k^2) u(x, y) = f(x, y) in Omega for arbitrary complex wavenumber k
 * (oscillatory k > 0, modified/screened k = i*kappa, damped complex k, or k = 0 Laplace/Poisson)
 * with Dirichlet, Neumann, Mixed, or Robin/Impedance (q + sigma*u = bv) boundary conditions!
 *
 * Supports four unified PDE modes:
 *   1. Homogeneous Helmholtz:           (nabla^2 + k^2) u = 0
 *        -> `find_helmholtz_unknowns_complex` (default empty forcing)
 *
 *   2. Exact Boundary-Only Off-Resonant Forcing: (nabla^2 + k^2) u = f, (nabla^2 + mu^2) f = 0, mu^2 != k^2
 *        -> `find_helmholtz_unknowns_complex` with `EigenmodeForcingData` (zero interior points!)
 *        Covers constant, linear, harmonic (mu = 0), and non-resonant plane-wave / Bessel sources.
 *
 *   3. Exact Boundary-Only Resonant Forcing:     (nabla^2 + k^2) u = f, (nabla^2 + k^2) f = 0
 *        -> `find_helmholtz_unknowns_complex` with `EigenmodeForcingData` (mu == k, zero interior points!)
 *        Implements Lobry & Broche Eq. (9) using resonant meta-Helmholtz kernels K_V^(k), K_W^(k).
 *
 *   4. General Arbitrary Inhomogeneous Helmholtz: (nabla^2 + k^2) u = f(x, y) (ANY smooth f!)
 *        -> `solve_helmholtz_general_complex` / `solve_helmholtz_general`
 *        Splits u = u_h + u_p via symmetry-reduced Augmented Quartic TPS RBF particular
 *        solutions (exact closed-form Helmholtz basis) + symmetry-reduced Helmholtz BEM!
 */

#include "bem/forcing.hpp"
#include "bem/symmetry.hpp"
#include "bem/types.hpp"

#include <functional>
#include <utility>
#include <vector>

namespace bem {

// =============================================================================
// 1. Mesh Builders (Linear & Quadratic, Full or Symmetry Cell Gamma_0)
// =============================================================================

BoundaryMesh build_mesh_linear(const std::vector<Vec2>& pts,
                               const SymmetryGroup& group = SymmetryGroup::None());

BoundaryMesh build_mesh_quadratic(const std::vector<Vec2>& pts,
                                  const SymmetryGroup& group = SymmetryGroup::None());

/// Merges multiple disjoint boundary mesh components (e.g., outer CCW loop + inner CW hole
/// loop(s) for multiply-connected domains like a concentric annulus) into one BoundaryMesh.
BoundaryMesh merge_meshes(const std::vector<BoundaryMesh>& parts);

/// Builds a linear multi-loop mesh (outer CCW boundary + optional CW interior holes).
BoundaryMesh build_mesh_multi_loop_linear(const std::vector<std::vector<Vec2>>& loops,
                                          const SymmetryGroup& group = SymmetryGroup::None());

/// Builds a quadratic multi-loop mesh (outer CCW boundary + optional CW interior holes).
BoundaryMesh build_mesh_multi_loop_quadratic(const std::vector<std::vector<Vec2>>& loops,
                                             const SymmetryGroup& group = SymmetryGroup::None());

// =============================================================================
// 2. Homogeneous & Exact Boundary-Only Eigenmode Forcing Helmholtz BEM
// =============================================================================

/**
 * @brief Solves (nabla^2 + k^2) u = f for homogeneous (forcing.empty()) or exact
 *        boundary-only eigenmode forcing ((nabla^2 + mu^2) f = 0, both off-resonant
 *        mu^2 != k^2 and resonant mu^2 == k^2) with full Lobry & Broche symmetry reduction.
 *
 * @param mesh         Full boundary or fundamental symmetry cell Gamma_0.
 * @param bc           BC type at each cell node (Dirichlet, Neumann, or Robin).
 * @param bv           Prescribed complex boundary values bv[g][k] on every copy g(Gamma_0).
 * @param k            Wavenumber (real, purely imaginary i*kappa, complex, or 0).
 * @param group        Symmetry group (C_1, C_s, C_n, D_n, or D_3 Table 2 complex).
 * @param forcing      Optional exact boundary-only forcing data (f, df/dn, mu).
 * @param robin_sigma  Optional per-cell-node impedance coefficient sigma_k for Robin BCs
 *                     (q + sigma_k * u = bv). Ignored on Dirichlet/Neumann nodes.
 * @param n_gl         Gauss-Legendre quadrature order (default: 16).
 */
ComplexBoundarySolution find_helmholtz_unknowns_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    Complex k,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const EigenmodeForcingData& forcing = {},
    const std::vector<Complex>& robin_sigma = {},
    int n_gl = 16);

/// Real-valued overload (e.g. modified Helmholtz k = i*kappa or real oscillatory BCs).
BoundarySolution find_helmholtz_unknowns(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<double>>& bv,
    Complex k,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const EigenmodeForcingData& forcing = {},
    const std::vector<double>& robin_sigma = {},
    int n_gl = 16);

/// Helper: constant forcing f(x, y) = f0 (satisfies nabla^2 f = 0 -> mu = 0).
EigenmodeForcingData make_constant_forcing(const BoundaryMesh& mesh,
                                           const SymmetryGroup& group,
                                           Complex f0);

/// Helper: general eigenmode forcing satisfying (nabla^2 + mu^2) f = 0 from f and grad_f.
EigenmodeForcingData make_eigenmode_forcing(
    const BoundaryMesh& mesh,
    const SymmetryGroup& group,
    Complex mu,
    const std::function<Complex(const Vec2&)>& f_func,
    const std::function<std::pair<Complex, Complex>(const Vec2&)>& grad_f_func);

/**
 * @brief Evaluates the interior potential u(pt) for homogeneous or exact boundary-only
 *        eigenmode-forced Helmholtz problems.
 *
 * Note: For off-resonant forcing (mu^2 != k^2), pass `f_at_pt` = f(pt) to include the
 * exact analytical particular shift f(pt) / (k^2 - mu^2) directly (when omitted, the
 * boundary integral formula recovers u(pt) directly from the boundary values of f & df/dn!).
 */
Complex find_helmholtz_domain_complex(const BoundaryMesh& mesh,
                                      const ComplexBoundarySolution& sol,
                                      const Vec2& pt,
                                      const SymmetryGroup& group = SymmetryGroup::None(),
                                      const EigenmodeForcingData& forcing = {},
                                      int n_gl = 16);

double find_helmholtz_domain(const BoundaryMesh& mesh,
                             const BoundarySolution& sol,
                             const Vec2& pt,
                             const SymmetryGroup& group = SymmetryGroup::None(),
                             const EigenmodeForcingData& forcing = {},
                             int n_gl = 16);

// =============================================================================
// 3. General Arbitrary Inhomogeneous Helmholtz BEM (u = u_h + u_p via Symmetry RBF)
// =============================================================================

struct ComplexHelmholtzSolution {
    ComplexBoundarySolution total;        ///< Total boundary solution (u = u_h + u_p, q = q_h + q_p)
    ComplexBoundarySolution homogeneous;  ///< Homogeneous Helmholtz BEM solution (u_h, q_h)
    HelmholtzParticularSolution particular; ///< Fitted exact Helmholtz RBF particular solution u_p
};

struct HelmholtzSolution {
    BoundarySolution total;
    ComplexHelmholtzSolution complex_rep;
};

/**
 * @brief Solves (nabla^2 + k^2) u = f(x, y) for ANY smooth (arbitrary, non-symmetric,
 *        complex-valued) forcing function `f_func` using symmetry-reduced Augmented Quartic
 *        TPS RBF particular solutions + Lobry & Broche symmetry-reduced Helmholtz BEM!
 */
ComplexHelmholtzSolution solve_helmholtz_general_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    Complex k,
    const std::function<Complex(const Vec2&)>& f_func,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const std::vector<Vec2>& interior_pts = {},
    const std::vector<Complex>& robin_sigma = {},
    int n_gl = 16);

/// Real-valued overload for general inhomogeneous Helmholtz problems.
HelmholtzSolution solve_helmholtz_general(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<double>>& bv,
    Complex k,
    const std::function<double(const Vec2&)>& f_func,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const std::vector<Vec2>& interior_pts = {},
    const std::vector<double>& robin_sigma = {},
    int n_gl = 16);

/// Convenience overload for non-symmetric real-valued general inhomogeneous Helmholtz (C_1).
HelmholtzSolution solve_helmholtz_general(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<double>& bv,
    Complex k,
    const std::function<double(const Vec2&)>& f_func,
    const std::vector<Vec2>& interior_pts = {},
    const std::vector<double>& robin_sigma = {},
    int n_gl = 16);

/// Evaluates the general inhomogeneous Helmholtz solution u(pt) = u_h(pt) + u_p(pt) inside Omega.
Complex find_helmholtz_general_domain_complex(const BoundaryMesh& mesh,
                                              const ComplexHelmholtzSolution& sol,
                                              const Vec2& pt,
                                              const SymmetryGroup& group = SymmetryGroup::None(),
                                              int n_gl = 16);

double find_helmholtz_general_domain(const BoundaryMesh& mesh,
                                     const HelmholtzSolution& sol,
                                     const Vec2& pt,
                                     const SymmetryGroup& group = SymmetryGroup::None(),
                                     int n_gl = 16);

}  // namespace bem
