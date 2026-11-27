#pragma once

/**
 * @file solver.hpp
 * @brief High-level 2D Laplace & Poisson BEM solver with group-theoretic symmetry
 *        reduction (J. Lobry & C. Broche, 1994).
 *
 * Supports three unified PDE modes:
 *   1. Laplace equation:              nabla^2 u = 0
 *        -> `find_BEM_unknowns` / `find_BEM_unknowns_complex` (default empty forcing)
 *
 *   2. Poisson with HARMONIC forcing: nabla^2 u = f,  nabla^2 f = 0  (exact, boundary-only!)
 *        -> `find_BEM_unknowns` / `find_BEM_unknowns_complex` with `HarmonicForcingData`
 *        Implements Lobry & Broche (1994) Equations (6) & (9) using biharmonic kernels
 *        K_V = v* and K_W = d(v*)/dn. Zero interior points required!
 *
 *   3. Poisson with GENERAL forcing:  nabla^2 u = f(x, y)  (arbitrary non-harmonic f!)
 *        -> `solve_poisson_general` / `solve_poisson_general_complex`
 *        Splits u = u_h + u_p via Meshless Particular Solutions (Augmented Quartic TPS RBF /
 *        Dual Reciprocity Method) and solves nabla^2 u_h = 0 with full Lobry-Broche symmetry!
 */

#include "bem/forcing.hpp"
#include "bem/symmetry.hpp"
#include "bem/types.hpp"

#include <functional>
#include <vector>

namespace bem {

// =============================================================================
// 1. Mesh Builders (Linear & Quadratic, Full or Symmetry Cell Gamma_0)
// =============================================================================

BoundaryMesh build_mesh_linear(const std::vector<Vec2>& pts,
                               const SymmetryGroup& group = SymmetryGroup::None());

BoundaryMesh build_mesh_quadratic(const std::vector<Vec2>& pts,
                                  const SymmetryGroup& group = SymmetryGroup::None());

// =============================================================================
// 2. Laplace & Exact Harmonic-Forcing Poisson BEM (Lobry & Broche Eqs. 6 & 9)
// =============================================================================

/**
 * @brief Solves nabla^2 u = f (Laplace when `forcing.empty()`, or exact boundary-only
 *        Poisson when `forcing` holds f and df/dn for a harmonic source nabla^2 f = 0).
 */
ComplexBoundarySolution find_BEM_unknowns_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const HarmonicForcingData& forcing = {},
    int n_gl = 16);

/// Real-valued overload (with optional harmonic forcing).
BoundarySolution find_BEM_unknowns(const BoundaryMesh& mesh,
                                   const std::vector<BCType>& bc,
                                   const std::vector<std::vector<double>>& bv,
                                   const SymmetryGroup& group = SymmetryGroup::None(),
                                   const HarmonicForcingData& forcing = {},
                                   int n_gl = 16);

/// Convenience overload for non-symmetric real-valued problems (C_1).
BoundarySolution find_BEM_unknowns(const BoundaryMesh& mesh,
                                   const std::vector<BCType>& bc,
                                   const std::vector<double>& bv,
                                   const HarmonicForcingData& forcing = {},
                                   int n_gl = 16);

/// Helper to build `HarmonicForcingData` from a constant forcing f(x, y) = f0 (df/dn = 0).
HarmonicForcingData make_constant_forcing(const BoundaryMesh& mesh,
                                          const SymmetryGroup& group,
                                          Complex f0);

/// Helper to build `HarmonicForcingData` from analytical f(x) and grad_f(x) functions,
/// automatically computing df/dn using exact nodal outward normals.
HarmonicForcingData make_harmonic_forcing(
    const BoundaryMesh& mesh,
    const SymmetryGroup& group,
    const std::function<Complex(const Vec2&)>& f_func,
    const std::function<std::pair<Complex, Complex>(const Vec2&)>& grad_f_func);

/// Evaluates interior potential phi(x, y) for Laplace or exact harmonic-forcing Poisson.
Complex find_BEM_domain_complex(const BoundaryMesh& mesh,
                                const ComplexBoundarySolution& sol,
                                const Vec2& pt,
                                const SymmetryGroup& group = SymmetryGroup::None(),
                                const HarmonicForcingData& forcing = {},
                                int n_gl = 16);

double find_BEM_domain(const BoundaryMesh& mesh,
                       const BoundarySolution& sol,
                       const Vec2& pt,
                       const SymmetryGroup& group = SymmetryGroup::None(),
                       const HarmonicForcingData& forcing = {},
                       int n_gl = 16);

// =============================================================================
// 3. General Non-Harmonic Poisson BEM (u = u_h + u_p via Augmented TPS RBF / MPS)
// =============================================================================

/**
 * @brief Complete solution container for general non-harmonic Poisson problems
 *        nabla^2 u = f(x, y), decomposed as u = u_h + u_p.
 */
struct ComplexPoissonSolution {
    ComplexBoundarySolution total;        ///< Total boundary solution (u = u_h + u_p, q = q_h + q_p)
    ComplexBoundarySolution homogeneous;  ///< Homogeneous Laplace BEM solution (u_h, q_h)
    ParticularSolution particular;        ///< Fitted RBF particular solution u_p
};

struct PoissonSolution {
    BoundarySolution total;
    ComplexPoissonSolution complex_rep;   ///< Underlying complex representation for interior eval
};

/**
 * @brief Solves nabla^2 u = f(x, y) for ANY smooth (possibly non-harmonic, non-symmetric,
 *        complex-valued) forcing function `f_func` using Method of Particular Solutions
 *        (Augmented Quartic TPS RBF) combined with Lobry-Broche symmetry-reduced BEM!
 *
 * @param mesh            Full boundary or fundamental symmetry cell Gamma_0.
 * @param bc              BC type at each unique node in `mesh`.
 * @param bv              Prescribed complex boundary values bv[g][k] on every copy g(Gamma_0).
 * @param f_func          Arbitrary forcing function f(x, y) -> Complex.
 * @param group           Symmetry group (C_1, C_s, C_n, D_n, or D_3 Table 2 complex).
 * @param interior_pts    Optional interior RBF collocation points inside Omega. If empty,
 *                        points are generated automatically via `generate_interior_points`.
 * @param n_gl            Gauss-Legendre quadrature order for boundary integrals (default: 16).
 */
ComplexPoissonSolution solve_poisson_general_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const std::function<Complex(const Vec2&)>& f_func,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const std::vector<Vec2>& interior_pts = {},
    int n_gl = 16);

/// Real-valued overload for general non-harmonic Poisson problems.
PoissonSolution solve_poisson_general(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<double>>& bv,
    const std::function<double(const Vec2&)>& f_func,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const std::vector<Vec2>& interior_pts = {},
    int n_gl = 16);

/// Convenience overload for non-symmetric real-valued general Poisson problems (C_1).
PoissonSolution solve_poisson_general(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<double>& bv,
    const std::function<double(const Vec2&)>& f_func,
    const std::vector<Vec2>& interior_pts = {},
    int n_gl = 16);

/// Evaluates the general Poisson solution u(x, y) = u_h(x, y) + u_p(x, y) inside Omega.
Complex find_poisson_domain_complex(const BoundaryMesh& mesh,
                                    const ComplexPoissonSolution& sol,
                                    const Vec2& pt,
                                    const SymmetryGroup& group = SymmetryGroup::None(),
                                    int n_gl = 16);

double find_poisson_domain(const BoundaryMesh& mesh,
                           const PoissonSolution& sol,
                           const Vec2& pt,
                           const SymmetryGroup& group = SymmetryGroup::None(),
                           int n_gl = 16);

}  // namespace bem
