#pragma once

/**
 * @file solver.hpp
 * @brief High-level 2D Laplace BEM boundary solver, interior domain evaluator, and
 *        mesh builders (Linear & Quadratic elements; real & complex fields; exact
 *        group-theoretic reduction following J. Lobry & C. Broche, 1994).
 *
 * Ports and corrects the original MATLAB top-level files:
 *   - `find_BEM_unknowns.m` -> `find_BEM_unknowns()` / `find_BEM_unknowns_complex()`
 *   - `find_BEM_domain.m`   -> `find_BEM_domain()` / `find_BEM_domain_complex()`
 *
 * Group-theoretic reference:
 *   J. Lobry & C. Broche, "Geometrical symmetry in the boundary element method",
 *   Engineering Analysis with Boundary Elements 14 (1994) 229-238.
 *   - Eq. (1) & (3): Fourier analysis of boundary data into nu-symmetric sets phi^(nu)_{l,j}
 *   - Eq. (4) & (9): Coupled d_nu x d_nu irrep BEM system on the open symmetry cell Gamma_0,
 *                    including the (n_G / d_nu) factor cancelling (d_nu / n_G) in w^(nu)_{l,m,i}
 *                    and shared LU factorization across j = 1..d_nu
 *   - Eq. (2):       Fourier synthesis reconstructing phi and dphi/dn across all g(Gamma_0)
 */

#include "bem/symmetry.hpp"
#include "bem/types.hpp"

#include <vector>

namespace bem {

/**
 * @brief Builds a boundary mesh of LINEAR elements (`met == 1`).
 *
 * Point conventions for `pts` (ordered counter-clockwise):
 *   - SymmetryGroup::None():
 *       All N nodes around the closed boundary; last element wraps from pts[N-1] to pts[0].
 *   - SymmetryGroup::Cyclic(n):
 *       N nodes on [0, 2*pi/n) (excluding the rotated copy of pts[0] at 2*pi/n).
 *       Last element connects pts[N-1] to R_{2*pi/n}(pts[0]).
 *   - SymmetryGroup::ReflectionX() or SymmetryGroup::Dihedral(n):
 *       N+1 nodes on [0, cell_angle] INCLUDING both endpoints on the mirror axes.
 *       Creates N open elements with NO artificial closing segment.
 */
BoundaryMesh build_mesh_linear(const std::vector<Vec2>& pts,
                               const SymmetryGroup& group = SymmetryGroup::None());

/**
 * @brief Builds a boundary mesh of QUADRATIC 3-node elements (`met == 2`).
 *
 * Point conventions for `pts` (ordered counter-clockwise, alternating vertex / midnode):
 *   - SymmetryGroup::None():
 *       2*Ne nodes around the closed boundary (even = vertices, odd = midnodes).
 *   - SymmetryGroup::Cyclic(n):
 *       2*Ne nodes on [0, 2*pi/n); last element ends at R_{2*pi/n}(pts[0]).
 *   - SymmetryGroup::ReflectionX() or SymmetryGroup::Dihedral(n):
 *       2*Ne + 1 nodes on [0, cell_angle] INCLUDING both mirror-axis endpoints.
 */
BoundaryMesh build_mesh_quadratic(const std::vector<Vec2>& pts,
                                  const SymmetryGroup& group = SymmetryGroup::None());

/**
 * @brief Solves the 2D Laplace BEM system for COMPLEX-VALUED boundary data (e.g.,
 *        sinusoidal electric potential phasors as in Lobry & Broche 1994, Example 1)
 *        using exact Lobry-Broche group-theoretic symmetry reduction.
 *
 * @param mesh   Discretized boundary (full boundary for C_1, or symmetry cell Gamma_0).
 * @param bc     BC type (Dirichlet or Neumann) at each unique node in `mesh`.
 *               (BC *type* must be invariant under `group`; BC *values* may be arbitrary!)
 * @param bv     Prescribed complex boundary values `bv[g][j]` at node g(mesh.nodes[j])
 *               for every g in [0, |G|) and j in [0, mesh.num_nodes()).
 * @param group  Symmetry group (C_1, C_s, C_n, D_n, or D_3 complex Table 2).
 * @param n_gl   Gauss-Legendre quadrature order for regular integrals (default: 16).
 */
ComplexBoundarySolution find_BEM_unknowns_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const SymmetryGroup& group = SymmetryGroup::None(),
    int n_gl = 16);

/**
 * @brief Solves the 2D Laplace BEM system for REAL-VALUED boundary data with optional
 *        group-theoretic symmetry reduction (thin wrapper around `find_BEM_unknowns_complex`).
 */
BoundarySolution find_BEM_unknowns(const BoundaryMesh& mesh,
                                   const std::vector<BCType>& bc,
                                   const std::vector<std::vector<double>>& bv,
                                   const SymmetryGroup& group = SymmetryGroup::None(),
                                   int n_gl = 16);

/**
 * @brief Convenience overload for standard non-symmetric real-valued problems (C_1).
 */
BoundarySolution find_BEM_unknowns(const BoundaryMesh& mesh,
                                   const std::vector<BCType>& bc,
                                   const std::vector<double>& bv,
                                   int n_gl = 16);

/**
 * @brief Evaluates the COMPLEX-VALUED BEM potential phi(x, y) at an arbitrary interior
 *        point `pt` in Omega by mapping `pt = g_map(x0)` and summing over all copies s(Gamma_0).
 */
Complex find_BEM_domain_complex(const BoundaryMesh& mesh,
                                const ComplexBoundarySolution& sol,
                                const Vec2& pt,
                                const SymmetryGroup& group = SymmetryGroup::None(),
                                int n_gl = 16);

/**
 * @brief Evaluates the REAL-VALUED BEM potential u(x, y) at an arbitrary interior point `pt`.
 */
double find_BEM_domain(const BoundaryMesh& mesh,
                       const BoundarySolution& sol,
                       const Vec2& pt,
                       const SymmetryGroup& group = SymmetryGroup::None(),
                       int n_gl = 16);

}  // namespace bem
