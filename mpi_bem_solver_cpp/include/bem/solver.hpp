#pragma once

/**
 * @file solver.hpp
 * @brief MPI-parallel 2D Laplace & Poisson BEM solver built on Lobry & Broche (1994)
 *        group-theoretic symmetry reduction and refactored batched kernel calls.
 *
 * Two MPI parallelization strategies are selectable via `MpiAssemblyMode`:
 *   1. `MpiAssemblyMode::SharedGeometry` (default, optimal compute efficiency):
 *        - Phase 1: All P MPI ranks split (g, e) boundary elements and evaluate
 *                   `integrate_element_pack` in ONE shared pass (each integral computed once!),
 *                   merging geometric tensors via `MPI_Allreduce`.
 *        - Phase 2: The K independent irreps (A1, A2, E1, E2, ...) are load-balanced across
 *                   ranks by d_nu^3 flop weight; each rank projects, LU-factorizes, and solves
 *                   only its assigned irreps.
 *        - Phase 3: One tiny `MPI_Allreduce` (length 2*n_G*N_0) synthesizes the global solution.
 *
 *   2. `MpiAssemblyMode::IrrepDirect` (minimal MPI memory & communication):
 *        - Phase 1: Each rank owns a disjoint set of irreps and calls the new
 *                   `integrate_irrep_element_pack` directly for ONLY its assigned irreps
 *                   (ZERO O(n_G * N_0^2) matrix communication!).
 *        - Phase 2: The rank owning the trivial irrep A1 extracts c_free[i] from A1's H-block
 *                   and broadcasts only N_0 doubles via `MPI_Bcast`.
 *        - Phase 3: Every rank solves its irreps and merges the final solution with one tiny
 *                   `MPI_Allreduce`.
 */

#include "bem/forcing.hpp"
#include "bem/symmetry.hpp"
#include "bem/types.hpp"

#include <mpi.h>

#include <functional>
#include <vector>

namespace bem {

enum class MpiAssemblyMode {
    SharedGeometry,  ///< Parallel (g, e) single-pass pack assembly + parallel irrep solve
    IrrepDirect      ///< Direct per-rank `integrate_irrep_element_pack` (zero matrix MPI traffic)
};

// =============================================================================
// 1. Mesh Builders & Harmonic Forcing Helpers
// =============================================================================

BoundaryMesh build_mesh_linear(const std::vector<Vec2>& pts,
                               const SymmetryGroup& group = SymmetryGroup::None());

BoundaryMesh build_mesh_quadratic(const std::vector<Vec2>& pts,
                                  const SymmetryGroup& group = SymmetryGroup::None());

HarmonicForcingData make_constant_forcing(const BoundaryMesh& mesh,
                                          const SymmetryGroup& group,
                                          Complex f0);

HarmonicForcingData make_harmonic_forcing(
    const BoundaryMesh& mesh,
    const SymmetryGroup& group,
    const std::function<Complex(const Vec2&)>& f_func,
    const std::function<std::pair<Complex, Complex>(const Vec2&)>& grad_f_func);

// =============================================================================
// 2. MPI-Parallel Laplace & Exact Harmonic-Forcing Poisson BEM
// =============================================================================

ComplexBoundarySolution find_BEM_unknowns_complex_mpi(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const HarmonicForcingData& forcing = {},
    MPI_Comm comm = MPI_COMM_WORLD,
    MpiAssemblyMode mode = MpiAssemblyMode::SharedGeometry,
    int n_gl = 16);

BoundarySolution find_BEM_unknowns_mpi(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<double>>& bv,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const HarmonicForcingData& forcing = {},
    MPI_Comm comm = MPI_COMM_WORLD,
    MpiAssemblyMode mode = MpiAssemblyMode::SharedGeometry,
    int n_gl = 16);

/// Evaluates a single interior point using single-pass `integrate_element_pack`.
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

/// MPI-parallel batch evaluation of a grid/list of interior points across all ranks in `comm`.
std::vector<Complex> find_BEM_domain_batch_mpi(
    const BoundaryMesh& mesh,
    const ComplexBoundarySolution& sol,
    const std::vector<Vec2>& points,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const HarmonicForcingData& forcing = {},
    MPI_Comm comm = MPI_COMM_WORLD,
    int n_gl = 16);

// =============================================================================
// 3. MPI-Parallel General Non-Harmonic Poisson BEM (Symmetric RBF + Symmetric BEM)
// =============================================================================

struct ComplexPoissonSolution {
    ComplexBoundarySolution total;
    ComplexBoundarySolution homogeneous;
    ParticularSolution particular;
};

struct PoissonSolution {
    BoundarySolution total;
    ComplexPoissonSolution complex_rep;
};

ComplexPoissonSolution solve_poisson_general_complex_mpi(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const std::function<Complex(const Vec2&)>& f_func,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const std::vector<Vec2>& interior_pts = {},
    MPI_Comm comm = MPI_COMM_WORLD,
    MpiAssemblyMode mode = MpiAssemblyMode::SharedGeometry,
    int n_gl = 16);

PoissonSolution solve_poisson_general_mpi(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<double>>& bv,
    const std::function<double(const Vec2&)>& f_func,
    const SymmetryGroup& group = SymmetryGroup::None(),
    const std::vector<Vec2>& interior_pts = {},
    MPI_Comm comm = MPI_COMM_WORLD,
    MpiAssemblyMode mode = MpiAssemblyMode::SharedGeometry,
    int n_gl = 16);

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

std::vector<Complex> find_poisson_domain_batch_mpi(
    const BoundaryMesh& mesh,
    const ComplexPoissonSolution& sol,
    const std::vector<Vec2>& points,
    const SymmetryGroup& group = SymmetryGroup::None(),
    MPI_Comm comm = MPI_COMM_WORLD,
    int n_gl = 16);

}  // namespace bem
