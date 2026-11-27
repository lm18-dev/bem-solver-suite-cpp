#pragma once

/**
 * @file forcing.hpp
 * @brief MPI-parallel Meshless Particular Solution (MPS / Dual Reciprocity Method) engine
 *        for arbitrary non-harmonic Poisson forcing f(x, y) in nabla^2 u = f, exploiting
 *        Lobry & Broche (1994) group-theoretic symmetry reduction!
 */

#include "bem/symmetry.hpp"
#include "bem/types.hpp"

#include <mpi.h>

#include <functional>
#include <utility>
#include <vector>

namespace bem {

/**
 * @brief Fitted Augmented Quartic Thin-Plate Spline RBF particular solution u_p(x).
 */
struct ParticularSolution {
    std::vector<Vec2> centers;
    std::vector<Complex> weights;
    std::vector<Complex> poly_coeff;
    bool quartic_tps = true;

    /// Standard serial full-domain RBF fit (no symmetry assumption).
    static ParticularSolution fit(const std::vector<Vec2>& centers_in,
                                  const std::function<Complex(const Vec2&)>& f_func);

    /**
     * @brief MPI-parallel symmetry-reduced RBF fit over fundamental-cell centers in Omega_0!
     *
     * Parallelization strategy:
     *   1. The K independent irreducible representations (A1, A2, E1, E2, ...) are assigned
     *      across MPI ranks in `comm` using d_nu^3-weighted load balancing.
     *   2. Each rank builds and LU-factorizes ONLY its assigned irrep saddle-point blocks
     *      and accumulates its partial Fourier synthesis.
     *   3. One MPI_Allreduce combines all irreps' weights across ranks to reconstruct the
     *      exact full-domain particular solution!
     */
    static ParticularSolution fit_symmetric_mpi(const std::vector<Vec2>& cell_centers,
                                                const SymmetryGroup& group,
                                                const std::function<Complex(const Vec2&)>& f_func,
                                                MPI_Comm comm = MPI_COMM_WORLD);

    Complex eval_forcing(const Vec2& x) const;
    Complex eval_u(const Vec2& x) const;
    std::pair<Complex, Complex> eval_grad_u(const Vec2& x) const;
    Complex eval_q(const Vec2& x, const Vec2& outward_normal) const;
};

/// Generates interior RBF centers inside the fundamental sector Omega_0.
std::vector<Vec2> generate_cell_interior_points(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group,
                                                int num_rings = 4);

/// Generates full-domain interior RBF centers (orbit union of cell interior points).
std::vector<Vec2> generate_interior_points(const BoundaryMesh& mesh,
                                           const SymmetryGroup& group,
                                           int num_rings = 4);

/// Computes outward unit normals at every unique node of `mesh`.
std::vector<Vec2> compute_nodal_outward_normals(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group = SymmetryGroup::None());

/// Greedy d_nu^3-weighted load balancer assigning each irrep nu in [0, group.irreps.size())
/// to an MPI rank in [0, comm_size).
std::vector<int> assign_irreps_to_ranks(const SymmetryGroup& group, int comm_size);

}  // namespace bem
