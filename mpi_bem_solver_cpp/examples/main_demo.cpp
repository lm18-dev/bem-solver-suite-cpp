/**
 * @file main_demo.cpp
 * @brief MPI-parallel scaling and accuracy benchmark for the 2D Poisson BEM solver
 *        on a D_6-symmetric 6-lobed curved domain (12 symmetry copies, 6 irreps:
 *        A1, A2, B1, B2, E1, E2) with a non-harmonic, non-symmetric forcing term!
 *
 * Run with real MPI:
 *   mpirun -np 4 ./mpi_bem_demo
 *   mpiexec -n 4 mpi_bem_demo.exe
 *
 * Or run directly when built with the bundled multi-threaded MPI-3 shim to see
 * an automatic P = 1, 2, 4 rank strong-scaling comparison!
 */

#include "bem/solver.hpp"

#include <mpi.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

static bem::Vec2 star6_point(double theta) {
    const double r = 1.0 + 0.08 * std::cos(6.0 * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

static double exact_u(const bem::Vec2& p) {
    return std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3)
         + 0.4 * std::exp(0.5 * p.x) * std::cos(0.5 * p.y);
}

static double forcing_f(const bem::Vec2& p) {
    return -2.25 * std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3);
}

struct BenchResult {
    double ms_shared = 0.0;
    double ms_direct = 0.0;
    double max_err_shared = 0.0;
    double max_err_direct = 0.0;
    double max_mode_diff = 0.0;
};

static BenchResult run_d6_poisson_benchmark() {
    using namespace bem;
    int rank = 0, comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    // D_6 (order 12, 6 irreps) with 8 quadratic elements per 30-deg sector -> 96 quadratic
    // elements (192 total boundary nodes, only 17 unique nodes in Gamma_0!).
    const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
    const std::size_t Ne_sec = 8;
    const std::size_t n_cell = 2 * Ne_sec + 1;
    std::vector<Vec2> cell_pts(n_cell);
    for (std::size_t i = 0; i < n_cell; ++i) {
        cell_pts[i] = star6_point(d6.cell_angle * static_cast<double>(i) / (n_cell - 1));
    }
    const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d6);
    const std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);
    std::vector<std::vector<double>> cell_bv(d6.order(), std::vector<double>(n_cell));
    for (std::size_t g = 0; g < d6.order(); ++g) {
        for (std::size_t k = 0; k < n_cell; ++k) {
            cell_bv[g][k] = exact_u(d6.ops[g].apply(cell_mesh.nodes[k]));
        }
    }

    // 1. Time SharedGeometry MPI mode (parallel (g, e) ElementKernelPack + parallel irreps)
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();
    const PoissonSolution sol_shared = solve_poisson_general_mpi(
        cell_mesh, cell_bc, cell_bv, forcing_f, d6, {},
        MPI_COMM_WORLD, MpiAssemblyMode::SharedGeometry);
    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();

    // 2. Time IrrepDirect MPI mode (per-rank IrrepElementKernelPack, zero matrix MPI traffic)
    MPI_Barrier(MPI_COMM_WORLD);
    const double t2 = MPI_Wtime();
    const PoissonSolution sol_direct = solve_poisson_general_mpi(
        cell_mesh, cell_bc, cell_bv, forcing_f, d6, {},
        MPI_COMM_WORLD, MpiAssemblyMode::IrrepDirect);
    MPI_Barrier(MPI_COMM_WORLD);
    const double t3 = MPI_Wtime();

    // 3. Parallel batch interior evaluation (24 interior probe points)
    std::vector<Vec2> probes;
    for (int i = 0; i < 24; ++i) {
        const double th = kTwoPi * i / 24.0;
        const double rad = 0.25 + 0.4 * (i % 3) / 2.0;
        probes.push_back({rad * std::cos(th), rad * std::sin(th)});
    }
    const std::vector<Complex> v_sh = find_poisson_domain_batch_mpi(
        cell_mesh, sol_shared.complex_rep, probes, d6, MPI_COMM_WORLD);
    const std::vector<Complex> v_di = find_poisson_domain_batch_mpi(
        cell_mesh, sol_direct.complex_rep, probes, d6, MPI_COMM_WORLD);

    BenchResult res;
    res.ms_shared = 1000.0 * (t1 - t0);
    res.ms_direct = 1000.0 * (t3 - t2);
    for (std::size_t q = 0; q < probes.size(); ++q) {
        res.max_err_shared = std::max(res.max_err_shared, std::abs(v_sh[q].real() - exact_u(probes[q])));
        res.max_err_direct = std::max(res.max_err_direct, std::abs(v_di[q].real() - exact_u(probes[q])));
        res.max_mode_diff = std::max(res.max_mode_diff, std::abs(v_sh[q] - v_di[q]));
    }
    return res;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    std::cout << "==============================================================================\n";
    std::cout << " MPI-Parallel 2D Poisson BEM Benchmark (D6 Symmetry: 6 Irreps, N = 192 nodes)\n";
    std::cout << " PDE: nabla^2 u = -2.25 * sin(1.2x + 0.4) * cos(0.9y - 0.3) [Non-Harmonic]\n";
    std::cout << "==============================================================================\n";

    // Print the irrep-to-rank load-balancing plan for 4 ranks
    const bem::SymmetryGroup d6 = bem::SymmetryGroup::Dihedral(6);
    const std::vector<int> plan4 = bem::assign_irreps_to_ranks(d6, 4);
    std::cout << "D6 Load-Balanced Irrep Assignment (4 MPI ranks):\n  ";
    for (std::size_t nu = 0; nu < d6.irreps.size(); ++nu) {
        std::cout << d6.irreps[nu].name << "(d=" << d6.irreps[nu].dim << ")->Rank " << plan4[nu] << "  ";
    }
    std::cout << "\n\n";

#ifdef BEM_USING_MPI_THREAD_SHIM
    std::cout << "Ranks   SharedGeom (ms)   Speedup    IrrepDirect (ms)   Speedup    |ModeDiff|   |ExactErr|\n";
    std::cout << "------------------------------------------------------------------------------------------\n";
    double base_sh = 0.0, base_di = 0.0;
    for (int p : {1, 2, 4}) {
        BenchResult r;
        bem_mpi_shim::run_in_parallel_ranks(p, [&]() {
            BenchResult loc = run_d6_poisson_benchmark();
            int rk = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rk);
            if (rk == 0) r = loc;
        });
        if (p == 1) { base_sh = r.ms_shared; base_di = r.ms_direct; }
        std::cout << std::setw(3) << p << "      "
                  << std::fixed << std::setprecision(2) << std::setw(10) << r.ms_shared << " ms    "
                  << std::setw(5) << (base_sh / r.ms_shared) << "x     "
                  << std::setw(10) << r.ms_direct << " ms    "
                  << std::setw(5) << (base_di / r.ms_direct) << "x     "
                  << std::scientific << std::setprecision(2) << r.max_mode_diff << "     "
                  << r.max_err_shared << "\n";
    }
#else
    int rank = 0, comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    const BenchResult r = run_d6_poisson_benchmark();
    if (rank == 0) {
        std::cout << "MPI Ranks: " << comm_size << "\n"
                  << std::fixed << std::setprecision(2)
                  << "  SharedGeometry time : " << r.ms_shared << " ms\n"
                  << "  IrrepDirect time    : " << r.ms_direct << " ms\n"
                  << std::scientific << std::setprecision(2)
                  << "  |Shared - Direct|   : " << r.max_mode_diff << "\n"
                  << "  Max exact u error   : " << r.max_err_shared << "\n";
    }
#endif

    MPI_Finalize();
    return 0;
}
