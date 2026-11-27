/**
 * @file test_mpi_bem.cpp
 * @brief Multi-rank MPI verification test suite for the refactored single-pass &
 *        irrep-direct BEM/Poisson solver.
 *
 * Works seamlessly BOTH under real MPI launchers (`mpirun -np 4 ./mpi_bem_tests`,
 * `mpiexec -n 4 mpi_bem_tests.exe`) AND standalone via the bundled multi-threaded
 * MPI-3 shim (which exercises P = 1, 2, 3, 4 concurrent worker ranks in-process).
 */

#include "bem/forcing.hpp"
#include "bem/geometry.hpp"
#include "bem/kernels.hpp"
#include "bem/solver.hpp"
#include "bem/symmetry.hpp"

#include <mpi.h>

#include <atomic>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

using namespace bem;

static std::atomic<int> g_passed{0};
static std::atomic<int> g_failed{0};
static std::mutex g_io_mtx;

static void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::lock_guard<std::mutex> lk(g_io_mtx);
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

static Vec2 star_point(double theta, int k, double amp) {
    const double r = 1.0 + amp * std::cos(k * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

static Vec2 star_normal(double theta, int k, double amp) {
    const double r = 1.0 + amp * std::cos(k * theta);
    const double dr = -amp * k * std::sin(k * theta);
    const double dx = dr * std::cos(theta) - r * std::sin(theta);
    const double dy = dr * std::sin(theta) + r * std::cos(theta);
    const double len = std::hypot(dx, dy);
    return {dy / len, -dx / len};
}

// Runs the full parallel MPI verification body on whatever MPI_COMM_WORLD size is active.
static void run_mpi_suite_body() {
    int rank = 0, comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    if (rank == 0) {
        std::cout << "--- Running MPI BEM/Poisson Verification on P = " << comm_size
                  << " rank(s) ---\n";
    }

    // =========================================================================
    // TEST 1: Refactored Kernel Pack & Load-Balanced Irrep Assignment
    // =========================================================================
    if (rank == 0) {
        const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
        const std::vector<int> owners4 = assign_irreps_to_ranks(d6, 4);
        // D6 has two 2D irreps (E1, E2 at indices 4, 5) — load balancer MUST put them on different ranks!
        check(owners4[4] != owners4[5], "D6 load balancer places 2D irreps E1 and E2 on distinct ranks");

        // Verify integrate_element_pack singular sums for linear & quadratic elements
        const double L = 2.0, R0 = 4.0;
        const ElementGeometry lin = ElementGeometry::make_linear({0.0, 0.0}, {L, 0.0});
        const ElementKernelPack lp =
            integrate_element_pack(ElementType::Linear, {0.0, 0.0}, lin, 1.0, true, 16, R0);
        const double exact_g = (L / kTwoPi) * (std::log(L / R0) - 1.0);
        const double exact_v = (L * L * L / (24.0 * kPi)) * (4.0 / 3.0 - std::log(L / R0));
        check(std::abs((lp.G[0] + lp.G[2]) - exact_g) < 1e-14, "ElementKernelPack linear singular G sum");
        check(std::abs((lp.V[0] + lp.V[2]) - exact_v) < 1e-14, "ElementKernelPack linear singular V sum");
    }

    // =========================================================================
    // TEST 2: Exact Complex Harmonic Poisson on D6 (6 irreps: A1,A2,B1,B2,E1,E2)
    //         Comparing: SharedGeometry vs IrrepDirect vs Serial Full C1
    //         AND verifying parallel interior batch evaluation!
    // =========================================================================
    {
        auto exact_u = [](const Vec2& p) -> Complex {
            const double x = p.x, y = p.y;
            const Complex c0(2.0, -1.0), cx(2.5, 1.5), cy(-1.2, 0.8), c2(0.6, -0.3), cxy(0.9, 0.4);
            return Complex(1.2 + 0.7 * x - 1.1 * y, 0.4 - 0.5 * x + 0.6 * y)
                 + c0 * (0.25 * (x * x + y * y))
                 + cx * (x * x * x / 6.0) + cy * (y * y * y / 6.0)
                 + c2 * ((x * x * x * x - y * y * y * y) / 12.0)
                 + cxy * ((x * x * x * y + x * y * y * y) / 12.0);
        };
        auto exact_grad_u = [](const Vec2& p) -> std::pair<Complex, Complex> {
            const double x = p.x, y = p.y;
            const Complex c0(2.0, -1.0), cx(2.5, 1.5), cy(-1.2, 0.8), c2(0.6, -0.3), cxy(0.9, 0.4);
            const Complex ux = Complex(0.7, -0.5) + c0 * (0.5 * x) + cx * (0.5 * x * x)
                             + c2 * (x * x * x / 3.0) + cxy * ((3.0 * x * x * y + y * y * y) / 12.0);
            const Complex uy = Complex(-1.1, 0.6) + c0 * (0.5 * y) + cy * (0.5 * y * y)
                             - c2 * (y * y * y / 3.0) + cxy * ((x * x * x + 3.0 * x * y * y) / 12.0);
            return {ux, uy};
        };
        auto f_func = [](const Vec2& p) -> Complex {
            const double x = p.x, y = p.y;
            return Complex(2.0, -1.0) + Complex(2.5, 1.5) * x + Complex(-1.2, 0.8) * y
                 + Complex(0.6, -0.3) * (x * x - y * y) + Complex(0.9, 0.4) * (x * y);
        };
        auto grad_f = [](const Vec2& p) -> std::pair<Complex, Complex> {
            const double x = p.x, y = p.y;
            return {Complex(2.5, 1.5) + Complex(1.2, -0.6) * x + Complex(0.9, 0.4) * y,
                    Complex(-1.2, 0.8) - Complex(1.2, -0.6) * y + Complex(0.9, 0.4) * x};
        };

        const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
        const std::size_t Ne_sec = 3;
        const std::size_t n_cell = 2 * Ne_sec + 1;  // 7 nodes/cell -> 72 total quadratic nodes
        std::vector<Vec2> cell_pts(n_cell);
        std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);
        for (std::size_t i = 0; i < n_cell; ++i) {
            cell_pts[i] = star_point(d6.cell_angle * static_cast<double>(i) / (n_cell - 1), 6, 0.08);
            if (i >= n_cell / 2 && i + 1 < n_cell) cell_bc[i] = BCType::Neumann;  // Mixed BC!
        }
        const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d6);

        std::vector<std::vector<Complex>> cell_bv(d6.order(), std::vector<Complex>(n_cell));
        HarmonicForcingData cell_forcing;
        cell_forcing.f.assign(d6.order(), std::vector<Complex>(n_cell));
        cell_forcing.dfdn.assign(d6.order(), std::vector<Complex>(n_cell));

        for (std::size_t g = 0; g < d6.order(); ++g) {
            for (std::size_t k = 0; k < n_cell; ++k) {
                const Vec2 pt = d6.ops[g].apply(cell_mesh.nodes[k]);
                double th = std::atan2(pt.y, pt.x);
                if (th < 0.0) th += kTwoPi;
                const Vec2 n = star_normal(th, 6, 0.08);
                if (cell_bc[k] == BCType::Dirichlet) {
                    cell_bv[g][k] = exact_u(pt);
                } else {
                    const auto [ux, uy] = exact_grad_u(pt);
                    cell_bv[g][k] = ux * n.x + uy * n.y;
                }
                cell_forcing.f[g][k] = f_func(pt);
                const auto [fx, fy] = grad_f(pt);
                cell_forcing.dfdn[g][k] = fx * n.x + fy * n.y;
            }
        }

        // Solve with BOTH MPI modes across all ranks in MPI_COMM_WORLD!
        const ComplexBoundarySolution sol_shared = find_BEM_unknowns_complex_mpi(
            cell_mesh, cell_bc, cell_bv, d6, cell_forcing,
            MPI_COMM_WORLD, MpiAssemblyMode::SharedGeometry);

        const ComplexBoundarySolution sol_direct = find_BEM_unknowns_complex_mpi(
            cell_mesh, cell_bc, cell_bv, d6, cell_forcing,
            MPI_COMM_WORLD, MpiAssemblyMode::IrrepDirect);

        // Serial reference on MPI_COMM_SELF (1 rank)
        const ComplexBoundarySolution sol_serial = find_BEM_unknowns_complex_mpi(
            cell_mesh, cell_bc, cell_bv, d6, cell_forcing,
            MPI_COMM_SELF, MpiAssemblyMode::SharedGeometry);

        // Parallel batch interior evaluation across all ranks
        const std::vector<Vec2> probes = {
            {0.0, 0.0}, {0.42, 0.18}, {-0.31, 0.44}, {-0.48, -0.29}, {0.35, -0.41},
            {0.15, 0.55}, {-0.52, 0.12}, {0.22, -0.22}
        };
        const std::vector<Complex> dom_shared = find_BEM_domain_batch_mpi(
            cell_mesh, sol_shared, probes, d6, cell_forcing, MPI_COMM_WORLD);
        const std::vector<Complex> dom_direct = find_BEM_domain_batch_mpi(
            cell_mesh, sol_direct, probes, d6, cell_forcing, MPI_COMM_WORLD);

        double max_bnd_shared = 0.0, max_bnd_direct = 0.0;
        for (std::size_t g = 0; g < d6.order(); ++g) {
            for (std::size_t k = 0; k < n_cell; ++k) {
                max_bnd_shared = std::max(max_bnd_shared, std::abs(sol_shared.u[g][k] - sol_serial.u[g][k]));
                max_bnd_shared = std::max(max_bnd_shared, std::abs(sol_shared.q[g][k] - sol_serial.q[g][k]));
                max_bnd_direct = std::max(max_bnd_direct, std::abs(sol_direct.u[g][k] - sol_serial.u[g][k]));
                max_bnd_direct = std::max(max_bnd_direct, std::abs(sol_direct.q[g][k] - sol_serial.q[g][k]));
            }
        }
        double max_dom_diff = 0.0, max_dom_err = 0.0;
        for (std::size_t q = 0; q < probes.size(); ++q) {
            max_dom_diff = std::max(max_dom_diff, std::abs(dom_shared[q] - dom_direct[q]));
            max_dom_err = std::max(max_dom_err, std::abs(dom_shared[q] - exact_u(probes[q])));
        }

        if (rank == 0) {
            std::cout << "  D6 Complex Harmonic Poisson (Mixed BC): |Shared-Serial|="
                      << std::scientific << std::setprecision(2) << max_bnd_shared
                      << " |Direct-Serial|=" << max_bnd_direct
                      << " |DomDiff|=" << max_dom_diff
                      << " |ExactErr|=" << max_dom_err << "\n";
        }
        check(max_bnd_shared < 1e-12, "D6 MPI SharedGeometry matches serial to machine precision");
        check(max_bnd_direct < 1e-12, "D6 MPI IrrepDirect matches serial to machine precision");
        check(max_dom_diff < 1e-12, "D6 MPI batch interior Shared == Direct");
        check(max_dom_err < 2e-4, "D6 MPI Complex Harmonic Poisson matches exact u");
    }

    // =========================================================================
    // TEST 3: General Non-Harmonic Transcendental Poisson with MPI-Parallel
    //         Symmetric RBF + MPI-Parallel Symmetric BEM (D3 Table 2 Complex!)
    // =========================================================================
    {
        auto u_ex = [](const Vec2& p) -> Complex {
            return Complex(std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3),
                           0.5 * std::cos(1.0 * p.x - 0.2) * std::sin(0.8 * p.y + 0.1));
        };
        auto f_fn = [](const Vec2& p) -> Complex {
            return Complex(-2.25 * std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3),
                           -0.82 * std::cos(1.0 * p.x - 0.2) * std::sin(0.8 * p.y + 0.1));
        };

        const SymmetryGroup d3c = SymmetryGroup::Dihedral3Complex();
        const std::size_t Ne_sec = 5, n_cell = 2 * Ne_sec + 1;
        std::vector<Vec2> cell_pts(n_cell);
        for (std::size_t i = 0; i < n_cell; ++i) {
            cell_pts[i] = star_point(d3c.cell_angle * static_cast<double>(i) / (n_cell - 1), 3, 0.12);
        }
        const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d3c);
        const std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);
        std::vector<std::vector<Complex>> cell_bv(d3c.order(), std::vector<Complex>(n_cell));
        for (std::size_t g = 0; g < d3c.order(); ++g) {
            for (std::size_t k = 0; k < n_cell; ++k) {
                cell_bv[g][k] = u_ex(d3c.ops[g].apply(cell_mesh.nodes[k]));
            }
        }

        const ComplexPoissonSolution psol_shared = solve_poisson_general_complex_mpi(
            cell_mesh, cell_bc, cell_bv, f_fn, d3c, {},
            MPI_COMM_WORLD, MpiAssemblyMode::SharedGeometry);

        const ComplexPoissonSolution psol_direct = solve_poisson_general_complex_mpi(
            cell_mesh, cell_bc, cell_bv, f_fn, d3c, {},
            MPI_COMM_WORLD, MpiAssemblyMode::IrrepDirect);

        const ComplexPoissonSolution psol_serial = solve_poisson_general_complex_mpi(
            cell_mesh, cell_bc, cell_bv, f_fn, d3c, {},
            MPI_COMM_SELF, MpiAssemblyMode::SharedGeometry);

        const std::vector<Vec2> probes = {{0.0, 0.0}, {0.4, 0.2}, {-0.3, 0.45}, {-0.4, -0.3}, {0.35, -0.45}};
        const std::vector<Complex> v_shared =
            find_poisson_domain_batch_mpi(cell_mesh, psol_shared, probes, d3c, MPI_COMM_WORLD);
        const std::vector<Complex> v_direct =
            find_poisson_domain_batch_mpi(cell_mesh, psol_direct, probes, d3c, MPI_COMM_WORLD);
        const std::vector<Complex> v_serial =
            find_poisson_domain_batch_mpi(cell_mesh, psol_serial, probes, d3c, MPI_COMM_SELF);

        double max_sh_diff = 0.0, max_dir_diff = 0.0, max_ex_err = 0.0;
        for (std::size_t q = 0; q < probes.size(); ++q) {
            max_sh_diff = std::max(max_sh_diff, std::abs(v_shared[q] - v_serial[q]));
            max_dir_diff = std::max(max_dir_diff, std::abs(v_direct[q] - v_serial[q]));
            max_ex_err = std::max(max_ex_err, std::abs(v_shared[q] - u_ex(probes[q])));
        }

        if (rank == 0) {
            std::cout << "  D3 Table-2 General Complex Poisson    : |Shared-Serial|="
                      << std::scientific << std::setprecision(2) << max_sh_diff
                      << " |Direct-Serial|=" << max_dir_diff
                      << " |ExactErr|=" << max_ex_err << "\n";
        }
        check(max_sh_diff < 1e-12, "D3 MPI General Poisson SharedGeometry == serial");
        check(max_dir_diff < 1e-12, "D3 MPI General Poisson IrrepDirect == serial");
        check(max_ex_err < 1e-4, "D3 MPI General Complex Poisson matches exact u to <1e-4");
    }

    MPI_Barrier(MPI_COMM_WORLD);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

#ifdef BEM_USING_MPI_THREAD_SHIM
    // When running locally with the bundled multi-threaded MPI-3 shim, exercise
    // P = 1, 2, 3, and 4 concurrent worker ranks in a single test run!
    for (int p : {1, 2, 3, 4}) {
        bem_mpi_shim::run_in_parallel_ranks(p, run_mpi_suite_body);
    }
#else
    // Under a real MPI launcher (mpirun / mpiexec), run directly on MPI_COMM_WORLD.
    run_mpi_suite_body();
#endif

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        std::cout << "\n========================================\n";
        std::cout << "MPI Tests passed: " << g_passed.load()
                  << ", failed: " << g_failed.load() << "\n";
        std::cout << "========================================\n";
    }

    MPI_Finalize();
    return (g_failed.load() == 0) ? 0 : 1;
}
