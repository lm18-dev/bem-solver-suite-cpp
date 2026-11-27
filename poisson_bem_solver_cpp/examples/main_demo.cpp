/**
 * @file main_demo.cpp
 * @brief Demonstrates the 2D Poisson BEM solver (nabla^2 u = f) in two modes:
 *
 *   Demo 1: Exact Boundary-Only Harmonic Forcing (nabla^2 f = 0) using Lobry & Broche
 *           (1994) Equations (6) & (9) on a D_3-symmetric curved domain with a
 *           NON-SYMMETRIC harmonic forcing term f(x, y) = 2 + 3x - 1.5y + 0.8(x^2-y^2) + 1.2xy.
 *           (Zero interior points needed!)
 *
 *   Demo 2: General NON-HARMONIC Forcing (nabla^2 f != 0) using Meshless Particular
 *           Solutions (Augmented Quartic TPS RBF) + D_3 symmetry-reduced BEM for the
 *           transcendental non-symmetric source f(x, y) = -2.25*sin(1.2x + 0.4)*cos(0.9y - 0.3).
 */

#include "bem/solver.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

static bem::Vec2 flower_point(double theta) {
    const double r = 1.0 + 0.15 * std::cos(3.0 * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

// =============================================================================
// Demo 1: Exact Harmonic Forcing (nabla^2 u = f, nabla^2 f = 0)
// =============================================================================
static void run_demo1_harmonic_forcing() {
    using namespace bem;
    std::cout << "===========================================================================\n";
    std::cout << " DEMO 1: Exact Boundary-Only Poisson BEM (Lobry & Broche 1994, Eqs. 6 & 9)\n";
    std::cout << "         nabla^2 u = f = 2 + 3x - 1.5y + 0.8(x^2 - y^2) + 1.2xy  (nabla^2 f = 0)\n";
    std::cout << "         Curved D3 Flower | Quadratic Elements | ZERO Interior Points!\n";
    std::cout << "===========================================================================\n";

    auto exact_u = [](const Vec2& p) -> double {
        const double x = p.x, y = p.y;
        return 1.0 + x - 2.0 * y                         // harmonic homogeneous part
             + 0.5 * (x * x + y * y)                     // -> laplacian = 2.0
             + 0.5 * (x * x * x)                         // -> laplacian = 3.0*x
             - 0.25 * (y * y * y)                        // -> laplacian = -1.5*y
             + (0.8 / 12.0) * (x * x * x * x - y * y * y * y)   // -> laplacian = 0.8*(x^2 - y^2)
             + (1.2 / 12.0) * (x * x * x * y + x * y * y * y);  // -> laplacian = 1.2*x*y
    };
    auto f_func = [](const Vec2& p) -> Complex {
        const double x = p.x, y = p.y;
        return Complex(2.0 + 3.0 * x - 1.5 * y + 0.8 * (x * x - y * y) + 1.2 * x * y, 0.0);
    };
    auto grad_f_func = [](const Vec2& p) -> std::pair<Complex, Complex> {
        const double x = p.x, y = p.y;
        return {Complex(3.0 + 1.6 * x + 1.2 * y, 0.0),
                Complex(-1.5 - 1.6 * y + 1.2 * x, 0.0)};
    };

    const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);
    const std::size_t Ne_sector = 6;
    const std::size_t n_cell = 2 * Ne_sector + 1;
    std::vector<Vec2> cell_pts(n_cell);
    for (std::size_t i = 0; i < n_cell; ++i) {
        cell_pts[i] = flower_point(d3.cell_angle * static_cast<double>(i) / (n_cell - 1));
    }
    const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d3);
    const std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);

    std::vector<std::vector<double>> cell_bv(d3.order(), std::vector<double>(n_cell));
    for (std::size_t g = 0; g < d3.order(); ++g) {
        for (std::size_t k = 0; k < n_cell; ++k) {
            cell_bv[g][k] = exact_u(d3.ops[g].apply(cell_mesh.nodes[k]));
        }
    }

    const HarmonicForcingData forcing = make_harmonic_forcing(cell_mesh, d3, f_func, grad_f_func);
    const BoundarySolution sol = find_BEM_unknowns(cell_mesh, cell_bc, cell_bv, d3, forcing);

    std::cout << "   Point (x, y)       Exact u        D3 Poisson BEM     |Error|\n";
    std::cout << "--------------------------------------------------------------------\n";
    for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.45, 0.20}, {-0.35, 0.45}, {-0.50, -0.35}, {0.40, -0.45}}) {
        const double u_ex = exact_u(pt);
        const double u_num = find_BEM_domain(cell_mesh, sol, pt, d3, forcing);
        std::cout << std::fixed << "(" << std::setw(5) << std::setprecision(2) << pt.x
                  << ", " << std::setw(5) << pt.y << ")  "
                  << std::setprecision(8) << std::setw(13) << u_ex << "   "
                  << std::setw(14) << u_num << "   "
                  << std::scientific << std::setprecision(2) << std::abs(u_num - u_ex) << "\n";
    }
    std::cout << "\n";
}

// =============================================================================
// Demo 2: General Non-Harmonic Forcing via Augmented Quartic TPS RBF (MPS/DRM)
// =============================================================================
static void run_demo2_general_nonharmonic_forcing() {
    using namespace bem;
    std::cout << "===========================================================================\n";
    std::cout << " DEMO 2: General Non-Harmonic Poisson BEM (MPS / Dual Reciprocity RBF + D3)\n";
    std::cout << "         nabla^2 u = f = -2.25 * sin(1.2x + 0.4) * cos(0.9y - 0.3)\n";
    std::cout << "         Curved D3 Flower | Quadratic Elements | Auto Interior RBF Points\n";
    std::cout << "===========================================================================\n";

    auto exact_u = [](const Vec2& p) -> double {
        return std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3)
             + 0.5 * std::exp(0.5 * p.x) * std::cos(0.5 * p.y);
    };
    auto f_func = [](const Vec2& p) -> double {
        return -2.25 * std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3);
    };

    const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);
    const std::size_t Ne_sector = 6;
    const std::size_t n_cell = 2 * Ne_sector + 1;
    std::vector<Vec2> cell_pts(n_cell);
    for (std::size_t i = 0; i < n_cell; ++i) {
        cell_pts[i] = flower_point(d3.cell_angle * static_cast<double>(i) / (n_cell - 1));
    }
    const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d3);
    const std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);

    std::vector<std::vector<double>> cell_bv(d3.order(), std::vector<double>(n_cell));
    for (std::size_t g = 0; g < d3.order(); ++g) {
        for (std::size_t k = 0; k < n_cell; ++k) {
            cell_bv[g][k] = exact_u(d3.ops[g].apply(cell_mesh.nodes[k]));
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const PoissonSolution sol = solve_poisson_general(cell_mesh, cell_bc, cell_bv, f_func, d3);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms_d3 = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Equivalent Full C1 solve for timing & accuracy comparison
    const std::size_t n_full = 2 * 6 * Ne_sector;
    std::vector<Vec2> full_pts(n_full);
    std::vector<BCType> full_bc(n_full, BCType::Dirichlet);
    std::vector<double> full_bv(n_full);
    for (std::size_t i = 0; i < n_full; ++i) {
        full_pts[i] = flower_point(kTwoPi * static_cast<double>(i) / n_full);
        full_bv[i] = exact_u(full_pts[i]);
    }
    const BoundaryMesh full_mesh = build_mesh_quadratic(full_pts);
    const std::vector<Vec2> full_int = generate_interior_points(cell_mesh, d3, 4);
    const auto t2 = std::chrono::steady_clock::now();
    const PoissonSolution sol_full =
        solve_poisson_general(full_mesh, full_bc, full_bv, f_func, full_int);
    const auto t3 = std::chrono::steady_clock::now();
    const double ms_full = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "End-to-End Poisson Timing (RBF Particular Solution + BEM Solve):\n";
    std::cout << "  Full C1 (no symmetry) : " << std::setw(7) << ms_full << " ms\n";
    std::cout << "  D3 Symmetry-Reduced   : " << std::setw(7) << ms_d3 << " ms  (gain = "
              << (ms_full / ms_d3) << "x)\n\n";

    std::cout << "   Point (x, y)       Exact u        D3 General BEM     |D3 - Full|    |D3 - Exact|\n";
    std::cout << "-------------------------------------------------------------------------------------\n";
    for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.45, 0.20}, {-0.35, 0.45}, {-0.50, -0.35}, {0.40, -0.45}}) {
        const double u_ex = exact_u(pt);
        const double u_d3 = find_poisson_domain(cell_mesh, sol, pt, d3);
        const double u_fl = find_poisson_domain(full_mesh, sol_full, pt);
        std::cout << std::fixed << "(" << std::setw(5) << std::setprecision(2) << pt.x
                  << ", " << std::setw(5) << pt.y << ")  "
                  << std::setprecision(8) << std::setw(13) << u_ex << "   "
                  << std::setw(14) << u_d3 << "   "
                  << std::scientific << std::setprecision(2) << std::abs(u_d3 - u_fl) << "     "
                  << std::abs(u_d3 - u_ex) << "\n";
    }
}

int main() {
    run_demo1_harmonic_forcing();
    run_demo2_general_nonharmonic_forcing();
    return 0;
}
