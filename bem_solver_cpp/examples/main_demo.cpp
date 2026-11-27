/**
 * @file main_demo.cpp
 * @brief Two complete demonstrations of the C++17 2D Laplace BEM solver:
 *
 *   Part 1: Analytical harmonic verification on a smooth D_3-symmetric 3-lobed curve
 *           r(theta) = 1 + 0.15*cos(3*theta) with quadratic elements and completely
 *           non-symmetric boundary data.
 *
 *   Part 2: Exact reproduction of Example 1 from J. Lobry & C. Broche (1994),
 *           "Geometrical symmetry in the boundary element method", EABE 14, 229-238:
 *           A 3-arm Y-shaped conductor (N = 120 nodes) with complex sinusoidal voltages
 *           (100, 50*exp(i*pi/6), 75*exp(-i*pi/3)), comparing Full C1, Abelian C3,
 *           Dihedral D3 (Table 3 real), and Dihedral D3 (Table 2 complex), including
 *           measured CPU speedup ratios gamma_{C3} and gamma_{D3}!
 */

#include "bem/solver.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

static double exact_u(const bem::Vec2& p) {
    const double x = p.x;
    const double y = p.y;
    return 1.5
         + 2.0 * x - 1.5 * y
         + 0.4 * (x * x - y * y) + 0.8 * x * y
         + 0.25 * (x * x * x - 3.0 * x * y * y)
         - 0.35 * (3.0 * x * x * y - y * y * y);
}

static bem::Vec2 flower_point(double theta) {
    const double r = 1.0 + 0.15 * std::cos(3.0 * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

static void run_part1_analytical_flower() {
    using namespace bem;
    std::cout << "========================================================================\n";
    std::cout << " PART 1: Smooth D3 3-Lobed Domain (Quadratic Elements, Non-Symmetric u)\n";
    std::cout << "========================================================================\n";

    const std::size_t Ne_sector = 6;
    const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);

    // Fundamental cell Gamma_0 on [0, pi/3]
    const std::size_t n_cell = 2 * Ne_sector + 1;
    std::vector<Vec2> cell_pts(n_cell);
    for (std::size_t i = 0; i < n_cell; ++i) {
        cell_pts[i] = flower_point(d3.cell_angle * static_cast<double>(i) / (n_cell - 1));
    }
    const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d3);
    std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);
    std::vector<std::vector<double>> cell_bv(d3.order(), std::vector<double>(n_cell));
    for (std::size_t g = 0; g < d3.order(); ++g) {
        for (std::size_t j = 0; j < n_cell; ++j) {
            cell_bv[g][j] = exact_u(d3.ops[g].apply(cell_mesh.nodes[j]));
        }
    }
    const BoundarySolution sol_d3 = find_BEM_unknowns(cell_mesh, cell_bc, cell_bv, d3);

    // Full mesh comparison
    const std::size_t n_full = 2 * 6 * Ne_sector;
    std::vector<Vec2> full_pts(n_full);
    std::vector<BCType> full_bc(n_full, BCType::Dirichlet);
    std::vector<double> full_bv(n_full);
    for (std::size_t i = 0; i < n_full; ++i) {
        full_pts[i] = flower_point(kTwoPi * static_cast<double>(i) / n_full);
        full_bv[i] = exact_u(full_pts[i]);
    }
    const BoundaryMesh full_mesh = build_mesh_quadratic(full_pts);
    const BoundarySolution sol_full = find_BEM_unknowns(full_mesh, full_bc, full_bv);

    std::cout << "   Point (x, y)       Exact u        Full BEM       D3 Sym BEM     |D3 - Exact|\n";
    std::cout << "--------------------------------------------------------------------------------\n";
    for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.45, 0.20}, {-0.30, 0.50}, {-0.55, -0.35}, {0.40, -0.50}}) {
        const double u_ex = exact_u(pt);
        const double u_full = find_BEM_domain(full_mesh, sol_full, pt);
        const double u_d3 = find_BEM_domain(cell_mesh, sol_d3, pt, d3);
        std::cout << std::fixed << "(" << std::setw(5) << std::setprecision(2) << pt.x
                  << ", " << std::setw(5) << pt.y << ")  "
                  << std::setprecision(8) << std::setw(13) << u_ex << "  "
                  << std::setw(13) << u_full << "  "
                  << std::setw(13) << u_d3 << "  "
                  << std::scientific << std::setprecision(2) << std::abs(u_d3 - u_ex) << "\n";
    }
    std::cout << "\n";
}

static void run_part2_lobry_broche_example1() {
    using namespace bem;
    using Clock = std::chrono::steady_clock;

    std::cout << "========================================================================\n";
    std::cout << " PART 2: Lobry & Broche (1994) Example 1 - 3-Arm D3 Complex Conductor\n";
    std::cout << "         N = 120 boundary nodes | Full (C1) vs. C3 vs. D3 (Table 2 & 3)\n";
    std::cout << "========================================================================\n";

    // Fundamental cell Gamma_0 of the 3-arm conductor with 20 elements -> N = 6 * 20 = 120 nodes
    // (matching the N = 120 benchmark on p. 236 of Lobry & Broche 1994!).
    const double w = 0.25;
    const Vec2 P0{1.0, 0.0};
    const Vec2 P1{1.0, w};
    const Vec2 P2{w / std::sqrt(3.0), w};
    const std::size_t n_tip = 6;
    const std::size_t n_wall = 14;  // 6 + 14 = 20 elements per 1/6 cell -> N = 120 total nodes!

    const Complex V_arm[3] = {
        Complex(100.0, 0.0),
        Complex(50.0 * std::cos(kPi / 6.0), 50.0 * std::sin(kPi / 6.0)),
        Complex(75.0 * std::cos(kPi / 3.0), -75.0 * std::sin(kPi / 3.0))
    };
    auto arm_voltage = [&](const Vec2& pt) -> Complex {
        double th = std::atan2(pt.y, pt.x);
        if (th < 0.0) th += kTwoPi;
        if (th < kPi / 3.0 || th > 5.0 * kPi / 3.0) return V_arm[0];
        if (th < kPi) return V_arm[1];
        return V_arm[2];
    };

    // Build D3 cell (21 nodes, 20 elements)
    std::vector<Vec2> d3_pts;
    std::vector<BCType> d3_bc;
    for (std::size_t i = 0; i <= n_tip; ++i) {
        const double t = static_cast<double>(i) / n_tip;
        d3_pts.push_back((1.0 - t) * P0 + t * P1);
        d3_bc.push_back(BCType::Dirichlet);
    }
    for (std::size_t i = 1; i <= n_wall; ++i) {
        const double t = static_cast<double>(i) / n_wall;
        d3_pts.push_back((1.0 - t) * P1 + t * P2);
        d3_bc.push_back(BCType::Neumann);
    }

    // Build C3 cell (40 nodes, 40 elements)
    const SymmetryOp refl60 = SymmetryOp::reflection(kPi / 3.0);
    std::vector<Vec2> c3_pts = d3_pts;
    std::vector<BCType> c3_bc = d3_bc;
    for (std::size_t k = d3_pts.size() - 1; k-- > 1;) {
        c3_pts.push_back(refl60.apply(d3_pts[k]));
        c3_bc.push_back(d3_bc[k]);
    }

    // Build full C1 closed boundary (120 nodes, 120 elements)
    std::vector<Vec2> full_pts;
    std::vector<BCType> full_bc;
    for (int m = 0; m < 3; ++m) {
        const SymmetryOp rot = SymmetryOp::rotation(kTwoPi * m / 3.0);
        for (std::size_t i = 0; i < c3_pts.size(); ++i) {
            full_pts.push_back(rot.apply(c3_pts[i]));
            full_bc.push_back(c3_bc[i]);
        }
    }

    auto run_timed = [&](const SymmetryGroup& grp,
                         const std::vector<Vec2>& pts,
                         const std::vector<BCType>& bc,
                         double& elapsed_ms) {
        const BoundaryMesh mesh = build_mesh_linear(pts, grp);
        std::vector<std::vector<Complex>> bv(grp.order(), std::vector<Complex>(pts.size(), 0.0));
        for (std::size_t g = 0; g < grp.order(); ++g) {
            for (std::size_t j = 0; j < pts.size(); ++j) {
                if (bc[j] == BCType::Dirichlet) {
                    bv[g][j] = arm_voltage(grp.ops[g].apply(pts[j]));
                }
            }
        }
        const auto t0 = Clock::now();
        const ComplexBoundarySolution sol = find_BEM_unknowns_complex(mesh, bc, bv, grp);
        const auto t1 = Clock::now();
        elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return std::make_pair(mesh, sol);
    };

    const SymmetryGroup c1 = SymmetryGroup::None();
    const SymmetryGroup c3 = SymmetryGroup::Cyclic(3);
    const SymmetryGroup d3_real = SymmetryGroup::Dihedral(3);
    const SymmetryGroup d3_cplx = SymmetryGroup::Dihedral3Complex();

    double ms_full = 0.0, ms_c3 = 0.0, ms_d3r = 0.0, ms_d3c = 0.0;
    auto [m_full, s_full] = run_timed(c1, full_pts, full_bc, ms_full);
    auto [m_c3, s_c3] = run_timed(c3, c3_pts, c3_bc, ms_c3);
    auto [m_d3r, s_d3r] = run_timed(d3_real, d3_pts, d3_bc, ms_d3r);
    auto [m_d3c, s_d3c] = run_timed(d3_cplx, d3_pts, d3_bc, ms_d3c);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "CPU Time (N = 120):\n";
    std::cout << "  Full C1 (120 nodes)        : " << std::setw(7) << ms_full << " ms  (gain = 1.00x)\n";
    std::cout << "  Abelian C3 (40 cell nodes) : " << std::setw(7) << ms_c3   << " ms  (gain = "
              << (ms_full / ms_c3) << "x)\n";
    std::cout << "  Dihedral D3 Table 3 (real) : " << std::setw(7) << ms_d3r  << " ms  (gain = "
              << (ms_full / ms_d3r) << "x)\n";
    std::cout << "  Dihedral D3 Table 2 (cplx) : " << std::setw(7) << ms_d3c  << " ms  (gain = "
              << (ms_full / ms_d3c) << "x)\n\n";

    std::cout << "Complex Interior Potential phi(x, y) [Re + i*Im]:\n";
    std::cout << "   Point (x, y)       Full C1 (Re, Im)             D3 Table-2 (Re, Im)         |Diff|\n";
    std::cout << "---------------------------------------------------------------------------------------\n";
    for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.6, 0.0}, {-0.3, 0.52}, {-0.3, -0.52}}) {
        const Complex vf = find_BEM_domain_complex(m_full, s_full, pt, c1);
        const Complex vd = find_BEM_domain_complex(m_d3c, s_d3c, pt, d3_cplx);
        std::cout << std::fixed << "(" << std::setw(5) << std::setprecision(2) << pt.x
                  << ", " << std::setw(5) << pt.y << ")  "
                  << "(" << std::setw(9) << std::setprecision(4) << vf.real() << ", "
                  << std::setw(9) << vf.imag() << ")   "
                  << "(" << std::setw(9) << vd.real() << ", "
                  << std::setw(9) << vd.imag() << ")   "
                  << std::scientific << std::setprecision(2) << std::abs(vf - vd) << "\n";
    }
}

int main() {
    run_part1_analytical_flower();
    run_part2_lobry_broche_example1();
    return 0;
}
