#include "bem/forcing.hpp"
#include "bem/solver.hpp"
#include "bem/symmetry.hpp"

#include <chrono>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace bem;

namespace {

Vec2 star_point(double theta, int lobes, double amp, double r0 = 1.0) {
    const double r = r0 + amp * std::cos(static_cast<double>(lobes) * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

}  // namespace

int main() {
    std::cout << "=======================================================================\n";
    std::cout << "  2D Inhomogeneous Helmholtz BEM Solver — Group-Theoretic Symmetry Demo\n";
    std::cout << "=======================================================================\n\n";

    // =========================================================================
    // DEMO 1: Exact Boundary-Only Resonant Helmholtz Forcing on D_3 Flower
    //   (nabla^2 + k^2) u = f,  where (nabla^2 + k^2) f = 0 (ZERO interior points!)
    // =========================================================================
    {
        std::cout << "[Demo 1] Resonant Inhomogeneous Helmholtz (mu = k = 2.0) on D_3 Flower\n";
        std::cout << "         Pure boundary-only Lobry & Broche Eq. (9) via K_V^(k), K_W^(k)\n";

        const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);
        const std::size_t elems_per_cell = 8;
        const std::size_t n_cell = 2 * elems_per_cell + 1;
        const std::size_t n_full = 2 * d3.order() * elems_per_cell;

        std::vector<Vec2> cell_pts(n_cell), full_pts(n_full);
        for (std::size_t i = 0; i < n_cell; ++i) {
            const double th = d3.cell_angle * static_cast<double>(i) / static_cast<double>(n_cell - 1);
            cell_pts[i] = star_point(th, 3, 0.15);
        }
        for (std::size_t i = 0; i < n_full; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_full);
            full_pts[i] = star_point(th, 3, 0.15);
        }

        const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d3);
        const BoundaryMesh full_mesh = build_mesh_quadratic(full_pts);

        const Complex k(2.0, 0.0);
        const Vec2 dk{0.6, 0.8};
        auto f_func = [&](const Vec2& p) -> Complex {
            return std::exp(Complex(0.0, 1.0) * k * dk.dot(p));
        };
        auto grad_f = [&](const Vec2& p) -> std::pair<Complex, Complex> {
            const Complex c = Complex(0.0, 1.0) * k * f_func(p);
            return {c * dk.x, c * dk.y};
        };
        auto u_exact = [&](const Vec2& p) -> Complex {
            const double s = dk.dot(p);
            return Complex(0.8, -0.4) * std::exp(Complex(0.0, 1.0) * k * (-0.8 * p.x + 0.6 * p.y)) +
                   (s / (Complex(0.0, 2.0) * k)) * std::exp(Complex(0.0, 1.0) * k * s);
        };

        const auto forcing_cell = make_eigenmode_forcing(cell_mesh, d3, k, f_func, grad_f);
        const auto forcing_full = make_eigenmode_forcing(full_mesh, SymmetryGroup::None(), k, f_func, grad_f);

        std::vector<BCType> bc_cell(n_cell, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_cell(d3.order(), std::vector<Complex>(n_cell));
        for (std::size_t g = 0; g < d3.order(); ++g)
            for (std::size_t j = 0; j < n_cell; ++j)
                bv_cell[g][j] = u_exact(d3.ops[g].apply(cell_mesh.nodes[j]));

        std::vector<BCType> bc_full(n_full, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_full(1, std::vector<Complex>(n_full));
        for (std::size_t i = 0; i < n_full; ++i) bv_full[0][i] = u_exact(full_mesh.nodes[i]);

        auto t0 = std::chrono::steady_clock::now();
        const auto sol_full = find_helmholtz_unknowns_complex(
            full_mesh, bc_full, bv_full, k, SymmetryGroup::None(), forcing_full);
        auto t1 = std::chrono::steady_clock::now();
        const auto sol_d3 = find_helmholtz_unknowns_complex(
            cell_mesh, bc_cell, bv_cell, k, d3, forcing_cell);
        auto t2 = std::chrono::steady_clock::now();

        const double ms_full = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double ms_d3 = std::chrono::duration<double, std::milli>(t2 - t1).count();

        const Vec2 probe{0.25, -0.32};
        const Complex u_d3 = find_helmholtz_domain_complex(cell_mesh, sol_d3, probe, d3, forcing_cell);
        const Complex u_full = find_helmholtz_domain_complex(full_mesh, sol_full, probe,
                                                             SymmetryGroup::None(), forcing_full);

        std::cout << "  Full C_1 (N = " << n_full << "): " << std::fixed << std::setprecision(2)
                  << ms_full << " ms\n";
        std::cout << "  Sym  D_3 (N_0 = " << n_cell << "): " << ms_d3 << " ms  (speedup = "
                  << (ms_full / ms_d3) << "x)\n";
        std::cout << "  Exact error at (0.25, -0.32): " << std::scientific << std::setprecision(3)
                  << std::abs(u_d3 - u_exact(probe))
                  << "  |  D_3 vs C_1 diff: " << std::abs(u_d3 - u_full) << "\n\n";
    }

    // =========================================================================
    // DEMO 2: General Arbitrary Inhomogeneous Helmholtz on D_6 Curved Star
    //   (nabla^2 + k^2) u = f(x, y)  with non-symmetric complex forcing & BCs!
    // =========================================================================
    {
        std::cout << "[Demo 2] General Non-Symmetric Inhomogeneous Helmholtz (k = 2.3) on D_6 Star\n";
        std::cout << "         Symmetry-Reduced Augmented Quartic TPS RBF + D_6 Helmholtz BEM\n";

        const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
        const std::size_t elems_per_cell = 6;
        const std::size_t n_cell = 2 * elems_per_cell + 1;
        const std::size_t n_full = 2 * d6.order() * elems_per_cell;  // 144 quadratic boundary nodes

        std::vector<Vec2> cell_pts(n_cell), full_pts(n_full);
        for (std::size_t i = 0; i < n_cell; ++i) {
            const double th = d6.cell_angle * static_cast<double>(i) / static_cast<double>(n_cell - 1);
            cell_pts[i] = star_point(th, 6, 0.12);
        }
        for (std::size_t i = 0; i < n_full; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_full);
            full_pts[i] = star_point(th, 6, 0.12);
        }

        const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d6);
        const BoundaryMesh full_mesh = build_mesh_quadratic(full_pts);

        const Complex k(2.3, 0.0);
        const double a = 0.4, b = -0.3, cx = 1.3, cy = 0.8, px = 1.0, py = -1.1;
        auto u_exact = [&](const Vec2& p) -> Complex {
            const double e = std::exp(a * p.x + b * p.y);
            return {e * std::sin(cx * p.x + cy * p.y), std::cos(px * p.x + py * p.y)};
        };
        auto f_func = [&](const Vec2& p) -> Complex {
            const double e = std::exp(a * p.x + b * p.y);
            const double s = std::sin(cx * p.x + cy * p.y);
            const double c = std::cos(cx * p.x + cy * p.y);
            const double lap_re =
                e * ((a * a + b * b - cx * cx - cy * cy) * s + 2.0 * (a * cx + b * cy) * c);
            const double lap_im = -(px * px + py * py) * std::cos(px * p.x + py * p.y);
            return Complex(lap_re, lap_im) + (k * k) * u_exact(p);
        };

        std::vector<BCType> bc_cell(n_cell, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_cell(d6.order(), std::vector<Complex>(n_cell));
        for (std::size_t g = 0; g < d6.order(); ++g)
            for (std::size_t j = 0; j < n_cell; ++j)
                bv_cell[g][j] = u_exact(d6.ops[g].apply(cell_mesh.nodes[j]));

        std::vector<BCType> bc_full(n_full, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_full(1, std::vector<Complex>(n_full));
        for (std::size_t i = 0; i < n_full; ++i) bv_full[0][i] = u_exact(full_mesh.nodes[i]);

        const auto int_cloud = generate_interior_points(cell_mesh, d6, 4);

        auto t0 = std::chrono::steady_clock::now();
        const auto sol_full = solve_helmholtz_general_complex(
            full_mesh, bc_full, bv_full, k, f_func, SymmetryGroup::None(), int_cloud);
        auto t1 = std::chrono::steady_clock::now();
        const auto sol_d6 = solve_helmholtz_general_complex(
            cell_mesh, bc_cell, bv_cell, k, f_func, d6, int_cloud);
        auto t2 = std::chrono::steady_clock::now();

        const double ms_full = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double ms_d6 = std::chrono::duration<double, std::milli>(t2 - t1).count();

        const Vec2 probe{-0.35, 0.42};
        const Complex u_d6 = find_helmholtz_general_domain_complex(cell_mesh, sol_d6, probe, d6);
        const Complex u_full = find_helmholtz_general_domain_complex(full_mesh, sol_full, probe);

        std::cout << "  Boundary nodes: " << n_full << "  |  RBF interior pts: " << int_cloud.size()
                  << "  |  Total RBF centers: " << sol_d6.particular.centers.size() << "\n";
        std::cout << "  Full C_1 total solve: " << std::fixed << std::setprecision(2) << ms_full << " ms\n";
        std::cout << "  Sym  D_6 total solve: " << ms_d6 << " ms  (speedup = "
                  << (ms_full / ms_d6) << "x)\n";
        std::cout << "  Exact error at (-0.35, 0.42): " << std::scientific << std::setprecision(3)
                  << std::abs(u_d6 - u_exact(probe))
                  << "  |  D_6 vs C_1 diff: " << std::abs(u_d6 - u_full) << "\n\n";
    }

    // =========================================================================
    // DEMO 3: Modified / Screened Helmholtz (k = 3.0i) & Damped Impedance (Robin)
    // =========================================================================
    {
        std::cout << "[Demo 3] Modified Helmholtz (nabla^2 u - 9 u = f) on D_4 Star\n";
        const SymmetryGroup d4 = SymmetryGroup::Dihedral(4);
        const std::size_t elems_per_cell = 5;
        const std::size_t n_cell = 2 * elems_per_cell + 1;
        std::vector<Vec2> cell_pts(n_cell);
        for (std::size_t i = 0; i < n_cell; ++i) {
            const double th = d4.cell_angle * static_cast<double>(i) / static_cast<double>(n_cell - 1);
            cell_pts[i] = star_point(th, 4, 0.14);
        }
        const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d4);
        const Complex k(0.0, 3.0);  // k^2 = -9

        auto u_exact = [](const Vec2& p) -> double {
            return std::exp(0.6 * p.x - 0.5 * p.y) * std::cos(1.1 * p.x + 0.9 * p.y);
        };
        auto f_func = [&](const Vec2& p) -> double {
            const double e = std::exp(0.6 * p.x - 0.5 * p.y);
            const double c = std::cos(1.1 * p.x + 0.9 * p.y);
            const double s = std::sin(1.1 * p.x + 0.9 * p.y);
            const double lap = e * ((0.36 + 0.25 - 1.21 - 0.81) * c - 2.0 * (0.66 - 0.45) * s);
            return lap - 9.0 * (e * c);
        };

        std::vector<BCType> bc_cell(n_cell, BCType::Dirichlet);
        std::vector<std::vector<double>> bv_cell(d4.order(), std::vector<double>(n_cell));
        for (std::size_t g = 0; g < d4.order(); ++g)
            for (std::size_t j = 0; j < n_cell; ++j)
                bv_cell[g][j] = u_exact(d4.ops[g].apply(cell_mesh.nodes[j]));

        const auto sol = solve_helmholtz_general(cell_mesh, bc_cell, bv_cell, k, f_func, d4);
        const Vec2 probe{0.22, 0.38};
        const double u_num = find_helmholtz_general_domain(cell_mesh, sol, probe, d4);
        std::cout << "  u_num(0.22, 0.38) = " << std::fixed << std::setprecision(10) << u_num
                  << "  |  u_exact = " << u_exact(probe)
                  << "  |  err = " << std::scientific << std::setprecision(2)
                  << std::abs(u_num - u_exact(probe)) << "\n";
    }

    return 0;
}
