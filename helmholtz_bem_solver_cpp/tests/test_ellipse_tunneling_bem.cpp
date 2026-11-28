/**
 * @file test_ellipse_tunneling_bem.cpp
 * @brief Verification tests for the Curved Ellipse (D_2 symmetry) with attractive Robin BC:
 *        Two-Well Curvature Tunneling Doublet & Exponential Splitting!
 *
 * Theoretical References Tested Against:
 *   - K. Pankrashkin & N. Popoff (2016), "An effective Hamiltonian for the eigenvalue
 *     asymptotics of the Robin Laplacian with a large parameter", J. Math. Pures Appl. 106,
 *     615-650; & V. Bonnaillie-Noel, M. Dauge & N. Popoff.
 *   - On the ellipse (x/a)^2 + (y/b)^2 = 1 (a > b), curvature attains TWO symmetric global
 *     maxima kappa_max = a / b^2 at the two major-axis tips (+a, 0) and (-a, 0), and minima
 *     kappa_min = b / a^2 at (0, +-b).
 *   - For attractive Robin BC du/dn - alpha*u = 0, the two lowest eigenvalues E_1 (even A_1
 *     irrep of D_2) and E_2 (x-odd B_1 irrep of D_2) concentrate equally on the two tips
 *     and form an exponentially close symmetric/antisymmetric TUNNELING DOUBLET:
 *       E_1(alpha), E_2(alpha) = -alpha^2 - (a/b^2)*alpha + O(alpha^{1/2}),
 *       Delta E(alpha) = E_2(alpha) - E_1(alpha) > 0 decays EXPONENTIALLY as alpha grows!
 */

#include "bem/bessel.hpp"
#include "bem/forcing.hpp"
#include "bem/geometry.hpp"
#include "bem/solver.hpp"
#include "bem/symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace bem;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

std::vector<Vec2> sample_ellipse_cell_D2(double a, double b, std::size_t n_elems) {
    // Quadrant I: t from 0 (tip (a, 0)) to pi/2 (minor axis (0, b))
    const std::size_t n_pts = 2 * n_elems + 1;
    std::vector<Vec2> pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th = (0.5 * kPi) * static_cast<double>(i) / static_cast<double>(n_pts - 1);
        pts[i] = {a * std::cos(th), b * std::sin(th)};
    }
    return pts;
}

std::vector<Vec2> sample_ellipse_full(double a, double b, std::size_t n_elems_per_quad) {
    const std::size_t n_pts = 8 * n_elems_per_quad;
    std::vector<Vec2> pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_pts);
        pts[i] = {a * std::cos(th), b * std::sin(th)};
    }
    return pts;
}

/// Locates an attractive Robin eigenvalue E = -lam^2 in either:
///   - even A_1 sector (odd_in_x == false): uniform harmonic forcing f(x, y) = -1
///   - odd  B_1 sector (odd_in_x == true):  x-odd harmonic forcing  f(x, y) = -x
/// Both are exact boundary-only harmonic forcings (mu = 0, ZERO interior points!).
double locate_ellipse_robin_lambda(const BoundaryMesh& cell_mesh,
                                   const SymmetryGroup& d2,
                                   double alpha,
                                   bool odd_in_x,
                                   double lam_scan_start) {
    const std::size_t N0 = cell_mesh.num_nodes();
    const std::vector<BCType> bc(N0, BCType::Robin);
    const std::vector<double> sig(N0, -alpha);
    const std::vector<std::vector<double>> bv(d2.order(), std::vector<double>(N0, 0.0));

    EigenmodeForcingData forcing;
    if (!odd_in_x) {
        forcing = make_constant_forcing(cell_mesh, d2, Complex(-1.0, 0.0));
    } else {
        forcing = make_eigenmode_forcing(
            cell_mesh, d2, Complex(0.0, 0.0),
            [](const Vec2& p) { return Complex(-p.x, 0.0); },
            [](const Vec2&) { return std::make_pair(Complex(-1.0, 0.0), Complex(0.0, 0.0)); });
    }

    auto response_tip = [&](double lam) -> double {
        const BoundarySolution sol = find_helmholtz_unknowns(
            cell_mesh, bc, bv, Complex(0.0, lam), d2, forcing, sig, 16);
        return sol.u[0][0];  // tip (a, 0) where both A_1 and B_1 ground states are non-zero!
    };

    // Scan downward from lam_scan_start (above the pole, where response > 0) to bracket the highest lam pole!
    double hi = lam_scan_start;
    double r_hi = response_tip(hi);
    double lo = hi;
    bool bracketed = false;
    for (int step = 1; step <= 80; ++step) {
        lo = hi - 0.08;
        if (lo <= alpha * 0.5) break;
        const double r_lo = response_tip(lo);
        if (r_hi * r_lo < 0.0) {
            bracketed = true;
            break;
        }
        hi = lo;
        r_hi = r_lo;
    }
    if (!bracketed) {
        throw std::runtime_error("locate_ellipse_robin_lambda: failed to bracket eigenvalue.");
    }

    double a = lo, b = hi;
    double fa = 1.0 / response_tip(a);
    double fb = 1.0 / response_tip(b);
    for (int iter = 0; iter < 20; ++iter) {
        double c = (a * fb - b * fa) / (fb - fa);
        if (c <= a + 0.05 * (b - a) || c >= b - 0.05 * (b - a)) c = 0.5 * (a + b);
        const double fc = 1.0 / response_tip(c);
        if (std::abs(b - a) < 1e-8 * std::max(1.0, c) || std::abs(fc) < 1e-12) return c;
        if (fa * fc < 0.0) { b = c; fb = fc; }
        else { a = c; fa = fc; }
    }
    return 0.5 * (a + b);
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  Curved Ellipse Two-Well Curvature Tunneling Test Suite (D_2 Symmetry BEM)\n";
    std::cout << "=============================================================================\n";

    // Equal-area ellipse to unit disk: a*b = 1 with a = 1.4, b = 1 / 1.4 = 0.714286!
    const double a = 1.4;
    const double b = 1.0 / a;
    const double kappa_max = a / (b * b);  // a^3 = 2.744
    const double kappa_min = b / (a * a);  // 1/a^3 = 0.3644
    std::cout << "Equal-area ellipse (a=" << std::fixed << std::setprecision(4) << a
              << ", b=" << b << "): kappa_max(tips) = " << kappa_max
              << ", kappa_min(top/bot) = " << kappa_min << "\n\n";

    const SymmetryGroup d2 = SymmetryGroup::Dihedral(2);
    const std::size_t n_elems_quad = 12;
    const BoundaryMesh cell_mesh =
        build_mesh_quadratic(sample_ellipse_cell_D2(a, b, n_elems_quad), d2);
    const BoundaryMesh full_mesh =
        build_mesh_quadratic(sample_ellipse_full(a, b, n_elems_quad));

    // -------------------------------------------------------------------------
    // TEST 1: Inhomogeneous Helmholtz with Robin BC on Ellipse (D_2 vs Full C_1)
    // -------------------------------------------------------------------------
    {
        std::cout << "--- Test 1: Inhomogeneous Robin Helmholtz on Ellipse (D_2 vs Full C_1) ---\n";
        const Complex k(2.0, 0.3);
        const Complex sigma(1.5, -0.4);
        auto u_ex = [](const Vec2& p) -> Complex {
            return Complex(std::exp(0.35 * p.x - 0.4 * p.y) * std::sin(1.1 * p.x + 0.8 * p.y),
                           std::cos(0.9 * p.x - 1.2 * p.y));
        };
        auto grad_ex = [](const Vec2& p) -> std::pair<Complex, Complex> {
            const double e = std::exp(0.35 * p.x - 0.4 * p.y);
            const double s = std::sin(1.1 * p.x + 0.8 * p.y);
            const double c = std::cos(1.1 * p.x + 0.8 * p.y);
            const double s2 = std::sin(0.9 * p.x - 1.2 * p.y);
            return {{e * (0.35 * s + 1.1 * c), -0.9 * s2},
                    {e * (-0.4 * s + 0.8 * c), +1.2 * s2}};
        };
        auto f_ex = [&](const Vec2& p) -> Complex {
            const double e = std::exp(0.35 * p.x - 0.4 * p.y);
            const double s = std::sin(1.1 * p.x + 0.8 * p.y);
            const double c = std::cos(1.1 * p.x + 0.8 * p.y);
            const double lap_re = e * ((0.1225 + 0.16 - 1.21 - 0.64) * s + 2.0 * (0.385 - 0.32) * c);
            const double lap_im = -(0.81 + 1.44) * std::cos(0.9 * p.x - 1.2 * p.y);
            return Complex(lap_re, lap_im) + (k * k) * u_ex(p);
        };

        const std::size_t N0 = cell_mesh.num_nodes();
        const std::size_t Nf = full_mesh.num_nodes();
        const auto c_norm = compute_nodal_outward_normals(cell_mesh, d2);
        const auto f_norm = compute_nodal_outward_normals(full_mesh);

        std::vector<BCType> c_bc(N0, BCType::Robin), f_bc(Nf, BCType::Robin);
        std::vector<Complex> c_sig(N0, sigma), f_sig(Nf, sigma);
        std::vector<std::vector<Complex>> c_bv(d2.order(), std::vector<Complex>(N0));
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(Nf));

        for (std::size_t j = 0; j < N0; ++j) {
            for (std::size_t g = 0; g < d2.order(); ++g) {
                const Vec2 pt = d2.ops[g].apply(cell_mesh.nodes[j]);
                const Vec2 n = d2.ops[g].apply(c_norm[j]);
                const auto [gx, gy] = grad_ex(pt);
                c_bv[g][j] = (gx * n.x + gy * n.y) + sigma * u_ex(pt);
            }
        }
        for (std::size_t i = 0; i < Nf; ++i) {
            const Vec2 pt = full_mesh.nodes[i];
            const auto [gx, gy] = grad_ex(pt);
            f_bv[0][i] = (gx * f_norm[i].x + gy * f_norm[i].y) + sigma * u_ex(pt);
        }

        const auto int_cloud = generate_interior_points(cell_mesh, d2, 4);
        const auto sol_d2 = solve_helmholtz_general_complex(cell_mesh, c_bc, c_bv, k, f_ex, d2, int_cloud, c_sig);
        const auto sol_c1 = solve_helmholtz_general_complex(
            full_mesh, f_bc, f_bv, k, f_ex, SymmetryGroup::None(), int_cloud, f_sig);

        const Vec2 probe{0.42, -0.28};
        const Complex u_d2 = find_helmholtz_general_domain_complex(cell_mesh, sol_d2, probe, d2);
        const Complex u_c1 = find_helmholtz_general_domain_complex(full_mesh, sol_c1, probe);
        std::cout << "  Ellipse inhomogeneous Robin: exact err = " << std::scientific
                  << std::setprecision(2) << std::abs(u_d2 - u_ex(probe))
                  << " | D_2 vs C_1 diff = " << std::abs(u_d2 - u_c1) << "\n\n";
        check(std::abs(u_d2 - u_ex(probe)) < 3e-4, "Test 1 Ellipse inhomogeneous Robin accuracy");
        check(std::abs(u_d2 - u_c1) < 1e-12, "Test 1 Ellipse D_2 vs Full C_1 equivalence");
    }

    // -------------------------------------------------------------------------
    // TEST 2: Two-Well Curvature Tunneling Doublet (E_1 in A_1 vs E_2 in B_1)
    //         Pankrashkin & Popoff (2016): exponentially shrinking splitting Delta E!
    // -------------------------------------------------------------------------
    {
        std::cout << "--- Test 2: Two-Well Curvature Tunneling Doublet (A_1 Even vs B_1 Odd) ---\n";
        double prev_split = 1e10;
        for (double alpha : {2.0, 3.0, 4.5, 6.0}) {
            const double lam_start = std::sqrt(alpha * alpha + kappa_max * alpha) + 0.6;
            const double lam1 = locate_ellipse_robin_lambda(cell_mesh, d2, alpha, false, lam_start);
            const double lam2 = locate_ellipse_robin_lambda(cell_mesh, d2, alpha, true, lam1 + 0.05);
            const double E1 = -lam1 * lam1;
            const double E2 = -lam2 * lam2;
            const double split = E2 - E1;
            const double E_pp_lead = -(alpha * alpha + kappa_max * alpha);

            std::cout << "  alpha=" << std::fixed << std::setprecision(1) << alpha
                      << " | -a^2-kmax*a=" << std::setprecision(3) << E_pp_lead
                      << " | E_1(A_1)=" << std::setprecision(6) << E1
                      << " | E_2(B_1)=" << E2
                      << " | splitting dE=" << std::scientific << std::setprecision(3) << split << "\n";
            check(E1 < E2, "Tunneling ground state E_1(A_1) strictly below odd E_2(B_1)");
            check(split < prev_split, "Tunneling splitting shrinks rapidly with alpha");
            prev_split = split;
        }
        check(prev_split < 2e-2, "Exponentially small two-well tunneling splitting at alpha=6.0");

        // Verify strong localization at the two high-curvature major-axis tips (+-a, 0) vs (0, +-b)
        const double alpha = 4.5;
        const double lam1 = locate_ellipse_robin_lambda(
            cell_mesh, d2, alpha, false, std::sqrt(alpha * alpha + kappa_max * alpha) + 0.6);
        const std::size_t N0 = cell_mesh.num_nodes();
        const std::vector<BCType> bc(N0, BCType::Robin);
        const std::vector<double> sig(N0, -alpha);
        const std::vector<std::vector<double>> bv(d2.order(), std::vector<double>(N0, 0.0));
        const auto forcing = make_constant_forcing(cell_mesh, d2, Complex(-1.0, 0.0));
        const auto sol = find_helmholtz_unknowns(cell_mesh, bc, bv, Complex(0.0, lam1 + 0.05), d2, forcing, sig);
        const double tip_to_side = sol.u[0][0] / sol.u[0][N0 - 1];
        std::cout << "  Tip-to-minor-axis localization at alpha=4.5: u(a,0)/u(0,b) = "
                  << std::fixed << std::setprecision(2) << tip_to_side << "x!\n";
        check(tip_to_side > 5.0, "Strong two-well localization at ellipse major-axis tips");
    }

    std::cout << "\n=============================================================================\n";
    std::cout << "  ELLIPSE TUNNELING TESTS: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
