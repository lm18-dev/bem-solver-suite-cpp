/**
 * @file test_curved_robin_bem.cpp
 * @brief Verification tests for the 2D Inhomogeneous Helmholtz & Robin Laplacian on
 *        CURVED BOUNDARIES with Lobry & Broche (1994) symmetry decomposition.
 *
 * Theoretical References Tested Against:
 *   1. P. Freitas & D. Krejcirik (2015), "The first Robin eigenvalue with negative
 *      boundary parameter", Adv. Math. 280, 322-339.
 *      - On a disk B_R of constant curvature kappa = 1/R with attractive Robin BC
 *        du/dn - alpha*u = 0 (sigma = -alpha < 0), the exact principal eigenvalue
 *        E_1(B_R, -alpha) = -lambda_1^2 satisfies the exact Bessel secular equation:
 *            lambda_1 * I_1(lambda_1 * R) = alpha * I_0(lambda_1 * R),
 *        with asymptotic curvature shift:
 *            E_1(B_R, -alpha) = -alpha^2 - (alpha / R) - 1/(4*R^2) + O(alpha^{-1}).
 *
 *   2. K. Pankrashkin & N. Popoff (2015), "Mean curvature bounds and eigenvalues of
 *      Robin Laplacians", Calc. Var. PDE 54, 1947-1961; & J. Math. Pures Appl. 106 (2016).
 *      - On a smooth curved domain Omega in R^2 with maximum boundary curvature kappa_max:
 *            E_1(Omega, -alpha) = -alpha^2 - kappa_max * alpha + O(alpha^{2/3}),
 *        giving the reverse Faber-Krahn inequality E_1(Omega_flower, -alpha) < E_1(B_1, -alpha)
 *        for equal-area star domains (since kappa_max > 1) and strong eigenmode localization
 *        at the high-curvature lobe tips!
 *
 *   3. Exact Fourier-Bessel / Dini Analytical Solution on the Disk B_R:
 *      - Closed-form oscillatory, modified, and inhomogeneous Helmholtz solutions with
 *        Robin BCs (repulsive and attractive), verifying O(h^4) quadratic convergence and
 *        D_n vs Full C_1 equivalence to machine precision.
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

/// Real modified Bessel functions I_0(x), I_1(x) via our 15-digit complex Bessel module.
double bessel_I0(double x) {
    return bessel_J0(Complex(0.0, x)).real();
}
double bessel_I1(double x) {
    return bessel_J1(Complex(0.0, x)).imag();
}

/// Exact Bessel J_m(z) for non-negative integer order m via upward/power recurrence.
double bessel_Jm_real(int m, double x) {
    if (m == 0) return bessel_J0(Complex(x, 0.0)).real();
    if (m == 1) return bessel_J1(Complex(x, 0.0)).real();
    // Upward recurrence is stable for m <= |x| + 2; for small x use ascending power series.
    if (std::abs(x) < 1e-15) return 0.0;
    const double w = -0.25 * x * x;
    double fact = 1.0;
    for (int k = 2; k <= m; ++k) fact *= static_cast<double>(k);
    double term = std::pow(0.5 * x, m) / fact;
    double sum = term;
    for (int k = 1; k <= 50; ++k) {
        term *= w / (static_cast<double>(k) * static_cast<double>(k + m));
        sum += term;
        if (std::abs(term) < 1e-16 * std::max(1.0, std::abs(sum))) break;
    }
    return sum;
}

/// Exact derivative d/dr [J_m(k*r)] = k * (m/(k*r) * J_m(k*r) - J_{m+1}(k*r)).
double d_bessel_Jm_dr(int m, double k, double r) {
    if (m == 0) return -k * bessel_J1(Complex(k * r, 0.0)).real();
    return (static_cast<double>(m) / r) * bessel_Jm_real(m, k * r) -
           k * bessel_Jm_real(m + 1, k * r);
}

/// Exact root lambda_1 > alpha of lambda * I_1(lambda * R) - alpha * I_0(lambda * R) = 0
/// (Freitas & Krejcirik 2015, exact principal attractive Robin eigenvalue E_1 = -lambda_1^2 on B_R).
double exact_disk_robin_lambda1(double R, double alpha) {
    // Initial guess from Pankrashkin-Popoff / Freitas-Krejcirik asymptotic:
    //   lambda^2 approx alpha^2 + alpha/R + 1/(4*R^2)
    double lam = std::sqrt(alpha * alpha + alpha / R + 0.25 / (R * R));
    for (int iter = 0; iter < 30; ++iter) {
        const double z = lam * R;
        const double I0 = bessel_I0(z);
        const double I1 = bessel_I1(z);
        // f(lam) = lam * I1(lam*R) - alpha * I0(lam*R)
        // d/dz [z * I1(z)] = z * I0(z)  =>  d/dlam [lam * I1(lam*R)] = R * lam * I0(z)
        // d/dlam [-alpha * I0(lam*R)] = -alpha * R * I1(z)
        const double f = lam * I1 - alpha * I0;
        const double df = R * (lam * I0 - alpha * I1);
        const double step = f / df;
        lam -= step;
        if (std::abs(step) < 1e-14 * lam) break;
    }
    return lam;
}

/// Curved star boundary r(theta) = R0 + amp * cos(lobes * theta), with exact signed curvature kappa(theta).
Vec2 star_point(double theta, double r0, int lobes, double amp) {
    const double r = r0 + amp * std::cos(static_cast<double>(lobes) * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

double star_curvature(double theta, double r0, int lobes, double amp) {
    const double m = static_cast<double>(lobes);
    const double r = r0 + amp * std::cos(m * theta);
    const double rp = -amp * m * std::sin(m * theta);
    const double rpp = -amp * m * m * std::cos(m * theta);
    const double num = r * r + 2.0 * rp * rp - r * rpp;
    const double den = std::pow(r * r + rp * rp, 1.5);
    return num / den;
}

std::vector<Vec2> sample_star_cell(std::size_t n_cell_pts, const SymmetryGroup& grp,
                                   double r0, int lobes, double amp) {
    std::vector<Vec2> pts(n_cell_pts);
    for (std::size_t i = 0; i < n_cell_pts; ++i) {
        const double th = grp.cell_angle * static_cast<double>(i) /
                          static_cast<double>(n_cell_pts - 1);
        pts[i] = star_point(th, r0, lobes, amp);
    }
    return pts;
}

std::vector<Vec2> sample_star_full(std::size_t n_pts, double r0, int lobes, double amp) {
    std::vector<Vec2> pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_pts);
        pts[i] = star_point(th, r0, lobes, amp);
    }
    return pts;
}

/// Locates the principal attractive Robin eigenvalue E_1(Omega, -alpha) = -lambda_1^2 directly
/// from our BEM solver by finding the sign-change pole of u(tip; lambda) for uniform forcing
/// (-Delta + lambda^2) u = 1, (du/dn - alpha*u)|_Gamma = 0 (i.e. root of 1 / u(tip; lambda) = 0)!
double locate_bem_principal_robin_lambda1(const BoundaryMesh& cell_mesh,
                                          const SymmetryGroup& group,
                                          double alpha,
                                          double lam_lo,
                                          double lam_hi) {
    const std::size_t N0 = cell_mesh.num_nodes();
    const std::vector<BCType> bc(N0, BCType::Robin);
    const std::vector<double> sigma(N0, -alpha);
    const std::vector<std::vector<double>> bv(group.order(), std::vector<double>(N0, 0.0));
    const EigenmodeForcingData forcing = make_constant_forcing(cell_mesh, group, Complex(-1.0, 0.0));

    auto inv_response = [&](double lam) -> double {
        const BoundarySolution sol = find_helmholtz_unknowns(
            cell_mesh, bc, bv, Complex(0.0, lam), group, forcing, sigma, 16);
        // Node 0 is at theta = 0 (lobe tip / max curvature point): u_tip ~ C / (lam^2 - lam_1^2)
        return 1.0 / sol.u[0][0];
    };

    double a = lam_lo;
    double b = lam_hi;
    double fa = inv_response(a);
    double fb = inv_response(b);
    if (fa * fb > 0.0) {
        throw std::runtime_error("locate_bem_principal_robin_lambda1: bracket did not straddle pole.");
    }

    // Secant-safeguarded bisection (Illinois/regula-falsi style) -> 1e-8 accuracy in ~10 evals!
    for (int iter = 0; iter < 18; ++iter) {
        double c = (a * fb - b * fa) / (fb - fa);
        if (c <= a + 0.05 * (b - a) || c >= b - 0.05 * (b - a)) {
            c = 0.5 * (a + b);
        }
        const double fc = inv_response(c);
        if (std::abs(b - a) < 1e-8 * std::max(1.0, c) || std::abs(fc) < 1e-12) {
            return c;
        }
        if (fa * fc < 0.0) {
            b = c;
            fb = fc;
        } else {
            a = c;
            fa = fc;
        }
    }
    return 0.5 * (a + b);
}

// =============================================================================
// TEST 1: Exact Closed-Form Curved-Disk Inhomogeneous Robin Helmholtz Solution
//         (Fourier-Bessel / Dini analytical matching + O(h^4) convergence + D_6 == C_1)
// =============================================================================
void test_curved_disk_exact_robin_inhomogeneous() {
    std::cout << "--- Test 1: Exact Closed-Form Disk Inhomogeneous Robin Helmholtz (B_1) ---\n";

    // Solve (nabla^2 + k^2) u = f on unit disk B_1 with homogeneous Robin BC:
    //   du/dr + sigma * u = 0  at r = 1.
    // Choose multi-mode Bessel forcing (non-symmetric in theta!):
    //   f(r, theta) = A0 * J_0(mu*r) + A1 * J_1(mu*r)*cos(theta - 0.4)
    //               + A2 * J_2(mu*r)*sin(2*theta + 0.7)
    // Since (nabla^2 + mu^2) f = 0 (mu != k), the exact particular solution is u_p = f/(k^2 - mu^2).
    // Adding homogeneous Helmholtz modes c_m * J_m(k*r) * trig(m*theta) with exact Robin matching:
    //   c_m = - (u_p_m'(1) + sigma * u_p_m(1)) / (k*J_m'(k) + sigma * J_m(k))
    // produces the EXACT closed-form inhomogeneous Robin solution on the curved unit disk!
    const double R = 1.0;
    const double k_val = 2.1;
    const double mu_val = 1.35;
    const double sigma = 1.75;
    const double A0 = 1.4, A1 = -0.9, A2 = 1.1;
    const double phi1 = 0.4, phi2 = 0.7;
    const double inv_km = 1.0 / (k_val * k_val - mu_val * mu_val);

    auto calc_cm = [&](int m, double Am) {
        const double up_val = Am * inv_km * bessel_Jm_real(m, mu_val * R);
        const double up_dr = Am * inv_km * d_bessel_Jm_dr(m, mu_val, R);
        const double denom = d_bessel_Jm_dr(m, k_val, R) + sigma * bessel_Jm_real(m, k_val * R);
        return -(up_dr + sigma * up_val) / denom;
    };
    const double c0 = calc_cm(0, A0);
    const double c1 = calc_cm(1, A1);
    const double c2 = calc_cm(2, A2);

    auto f_func = [&](const Vec2& p) -> double {
        const double r = p.norm();
        const double th = std::atan2(p.y, p.x);
        return A0 * bessel_Jm_real(0, mu_val * r) +
               A1 * bessel_Jm_real(1, mu_val * r) * std::cos(th - phi1) +
               A2 * bessel_Jm_real(2, mu_val * r) * std::sin(2.0 * th + phi2);
    };
    auto grad_f = [&](const Vec2& p) -> std::pair<Complex, Complex> {
        const double r = p.norm();
        const double th = std::atan2(p.y, p.x);
        const double cth = std::cos(th), sth = std::sin(th);
        const double fr = A0 * d_bessel_Jm_dr(0, mu_val, r) +
                          A1 * d_bessel_Jm_dr(1, mu_val, r) * std::cos(th - phi1) +
                          A2 * d_bessel_Jm_dr(2, mu_val, r) * std::sin(2.0 * th + phi2);
        const double fth_over_r =
            (-A1 * bessel_Jm_real(1, mu_val * r) * std::sin(th - phi1) +
             2.0 * A2 * bessel_Jm_real(2, mu_val * r) * std::cos(2.0 * th + phi2)) / r;
        return {Complex(fr * cth - fth_over_r * sth, 0.0),
                Complex(fr * sth + fth_over_r * cth, 0.0)};
    };
    auto u_exact = [&](const Vec2& p) -> double {
        const double r = p.norm();
        const double th = std::atan2(p.y, p.x);
        const double u_p = f_func(p) * inv_km;
        const double u_h = c0 * bessel_Jm_real(0, k_val * r) +
                           c1 * bessel_Jm_real(1, k_val * r) * std::cos(th - phi1) +
                           c2 * bessel_Jm_real(2, k_val * r) * std::sin(2.0 * th + phi2);
        return u_p + u_h;
    };

    const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
    const Vec2 probe{0.34, -0.48};
    const double u_ref = u_exact(probe);

    // 1a. Quadratic convergence using exact boundary-only off-resonant forcing with D_6 symmetry
    std::vector<double> errs;
    for (std::size_t elems_per_cell : {1, 2, 4}) {
        const std::size_t n_cell = 2 * elems_per_cell + 1;
        const BoundaryMesh cell_mesh =
            build_mesh_quadratic(sample_star_cell(n_cell, d6, R, 6, 0.0), d6);
        const auto forcing = make_eigenmode_forcing(
            cell_mesh, d6, Complex(mu_val, 0.0),
            [&](const Vec2& p) { return Complex(f_func(p), 0.0); }, grad_f);

        std::vector<BCType> bc(n_cell, BCType::Robin);
        std::vector<double> sig(n_cell, sigma);
        std::vector<std::vector<double>> bv(d6.order(), std::vector<double>(n_cell, 0.0));

        const BoundarySolution sol =
            find_helmholtz_unknowns(cell_mesh, bc, bv, Complex(k_val, 0.0), d6, forcing, sig);
        const double u_num = find_helmholtz_domain(cell_mesh, sol, probe, d6, forcing);
        errs.push_back(std::abs(u_num - u_ref));
    }
    const double order = std::log2(errs[1] / errs[2]);
    std::cout << "  1a Disk exact Robin (Ne=12,24,48): " << std::scientific << std::setprecision(2)
              << errs[0] << ", " << errs[1] << ", " << errs[2]
              << " (order = " << std::fixed << order << ")\n";
    check(order > 3.7 && errs[2] < 2e-6, "Test 1a curved disk Robin O(h^4) convergence");

    // 1b. General RBF inhomogeneous solver + D_6 vs Full C_1 equivalence on curved disk
    {
        const std::size_t elems_per_cell = 3;
        const std::size_t n_cell = 2 * elems_per_cell + 1;
        const BoundaryMesh cell_mesh =
            build_mesh_quadratic(sample_star_cell(n_cell, d6, R, 6, 0.0), d6);
        const BoundaryMesh full_mesh =
            build_mesh_quadratic(sample_star_full(2 * d6.order() * elems_per_cell, R, 6, 0.0));

        const auto int_cloud = generate_interior_points(cell_mesh, d6, 4);
        std::vector<BCType> bc_cell(n_cell, BCType::Robin), bc_full(full_mesh.num_nodes(), BCType::Robin);
        std::vector<double> sig_cell(n_cell, sigma), sig_full(full_mesh.num_nodes(), sigma);
        std::vector<std::vector<double>> bv_cell(d6.order(), std::vector<double>(n_cell, 0.0));
        std::vector<std::vector<double>> bv_full(1, std::vector<double>(full_mesh.num_nodes(), 0.0));

        const auto sol_d6 = solve_helmholtz_general(
            cell_mesh, bc_cell, bv_cell, Complex(k_val, 0.0), f_func, d6, int_cloud, sig_cell);
        const auto sol_c1 = solve_helmholtz_general(
            full_mesh, bc_full, bv_full, Complex(k_val, 0.0), f_func, SymmetryGroup::None(),
            int_cloud, sig_full);

        const double u_d6 = find_helmholtz_general_domain(cell_mesh, sol_d6, probe, d6);
        const double u_c1 = find_helmholtz_general_domain(full_mesh, sol_c1, probe);
        std::cout << "  1b General RBF Disk Robin: exact err = " << std::scientific
                  << std::abs(u_d6 - u_ref) << " | D_6 vs C_1 diff = " << std::abs(u_d6 - u_c1) << "\n";
        check(std::abs(u_d6 - u_ref) < 5e-5, "Test 1b general RBF curved disk Robin accuracy");
        check(std::abs(u_d6 - u_c1) < 1e-12, "Test 1b general RBF curved disk D_6 == C_1");
    }
}

// =============================================================================
// TEST 2: Freitas & Krejcirik (2015) / Pankrashkin & Popoff (2015)
//         Curvature-Shifted Principal Attractive Robin Eigenvalue on the Disk B_1!
// =============================================================================
void test_disk_curvature_shifted_robin_eigenvalue() {
    std::cout << "\n--- Test 2: Disk Curvature-Shifted Attractive Robin Eigenvalue (Freitas-Krejcirik 2015) ---\n";

    const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
    const std::size_t elems_per_cell = 4;
    const std::size_t n_cell = 2 * elems_per_cell + 1;  // 48 quadratic elements on unit circle
    const BoundaryMesh cell_mesh =
        build_mesh_quadratic(sample_star_cell(n_cell, d6, 1.0, 6, 0.0), d6);

    for (double alpha : {2.0, 4.0, 6.0}) {
        const double lam_exact = exact_disk_robin_lambda1(1.0, alpha);
        const double E1_exact = -lam_exact * lam_exact;
        // Exact 3-term disk asymptotic from I_1(z)/I_0(z) = 1 - 1/(2z) - 1/(8z^2) + ...:
        //   lam_1 = alpha + 1/(2R) + 1/(8*alpha*R^2) + ...  =>  E_1 = -alpha^2 - alpha/R - 1/(2*R^2) + O(1/alpha)
        const double E1_asymp = -(alpha * alpha + alpha + 0.5);
        const double E_halfplane = -alpha * alpha;

        // Locate exact eigenvalue directly from BEM resolvent pole!
        const double lam_bem = locate_bem_principal_robin_lambda1(
            cell_mesh, d6, alpha, lam_exact - 0.15, lam_exact + 0.15);
        const double E1_bem = -lam_bem * lam_bem;
        const double rel_err = std::abs(E1_bem - E1_exact) / std::abs(E1_exact);

        std::cout << "  alpha = " << std::fixed << std::setprecision(1) << alpha
                  << " | Half-plane=" << std::setprecision(3) << E_halfplane
                  << " | Asymp=" << E1_asymp
                  << " | Exact=" << std::setprecision(6) << E1_exact
                  << " | BEM=" << E1_bem
                  << " | rel err=" << std::scientific << std::setprecision(2) << rel_err << "\n";
        check(rel_err < 1e-5, "Disk principal Robin eigenvalue BEM vs exact Bessel root");
        check(E1_bem < E_halfplane - 0.9 * alpha, "Curvature shift strictly below half-plane -alpha^2");
    }
}

// =============================================================================
// TEST 3: Non-Constant Curvature D_4 Curved Flower (Pankrashkin & Popoff 2015)
//         (a) Equal-area Reverse Faber-Krahn: E_1(flower, -alpha) < E_1(disk, -alpha)
//         (b) Curvature-induced localization at maximum-curvature lobe tips!
//         (c) Curvature-modulated Robin BC sigma(theta) = sigma_0 + gamma*kappa(theta)!
// =============================================================================
void test_curved_flower_pankrashkin_popoff() {
    std::cout << "\n--- Test 3: Varying-Curvature D_4 Flower (Pankrashkin & Popoff 2015) ---\n";

    // Equal-area D_4 curved flower: Area = pi*(r0^2 + amp^2 / 2) = pi  =>  r0 = sqrt(1 - amp^2 / 2)
    const int lobes = 4;
    const double amp = 0.12;
    const double r0 = std::sqrt(1.0 - 0.5 * amp * amp);
    const double kappa_tip = star_curvature(0.0, r0, lobes, amp);
    const double kappa_val = star_curvature(kPi / 4.0, r0, lobes, amp);
    std::cout << "  Equal-area D_4 flower (r0=" << std::fixed << std::setprecision(5) << r0
              << ", amp=" << amp << "): kappa_max(tip) = " << std::setprecision(4) << kappa_tip
              << ", kappa_min(valley) = " << kappa_val << "\n";
    check(kappa_tip > 2.4 && kappa_val < -1.0, "D_4 flower has high-curvature tips and concave valleys");

    const SymmetryGroup d4 = SymmetryGroup::Dihedral(4);
    const std::size_t elems_per_cell = 8;
    const std::size_t n_cell = 2 * elems_per_cell + 1;
    const BoundaryMesh flower_mesh =
        build_mesh_quadratic(sample_star_cell(n_cell, d4, r0, lobes, amp), d4);

    // 3a. Reverse Faber-Krahn & Pankrashkin-Popoff curvature bound at alpha = 3.5:
    //     E_1(flower, -alpha) < E_1(disk, -alpha) < -alpha^2 !
    const double alpha = 3.5;
    const double lam_disk = exact_disk_robin_lambda1(1.0, alpha);
    const double E1_disk = -lam_disk * lam_disk;

    // Scan upward from lam_disk to bracket the flower's more-negative principal eigenvalue
    const std::vector<BCType> bc_r(n_cell, BCType::Robin);
    const std::vector<double> sig_attr(n_cell, -alpha);
    const std::vector<std::vector<double>> bv_zero(d4.order(), std::vector<double>(n_cell, 0.0));
    const EigenmodeForcingData unit_forcing =
        make_constant_forcing(flower_mesh, d4, Complex(-1.0, 0.0));

    double lam_lo = lam_disk + 0.05;
    double lam_hi = lam_lo;
    double prev_u = find_helmholtz_unknowns(
        flower_mesh, bc_r, bv_zero, Complex(0.0, lam_lo), d4, unit_forcing, sig_attr).u[0][0];
    bool bracketed = false;
    for (int step = 1; step <= 25; ++step) {
        lam_hi = lam_lo + 0.15;
        const double cur_u = find_helmholtz_unknowns(
            flower_mesh, bc_r, bv_zero, Complex(0.0, lam_hi), d4, unit_forcing, sig_attr).u[0][0];
        if (prev_u * cur_u < 0.0) {
            bracketed = true;
            break;
        }
        lam_lo = lam_hi;
        prev_u = cur_u;
    }
    check(bracketed, "3a Bracketed D_4 flower principal Robin eigenvalue strictly below disk E_1");

    const double lam_flower =
        locate_bem_principal_robin_lambda1(flower_mesh, d4, alpha, lam_lo, lam_hi);
    const double E1_flower = -lam_flower * lam_flower;
    std::cout << "  3a Reverse Faber-Krahn (alpha=3.5, equal area pi):\n"
              << "     E_halfplane = " << std::setprecision(4) << (-alpha * alpha)
              << "  >  E_1(Disk) = " << E1_disk
              << "  >  E_1(D_4 Flower) = " << E1_flower << "\n";
    check(E1_flower < E1_disk - 1.0, "3a Pankrashkin-Popoff reverse Faber-Krahn: E_1(flower) < E_1(disk)");

    // 3b. Curvature-induced boundary localization just below E_1(flower):
    //     At lam = lam_flower + 0.05, solve (-Delta + lam^2) u = 1 with Robin BC du/dn - alpha*u = 0!
    //     Node 0 is at theta = 0 (lobe tip, kappa_max), Node N0-1 is at theta = pi/4 (valley, kappa_min).
    const BoundarySolution sol_loc = find_helmholtz_unknowns(
        flower_mesh, bc_r, bv_zero, Complex(0.0, lam_flower + 0.05), d4, unit_forcing, sig_attr);
    const double u_tip = sol_loc.u[0][0];
    const double u_valley = sol_loc.u[0][n_cell - 1];
    const double loc_ratio = u_tip / u_valley;
    std::cout << "  3b Curvature-induced localization near E_1: u(tip) = " << std::setprecision(5)
              << u_tip << ", u(valley) = " << u_valley
              << " (tip/valley ratio = " << std::setprecision(2) << loc_ratio << "x!)\n";
    check(loc_ratio > 2.0, "3b Curvature-induced boundary localization at high-curvature lobe tips");

    // 3c. Curvature-modulated Robin BC sigma(theta) = sigma_0 + 0.6 * kappa(theta) on D_4 flower
    //     with general non-symmetric inhomogeneous Helmholtz forcing (k = 2.0 + 0.4i):
    //     Verify exact accuracy AND D_4 vs Full C_1 equivalence!
    {
        const Complex k(2.0, 0.4);
        const std::size_t elems_c = 5;
        const std::size_t nc = 2 * elems_c + 1;
        const BoundaryMesh c_mesh = build_mesh_quadratic(sample_star_cell(nc, d4, r0, lobes, amp), d4);
        const BoundaryMesh f_mesh =
            build_mesh_quadratic(sample_star_full(2 * d4.order() * elems_c, r0, lobes, amp));
        const auto c_norm = compute_nodal_outward_normals(c_mesh, d4);
        const auto f_norm = compute_nodal_outward_normals(f_mesh);

        auto sigma_of_pt = [&](const Vec2& p) -> Complex {
            const double th = std::atan2(p.y, p.x);
            return Complex(1.8 + 0.6 * star_curvature(th, r0, lobes, amp), -0.5);
        };
        auto u_ex = [](const Vec2& p) -> Complex {
            return Complex(std::exp(0.4 * p.x - 0.3 * p.y) * std::sin(1.2 * p.x + 0.9 * p.y),
                           std::cos(0.8 * p.x - 1.1 * p.y));
        };
        auto grad_ex = [](const Vec2& p) -> std::pair<Complex, Complex> {
            const double e = std::exp(0.4 * p.x - 0.3 * p.y);
            const double s = std::sin(1.2 * p.x + 0.9 * p.y);
            const double c = std::cos(1.2 * p.x + 0.9 * p.y);
            const double s2 = std::sin(0.8 * p.x - 1.1 * p.y);
            return {{e * (0.4 * s + 1.2 * c), -0.8 * s2},
                    {e * (-0.3 * s + 0.9 * c), +1.1 * s2}};
        };
        auto f_ex = [&](const Vec2& p) -> Complex {
            const double e = std::exp(0.4 * p.x - 0.3 * p.y);
            const double s = std::sin(1.2 * p.x + 0.9 * p.y);
            const double c = std::cos(1.2 * p.x + 0.9 * p.y);
            const double lap_re = e * ((0.16 + 0.09 - 1.44 - 0.81) * s + 2.0 * (0.48 - 0.27) * c);
            const double lap_im = -(0.64 + 1.21) * std::cos(0.8 * p.x - 1.1 * p.y);
            return Complex(lap_re, lap_im) + (k * k) * u_ex(p);
        };

        std::vector<BCType> c_bc(nc, BCType::Robin), f_bc(f_mesh.num_nodes(), BCType::Robin);
        std::vector<Complex> c_sig(nc), f_sig(f_mesh.num_nodes());
        std::vector<std::vector<Complex>> c_bv(d4.order(), std::vector<Complex>(nc));
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(f_mesh.num_nodes()));

        for (std::size_t j = 0; j < nc; ++j) {
            c_sig[j] = sigma_of_pt(c_mesh.nodes[j]);
            for (std::size_t g = 0; g < d4.order(); ++g) {
                const Vec2 pt = d4.ops[g].apply(c_mesh.nodes[j]);
                const Vec2 n = d4.ops[g].apply(c_norm[j]);
                const auto [gx, gy] = grad_ex(pt);
                c_bv[g][j] = (gx * n.x + gy * n.y) + c_sig[j] * u_ex(pt);
            }
        }
        for (std::size_t i = 0; i < f_mesh.num_nodes(); ++i) {
            const Vec2 pt = f_mesh.nodes[i];
            f_sig[i] = sigma_of_pt(pt);
            const auto [gx, gy] = grad_ex(pt);
            f_bv[0][i] = (gx * f_norm[i].x + gy * f_norm[i].y) + f_sig[i] * u_ex(pt);
        }

        const auto int_cloud = generate_interior_points(c_mesh, d4, 4);
        const auto sol_d4 = solve_helmholtz_general_complex(
            c_mesh, c_bc, c_bv, k, f_ex, d4, int_cloud, c_sig);
        const auto sol_c1 = solve_helmholtz_general_complex(
            f_mesh, f_bc, f_bv, k, f_ex, SymmetryGroup::None(), int_cloud, f_sig);

        const Vec2 probe{0.29, -0.37};
        const Complex u_d4 = find_helmholtz_general_domain_complex(c_mesh, sol_d4, probe, d4);
        const Complex u_c1 = find_helmholtz_general_domain_complex(f_mesh, sol_c1, probe);
        std::cout << "  3c Curvature-modulated Robin on D_4 flower: exact err = " << std::scientific
                  << std::setprecision(2) << std::abs(u_d4 - u_ex(probe))
                  << " | D_4 vs C_1 diff = " << std::abs(u_d4 - u_c1) << "\n";
        check(std::abs(u_d4 - u_ex(probe)) < 1e-4, "3c Curvature-modulated Robin accuracy");
        check(std::abs(u_d4 - u_c1) < 1e-12, "3c Curvature-modulated Robin D_4 == C_1");
    }
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  Curved-Boundary Robin Laplacian & Inhomogeneous Helmholtz Test Suite\n";
    std::cout << "=============================================================================\n";

    test_curved_disk_exact_robin_inhomogeneous();
    test_disk_curvature_shifted_robin_eigenvalue();
    test_curved_flower_pankrashkin_popoff();

    std::cout << "\n=============================================================================\n";
    std::cout << "  CURVED ROBIN TESTS: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
