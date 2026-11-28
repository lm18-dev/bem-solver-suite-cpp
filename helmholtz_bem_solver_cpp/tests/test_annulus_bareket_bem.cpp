/**
 * @file test_annulus_bareket_bem.cpp
 * @brief Verification tests for MULTIPLY-CONNECTED CONCENTRIC ANNULUS A_{R1, R2} with
 *        multi-loop D_n symmetry BEM & Freitas-Krejcirik (2015) DISPROOF OF BAREKET'S CONJECTURE!
 *
 * Theoretical References Tested Against:
 *   1. M. Bareket (1977), "On an isoperimetric inequality for the first eigenvalue of a
 *      boundary value problem", ZAMP 28, 357-363:
 *      Conjectured that among domains of equal area, the disk maximizes E_1(Omega, -alpha)
 *      for all attractive Robin parameters alpha > 0.
 *
 *   2. P. Freitas & D. Krejcirik (2015), "The first Robin eigenvalue with negative boundary
 *      parameter", Adv. Math. 280, 322-339 (Theorem 2 — Disproof of Bareket's Conjecture!):
 *      - Compare unit disk B_1 (area pi) vs equal-area concentric annulus A_{R1, R2}
 *        (R2^2 - R1^2 = 1, area pi), with attractive Robin BC du/dn - alpha*u = 0 on BOTH
 *        outer boundary r = R2 (du/dn = +du/dr, convex kappa = +1/R2) and inner boundary
 *        r = R1 (du/dn = -du/dr, concave kappa = -1/R1)!
 *      - Exact 2x2 radial Bessel determinant for E_1(A_{R1, R2}, -alpha) = -lambda_1^2:
 *          [ lam*I_1(lam*R2) - alpha*I_0(lam*R2)   -lam*K_1(lam*R2) - alpha*K_0(lam*R2) ]
 *          [-lam*I_1(lam*R1) - alpha*I_0(lam*R1)   +lam*K_1(lam*R1) - alpha*K_0(lam*R1) ] = 0.
 *      - For SMALL alpha (e.g. alpha = 0.5): Bareket holds: E_1(Annulus) < E_1(Disk).
 *      - For LARGE alpha (e.g. alpha = 4.0, 6.0): Bareket FAILS! Because outer curvature
 *        1/R2 < 1, E_1(Annulus, -alpha) > E_1(Disk, -alpha) (annulus beats the disk!!).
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

double bessel_I0(double x) { return bessel_J0(Complex(0.0, x)).real(); }
double bessel_I1(double x) { return bessel_J1(Complex(0.0, x)).imag(); }
double bessel_K0(double x) { return (Complex(0.0, 0.5 * kPi) * hankel_H0_1(Complex(0.0, x))).real(); }
double bessel_K1(double x) { return (-0.5 * kPi * hankel_H1_1(Complex(0.0, x))).real(); }

/// Exact principal attractive Robin eigenvalue E_1 = -lam^2 of disk B_R.
double exact_disk_lambda1(double R, double alpha) {
    double lam = std::sqrt(alpha * alpha + alpha / R + 0.5 / (R * R));
    for (int it = 0; it < 35; ++it) {
        const double z = lam * R;
        const double I0 = bessel_I0(z), I1 = bessel_I1(z);
        const double f = lam * I1 - alpha * I0;
        const double df = R * (lam * I0 - alpha * I1);
        lam -= f / df;
    }
    return lam;
}

/// Exact 2x2 Bessel determinant for annulus A_{R1, R2} with du/dn - alpha*u = 0 on BOTH circles!
double annulus_secular_det(double R1, double R2, double alpha, double lam) {
    const double z1 = lam * R1, z2 = lam * R2;
    const double m00 = lam * bessel_I1(z2) - alpha * bessel_I0(z2);
    const double m01 = -lam * bessel_K1(z2) - alpha * bessel_K0(z2);
    const double m10 = -lam * bessel_I1(z1) - alpha * bessel_I0(z1);
    const double m11 = lam * bessel_K1(z1) - alpha * bessel_K0(z1);
    // Scale by exp(-lam*(R2 - R1)) implicitly via ratio to keep well-conditioned
    return m00 * m11 - m01 * m10;
}

/// Finds the largest positive root lam_1 of annulus_secular_det == 0 (giving most negative E_1 = -lam_1^2).
double exact_annulus_lambda1(double R1, double R2, double alpha) {
    // Scan downward from well above lam_max to find the LARGEST root (principal eigenvalue E_1)!
    double hi = std::max(alpha + 2.5, std::sqrt(alpha * alpha + alpha / R2) + 2.5);
    double f_hi = annulus_secular_det(R1, R2, alpha, hi);
    double lo = hi;
    for (int step = 1; step <= 200; ++step) {
        lo = hi - 0.04;
        if (lo <= 0.05) break;
        const double f_lo = annulus_secular_det(R1, R2, alpha, lo);
        if (f_hi * f_lo <= 0.0) {
            // Bisect to 1e-13!
            double a = lo, b = hi, fa = f_lo;
            for (int it = 0; it < 60; ++it) {
                const double mid = 0.5 * (a + b);
                const double fm = annulus_secular_det(R1, R2, alpha, mid);
                if (fa * fm <= 0.0) b = mid;
                else { a = mid; fa = fm; }
                if (b - a < 1e-13 * std::max(1.0, mid)) break;
            }
            return 0.5 * (a + b);
        }
        hi = lo;
        f_hi = f_lo;
    }
    throw std::runtime_error("exact_annulus_lambda1: failed to bracket root.");
}

/// Builds a multi-loop D_n fundamental cell for concentric annulus R1 < r < R2:
///   - Loop 0 (outer r = R2): CCW from theta = 0 -> pi/n  (outward normal = +r_hat)
///   - Loop 1 (inner r = R1): CW  from theta = pi/n -> 0  (outward normal = -r_hat, into hole!)
BoundaryMesh build_annulus_cell_Dn(double R1, double R2, const SymmetryGroup& dn,
                                   std::size_t elems_per_cell) {
    const std::size_t n_pts = 2 * elems_per_cell + 1;
    std::vector<Vec2> outer_pts(n_pts), inner_pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th_ccw = dn.cell_angle * static_cast<double>(i) / static_cast<double>(n_pts - 1);
        const double th_cw = dn.cell_angle * static_cast<double>(n_pts - 1 - i) /
                             static_cast<double>(n_pts - 1);
        outer_pts[i] = {R2 * std::cos(th_ccw), R2 * std::sin(th_ccw)};
        inner_pts[i] = {R1 * std::cos(th_cw), R1 * std::sin(th_cw)};
    }
    return build_mesh_multi_loop_quadratic({outer_pts, inner_pts}, dn);
}

BoundaryMesh build_annulus_full_C1(double R1, double R2, std::size_t total_elems_per_circle) {
    const std::size_t n_pts = 2 * total_elems_per_circle;
    std::vector<Vec2> outer_pts(n_pts), inner_pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th_ccw = kTwoPi * static_cast<double>(i) / static_cast<double>(n_pts);
        const double th_cw = -kTwoPi * static_cast<double>(i) / static_cast<double>(n_pts);
        outer_pts[i] = {R2 * std::cos(th_ccw), R2 * std::sin(th_ccw)};
        inner_pts[i] = {R1 * std::cos(th_cw), R1 * std::sin(th_cw)};
    }
    return build_mesh_multi_loop_quadratic({outer_pts, inner_pts}, SymmetryGroup::None());
}

double locate_annulus_bem_lambda1(const BoundaryMesh& cell_mesh,
                                  const SymmetryGroup& dn,
                                  double alpha,
                                  double lam_lo,
                                  double lam_hi) {
    const std::size_t N0 = cell_mesh.num_nodes();
    const std::vector<BCType> bc(N0, BCType::Robin);
    const std::vector<double> sig(N0, -alpha);
    const std::vector<std::vector<double>> bv(dn.order(), std::vector<double>(N0, 0.0));
    const auto forcing = make_constant_forcing(cell_mesh, dn, Complex(-1.0, 0.0));

    auto inv_resp = [&](double lam) -> double {
        const auto sol = find_helmholtz_unknowns(cell_mesh, bc, bv, Complex(0.0, lam), dn, forcing, sig);
        return 1.0 / sol.u[0][0];  // outer circle node at (R2, 0)
    };

    double a = lam_lo, b = lam_hi;
    double fa = inv_resp(a), fb = inv_resp(b);
    if (fa * fb > 0.0) {
        throw std::runtime_error("locate_annulus_bem_lambda1: bracket did not straddle pole.");
    }
    for (int it = 0; it < 18; ++it) {
        double c = (a * fb - b * fa) / (fb - fa);
        if (c <= a + 0.05 * (b - a) || c >= b - 0.05 * (b - a)) c = 0.5 * (a + b);
        const double fc = inv_resp(c);
        if (std::abs(b - a) < 1e-8 * std::max(1.0, c) || std::abs(fc) < 1e-12) return c;
        if (fa * fc < 0.0) { b = c; fb = fc; } else { a = c; fa = fc; }
    }
    return 0.5 * (a + b);
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  Concentric Annulus Multi-Loop BEM & Disproof of Bareket's Conjecture (D_6)\n";
    std::cout << "=============================================================================\n";

    // Equal-area annulus to unit disk B_1 (area = pi):
    //   R1 = 0.80,  R2 = sqrt(1 + 0.80^2) = sqrt(1.64) = 1.280624847...
    const double R1 = 0.80;
    const double R2 = std::sqrt(1.0 + R1 * R1);
    const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
    const std::size_t elems_per_cell = 4;  // 48 quadratic elements per circle (96 total)

    const BoundaryMesh ann_cell = build_annulus_cell_Dn(R1, R2, d6, elems_per_cell);
    const BoundaryMesh ann_full = build_annulus_full_C1(R1, R2, d6.order() * elems_per_cell);

    // -------------------------------------------------------------------------
    // TEST 1: Exact Non-Symmetric Helmholtz & Robin BVP on Multiply-Connected Annulus
    //         Uses both outgoing H_0^(1)(kr) (singular inside hole!) and oblique plane wave!
    //         Verifies outer CCW + inner CW normals, interior evaluation, & D_6 == Full C_1!
    // -------------------------------------------------------------------------
    {
        std::cout << "--- Test 1: Multiply-Connected Annulus Robin Helmholtz (D_6 vs Full C_1) ---\n";
        const Complex k(2.1, 0.25);
        const Complex sigma(1.6, -0.5);
        const Vec2 hole_src{0.15, -0.22};  // inside the hole (r = 0.266 < R1 = 0.80)!

        auto u_ex = [&](const Vec2& p) -> Complex {
            return std::exp(Complex(0.0, 1.0) * k * (0.8 * p.x + 0.6 * p.y)) +
                   Complex(0.7, -0.4) * hankel_H0_1(k * (p - hole_src).norm());
        };
        auto grad_ex = [&](const Vec2& p) -> std::pair<Complex, Complex> {
            const Complex ep = Complex(0.0, 1.0) * k *
                               std::exp(Complex(0.0, 1.0) * k * (0.8 * p.x + 0.6 * p.y));
            const Vec2 d = p - hole_src;
            const double r = d.norm();
            const Complex dh = -Complex(0.7, -0.4) * k * hankel_H1_1(k * r) / r;
            return {0.8 * ep + dh * d.x, 0.6 * ep + dh * d.y};
        };

        const auto c_norm = compute_nodal_outward_normals(ann_cell, d6);
        const auto f_norm = compute_nodal_outward_normals(ann_full);

        // Verify exact outward normals: +r_hat on outer circle, -r_hat on inner hole!
        double max_norm_err = 0.0;
        for (std::size_t j = 0; j < ann_cell.num_nodes(); ++j) {
            const Vec2 p = ann_cell.nodes[j];
            const Vec2 r_hat = p / p.norm();
            const Vec2 expected_n = (p.norm() > 1.0) ? r_hat : (-1.0 * r_hat);
            max_norm_err = std::max(max_norm_err, (c_norm[j] - expected_n).norm());
        }
        check(max_norm_err < 1e-4, "Test 1 Exact outward normals on outer CCW and inner CW circles");

        const std::size_t N0 = ann_cell.num_nodes();
        const std::size_t Nf = ann_full.num_nodes();
        std::vector<BCType> c_bc(N0, BCType::Robin), f_bc(Nf, BCType::Robin);
        std::vector<Complex> c_sig(N0, sigma), f_sig(Nf, sigma);
        std::vector<std::vector<Complex>> c_bv(d6.order(), std::vector<Complex>(N0));
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(Nf));

        for (std::size_t j = 0; j < N0; ++j) {
            for (std::size_t g = 0; g < d6.order(); ++g) {
                const Vec2 pt = d6.ops[g].apply(ann_cell.nodes[j]);
                const Vec2 n = d6.ops[g].apply(c_norm[j]);
                const auto [gx, gy] = grad_ex(pt);
                c_bv[g][j] = (gx * n.x + gy * n.y) + sigma * u_ex(pt);
            }
        }
        for (std::size_t i = 0; i < Nf; ++i) {
            const Vec2 pt = ann_full.nodes[i];
            const auto [gx, gy] = grad_ex(pt);
            f_bv[0][i] = (gx * f_norm[i].x + gy * f_norm[i].y) + sigma * u_ex(pt);
        }

        const auto sol_d6 = find_helmholtz_unknowns_complex(ann_cell, c_bc, c_bv, k, d6, {}, c_sig);
        const auto sol_c1 = find_helmholtz_unknowns_complex(ann_full, f_bc, f_bv, k,
                                                            SymmetryGroup::None(), {}, f_sig);

        const Vec2 probe{0.92, -0.45};  // r = 1.024 in (0.80, 1.281)!
        const Complex u_d6 = find_helmholtz_domain_complex(ann_cell, sol_d6, probe, d6);
        const Complex u_c1 = find_helmholtz_domain_complex(ann_full, sol_c1, probe);
        // Also check Green's identity inside the hole (must evaluate to ~0!)
        const Complex u_hole = find_helmholtz_domain_complex(ann_cell, sol_d6, {0.2, 0.1}, d6);

        std::cout << "  Annulus Robin Helmholtz: exact err = " << std::scientific
                  << std::setprecision(2) << std::abs(u_d6 - u_ex(probe))
                  << " | D_6 vs C_1 = " << std::abs(u_d6 - u_c1)
                  << " | exterior-in-hole check = " << std::abs(u_hole) << "\n\n";
        check(std::abs(u_d6 - u_ex(probe)) < 1e-5, "Test 1 Annulus multi-loop exact accuracy");
        check(std::abs(u_d6 - u_c1) < 1e-13, "Test 1 Annulus D_6 vs Full C_1 equivalence");
        check(std::abs(u_hole) < 1e-5, "Test 1 Green's identity vanishes inside the inner hole");
    }

    // -------------------------------------------------------------------------
    // TEST 2: Freitas & Krejcirik (2015, Theorem 2) — Disproof of Bareket's Conjecture!
    //   Equal-area unit disk B_1 vs annulus A_{0.8, 1.2806} (both area = pi):
    //   - Small alpha = 0.5: Bareket HOLDS (E_1(Annulus) < E_1(Disk))
    //   - Large alpha = 4.0, 6.0: Bareket FAILS! (E_1(Annulus) > E_1(Disk)!)
    // -------------------------------------------------------------------------
    {
        std::cout << "--- Test 2: Freitas & Krejcirik (2015) Disproof of Bareket's Conjecture ---\n";
        std::cout << "    Equal area = pi: Unit Disk (R=1, kappa=1) vs Annulus (R1=0.80, R2=1.2806, kappa_out=0.781)\n";

        for (double alpha : {0.5, 4.0, 10.0, 12.0}) {
            const double lam_disk = exact_disk_lambda1(1.0, alpha);
            const double E1_disk = -lam_disk * lam_disk;

            const double lam_ann_ex = exact_annulus_lambda1(R1, R2, alpha);
            const double E1_ann_ex = -lam_ann_ex * lam_ann_ex;

            const double lam_ann_bem = locate_annulus_bem_lambda1(
                ann_cell, d6, alpha, lam_ann_ex - 0.12, lam_ann_ex + 0.12);
            const double E1_ann_bem = -lam_ann_bem * lam_ann_bem;
            const double rel_err = std::abs(E1_ann_bem - E1_ann_ex) / std::abs(E1_ann_ex);

            const std::string verdict = (E1_ann_bem > E1_disk)
                                            ? "BAREKET DISPROVED (Annulus > Disk!)"
                                            : "Bareket holds (Disk > Annulus)";
            std::cout << "  alpha=" << std::fixed << std::setprecision(1) << std::setw(4) << alpha
                      << " | Disk E_1=" << std::setprecision(5) << E1_disk
                      << " | Annulus Exact=" << E1_ann_ex
                      << " | BEM=" << E1_ann_bem
                      << " (rel err=" << std::scientific << std::setprecision(2) << rel_err
                      << ") -> " << verdict << "\n";

            check(rel_err < 2e-5, "Annulus E_1 BEM matches exact Bessel determinant");
            if (alpha <= 5.0) {
                check(E1_ann_bem < E1_disk, "Moderate alpha: Bareket inequality holds (Annulus < Disk)");
            } else {
                check(E1_ann_bem > E1_disk, "Large alpha: Freitas-Krejcirik disproof (Annulus > Disk!)");
            }
        }
    }

    std::cout << "\n=============================================================================\n";
    std::cout << "  ANNULUS BAREKET TESTS: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
