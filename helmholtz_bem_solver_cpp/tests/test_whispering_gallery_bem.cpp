/**
 * @file test_whispering_gallery_bem.cpp
 * @brief Verification tests for IMPEDANCE-DAMPED WHISPERING-GALLERY RESONANCES &
 *        QUALITY FACTORS (Q-FACTORS) in a circular acoustic cavity (D_6 symmetry BEM)!
 *
 * Theoretical References Tested Against:
 *   - Lord Rayleigh (Whispering-Gallery Waves); S. N. Chandler-Wilde; D. Colton & R. Kress
 *     ("Inverse Acoustic and Electromagnetic Scattering Theory").
 *   - Circular cavity B_1 with absorbing acoustic impedance BC:
 *         du/dr - i * k * beta * u = 0   at r = 1   (beta > 0, sigma = -i*k*beta).
 *   - Exact complex resonance poles k_{m,p} in the lower half-plane (Im(k_{m,p}) < 0) satisfy:
 *         J_m'(k) - i * beta * J_m(k) = 0,
 *     defining:
 *       * Resonance frequency:  omega_res = Re(k_{m,p})
 *       * Damping rate:         gamma     = -Im(k_{m,p}) > 0
 *       * Quality Factor:       Q         = Re(k_{m,p}) / (2 * |Im(k_{m,p})|)
 *   - For driving boundary excitation du/dr - i*k*beta*u = cos(m*theta) at real k:
 *       u_exact(r, theta; k) = [ J_m(k*r) / (k * (J_m'(k) - i*beta*J_m(k))) ] * cos(m*theta),
 *     producing a sharp Lorentzian resonance peak centered at omega_res with FWHM = 2*gamma
 *     and dramatic whispering-gallery rim concentration (r^m decay near the origin)!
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

/// Complex Bessel function J_m(z) and derivative J_m'(z) for integer order m >= 0 via ascending
/// power series (exact to ~1e-14 for all complex z with |z| <= 12, including Im(z) < 0!).
Complex bessel_Jm_complex(int m, Complex z) {
    if (std::abs(z) < 1e-15) {
        return (m == 0) ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
    }
    const Complex neg_w = -0.25 * z * z;
    double fact = 1.0;
    for (int k = 2; k <= m; ++k) fact *= static_cast<double>(k);
    Complex term = std::pow(0.5 * z, m) / fact;
    Complex sum = term;
    for (int k = 1; k <= 80; ++k) {
        term *= neg_w / (static_cast<double>(k) * static_cast<double>(k + m));
        sum += term;
        if (std::abs(term) < 1e-16 * std::max(1.0, std::abs(sum))) break;
    }
    return sum;
}

Complex d_bessel_Jm_complex(int m, Complex z) {
    if (m == 0) return -bessel_Jm_complex(1, z);
    return (static_cast<double>(m) / z) * bessel_Jm_complex(m, z) - bessel_Jm_complex(m + 1, z);
}

/// Solves J_m'(k) - i * beta * J_m(k) = 0 in the complex plane via Newton's method!
/// Uses Bessel's ODE: J_m''(k) = -(1/k)*J_m'(k) - (1 - m^2/k^2)*J_m(k).
Complex exact_impedance_resonance_pole(int m, double beta, Complex k_init) {
    Complex k = k_init;
    for (int it = 0; it < 30; ++it) {
        const Complex J = bessel_Jm_complex(m, k);
        const Complex Jp = d_bessel_Jm_complex(m, k);
        const Complex Jpp = -(1.0 / k) * Jp - (1.0 - (static_cast<double>(m * m)) / (k * k)) * J;
        const Complex F = Jp - Complex(0.0, beta) * J;
        const Complex Fp = Jpp - Complex(0.0, beta) * Jp;
        const Complex step = F / Fp;
        k -= step;
        if (std::abs(step) < 1e-14 * std::abs(k)) break;
    }
    return k;
}

std::vector<Vec2> sample_circle_cell_D6(std::size_t elems_per_cell) {
    const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
    const std::size_t n_pts = 2 * elems_per_cell + 1;
    std::vector<Vec2> pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th = d6.cell_angle * static_cast<double>(i) / static_cast<double>(n_pts - 1);
        pts[i] = {std::cos(th), std::sin(th)};
    }
    return pts;
}

std::vector<Vec2> sample_circle_full(std::size_t total_elems) {
    const std::size_t n_pts = 2 * total_elems;
    std::vector<Vec2> pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_pts);
        pts[i] = {std::cos(th), std::sin(th)};
    }
    return pts;
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  Impedance-Damped Whispering-Gallery Resonances & Q-Factor Suite (D_6 BEM)\n";
    std::cout << "=============================================================================\n";

    const double beta = 0.08;  // weak acoustic wall absorption -> sharp high-Q WGM peak!
    const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
    const std::size_t elems_per_cell = 8;  // 96 quadratic elements around circumference
    const BoundaryMesh cell_mesh = build_mesh_quadratic(sample_circle_cell_D6(elems_per_cell), d6);
    const BoundaryMesh full_mesh = build_mesh_quadratic(sample_circle_full(d6.order() * elems_per_cell));
    const std::size_t N0 = cell_mesh.num_nodes();

    // -------------------------------------------------------------------------
    // TEST 1: Whispering-Gallery Mode m = 6 Complex Resonance Pole & Q-Factor Sweep!
    //   Hard-wall Neumann zero of J_6'(x) is x'_{6,1} = 7.501266...
    // -------------------------------------------------------------------------
    {
        const int m = 6;
        const Complex k_pole = exact_impedance_resonance_pole(m, beta, Complex(7.50, -0.10));
        const double omega_res = k_pole.real();
        const double gamma = -k_pole.imag();
        const double Q_exact = omega_res / (2.0 * gamma);

        std::cout << "--- Test 1: Whispering-Gallery Mode m = 6 (beta = " << std::fixed
                  << std::setprecision(2) << beta << ") ---\n";
        std::cout << "  Exact complex pole k_{6,1} = " << std::setprecision(6) << omega_res
                  << " - " << gamma << "i  |  Exact Q-factor = " << std::setprecision(2) << Q_exact << "\n";
        check(gamma > 0.05 && Q_exact > 15.0, "WGM m=6 pole in lower half-plane with high Q");

        auto u_exact_wgm = [&](const Vec2& p, double k_real) -> Complex {
            const Complex kc(k_real, 0.0);
            const double r = p.norm();
            const double th = std::atan2(p.y, p.x);
            const Complex denom = kc * (d_bessel_Jm_complex(m, kc) - Complex(0.0, beta) * bessel_Jm_complex(m, kc));
            return (bessel_Jm_complex(m, kc * r) / denom) * std::cos(static_cast<double>(m) * th);
        };

        auto solve_at_k = [&](double k_real) -> ComplexBoundarySolution {
            const Complex kc(k_real, 0.0);
            const Complex sigma(0.0, -k_real * beta);  // du/dr - i*k*beta*u = cos(6*theta)
            std::vector<BCType> bc(N0, BCType::Robin);
            std::vector<Complex> sig(N0, sigma);
            std::vector<std::vector<Complex>> bv(d6.order(), std::vector<Complex>(N0));
            for (std::size_t g = 0; g < d6.order(); ++g) {
                for (std::size_t j = 0; j < N0; ++j) {
                    const Vec2 pt = d6.ops[g].apply(cell_mesh.nodes[j]);
                    bv[g][j] = Complex(std::cos(6.0 * std::atan2(pt.y, pt.x)), 0.0);
                }
            }
            return find_helmholtz_unknowns_complex(cell_mesh, bc, bv, kc, d6, {}, sig);
        };

        // Sweep real frequency k across [omega_res - 2*gamma, omega_res + 2*gamma]:
        //   At k = omega_res: peak intensity I_peak = |u(r=0.9, 0)|^2
        //   At k = omega_res +- gamma: Lorentzian half-maximum I / I_peak ~ 0.50!
        const Vec2 rim_pt{0.90, 0.0};
        const Vec2 core_pt{0.20, 0.0};

        const auto sol_peak = solve_at_k(omega_res);
        const Complex u_peak_bem = find_helmholtz_domain_complex(cell_mesh, sol_peak, rim_pt, d6);
        const Complex u_peak_ex = u_exact_wgm(rim_pt, omega_res);
        const double I_peak = std::norm(u_peak_bem);

        const auto sol_lo = solve_at_k(omega_res - gamma);
        const auto sol_hi = solve_at_k(omega_res + gamma);
        const double I_lo = std::norm(find_helmholtz_domain_complex(cell_mesh, sol_lo, rim_pt, d6));
        const double I_hi = std::norm(find_helmholtz_domain_complex(cell_mesh, sol_hi, rim_pt, d6));

        const double rel_peak_err = std::abs(u_peak_bem - u_peak_ex) / std::abs(u_peak_ex);
        const double ratio_lo = I_lo / I_peak;
        const double ratio_hi = I_hi / I_peak;

        // Whispering-gallery radial concentration: rim (r=0.90) vs core (r=0.20)!
        const Complex u_core_bem = find_helmholtz_domain_complex(cell_mesh, sol_peak, core_pt, d6);
        const double rim_to_core = std::abs(u_peak_bem) / std::abs(u_core_bem);

        std::cout << "  Peak amplitude at k=omega_res: BEM=" << std::setprecision(6)
                  << std::abs(u_peak_bem) << " vs Exact=" << std::abs(u_peak_ex)
                  << " (rel err = " << std::scientific << std::setprecision(2) << rel_peak_err << ")\n";
        std::cout << "  Lorentzian FWHM check at omega_res +- gamma: I_lo/I_peak = "
                  << std::fixed << std::setprecision(4) << ratio_lo
                  << ", I_hi/I_peak = " << ratio_hi << " (theoretical Lorentzian = 0.5000)\n";
        std::cout << "  Whispering-gallery rim concentration |u(0.9)|/|u(0.2)| = "
                  << std::setprecision(1) << rim_to_core << "x!\n";

        check(rel_peak_err < 2e-4, "Test 1 WGM m=6 peak amplitude BEM vs exact Bessel formula");
        check(std::abs(ratio_lo - 0.5) < 0.03 && std::abs(ratio_hi - 0.5) < 0.03,
              "Test 1 WGM Lorentzian FWHM matches 2*|Im(k_{6,1})| = omega_res / Q");
        check(rim_to_core > 500.0, "Test 1 Whispering-gallery rim concentration (> 500x)");
    }

    // -------------------------------------------------------------------------
    // TEST 2: Non-Symmetric Multi-Mode Cavity Drive + D_6 vs Full C_1 Equivalence
    //         Driving near m = 3 impedance resonance k_{3,1} with mixed m = 0, 1, 3 modes!
    // -------------------------------------------------------------------------
    {
        std::cout << "\n--- Test 2: Non-Symmetric Multi-Mode Impedance Resonance (m = 3, D_6 vs C_1) ---\n";
        const Complex k_pole3 = exact_impedance_resonance_pole(3, beta, Complex(4.20, -0.10));
        const double k_drive = k_pole3.real();
        const Complex kc(k_drive, 0.0);
        const Complex sigma(0.0, -k_drive * beta);

        auto mode_coeff = [&](int m) -> Complex {
            return 1.0 / (kc * (d_bessel_Jm_complex(m, kc) - Complex(0.0, beta) * bessel_Jm_complex(m, kc)));
        };
        const Complex c0 = mode_coeff(0), c1 = mode_coeff(1), c3 = mode_coeff(3);

        auto g_drive = [](double th) -> Complex {
            return Complex(0.5 + 0.8 * std::cos(th) + 1.0 * std::cos(3.0 * th - 0.4),
                           0.3 * std::sin(th));
        };
        auto u_exact_multi = [&](const Vec2& p) -> Complex {
            const double r = p.norm();
            const double th = std::atan2(p.y, p.x);
            return 0.5 * c0 * bessel_Jm_complex(0, kc * r) +
                   c1 * bessel_Jm_complex(1, kc * r) * Complex(0.8 * std::cos(th), 0.3 * std::sin(th)) +
                   c3 * bessel_Jm_complex(3, kc * r) * std::cos(3.0 * th - 0.4);
        };

        const std::size_t Nf = full_mesh.num_nodes();
        std::vector<BCType> c_bc(N0, BCType::Robin), f_bc(Nf, BCType::Robin);
        std::vector<Complex> c_sig(N0, sigma), f_sig(Nf, sigma);
        std::vector<std::vector<Complex>> c_bv(d6.order(), std::vector<Complex>(N0));
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(Nf));

        for (std::size_t g = 0; g < d6.order(); ++g)
            for (std::size_t j = 0; j < N0; ++j) {
                const Vec2 pt = d6.ops[g].apply(cell_mesh.nodes[j]);
                c_bv[g][j] = g_drive(std::atan2(pt.y, pt.x));
            }
        for (std::size_t i = 0; i < Nf; ++i) {
            f_bv[0][i] = g_drive(std::atan2(full_mesh.nodes[i].y, full_mesh.nodes[i].x));
        }

        const auto sol_d6 = find_helmholtz_unknowns_complex(cell_mesh, c_bc, c_bv, kc, d6, {}, c_sig);
        const auto sol_c1 = find_helmholtz_unknowns_complex(full_mesh, f_bc, f_bv, kc,
                                                            SymmetryGroup::None(), {}, f_sig);

        const Vec2 probe{0.58, -0.49};
        const Complex u_d6 = find_helmholtz_domain_complex(cell_mesh, sol_d6, probe, d6);
        const Complex u_c1 = find_helmholtz_domain_complex(full_mesh, sol_c1, probe);
        const Complex u_ref = u_exact_multi(probe);
        const double rel_err = std::abs(u_d6 - u_ref) / std::abs(u_ref);

        std::cout << "  Resonance k_{3,1} = " << std::fixed << std::setprecision(5) << k_pole3.real()
                  << " - " << (-k_pole3.imag()) << "i (Q = " << std::setprecision(2)
                  << (k_pole3.real() / (-2.0 * k_pole3.imag())) << ")\n";
        std::cout << "  Non-symmetric multi-mode rel err = " << std::scientific << std::setprecision(2)
                  << rel_err << " | D_6 vs Full C_1 diff = " << std::abs(u_d6 - u_c1) << "\n";
        check(rel_err < 2e-5, "Test 2 Multi-mode resonance BEM vs exact Bessel solution");
        check(std::abs(u_d6 - u_c1) < 1e-12, "Test 2 Multi-mode resonance D_6 vs Full C_1 equivalence");
    }

    std::cout << "\n=============================================================================\n";
    std::cout << "  WHISPERING-GALLERY TESTS: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
