/**
 * @file test_periodic_robin_bem.cpp
 * @brief Verification tests for SPATIALLY PERIODIC ROBIN BOUNDARY CONDITIONS on circular
 *        and curved domains with Lobry & Broche (1994) symmetry decomposition (D_n & C_n).
 *
 * Theoretical References Tested Against:
 *   1. Exact Coupled Fourier-Bessel Spectral Solution on the Unit Disk:
 *      For (nabla^2 + k^2) u = 0 with spatially periodic Robin BC
 *          du/dr + sigma(theta) * u = g(theta)  at r = 1,
 *      where sigma(theta) = sum_p s_p * exp(i*p*theta) is (2*pi/n)-periodic,
 *      expanding u(r, theta) = sum_{m=-M}^{M} c_m * (Phi_m(r) / Phi_m(1)) * exp(i*m*theta)
 *      yields the exact banded/Toeplitz spectral system:
 *          Lambda_m(k) * c_m + sum_p s_p * c_{m - p} = g_hat_m,
 *      where Lambda_m(k) = Phi_m'(1) / Phi_m(1) is the exact Bessel Dirichlet-to-Neumann
 *      multiplier (computed via backward Miller recurrence to ~1e-15).
 *      - Verifies exact sideband mode coupling (m <-> m +- n) for both oscillatory (k > 0)
 *        and modified (k = i*lambda) Helmholtz, plus inhomogeneous forcing!
 *
 *   2. Periodic Robin Homogenization Theory (Chechkin, Gadyl'shin & Piatnitski;
 *      Borisov & Cardone 2009/2011; Friedman, Huang & Yong 1995):
 *      As the oscillation frequency n -> infinity (period eps = 2*pi/n -> 0), the solution
 *      u_n of (-Delta + lambda^2) u_n = f with rapidly oscillating Robin coefficient
 *          sigma_n(theta) = sigma_0 + sigma_1 * cos(n * theta)
 *      converges to the homogenized constant-Robin solution u_hom with effective coefficient
 *          sigma_eff = (1 / 2*pi) * int_0^{2*pi} sigma_n(theta) dtheta = sigma_0,
 *      with O(1/n) boundary-layer oscillations on Gamma and exponential O(r^n) convergence
 *      in the interior!
 *
 *   3. Phase-Shifted Periodic Robin BC (Breaking D_n -> Cyclic C_n) & Simultaneously
 *      Curved Corrugated Boundary + Complex Periodic Impedance Coating (D_6).
 */

#include "bem/bessel.hpp"
#include "bem/forcing.hpp"
#include "bem/geometry.hpp"
#include "bem/linear_algebra.hpp"
#include "bem/solver.hpp"
#include "bem/symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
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

// =============================================================================
// Independent 15-Digit Exact Coupled Fourier-Bessel Spectral Solver on Unit Disk
//   Solves (nabla^2 + k^2) u = 0 in B_1,  du/dr + sigma(theta) * u = g(theta) at r = 1
//   for arbitrary smooth periodic sigma(theta) and arbitrary complex boundary data g(theta)!
// =============================================================================

/// Evaluates normalized radial Bessel ratio Phi_m(r) / Phi_m(1) and DtN ratio Phi_m'(1) / Phi_m(1)
/// for integer order m >= 0 via backward Miller recurrence (zero overflow/underflow for all m <= 80!).
///   - Real k > 0:      Phi_m(r) = J_m(k * r)
///   - Imaginary i*lam: Phi_m(r) = I_m(lam * r)
struct DiskSpectralSolution {
    int M = 40;
    Complex k = Complex(0.0, 0.0);
    std::vector<Complex> coeffs;  ///< coeffs[m + M] = Fourier mode c_m of u(1, theta)

    /// Computes J_m(z) for m = 0..Mmax using stable backward Miller recurrence!
    static std::vector<Complex> compute_all_Jm_or_Im(int Mmax, Complex k_in, double r) {
        const bool is_imag = (std::abs(k_in.real()) < 1e-14 && k_in.imag() > 0.0);
        const double z = is_imag ? (k_in.imag() * r) : (k_in.real() * r);
        std::vector<Complex> out(static_cast<std::size_t>(Mmax + 1), Complex(0.0, 0.0));
        if (z < 1e-15) {
            out[0] = Complex(1.0, 0.0);
            return out;
        }

        const int Mstart = Mmax + 45 + static_cast<int>(std::ceil(2.0 * z));
        double f_next = 0.0;
        double f_curr = 1e-250;
        std::vector<double> vals(static_cast<std::size_t>(Mmax + 1), 0.0);

        for (int m = Mstart; m >= 1; --m) {
            // J_{m-1}(z) = (2m/z)*J_m(z) - J_{m+1}(z)
            // I_{m-1}(z) = (2m/z)*I_m(z) + I_{m+1}(z)
            const double f_prev = (2.0 * static_cast<double>(m) / z) * f_curr +
                                  (is_imag ? +f_next : -f_next);
            if (m - 1 <= Mmax) {
                vals[static_cast<std::size_t>(m - 1)] = f_prev;
            }
            // Prevent overflow during downward sweep
            if (std::abs(f_prev) > 1e150) {
                const double s = 1e-150;
                f_curr *= s;
                f_next *= s;
                for (double& v : vals) v *= s;
            }
            f_next = f_curr;
            f_curr = f_prev;
        }
        // Normalize using exact 15-digit J_0(z) or I_0(z) from bessel.hpp
        const double ref0 = is_imag ? bessel_J0(Complex(0.0, z)).real()
                                    : bessel_J0(Complex(z, 0.0)).real();
        const double scale = ref0 / vals[0];
        for (int m = 0; m <= Mmax; ++m) {
            out[static_cast<std::size_t>(m)] = Complex(vals[static_cast<std::size_t>(m)] * scale, 0.0);
        }
        return out;
    }

    static DiskSpectralSolution solve(Complex k_in,
                                      const std::function<Complex(double)>& sigma_fn,
                                      const std::function<Complex(double)>& g_fn,
                                      int M_trunc = 36) {
        const Complex kn = normalize_wavenumber(k_in);
        const bool is_imag = (std::abs(kn.real()) < 1e-14 && kn.imag() > 0.0);
        const double z = is_imag ? kn.imag() : kn.real();

        const auto phi_at_1 = compute_all_Jm_or_Im(M_trunc + 2, kn, 1.0);

        // Exact DtN multiplier Lambda_m = Phi_{|m|}'(1) / Phi_{|m|}(1):
        //   J_m'(z) / J_m(z) = (m/z) - J_{m+1}(z)/J_m(z)  =>  z * J_m'(z)/J_m(z) = m - z*J_{m+1}/J_m
        //   I_m'(z) / I_m(z) = (m/z) + I_{m+1}(z)/I_m(z)  =>  z * I_m'(z)/I_m(z) = m + z*I_{m+1}/I_m
        auto dtn = [&](int m) -> Complex {
            const int am = std::abs(m);
            const Complex ratio = phi_at_1[static_cast<std::size_t>(am + 1)] /
                                  phi_at_1[static_cast<std::size_t>(am)];
            return Complex(static_cast<double>(am), 0.0) + (is_imag ? (+z * ratio) : (-z * ratio));
        };

        // Compute exact Fourier coefficients of sigma(theta) and g(theta) via 512-pt FFT/DFT
        constexpr int N_dft = 512;
        const int dim = 2 * M_trunc + 1;
        std::vector<Complex> sig_samples(N_dft), g_samples(N_dft);
        for (int j = 0; j < N_dft; ++j) {
            const double th = kTwoPi * static_cast<double>(j) / static_cast<double>(N_dft);
            sig_samples[j] = sigma_fn(th);
            g_samples[j] = g_fn(th);
        }

        auto fourier_coeff = [&](const std::vector<Complex>& samples, int p) -> Complex {
            Complex sum(0.0, 0.0);
            for (int j = 0; j < N_dft; ++j) {
                const double ang = -static_cast<double>(p) * kTwoPi * static_cast<double>(j) /
                                   static_cast<double>(N_dft);
                sum += samples[j] * Complex(std::cos(ang), std::sin(ang));
            }
            return sum / static_cast<double>(N_dft);
        };

        // Precompute s_p for p in [-2*M, +2*M]
        std::vector<Complex> s_hat(static_cast<std::size_t>(4 * M_trunc + 1));
        for (int p = -2 * M_trunc; p <= 2 * M_trunc; ++p) {
            s_hat[static_cast<std::size_t>(p + 2 * M_trunc)] = fourier_coeff(sig_samples, p);
        }

        // Assemble coupled Fourier-Galerkin system:
        //   Lambda_m * c_m + sum_{l=-M}^{M} s_{m - l} * c_l = g_hat_m
        ComplexMatrix A(static_cast<std::size_t>(dim));
        std::vector<Complex> rhs(static_cast<std::size_t>(dim));
        for (int row = 0; row < dim; ++row) {
            const int m = row - M_trunc;
            rhs[static_cast<std::size_t>(row)] = fourier_coeff(g_samples, m);
            for (int col = 0; col < dim; ++col) {
                const int l = col - M_trunc;
                Complex val = s_hat[static_cast<std::size_t>((m - l) + 2 * M_trunc)];
                if (m == l) val += dtn(m);
                A(static_cast<std::size_t>(row), static_cast<std::size_t>(col)) = val;
            }
        }

        DiskSpectralSolution sol;
        sol.M = M_trunc;
        sol.k = kn;
        sol.coeffs = LUFactorization::factorize(A).solve(rhs);
        return sol;
    }

    Complex eval(const Vec2& pt) const {
        const double r = pt.norm();
        const double th = std::atan2(pt.y, pt.x);
        const auto phi_1 = compute_all_Jm_or_Im(M, k, 1.0);
        const auto phi_r = compute_all_Jm_or_Im(M, k, r);
        Complex sum(0.0, 0.0);
        for (int m = -M; m <= M; ++m) {
            const int am = std::abs(m);
            const Complex radial = phi_r[static_cast<std::size_t>(am)] /
                                   phi_1[static_cast<std::size_t>(am)];
            const double ang = static_cast<double>(m) * th;
            sum += coeffs[static_cast<std::size_t>(m + M)] * radial *
                   Complex(std::cos(ang), std::sin(ang));
        }
        return sum;
    }

    Complex mode_coeff(int m) const {
        return coeffs[static_cast<std::size_t>(m + M)];
    }
};

std::vector<Vec2> sample_circle_cell(std::size_t n_cell_pts, const SymmetryGroup& grp,
                                     double R = 1.0) {
    std::vector<Vec2> pts(n_cell_pts);
    if (grp.is_cyclic_only) {
        for (std::size_t i = 0; i < n_cell_pts; ++i) {
            const double th = grp.cell_angle * static_cast<double>(i) /
                              static_cast<double>(n_cell_pts);
            pts[i] = {R * std::cos(th), R * std::sin(th)};
        }
    } else {
        for (std::size_t i = 0; i < n_cell_pts; ++i) {
            const double th = grp.cell_angle * static_cast<double>(i) /
                              static_cast<double>(n_cell_pts - 1);
            pts[i] = {R * std::cos(th), R * std::sin(th)};
        }
    }
    return pts;
}

std::vector<Vec2> sample_circle_full(std::size_t n_pts, double R = 1.0) {
    std::vector<Vec2> pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_pts);
        pts[i] = {R * std::cos(th), R * std::sin(th)};
    }
    return pts;
}

// =============================================================================
// TEST 1: Exact Coupled Fourier-Bessel Spectral Solution vs D_n BEM on Unit Disk
//         with Spatially Periodic Robin BC sigma(theta) = sigma_0 + sigma_1*cos(n*theta)
// =============================================================================
void test_periodic_robin_coupled_fourier_bessel() {
    std::cout << "--- Test 1: Exact Coupled Fourier-Bessel Spectral Solver vs D_n BEM ---\n";

    // Test BOTH oscillatory Helmholtz (k = 2.0) and modified Helmholtz (k = 2.0i)
    // with strong 4-periodic Robin modulation sigma(theta) = 2.2 + 1.5*cos(4*theta)
    // and non-symmetric complex boundary data g(theta) = 1.0 + 0.9*cos(theta) - 0.7i*sin(2*theta)!
    const int n_per = 4;
    const SymmetryGroup d4 = SymmetryGroup::Dihedral(n_per);
    const std::size_t elems_per_cell = 6;
    const std::size_t n_cell = 2 * elems_per_cell + 1;
    const BoundaryMesh cell_mesh = build_mesh_quadratic(sample_circle_cell(n_cell, d4), d4);
    const BoundaryMesh full_mesh =
        build_mesh_quadratic(sample_circle_full(2 * d4.order() * elems_per_cell));

    auto sigma_fn = [&](double th) -> Complex {
        return Complex(2.2 + 1.5 * std::cos(static_cast<double>(n_per) * th), 0.0);
    };
    auto g_fn = [](double th) -> Complex {
        return Complex(1.0 + 0.9 * std::cos(th), -0.7 * std::sin(2.0 * th));
    };

    const std::vector<Vec2> probes = {{0.0, 0.0}, {0.42, -0.31}, {-0.55, 0.48}, {0.72, 0.19}};

    for (const auto& [label, k] : std::vector<std::pair<std::string, Complex>>{
             {"1a Oscillatory k=2.0  (D_4)", Complex(2.0, 0.0)},
             {"1b Modified    k=2.0i (D_4)", Complex(0.0, 2.0)}}) {
        const DiskSpectralSolution spec = DiskSpectralSolution::solve(k, sigma_fn, g_fn, 36);

        std::vector<BCType> c_bc(n_cell, BCType::Robin), f_bc(full_mesh.num_nodes(), BCType::Robin);
        std::vector<Complex> c_sig(n_cell), f_sig(full_mesh.num_nodes());
        std::vector<std::vector<Complex>> c_bv(d4.order(), std::vector<Complex>(n_cell));
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(full_mesh.num_nodes()));

        for (std::size_t j = 0; j < n_cell; ++j) {
            const double th0 = std::atan2(cell_mesh.nodes[j].y, cell_mesh.nodes[j].x);
            c_sig[j] = sigma_fn(th0);
            for (std::size_t g = 0; g < d4.order(); ++g) {
                const Vec2 pt = d4.ops[g].apply(cell_mesh.nodes[j]);
                c_bv[g][j] = g_fn(std::atan2(pt.y, pt.x));
            }
        }
        for (std::size_t i = 0; i < full_mesh.num_nodes(); ++i) {
            const double th = std::atan2(full_mesh.nodes[i].y, full_mesh.nodes[i].x);
            f_sig[i] = sigma_fn(th);
            f_bv[0][i] = g_fn(th);
        }

        const auto sol_d4 = find_helmholtz_unknowns_complex(cell_mesh, c_bc, c_bv, k, d4, {}, c_sig);
        const auto sol_c1 = find_helmholtz_unknowns_complex(
            full_mesh, f_bc, f_bv, k, SymmetryGroup::None(), {}, f_sig);

        double max_spec_err = 0.0, max_sym_diff = 0.0;
        for (const Vec2& pr : probes) {
            const Complex u_d4 = find_helmholtz_domain_complex(cell_mesh, sol_d4, pr, d4);
            const Complex u_c1 = find_helmholtz_domain_complex(full_mesh, sol_c1, pr);
            const Complex u_ref = spec.eval(pr);
            max_spec_err = std::max(max_spec_err, std::abs(u_d4 - u_ref));
            max_sym_diff = std::max(max_sym_diff, std::abs(u_d4 - u_c1));
        }

        // Verify periodic mode coupling: boundary Fourier sideband m = 5 generated from m = 1!
        Complex bem_c5(0.0, 0.0);
        const std::size_t Nf = full_mesh.num_nodes();
        for (std::size_t i = 0; i < Nf; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(Nf);
            bem_c5 += sol_c1.u[0][i] * Complex(std::cos(-5.0 * th), std::sin(-5.0 * th));
        }
        bem_c5 /= static_cast<double>(Nf);
        const double sideband_err = std::abs(bem_c5 - spec.mode_coeff(5));

        std::cout << "  " << label << " | spectral err = " << std::scientific << std::setprecision(2)
                  << max_spec_err << " | sideband c_5 err = " << sideband_err
                  << " | D_4 vs C_1 = " << max_sym_diff << "\n";
        check(max_spec_err < 2e-5, label + " match vs exact coupled Fourier-Bessel solution");
        check(sideband_err < 2e-5 && std::abs(spec.mode_coeff(5)) > 1e-3,
              label + " periodic sideband mode coupling c_5");
        check(max_sym_diff < 1e-13, label + " D_4 vs Full C_1 equivalence");
    }

    // 1c. Inhomogeneous forcing f(x, y) = 2.0 + 1.5*x - 1.2*y (harmonic, mu=0) + periodic Robin BC
    //     on B_1 at k = 2.0i (modified Helmholtz: nabla^2 u - 4 u = f)!
    //     Since u_p = f / (-4) = -f/4 is exact, u_h = u - u_p satisfies homogeneous Helmholtz with
    //     shifted Robin BC: du_h/dr + sigma(theta)*u_h = -(du_p/dr + sigma(theta)*u_p),
    //     giving an EXACT spectral reference for our general RBF solver `solve_helmholtz_general`!
    {
        const Complex k(0.0, 2.0);
        auto f_inhom = [](const Vec2& p) -> double { return 2.0 + 1.5 * p.x - 1.2 * p.y; };
        auto g_shift = [&](double th) -> Complex {
            const double cth = std::cos(th), sth = std::sin(th);
            const double up = -(2.0 + 1.5 * cth - 1.2 * sth) / 4.0;
            const double dup_dr = -(1.5 * cth - 1.2 * sth) / 4.0;
            return -(dup_dr + sigma_fn(th) * up);
        };
        const DiskSpectralSolution spec_h = DiskSpectralSolution::solve(k, sigma_fn, g_shift, 36);

        std::vector<BCType> c_bc(n_cell, BCType::Robin);
        std::vector<double> c_sig(n_cell);
        for (std::size_t j = 0; j < n_cell; ++j) {
            c_sig[j] = sigma_fn(std::atan2(cell_mesh.nodes[j].y, cell_mesh.nodes[j].x)).real();
        }
        std::vector<std::vector<double>> c_bv(d4.order(), std::vector<double>(n_cell, 0.0));

        const auto sol = solve_helmholtz_general(cell_mesh, c_bc, c_bv, k, f_inhom, d4, {}, c_sig);
        double max_err = 0.0;
        for (const Vec2& pr : probes) {
            const double u_bem = find_helmholtz_general_domain(cell_mesh, sol, pr, d4);
            const double u_ref = spec_h.eval(pr).real() - f_inhom(pr) / 4.0;
            max_err = std::max(max_err, std::abs(u_bem - u_ref));
        }
        std::cout << "  1c Inhomogeneous + Periodic Robin (D_4 RBF+BEM): exact err = "
                  << std::scientific << std::setprecision(2) << max_err << "\n";
        check(max_err < 2e-5, "1c Inhomogeneous + periodic Robin match vs exact spectral reference");
    }
}

// =============================================================================
// TEST 2: Homogenization Limit of Rapidly Oscillating Periodic Robin BC
//         sigma_n(theta) = sigma_0 + sigma_1*cos(n*theta) -> sigma_eff = sigma_0
//         (Chechkin-Gadyl'shin-Piatnitski; Borisov-Cardone; Friedman-Huang-Yong)
// =============================================================================
void test_periodic_robin_homogenization() {
    std::cout << "\n--- Test 2: Homogenization Limit of Rapidly Oscillating Periodic Robin BC ---\n";
    std::cout << "    sigma_n(theta) = 2.0 + 1.8*cos(n*theta)  -->  sigma_eff = 2.0 (average)\n";

    const Complex k(0.0, 1.8);  // (-Delta + 3.24) u_n = 1 + 0.7*x - 0.5*y
    const double sigma0 = 2.0;
    const double sigma1 = 1.8;  // 90% strong oscillation amplitude!
    auto f_inhom = [](const Vec2& p) -> Complex { return Complex(1.0 + 0.7 * p.x - 0.5 * p.y, 0.0); };
    auto grad_f = [](const Vec2&) -> std::pair<Complex, Complex> {
        return {Complex(0.7, 0.0), Complex(-0.5, 0.0)};
    };

    // Exact homogenized solution u_hom for constant effective Robin coefficient sigma_eff = sigma_0:
    //   u_p = -f / lam^2,  shifted BC: du_h/dr + sigma0*u_h = -(du_p/dr + sigma0*u_p)
    const double lam2 = 1.8 * 1.8;
    auto g_hom_shift = [&](double th) -> Complex {
        const double cth = std::cos(th), sth = std::sin(th);
        const double up = -(1.0 + 0.7 * cth - 0.5 * sth) / lam2;
        const double dup = -(0.7 * cth - 0.5 * sth) / lam2;
        return Complex(-(dup + sigma0 * up), 0.0);
    };
    const DiskSpectralSolution spec_hom = DiskSpectralSolution::solve(
        k, [&](double) { return Complex(sigma0, 0.0); }, g_hom_shift, 12);

    const Vec2 int_probe{0.45, -0.32};
    const double u_hom_int = spec_hom.eval(int_probe).real() - f_inhom(int_probe).real() / lam2;

    // Also compute exact 2nd-order Schur-complement effective coefficient:
    //   sigma_eff^(2)(n) = sigma_0 - sigma_1^2 / (2 * (Lambda_n + sigma_0))
    // which captures the O(1/n) macroscopic softening from the quadratic coupling m=0 <-> m=+-n!
    const auto phi_at_1 = DiskSpectralSolution::compute_all_Jm_or_Im(14, k, 1.0);

    double prev_bnd_err = 1e10;
    double last_int_err = 1e10;
    double last_int_err_2nd = 1e10;
    for (int n : {2, 4, 6, 8, 12}) {
        const SymmetryGroup dn = SymmetryGroup::Dihedral(n);
        const std::size_t elems_per_cell = 4;
        const std::size_t n_cell = 2 * elems_per_cell + 1;
        const BoundaryMesh cell_mesh = build_mesh_quadratic(sample_circle_cell(n_cell, dn), dn);
        const auto forcing = make_eigenmode_forcing(cell_mesh, dn, Complex(0.0, 0.0), f_inhom, grad_f);

        std::vector<BCType> bc(n_cell, BCType::Robin);
        std::vector<Complex> sig(n_cell);
        for (std::size_t j = 0; j < n_cell; ++j) {
            const double th = std::atan2(cell_mesh.nodes[j].y, cell_mesh.nodes[j].x);
            sig[j] = Complex(sigma0 + sigma1 * std::cos(static_cast<double>(n) * th), 0.0);
        }
        std::vector<std::vector<Complex>> bv(dn.order(), std::vector<Complex>(n_cell, 0.0));

        const auto sol = find_helmholtz_unknowns_complex(cell_mesh, bc, bv, k, dn, forcing, sig);
        const double u_n_int = find_helmholtz_domain_complex(cell_mesh, sol, int_probe, dn, forcing).real();
        const double int_err = std::abs(u_n_int - u_hom_int);

        // 2nd-order Schur-complement homogenized reference: sigma_eff^(2) = sigma_0 - sigma_1^2 / (2*(Lam_n + sigma_0))
        const double lam_n = static_cast<double>(n) +
                             1.8 * (phi_at_1[static_cast<std::size_t>(n + 1)].real() /
                                    phi_at_1[static_cast<std::size_t>(n)].real());
        const double sigma_eff_2nd = sigma0 - (sigma1 * sigma1) / (2.0 * (lam_n + sigma0));
        auto g_hom2_shift = [&](double th) -> Complex {
            const double cth = std::cos(th), sth = std::sin(th);
            const double up = -(1.0 + 0.7 * cth - 0.5 * sth) / lam2;
            const double dup = -(0.7 * cth - 0.5 * sth) / lam2;
            return Complex(-(dup + sigma_eff_2nd * up), 0.0);
        };
        const DiskSpectralSolution spec_hom2 = DiskSpectralSolution::solve(
            k, [&](double) { return Complex(sigma_eff_2nd, 0.0); }, g_hom2_shift, 12);
        const double u_hom2_int = spec_hom2.eval(int_probe).real() - f_inhom(int_probe).real() / lam2;
        const double int_err_2nd = std::abs(u_n_int - u_hom2_int);

        double bnd_err = 0.0;
        for (std::size_t g = 0; g < dn.order(); ++g) {
            for (std::size_t j = 0; j < n_cell; ++j) {
                const Vec2 pt = dn.ops[g].apply(cell_mesh.nodes[j]);
                const double u_hom_b = spec_hom.eval(pt).real() - f_inhom(pt).real() / lam2;
                bnd_err = std::max(bnd_err, std::abs(sol.u[g][j].real() - u_hom_b));
            }
        }

        std::cout << "  n = " << std::setw(2) << n << " (D_" << std::left << std::setw(2) << n
                  << std::right << ") | bnd |u_n-u_hom|=" << std::scientific << std::setprecision(2)
                  << bnd_err << " | int 1st-ord=" << int_err
                  << " | int 2nd-ord(Schur)=" << int_err_2nd << "\n";
        check(bnd_err < prev_bnd_err, "Homogenization boundary O(1/n) decay for n=" + std::to_string(n));
        if (n >= 6) {
            check(int_err < last_int_err, "Homogenization interior O(1/n) decay for n=" + std::to_string(n));
        }
        prev_bnd_err = bnd_err;
        last_int_err = int_err;
        last_int_err_2nd = int_err_2nd;
    }
    check(last_int_err < 5e-3, "1st-order homogenized interior O(1/n) convergence at n=12");
    check(last_int_err_2nd < 2e-4, "2nd-order Schur-complement homogenized interior accuracy (< 2e-4 at n=12)");
    check(prev_bnd_err < 3.5e-2, "Homogenized boundary O(1/n) convergence at n=12");
}

// =============================================================================
// TEST 3: Phase-Shifted Periodic Robin BC (Pure Cyclic C_4 Symmetry!) &
//         Curved Corrugated D_6 Boundary + Complex Periodic Impedance Coating
// =============================================================================
void test_phase_shifted_cyclic_and_curved_periodic() {
    std::cout << "\n--- Test 3: Phase-Shifted Periodic Robin (C_4) & Curved Corrugated Periodic (D_6) ---\n";

    // 3a. Phase-shifted periodic Robin: sigma(theta) = 2.0 + 1.0*cos(4*theta) + 0.9*sin(4*theta)
    //     Breaks y -> -y reflection symmetry (not D_4!), but is EXACTLY C_4 invariant!
    {
        const SymmetryGroup c4 = SymmetryGroup::Cyclic(4);
        const std::size_t elems_per_cell = 8;
        const std::size_t n_cell = 2 * elems_per_cell;  // cyclic cell: even number of nodes!
        const BoundaryMesh cell_mesh = build_mesh_quadratic(sample_circle_cell(n_cell, c4), c4);
        const BoundaryMesh full_mesh =
            build_mesh_quadratic(sample_circle_full(2 * c4.order() * elems_per_cell));

        const Complex k(1.9, 0.0);
        auto sigma_fn = [](double th) -> Complex {
            return Complex(2.0 + 1.0 * std::cos(4.0 * th) + 0.9 * std::sin(4.0 * th), -0.4);
        };
        auto g_fn = [](double th) -> Complex {
            return Complex(0.8 + std::cos(th), 0.5 * std::sin(2.0 * th));
        };

        const DiskSpectralSolution spec = DiskSpectralSolution::solve(k, sigma_fn, g_fn, 36);

        std::vector<BCType> c_bc(n_cell, BCType::Robin), f_bc(full_mesh.num_nodes(), BCType::Robin);
        std::vector<Complex> c_sig(n_cell), f_sig(full_mesh.num_nodes());
        std::vector<std::vector<Complex>> c_bv(c4.order(), std::vector<Complex>(n_cell));
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(full_mesh.num_nodes()));

        for (std::size_t j = 0; j < n_cell; ++j) {
            c_sig[j] = sigma_fn(std::atan2(cell_mesh.nodes[j].y, cell_mesh.nodes[j].x));
            for (std::size_t g = 0; g < c4.order(); ++g) {
                const Vec2 pt = c4.ops[g].apply(cell_mesh.nodes[j]);
                c_bv[g][j] = g_fn(std::atan2(pt.y, pt.x));
            }
        }
        for (std::size_t i = 0; i < full_mesh.num_nodes(); ++i) {
            const double th = std::atan2(full_mesh.nodes[i].y, full_mesh.nodes[i].x);
            f_sig[i] = sigma_fn(th);
            f_bv[0][i] = g_fn(th);
        }

        const auto sol_c4 = find_helmholtz_unknowns_complex(cell_mesh, c_bc, c_bv, k, c4, {}, c_sig);
        const auto sol_c1 = find_helmholtz_unknowns_complex(
            full_mesh, f_bc, f_bv, k, SymmetryGroup::None(), {}, f_sig);

        const Vec2 probe{-0.38, 0.44};
        const Complex u_c4 = find_helmholtz_domain_complex(cell_mesh, sol_c4, probe, c4);
        const Complex u_c1 = find_helmholtz_domain_complex(full_mesh, sol_c1, probe);
        const Complex u_ref = spec.eval(probe);

        std::cout << "  3a Phase-shifted periodic Robin (C_4): spectral err = " << std::scientific
                  << std::setprecision(2) << std::abs(u_c4 - u_ref)
                  << " | C_4 vs C_1 diff = " << std::abs(u_c4 - u_c1) << "\n";
        check(std::abs(u_c4 - u_ref) < 5e-5, "3a Phase-shifted periodic Robin vs exact spectral");
        check(std::abs(u_c4 - u_c1) < 1e-13, "3a Phase-shifted periodic Robin C_4 == C_1");
    }

    // 3b. Simultaneously Curved Corrugated D_6 Boundary + Complex Periodic Impedance Coating
    //     + General Non-Symmetric Inhomogeneous Helmholtz Forcing!
    //     Boundary: r(theta) = 1 + 0.12*cos(6*theta)
    //     Coating:  sigma(theta) = (2.0 + 1.2*cos(6*theta)) + i*(-1.0 + 0.6*cos(12*theta))
    {
        const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
        const std::size_t elems_per_cell = 4;
        const std::size_t n_cell = 2 * elems_per_cell + 1;

        auto star_pt = [](double th) -> Vec2 {
            const double r = 1.0 + 0.12 * std::cos(6.0 * th);
            return {r * std::cos(th), r * std::sin(th)};
        };
        std::vector<Vec2> c_pts(n_cell), f_pts(2 * d6.order() * elems_per_cell);
        for (std::size_t i = 0; i < n_cell; ++i) {
            c_pts[i] = star_pt(d6.cell_angle * static_cast<double>(i) / static_cast<double>(n_cell - 1));
        }
        for (std::size_t i = 0; i < f_pts.size(); ++i) {
            f_pts[i] = star_pt(kTwoPi * static_cast<double>(i) / static_cast<double>(f_pts.size()));
        }

        const BoundaryMesh c_mesh = build_mesh_quadratic(c_pts, d6);
        const BoundaryMesh f_mesh = build_mesh_quadratic(f_pts);
        const auto c_norm = compute_nodal_outward_normals(c_mesh, d6);
        const auto f_norm = compute_nodal_outward_normals(f_mesh);

        const Complex k(2.2, 0.3);
        auto sigma_fn = [](double th) -> Complex {
            return Complex(2.0 + 1.2 * std::cos(6.0 * th), -1.0 + 0.6 * std::cos(12.0 * th));
        };
        auto u_ex = [](const Vec2& p) -> Complex {
            return Complex(std::exp(0.35 * p.x - 0.25 * p.y) * std::cos(1.1 * p.x + 0.85 * p.y),
                           std::sin(0.95 * p.x - 1.05 * p.y));
        };
        auto grad_ex = [](const Vec2& p) -> std::pair<Complex, Complex> {
            const double e = std::exp(0.35 * p.x - 0.25 * p.y);
            const double c = std::cos(1.1 * p.x + 0.85 * p.y);
            const double s = std::sin(1.1 * p.x + 0.85 * p.y);
            const double c2 = std::cos(0.95 * p.x - 1.05 * p.y);
            return {{e * (0.35 * c - 1.1 * s), 0.95 * c2},
                    {e * (-0.25 * c - 0.85 * s), -1.05 * c2}};
        };
        auto f_ex = [&](const Vec2& p) -> Complex {
            const double e = std::exp(0.35 * p.x - 0.25 * p.y);
            const double c = std::cos(1.1 * p.x + 0.85 * p.y);
            const double s = std::sin(1.1 * p.x + 0.85 * p.y);
            const double lap_re = e * ((0.1225 + 0.0625 - 1.21 - 0.7225) * c - 2.0 * (0.385 - 0.2125) * s);
            const double lap_im = -(0.9025 + 1.1025) * std::sin(0.95 * p.x - 1.05 * p.y);
            return Complex(lap_re, lap_im) + (k * k) * u_ex(p);
        };

        std::vector<BCType> c_bc(n_cell, BCType::Robin), f_bc(f_mesh.num_nodes(), BCType::Robin);
        std::vector<Complex> c_sig(n_cell), f_sig(f_mesh.num_nodes());
        std::vector<std::vector<Complex>> c_bv(d6.order(), std::vector<Complex>(n_cell));
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(f_mesh.num_nodes()));

        for (std::size_t j = 0; j < n_cell; ++j) {
            c_sig[j] = sigma_fn(std::atan2(c_mesh.nodes[j].y, c_mesh.nodes[j].x));
            for (std::size_t g = 0; g < d6.order(); ++g) {
                const Vec2 pt = d6.ops[g].apply(c_mesh.nodes[j]);
                const Vec2 n = d6.ops[g].apply(c_norm[j]);
                const auto [gx, gy] = grad_ex(pt);
                c_bv[g][j] = (gx * n.x + gy * n.y) + c_sig[j] * u_ex(pt);
            }
        }
        for (std::size_t i = 0; i < f_mesh.num_nodes(); ++i) {
            const Vec2 pt = f_mesh.nodes[i];
            f_sig[i] = sigma_fn(std::atan2(pt.y, pt.x));
            const auto [gx, gy] = grad_ex(pt);
            f_bv[0][i] = (gx * f_norm[i].x + gy * f_norm[i].y) + f_sig[i] * u_ex(pt);
        }

        const auto int_cloud = generate_interior_points(c_mesh, d6, 4);
        const auto sol_d6 = solve_helmholtz_general_complex(
            c_mesh, c_bc, c_bv, k, f_ex, d6, int_cloud, c_sig);
        const auto sol_c1 = solve_helmholtz_general_complex(
            f_mesh, f_bc, f_bv, k, f_ex, SymmetryGroup::None(), int_cloud, f_sig);

        const Vec2 probe{0.31, -0.43};
        const Complex u_d6 = find_helmholtz_general_domain_complex(c_mesh, sol_d6, probe, d6);
        const Complex u_c1 = find_helmholtz_general_domain_complex(f_mesh, sol_c1, probe);

        std::cout << "  3b Curved D_6 + Complex Periodic Impedance: exact err = " << std::scientific
                  << std::setprecision(2) << std::abs(u_d6 - u_ex(probe))
                  << " | D_6 vs C_1 diff = " << std::abs(u_d6 - u_c1) << "\n";
        check(std::abs(u_d6 - u_ex(probe)) < 1e-4, "3b Curved D_6 + periodic impedance accuracy");
        check(std::abs(u_d6 - u_c1) < 1e-12, "3b Curved D_6 + periodic impedance D_6 == C_1");
    }
}

// =============================================================================
// TEST 4: Smooth Sharp Alternating 2-State Periodic Acoustic Liner (tanh profile)
//         sigma(theta) = 0.5*(sig_A + sig_B) + 0.5*(sig_A - sig_B)*tanh(3*cos(n*theta))
// =============================================================================
void test_alternating_periodic_liner() {
    std::cout << "\n--- Test 4: Alternating 2-State Periodic Acoustic Liner (D_6) ---\n";

    const int n_per = 6;
    const SymmetryGroup d6 = SymmetryGroup::Dihedral(n_per);
    const std::size_t elems_per_cell = 10;
    const std::size_t n_cell = 2 * elems_per_cell + 1;
    const BoundaryMesh cell_mesh = build_mesh_quadratic(sample_circle_cell(n_cell, d6), d6);

    const Complex k(1.75, 0.0);
    const Complex sigA(3.5, -1.2);
    const Complex sigB(0.5, -0.2);
    auto sigma_liner = [&](double th) -> Complex {
        return 0.5 * (sigA + sigB) +
               0.5 * (sigA - sigB) * std::tanh(3.0 * std::cos(static_cast<double>(n_per) * th));
    };
    auto g_fn = [](double th) -> Complex {
        return Complex(std::cos(th) + 0.4 * std::cos(3.0 * th), 0.6 * std::sin(th));
    };

    const DiskSpectralSolution spec = DiskSpectralSolution::solve(k, sigma_liner, g_fn, 60);

    std::vector<BCType> bc(n_cell, BCType::Robin);
    std::vector<Complex> sig(n_cell);
    std::vector<std::vector<Complex>> bv(d6.order(), std::vector<Complex>(n_cell));
    for (std::size_t j = 0; j < n_cell; ++j) {
        sig[j] = sigma_liner(std::atan2(cell_mesh.nodes[j].y, cell_mesh.nodes[j].x));
        for (std::size_t g = 0; g < d6.order(); ++g) {
            const Vec2 pt = d6.ops[g].apply(cell_mesh.nodes[j]);
            bv[g][j] = g_fn(std::atan2(pt.y, pt.x));
        }
    }

    const auto sol = find_helmholtz_unknowns_complex(cell_mesh, bc, bv, k, d6, {}, sig);
    const std::vector<Vec2> probes = {{0.0, 0.0}, {0.5, 0.25}, {-0.3, -0.6}};
    double max_err = 0.0;
    for (const Vec2& pr : probes) {
        max_err = std::max(max_err,
                           std::abs(find_helmholtz_domain_complex(cell_mesh, sol, pr, d6) - spec.eval(pr)));
    }
    std::cout << "  D_6 2-state alternating impedance liner vs exact 121-mode spectral: err = "
              << std::scientific << std::setprecision(2) << max_err << "\n";
    check(max_err < 5e-5, "Test 4 alternating 2-state periodic acoustic liner vs spectral solver");
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  Spatially Periodic Robin BC & Homogenization Test Suite (D_n & C_n BEM)\n";
    std::cout << "=============================================================================\n";

    test_periodic_robin_coupled_fourier_bessel();
    test_periodic_robin_homogenization();
    test_phase_shifted_cyclic_and_curved_periodic();
    test_alternating_periodic_liner();

    std::cout << "\n=============================================================================\n";
    std::cout << "  PERIODIC ROBIN TESTS: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
