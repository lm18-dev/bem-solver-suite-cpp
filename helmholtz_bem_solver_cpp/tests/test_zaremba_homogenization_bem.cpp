/**
 * @file test_zaremba_homogenization_bem.cpp
 * @brief Verification tests for ALTERNATING MIXED DIRICHLET-NEUMANN (ZAREMBA) BOUNDARY
 *        CONDITIONS & "STRANGE-TERM" CAPACITY HOMOGENIZATION TO EFFECTIVE ROBIN BC!
 *
 * Theoretical References Tested Against:
 *   - G. A. Chechkin, R. R. Gadyl'shin & A. L. Piatnitski; D. Borisov & G. Cardone
 *     (SIAM J. Math. Anal. 2009); V. A. Marchenko & E. Ya. Khruslov (Homogenization of PDEs).
 *   - On the unit disk B_1 partitioned into n periodic D_n cells, each containing a Dirichlet
 *     arc (u = 0) of angular fraction eta and a Neumann arc (du/dr = 0) of fraction (1 - eta):
 *     From the exact 2D conformal slit-array slip length:
 *         ell_slip = (2 / n) * ln(1 / sin(pi * eta / 2)),
 *     the effective macroscopic Robin coefficient is:
 *         sigma_eff(n, eta) = n / (2 * ln(1 / sin(pi * eta / 2))).
 *   - Two famous homogenization regimes tested with our D_n symmetry-reduced BEM:
 *     1. Critical "Strange-Term" Scaling (Chechkin / Marchenko-Khruslov):
 *        Choose exponentially shrinking Dirichlet patches eta_n = (2/pi) * arcsin(exp(-n / (2*sigma_star)))
 *        so sigma_eff(n, eta_n) == sigma_star stays FIXED as n grows!
 *        Then the mixed Dirichlet-Neumann solution u_n converges directly to the smooth
 *        CONSTANT-ROBIN solution u_Robin with du/dr + sigma_star * u = 0!
 *     2. Fixed-Fraction Homogenization (eta = 0.25):
 *        As n grows (n = 4, 8, 12, 16), sigma_eff ~ n -> infinity and u_n converges monotonically
 *        to the pure homogeneous DIRICHLET solution u_Dir!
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

double bessel_I0(double x) { return bessel_J0(Complex(0.0, x)).real(); }
double bessel_I1(double x) { return bessel_J1(Complex(0.0, x)).imag(); }

/// Exact radially symmetric solution of (-Delta + lam^2) u = 1 on unit disk B_1 with
/// constant Robin BC du/dr + sigma * u = 0 at r = 1:
///   u(r) = (1 / lam^2) * [ 1 - (sigma / (lam * I_1(lam) + sigma * I_0(lam))) * I_0(lam * r) ]
/// (Limit sigma -> inf gives exact Dirichlet u_Dir(r) = (1/lam^2) * [1 - I_0(lam*r)/I_0(lam)]!)
double exact_disk_const_robin(double r, double lam, double sigma) {
    const double I0_1 = bessel_I0(lam);
    const double I1_1 = bessel_I1(lam);
    const double I0_r = bessel_I0(lam * r);
    const double c = sigma / (lam * I1_1 + sigma * I0_1);
    return (1.0 - c * I0_r) / (lam * lam);
}

double exact_disk_dirichlet(double r, double lam) {
    return (1.0 - bessel_I0(lam * r) / bessel_I0(lam)) / (lam * lam);
}

/// Builds a D_n fundamental cell Gamma_0 (theta in [0, pi/n]) split cleanly at theta_split = eta * (pi/n):
///   - [0, theta_split]:       n_dir quadratic elements (Dirichlet, u = 0)
///   - [theta_split, pi/n]:    n_neu quadratic elements (Neumann,   du/dr = 0)
/// Grading toward theta_split resolves the classic sqrt(r) Zaremba mixed-BC singularity cleanly!
struct ZarembaCellMesh {
    BoundaryMesh mesh;
    std::vector<BCType> bc;
};

ZarembaCellMesh build_zaremba_cell_Dn(int n, double eta, std::size_t n_dir, std::size_t n_neu) {
    const SymmetryGroup dn = SymmetryGroup::Dihedral(n);
    const double th_max = dn.cell_angle;  // pi / n
    const double th_split = eta * th_max;

    std::vector<Vec2> pts;
    std::vector<BCType> bc;
    pts.reserve(2 * (n_dir + n_neu) + 1);
    bc.reserve(2 * (n_dir + n_neu) + 1);

    // Dirichlet arc: theta from 0 -> th_split (graded toward th_split!)
    for (std::size_t i = 0; i <= 2 * n_dir; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(2 * n_dir);
        const double s = 1.0 - std::pow(1.0 - u, 1.5);
        const double th = s * th_split;
        pts.push_back({std::cos(th), std::sin(th)});
        bc.push_back(BCType::Dirichlet);
    }
    // Neumann arc: theta from th_split -> th_max (graded away from th_split!)
    for (std::size_t i = 1; i <= 2 * n_neu; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(2 * n_neu);
        const double s = std::pow(u, 1.5);
        const double th = th_split + s * (th_max - th_split);
        pts.push_back({std::cos(th), std::sin(th)});
        bc.push_back(BCType::Neumann);
    }

    return {build_mesh_quadratic(pts, dn), bc};
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  Alternating Mixed Dirichlet-Neumann (Zaremba) Homogenization Test Suite\n";
    std::cout << "=============================================================================\n";

    const double lam = 1.6;
    const Complex k(0.0, lam);
    const Vec2 probe_center{0.0, 0.0};
    const Vec2 probe_mid{0.42, -0.27};

    // -------------------------------------------------------------------------
    // TEST 1: Exact D_4 vs Full C_1 Equivalence for Mixed Alternating Zaremba BC
    // -------------------------------------------------------------------------
    {
        std::cout << "--- Test 1: Mixed Alternating Zaremba D_4 vs Full C_1 Equivalence ---\n";
        const int n = 4;
        const double eta = 0.35;
        const SymmetryGroup d4 = SymmetryGroup::Dihedral(n);
        const ZarembaCellMesh zm = build_zaremba_cell_Dn(n, eta, 4, 6);
        const std::size_t N0 = zm.mesh.num_nodes();

        // Build matching full closed C_1 mesh & BCs from D_4 cell!
        std::vector<Vec2> f_pts;
        std::vector<BCType> f_bc;
        for (int sector = 0; sector < n; ++sector) {
            const SymmetryOp rot = SymmetryOp::rotation(kTwoPi * sector / n);
            for (std::size_t i = 0; i < N0 - 1; ++i) {
                f_pts.push_back(rot.apply(zm.mesh.nodes[i]));
                f_bc.push_back(zm.bc[i]);
            }
            const SymmetryOp rot_next = SymmetryOp::rotation(kTwoPi * ((sector + 1) % n) / n);
            const SymmetryOp refl = SymmetryOp::reflection(0.0);
            for (std::size_t i = N0 - 1; i > 0; --i) {
                f_pts.push_back(rot_next.apply(refl.apply(zm.mesh.nodes[i])));
                f_bc.push_back(zm.bc[i]);
            }
        }
        const BoundaryMesh full_mesh = build_mesh_quadratic(f_pts);

        // Non-symmetric harmonic forcing f(x, y) = -1 - 0.6*x + 0.4*y (excites all irreps!)
        auto f_fn = [](const Vec2& p) { return Complex(-1.0 - 0.6 * p.x + 0.4 * p.y, 0.0); };
        auto gf_fn = [](const Vec2&) { return std::make_pair(Complex(-0.6, 0.0), Complex(0.4, 0.0)); };
        const auto forcing_c = make_eigenmode_forcing(zm.mesh, d4, Complex(0.0, 0.0), f_fn, gf_fn);
        const auto forcing_f =
            make_eigenmode_forcing(full_mesh, SymmetryGroup::None(), Complex(0.0, 0.0), f_fn, gf_fn);

        std::vector<std::vector<double>> c_bv(d4.order(), std::vector<double>(N0, 0.0));
        std::vector<std::vector<double>> f_bv(1, std::vector<double>(full_mesh.num_nodes(), 0.0));

        const auto sol_d4 = find_helmholtz_unknowns(zm.mesh, zm.bc, c_bv, k, d4, forcing_c);
        const auto sol_c1 = find_helmholtz_unknowns(full_mesh, f_bc, f_bv, k,
                                                    SymmetryGroup::None(), forcing_f);

        const double u_d4 = find_helmholtz_domain(zm.mesh, sol_d4, probe_mid, d4, forcing_c);
        const double u_c1 = find_helmholtz_domain(full_mesh, sol_c1, probe_mid,
                                                  SymmetryGroup::None(), forcing_f);
        std::cout << "  D_4 mixed Zaremba vs Full C_1 diff = " << std::scientific
                  << std::setprecision(2) << std::abs(u_d4 - u_c1) << "\n\n";
        check(std::abs(u_d4 - u_c1) < 1e-13, "Test 1 Zaremba D_4 vs Full C_1 equivalence");
    }

    // -------------------------------------------------------------------------
    // TEST 2: Critical "Strange-Term" Capacity Homogenization (Chechkin / Marchenko-Khruslov)
    //   Choose eta_n = (2/pi) * arcsin(exp(-n / (2 * sigma_star))) with target sigma_star = 2.5!
    //   Every n has ONLY pure Dirichlet (u=0) and pure Neumann (du/dr=0) boundary conditions,
    //   yet as n increases (n = 4, 6, 8, 12), u_n converges to the EFFECTIVE ROBIN solution
    //   with du/dr + sigma_star * u = 0!
    // -------------------------------------------------------------------------
    {
        const double sigma_star = 2.5;
        const double u_robin_c = exact_disk_const_robin(0.0, lam, sigma_star);
        const double u_robin_m = exact_disk_const_robin(probe_mid.norm(), lam, sigma_star);
        const double u_dir_c = exact_disk_dirichlet(0.0, lam);
        const double u_neu_c = 1.0 / (lam * lam);  // exact constant Neumann solution u = 1/lam^2

        std::cout << "--- Test 2: Critical 'Strange-Term' Homogenization -> Effective Robin (sigma* = "
                  << std::fixed << std::setprecision(1) << sigma_star << ") ---\n";
        std::cout << "    Reference u(0): Pure Dirichlet=" << std::setprecision(6) << u_dir_c
                  << " | Effective Robin(2.5)=" << u_robin_c
                  << " | Pure Neumann=" << u_neu_c << "\n";

        double prev_err = 1e10;
        for (int n : {4, 6, 8, 12}) {
            // Exact conformal-slit critical Dirichlet fraction:
            //   sigma_eff = n / (2 * ln(1 / sin(pi * eta / 2))) == sigma_star
            const double eta_n = (2.0 / kPi) * std::asin(std::exp(-static_cast<double>(n) / (2.0 * sigma_star)));
            const SymmetryGroup dn = SymmetryGroup::Dihedral(n);
            const ZarembaCellMesh zm = build_zaremba_cell_Dn(n, eta_n, 6, 8);
            const std::size_t N0 = zm.mesh.num_nodes();

            const auto forcing = make_constant_forcing(zm.mesh, dn, Complex(-1.0, 0.0));
            std::vector<std::vector<double>> bv(dn.order(), std::vector<double>(N0, 0.0));

            const auto sol = find_helmholtz_unknowns(zm.mesh, zm.bc, bv, k, dn, forcing);
            const double u_c = find_helmholtz_domain(zm.mesh, sol, probe_center, dn, forcing);
            const double u_m = find_helmholtz_domain(zm.mesh, sol, probe_mid, dn, forcing);
            const double err = std::max(std::abs(u_c - u_robin_c), std::abs(u_m - u_robin_m));

            std::cout << "    n=" << std::setw(2) << n << " (D_" << std::left << std::setw(2) << n
                      << std::right << ", eta=" << std::fixed << std::setprecision(4) << eta_n
                      << ") | u_n(0)=" << std::setprecision(6) << u_c
                      << " vs u_Robin(0)=" << u_robin_c
                      << " | err=" << std::scientific << std::setprecision(2) << err << "\n";
            check(err < prev_err, "Strange-term convergence to effective Robin for n=" + std::to_string(n));
            prev_err = err;
        }
        check(prev_err < 1.5e-3, "Test 2 Strange-term mixed D/N converges to effective Robin (< 1.5e-3 at n=12)");
    }

    // -------------------------------------------------------------------------
    // TEST 3: Fixed-Fraction Alternating Zaremba (eta = 0.25) -> Effective Dirichlet Limit
    //   As n grows at fixed eta = 0.25, sigma_eff(n, 0.25) = n / (2 * ln(1/sin(pi/8))) ~ 0.520*n -> inf,
    //   so u_n matches u_Robin(sigma_eff(n, 0.25)) and converges monotonically to u_Dirichlet!
    // -------------------------------------------------------------------------
    {
        const double eta = 0.25;
        const double u_dir_c = exact_disk_dirichlet(0.0, lam);
        std::cout << "\n--- Test 3: Fixed-Fraction Zaremba (eta = 0.25) -> Homogenized Dirichlet ---\n";

        double prev_dir_err = 1e10;
        for (int n : {4, 8, 12}) {
            const double sig_eff = static_cast<double>(n) / (2.0 * std::log(1.0 / std::sin(0.5 * kPi * eta)));
            const double u_eff_c = exact_disk_const_robin(0.0, lam, sig_eff);

            const SymmetryGroup dn = SymmetryGroup::Dihedral(n);
            const ZarembaCellMesh zm = build_zaremba_cell_Dn(n, eta, 4, 6);
            const auto forcing = make_constant_forcing(zm.mesh, dn, Complex(-1.0, 0.0));
            std::vector<std::vector<double>> bv(dn.order(), std::vector<double>(zm.mesh.num_nodes(), 0.0));

            const auto sol = find_helmholtz_unknowns(zm.mesh, zm.bc, bv, k, dn, forcing);
            const double u_c = find_helmholtz_domain(zm.mesh, sol, probe_center, dn, forcing);
            const double dir_err = std::abs(u_c - u_dir_c);
            const double eff_err = std::abs(u_c - u_eff_c);

            std::cout << "    n=" << std::setw(2) << n << " (sig_eff=" << std::fixed
                      << std::setprecision(2) << sig_eff << ") | |u_n - u_Dir|=" << std::scientific
                      << std::setprecision(2) << dir_err
                      << " | |u_n - u_Robin(sig_eff)|=" << eff_err << "\n";
            check(dir_err < prev_dir_err, "Fixed-eta monotonic convergence to Dirichlet");
            check(eff_err < 3e-3, "Conformal-slit effective Robin formula matches BEM");
            prev_dir_err = dir_err;
        }
    }

    std::cout << "\n=============================================================================\n";
    std::cout << "  ZAREMBA HOMOGENIZATION TESTS: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
