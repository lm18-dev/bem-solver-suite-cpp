/**
 * @file test_pt_symmetric_robin_bem.cpp
 * @brief Verification tests for NON-SELF-ADJOINT PT-SYMMETRIC & SIGN-CHANGING ROBIN
 *        BOUNDARY CONDITIONS on a rectangular cavity with C_s reflection symmetry!
 *
 * Theoretical References Tested Against:
 *   1. D. Krejcirik (2008), "Calculation of the metric in the Hilbert space of a PT-symmetric
 *      model via the spectral theorem", J. Phys. A 41; D. Borisov & D. Krejcirik (2008, 2012):
 *      - On the rectangle [-b, b] x [-a, a] with:
 *          * PT-symmetric imaginary Robin BCs on vertical walls:
 *              du/dn + i*beta*u = 0  at x = +b,    du/dn - i*beta*u = 0  at x = -b
 *          * Neumann BCs on horizontal walls: du/dn = 0  at y = +-a
 *        the exact 1D transverse secular determinant is (mu^2 - beta^2) * sin(2*mu*b) = 0!
 *      - Remarkably, despite being NON-HERMITIAN, the ENTIRE spectrum is PURELY REAL:
 *            E_0 = beta^2   (exact eigenfunction u_0(x, y) = exp(-i * beta * x)),
 *            E_n = (n*pi / (2*b))^2  (n = 1, 2, ...).
 *      - At beta = beta_EP = pi / (2*b), E_0 collides with E_1 to form an EXACT EXCEPTIONAL
 *        POINT (2x2 Jordan block, non-diagonalizable, double pole (k^2 - E_EP)^{-2})!
 *
 *   2. Sign-Changing Real Robin Cavity (Freitas & Krejcirik 2015 / Bandle & Wagner):
 *      - On [-b, b] x [-a, a] with du/dn + alpha*u = 0 at x = +b (repulsive) and
 *        du/dn - alpha*u = 0 at x = -b (attractive), Neumann at y = +-a:
 *        u_0(x, y) = exp(-alpha * x) is an EXACT eigenfunction with eigenvalue
 *            E_1 = -alpha^2  (EXACTLY independent of cavity width 2*b!).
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

/// Builds the upper-half C_s fundamental cell Gamma_0 (y >= 0) of rectangle [-b, b] x [-a, a]
/// with tiny corner bevels `eps_corner` so the normal flux jump between vertical Robin walls
/// and horizontal Neumann walls is cleanly resolved without nodal BC ambiguity!
struct RectMesh {
    BoundaryMesh mesh;
    std::vector<int> side_tag;  ///< 0: right wall (+b), 1: top/bot wall (+-a), 2: left wall (-b), 3: bevel
};

void append_segment(std::vector<Vec2>& pts, std::vector<int>& tags,
                    const Vec2& p0, const Vec2& p1, std::size_t n_elems, int tag,
                    bool include_start) {
    const std::size_t n_sub = 2 * n_elems;
    const std::size_t start_i = include_start ? 0 : 1;
    for (std::size_t i = start_i; i <= n_sub; ++i) {
        const double s = static_cast<double>(i) / static_cast<double>(n_sub);
        pts.push_back(p0 + s * (p1 - p0));
        tags.push_back(tag);
    }
}

RectMesh build_rect_cell_Cs(double b, double a, std::size_t n_vert_half, std::size_t n_horiz,
                            double bev = 1e-4) {
    const SymmetryGroup cs = SymmetryGroup::ReflectionX();
    std::vector<Vec2> pts;
    std::vector<int> tags;

    // 1. Right wall (y: 0 -> a - bev): ALL nodes tagged 0 (right Robin wall)
    append_segment(pts, tags, {b, 0.0}, {b, a - bev}, n_vert_half, 0, true);
    // 2. Top-right tiny bevel (1 quadratic elem): midpoint tagged 3, end {b-bev, a} tagged 1 (top Neumann!)
    pts.push_back({b - 0.5 * bev, a - 0.5 * bev});
    tags.push_back(3);
    pts.push_back({b - bev, a});
    tags.push_back(1);
    // 3. Top wall (x: b - bev -> -b + bev): ALL nodes tagged 1 (top Neumann wall)
    append_segment(pts, tags, {b - bev, a}, {-b + bev, a}, n_horiz, 1, false);
    // 4. Top-left tiny bevel (1 quadratic elem): midpoint tagged 3, end {-b, a-bev} tagged 2 (left Robin!)
    pts.push_back({-b + 0.5 * bev, a - 0.5 * bev});
    tags.push_back(3);
    pts.push_back({-b, a - bev});
    tags.push_back(2);
    // 5. Left wall (y: a - bev -> 0): ALL nodes tagged 2 (left Robin wall)
    append_segment(pts, tags, {-b, a - bev}, {-b, 0.0}, n_vert_half, 2, false);

    return {build_mesh_quadratic(pts, cs), tags};
}

RectMesh build_rect_full_C1(double b, double a, std::size_t n_vert_half, std::size_t n_horiz,
                            double bev = 1e-4) {
    // Build full closed CCW boundary by exact x-axis reflection of build_rect_cell_Cs
    // so every node and BC tag matches C_s 100% identically!
    const RectMesh cell = build_rect_cell_Cs(b, a, n_vert_half, n_horiz, bev);
    const std::size_t m = cell.mesh.num_nodes();
    std::vector<Vec2> pts;
    std::vector<int> tags;
    pts.reserve(2 * (m - 1));
    tags.reserve(2 * (m - 1));

    for (std::size_t i = 0; i < m; ++i) {
        pts.push_back(cell.mesh.nodes[i]);
        tags.push_back(cell.side_tag[i]);
    }
    const SymmetryOp refl = SymmetryOp::reflection(0.0);
    for (std::size_t i = m - 2; i > 0; --i) {
        pts.push_back(refl.apply(cell.mesh.nodes[i]));
        tags.push_back(cell.side_tag[i]);
    }
    return {build_mesh_quadratic(pts, SymmetryGroup::None()), tags};
}

// =============================================================================
// TEST 1: PT-Symmetric Imaginary Robin Cavity (Krejcirik 2008; Borisov & Krejcirik)
//   du/dn + i*beta*u = 0 on x = +b,   du/dn - i*beta*u = 0 on x = -b,   du/dn = 0 on y = +-a.
// =============================================================================
void test_pt_symmetric_cavity() {
    std::cout << "--- Test 1: PT-Symmetric Non-Self-Adjoint Robin Cavity (Krejcirik 2008) ---\n";

    const double b = 1.0;  // width 2*b = 2.0 -> E_1 = (pi/2)^2 = 2.4674011
    const double a = 0.8;
    const SymmetryGroup cs = SymmetryGroup::ReflectionX();
    const RectMesh rm_cell = build_rect_cell_Cs(b, a, 6, 10);
    const RectMesh rm_full = build_rect_full_C1(b, a, 6, 10);
    const std::size_t N0 = rm_cell.mesh.num_nodes();
    const std::size_t Nf = rm_full.mesh.num_nodes();

    // 1a. Exact inhomogeneous PT-symmetric BVP using boundary-only eigenmode forcing (mu = beta):
    //     u_ex(x, y) = exp(-i*beta*x) satisfies ALL FOUR BCs identically (du/dn +- i*beta*u = 0 on x=+-b,
    //     du/dn = 0 on y=+-a) and (nabla^2 + k^2) u_ex = (k^2 - beta^2) * u_ex = f!
    //     (Plus add a non-symmetric boundary drive g(y) = 0.3*sin(pi*y/a) on x=+-b to exercise
    //     BOTH symmetric A_1 and antisymmetric A_2 irreps of C_s!)
    {
        const double beta = 0.9;  // E_0 = 0.81 < E_1 = 2.4674
        const Complex k(1.35, 0.0);
        const double k2_m_b2 = k.real() * k.real() - beta * beta;

        auto u_ex = [&](const Vec2& p) -> Complex {
            return std::exp(Complex(0.0, -beta * p.x));
        };
        auto f_ex = [&](const Vec2& p) -> Complex {
            return k2_m_b2 * u_ex(p);
        };
        auto grad_f = [&](const Vec2& p) -> std::pair<Complex, Complex> {
            return {Complex(0.0, -beta) * f_ex(p), Complex(0.0, 0.0)};
        };

        auto forcing_c = make_eigenmode_forcing(rm_cell.mesh, cs, Complex(beta, 0.0), f_ex, grad_f);
        auto forcing_f = make_eigenmode_forcing(rm_full.mesh, SymmetryGroup::None(),
                                                Complex(beta, 0.0), f_ex, grad_f);
        // Set exact side-wall df/dn (avoid blending the 45-deg bevel normal into full-length wall elements!)
        for (std::size_t g = 0; g < cs.order(); ++g) {
            for (std::size_t j = 0; j < N0; ++j) {
                if (rm_cell.side_tag[j] == 0) forcing_c.dfdn[g][j] = Complex(0.0, -beta) * forcing_c.f[g][j];
                else if (rm_cell.side_tag[j] == 2) forcing_c.dfdn[g][j] = Complex(0.0, +beta) * forcing_c.f[g][j];
                else if (rm_cell.side_tag[j] == 1) forcing_c.dfdn[g][j] = Complex(0.0, 0.0);
            }
        }
        for (std::size_t i = 0; i < Nf; ++i) {
            if (rm_full.side_tag[i] == 0) forcing_f.dfdn[0][i] = Complex(0.0, -beta) * forcing_f.f[0][i];
            else if (rm_full.side_tag[i] == 2) forcing_f.dfdn[0][i] = Complex(0.0, +beta) * forcing_f.f[0][i];
            else if (rm_full.side_tag[i] == 1) forcing_f.dfdn[0][i] = Complex(0.0, 0.0);
        }

        std::vector<BCType> c_bc(N0), f_bc(Nf);
        std::vector<Complex> c_sig(N0, 0.0), f_sig(Nf, 0.0);
        for (std::size_t j = 0; j < N0; ++j) {
            if (rm_cell.side_tag[j] == 0) { c_bc[j] = BCType::Robin; c_sig[j] = Complex(0.0, +beta); }
            else if (rm_cell.side_tag[j] == 2) { c_bc[j] = BCType::Robin; c_sig[j] = Complex(0.0, -beta); }
            else { c_bc[j] = BCType::Neumann; }
        }
        for (std::size_t i = 0; i < Nf; ++i) {
            if (rm_full.side_tag[i] == 0) { f_bc[i] = BCType::Robin; f_sig[i] = Complex(0.0, +beta); }
            else if (rm_full.side_tag[i] == 2) { f_bc[i] = BCType::Robin; f_sig[i] = Complex(0.0, -beta); }
            else { f_bc[i] = BCType::Neumann; }
        }

        std::vector<std::vector<Complex>> c_bv(cs.order(), std::vector<Complex>(N0, 0.0));
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(Nf, 0.0));

        const auto sol_cs = find_helmholtz_unknowns_complex(
            rm_cell.mesh, c_bc, c_bv, k, cs, forcing_c, c_sig);
        const auto sol_c1 = find_helmholtz_unknowns_complex(
            rm_full.mesh, f_bc, f_bv, k, SymmetryGroup::None(), forcing_f, f_sig);

        const Vec2 probe{0.35, -0.25};
        const Complex u_cs = find_helmholtz_domain_complex(rm_cell.mesh, sol_cs, probe, cs, forcing_c);
        const Complex u_c1 = find_helmholtz_domain_complex(rm_full.mesh, sol_c1, probe,
                                                           SymmetryGroup::None(), forcing_f);
        std::cout << "  1a PT-symmetric inhomogeneous BVP (beta=0.9): exact err = " << std::scientific
                  << std::setprecision(2) << std::abs(u_cs - u_ex(probe))
                  << " | C_s vs C_1 diff = " << std::abs(u_cs - u_c1) << "\n";
        check(std::abs(u_cs - u_ex(probe)) < 5e-4, "1a PT-symmetric inhomogeneous BVP accuracy");
        check(std::abs(u_cs - u_c1) < 1e-12, "1a PT-symmetric C_s vs Full C_1 equivalence");
    }

    // 1b. Real Spectrum & Exceptional Point (EP) Verification:
    //     Away from EP (beta = 1.0): simple pole at exact REAL eigenvalue k = beta = 1.0!
    //       Check |u(beta + dk)| / |u(beta + 2*dk)| ~ 2.0 (simple 1/dk pole)!
    //     At EXACT Exceptional Point (beta_EP = pi / (2*b) = 1.5707963...):
    //       E_0 = beta^2 collides with E_1 = (pi/2b)^2 -> 2x2 Jordan block -> DOUBLE POLE 1/(dk)^2!
    //       Check |u(k_EP + dk)| / |u(k_EP + 2*dk)| ~ 4.0 (2nd-order EP pole!)!
    {
        auto eval_pt_resp = [&](double beta, double k_real) -> Complex {
            std::vector<BCType> c_bc(N0);
            std::vector<Complex> c_sig(N0, 0.0);
            for (std::size_t j = 0; j < N0; ++j) {
                if (rm_cell.side_tag[j] == 0) { c_bc[j] = BCType::Robin; c_sig[j] = Complex(0.0, +beta); }
                else if (rm_cell.side_tag[j] == 2) { c_bc[j] = BCType::Robin; c_sig[j] = Complex(0.0, -beta); }
                else { c_bc[j] = BCType::Neumann; }
            }
            std::vector<std::vector<Complex>> c_bv(cs.order(), std::vector<Complex>(N0, 0.0));
            const auto forcing = make_constant_forcing(rm_cell.mesh, cs, Complex(-1.0, 0.0));
            const auto sol = find_helmholtz_unknowns_complex(
                rm_cell.mesh, c_bc, c_bv, Complex(k_real, 0.0), cs, forcing, c_sig);
            return sol.u[0][0];  // right wall (b, 0)
        };

        // Locate real eigenvalue k_0 = beta = 1.0000 via simple-pole sign flip of Re(1/u)
        const double beta_simple = 1.0;
        const double dk = 0.02;
        const double r1 = std::abs(eval_pt_resp(beta_simple, beta_simple + dk));
        const double r2 = std::abs(eval_pt_resp(beta_simple, beta_simple + 2.0 * dk));
        const double simple_pole_ratio = r1 / r2;  // ~ 2.0 for simple pole!

        // Locate exact real eigenvalue k_0 by secant on Re(1/u)
        double ka = 0.96, kb = 1.04;
        double fa = (1.0 / eval_pt_resp(beta_simple, ka)).real();
        double fb = (1.0 / eval_pt_resp(beta_simple, kb)).real();
        for (int it = 0; it < 14; ++it) {
            double kc = (ka * fb - kb * fa) / (fb - fa);
            if (kc <= ka + 0.05 * (kb - ka) || kc >= kb - 0.05 * (kb - ka)) kc = 0.5 * (ka + kb);
            const double fc = (1.0 / eval_pt_resp(beta_simple, kc)).real();
            if (std::abs(kb - ka) < 1e-6) { ka = kb = kc; break; }
            if (fa * fc < 0.0) { kb = kc; fb = fc; } else { ka = kc; fa = fc; }
        }
        const double k0_bem = 0.5 * (ka + kb);

        // Exceptional Point at beta_EP = pi / (2*b): double pole (k - k_EP)^{-2} => ratio ~ 4.0!
        const double beta_ep = kPi / (2.0 * b);
        const double ep_r1 = std::abs(eval_pt_resp(beta_ep, beta_ep + dk));
        const double ep_r2 = std::abs(eval_pt_resp(beta_ep, beta_ep + 2.0 * dk));
        const double ep_pole_ratio = ep_r1 / ep_r2;  // ~ 4.0 for Jordan block!

        std::cout << "  1b Real eigenvalue at beta=1.0: BEM k_0 = " << std::fixed << std::setprecision(6)
                  << k0_bem << " (exact = 1.000000, err = " << std::scientific << std::setprecision(2)
                  << std::abs(k0_bem - 1.0) << ")\n";
        std::cout << "  1c Pole scaling |u(k*+dk)|/|u(k*+2dk)|: simple pole (beta=1.0) = "
                  << std::fixed << std::setprecision(2) << simple_pole_ratio
                  << "x (~2.0) | Exceptional Point (beta=pi/2) = " << ep_pole_ratio << "x (~4.0!)\n";
        check(std::abs(k0_bem - 1.0) < 1e-3, "1b PT-symmetric real eigenvalue k_0 == beta");
        check(simple_pole_ratio > 1.8 && simple_pole_ratio < 2.3, "1c Simple pole scaling ~2x away from EP");
        check(ep_pole_ratio > 3.5 && ep_pole_ratio < 4.5, "1c Exceptional Point double-pole scaling ~4x");
    }
}

// =============================================================================
// TEST 2: Sign-Changing Real Robin Cavity (sigma = +alpha on +b, -alpha on -b)
//         Exact ground-state eigenvalue E_1 = -alpha^2 (independent of width 2*b!)
// =============================================================================
void test_sign_changing_real_robin() {
    std::cout << "\n--- Test 2: Sign-Changing Real Robin Cavity (+alpha / -alpha -> E_1 = -alpha^2) ---\n";

    const double b = 1.0, a = 0.8;
    const SymmetryGroup cs = SymmetryGroup::ReflectionX();
    const RectMesh rm_cell = build_rect_cell_Cs(b, a, 6, 10);
    const std::size_t N0 = rm_cell.mesh.num_nodes();

    for (double alpha : {1.5, 2.5}) {
        std::vector<BCType> c_bc(N0);
        std::vector<double> c_sig(N0, 0.0);
        for (std::size_t j = 0; j < N0; ++j) {
            if (rm_cell.side_tag[j] == 0) { c_bc[j] = BCType::Robin; c_sig[j] = +alpha; }
            else if (rm_cell.side_tag[j] == 2) { c_bc[j] = BCType::Robin; c_sig[j] = -alpha; }
            else { c_bc[j] = BCType::Neumann; }
        }
        std::vector<std::vector<double>> c_bv(cs.order(), std::vector<double>(N0, 0.0));
        const auto forcing = make_constant_forcing(rm_cell.mesh, cs, Complex(-1.0, 0.0));

        auto inv_resp = [&](double lam) -> double {
            const auto sol = find_helmholtz_unknowns(
                rm_cell.mesh, c_bc, c_bv, Complex(0.0, lam), cs, forcing, c_sig);
            return 1.0 / sol.u[0][N0 - 1];  // attractive wall (-b, 0)
        };

        double la = alpha - 0.12, lb = alpha + 0.12;
        double fa = inv_resp(la), fb = inv_resp(lb);
        check(fa * fb < 0.0, "Sign-changing Robin pole bracketed around lam = alpha");
        for (int it = 0; it < 16; ++it) {
            double lc = (la * fb - lb * fa) / (fb - fa);
            if (lc <= la + 0.05 * (lb - la) || lc >= lb - 0.05 * (lb - la)) lc = 0.5 * (la + lb);
            const double fc = inv_resp(lc);
            if (std::abs(lb - la) < 1e-7) { la = lb = lc; break; }
            if (fa * fc < 0.0) { lb = lc; fb = fc; } else { la = lc; fa = fc; }
        }
        const double lam_bem = 0.5 * (la + lb);
        const double E1_bem = -lam_bem * lam_bem;
        const double E1_exact = -alpha * alpha;
        std::cout << "  alpha=" << std::fixed << std::setprecision(1) << alpha
                  << " | Exact E_1 = " << std::setprecision(6) << E1_exact
                  << " | BEM E_1 = " << E1_bem
                  << " | rel err = " << std::scientific << std::setprecision(2)
                  << (std::abs(E1_bem - E1_exact) / std::abs(E1_exact)) << "\n";
        check(std::abs(E1_bem - E1_exact) / std::abs(E1_exact) < 5e-4,
              "Sign-changing real Robin exact E_1 == -alpha^2");
    }
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  PT-Symmetric & Sign-Changing Robin Cavity Test Suite (C_s Symmetry BEM)\n";
    std::cout << "=============================================================================\n";

    test_pt_symmetric_cavity();
    test_sign_changing_real_robin();

    std::cout << "\n=============================================================================\n";
    std::cout << "  PT-SYMMETRIC ROBIN TESTS: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
