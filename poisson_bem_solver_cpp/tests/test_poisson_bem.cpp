/**
 * @file test_poisson_bem.cpp
 * @brief Comprehensive verification suite for the 2D Laplace & Poisson BEM solver:
 *   1. Biharmonic kernels (K_V, K_W), singular integrals, and Lobry-Broche symmetrized kernels
 *   2. Exact Harmonic-Forcing Poisson BEM (constant & non-symmetric harmonic polynomials,
 *      Linear O(h^2) & Quadratic O(h^4) convergence, Gamma-contour R=1 invariance)
 *   3. Exact Symmetry-Equivalence for Harmonic Poisson (Cs, C4, D3 Table 3 Real,
 *      D3 Table 2 Complex, Mixed BCs, Complex-Valued Forcing)
 *   4. General Non-Harmonic Forcing Poisson BEM via Augmented Quartic TPS RBF (MPS/DRM):
 *      - Polynomial non-harmonic forcing (exact RBF reproduction!)
 *      - Transcendental non-harmonic forcing (Dirichlet & Mixed BCs, Full C1 == D3 symmetry!)
 */

#include "bem/forcing.hpp"
#include "bem/geometry.hpp"
#include "bem/kernels.hpp"
#include "bem/quadrature.hpp"
#include "bem/solver.hpp"
#include "bem/symmetry.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace bem;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

static void check_near(double a, double b, double tol, const std::string& msg) {
    const double diff = std::abs(a - b);
    if (diff <= tol) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << " | got=" << std::setprecision(15) << a
                  << " expected=" << b << " diff=" << diff << " tol=" << tol << "\n";
    }
}

static Vec2 star_point(double theta, int k, double amp) {
    const double r = 1.0 + amp * std::cos(k * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

static Vec2 star_normal(double theta, int k, double amp) {
    const double r = 1.0 + amp * std::cos(k * theta);
    const double dr = -amp * k * std::sin(k * theta);
    const double dx = dr * std::cos(theta) - r * std::sin(theta);
    const double dy = dr * std::sin(theta) + r * std::cos(theta);
    const double len = std::hypot(dx, dy);
    return {dy / len, -dx / len};
}

// =============================================================================
// TEST 1: Biharmonic Kernels (K_V, K_W), Singular Integrals & Symmetrized Kernels
// =============================================================================
static void test_biharmonic_kernels() {
    std::cout << "Running Test 1: Biharmonic Kernels & Singular Integrals...\n";

    const double L = 1.8;
    const double R0 = 3.5;
    const ElementGeometry lin = ElementGeometry::make_linear({0.0, 0.0}, {L, 0.0});
    const ElementGeometry quad =
        ElementGeometry::make_quadratic({0.0, 0.0}, {0.5 * L, 0.0}, {L, 0.0});

    // Exact integral int_0^L (s^2 / 8*pi) * (1 - ln(s/R0)) ds = L^3/(24*pi)*(4/3 - ln(L/R0))
    const double exact_v_end = (L * L * L / (24.0 * kPi)) * (4.0 / 3.0 - std::log(L / R0));
    const double v_lin_sum = findV_lin_singular(lin, LocalNode::Start, LocalNode::Start, R0) +
                             findV_lin_singular(lin, LocalNode::End, LocalNode::Start, R0);
    check_near(v_lin_sum, exact_v_end, 1e-15, "Linear singular V self + adjacent sum");

    const double v_quad_end = findV_quad_singular(quad, LocalNode::Start, LocalNode::Start, 20, R0) +
                              findV_quad_singular(quad, LocalNode::Mid, LocalNode::Start, 20, R0) +
                              findV_quad_singular(quad, LocalNode::End, LocalNode::Start, 20, R0);
    check_near(v_quad_end, exact_v_end, 1e-14, "Quadratic singular V partition sum at t0=-1");

    // At t0 = 0 (midpoint L/2): 2 * int_0^{L/2} (s^2/8pi)*(1 - ln(s/R0)) ds
    const double halfL = 0.5 * L;
    const double exact_v_mid =
        2.0 * (halfL * halfL * halfL / (24.0 * kPi)) * (4.0 / 3.0 - std::log(halfL / R0));
    const double v_quad_mid = findV_quad_singular(quad, LocalNode::Start, LocalNode::Mid, 20, R0) +
                              findV_quad_singular(quad, LocalNode::Mid, LocalNode::Mid, 20, R0) +
                              findV_quad_singular(quad, LocalNode::End, LocalNode::Mid, 20, R0);
    check_near(v_quad_mid, exact_v_mid, 1e-14, "Quadratic singular V partition sum at t0=0");

    // Curved quadratic singular W integral verified against fine split regular quadrature
    const double dth = kPi / 8.0;
    const ElementGeometry arc = ElementGeometry::make_quadratic(
        {2.0, 0.0},
        {2.0 * std::cos(0.5 * dth), 2.0 * std::sin(0.5 * dth)},
        {2.0 * std::cos(dth), 2.0 * std::sin(dth)});
    const double w_sing = findW_quad_singular(arc, LocalNode::Mid, LocalNode::Mid, 1.0, 20, R0);
    // Reference: split [-1, 0] and [0, 1] with 32-pt GL (since t^2 ln|t| is C^1 smooth)
    const GaussRule& gl32 = gauss_legendre(32);
    double w_ref = 0.0;
    for (int side = 0; side < 2; ++side) {
        const double a = (side == 0) ? -1.0 : 0.0;
        const double b = (side == 0) ? 0.0 : 1.0;
        for (std::size_t i = 0; i < gl32.nodes.size(); ++i) {
            const double t = 0.5 * (a + b) + 0.5 * (b - a) * gl32.nodes[i];
            const Vec2 r = find_R(ElementType::Quadratic, arc.p2, arc, t);
            const Vec2 n = find_N(ElementType::Quadratic, arc, t, 1.0);
            w_ref += 0.5 * (b - a) * gl32.weights[i] *
                     shape_fun(ElementType::Quadratic, LocalNode::Mid, t) *
                     kernel_W(r, n, R0) * abs_J(ElementType::Quadratic, arc, t);
        }
    }
    check_near(w_sing, w_ref, 1e-12, "Curved quadratic singular W matches split quadrature");

    // Verify Lobry & Broche Eq. (9) identity for symmetrized_kernel_V / W
    const SymmetryGroup d3c = SymmetryGroup::Dihedral3Complex();
    const Irrep& E = d3c.irreps[2];
    const Vec2 xi{0.7, 0.2}, x{0.4, 0.5}, nx{0.6, 0.8};
    for (int l = 0; l < 2; ++l) {
        for (int m = 0; m < 2; ++m) {
            const Complex wV = symmetrized_kernel_V(xi, x, d3c, E, l, m, R0);
            const Complex wW = symmetrized_kernel_W(xi, x, nx, d3c, E, l, m, R0);
            Complex refV(0.0, 0.0), refW(0.0, 0.0);
            for (std::size_t s = 0; s < 6; ++s) {
                const Vec2 sx = d3c.ops[s].apply(x);
                const Vec2 sn = d3c.ops[s].apply(nx);
                refV += std::conj(E.at(s, m, l)) * kernel_V(sx - xi, R0);
                refW += std::conj(E.at(s, m, l)) * kernel_W(sx - xi, sn, R0);
            }
            check(std::abs(3.0 * std::conj(wV) - refV) < 1e-13, "Symmetrized K_V Eq.(9) identity");
            check(std::abs(3.0 * std::conj(wW) - refW) < 1e-13, "Symmetrized K_W Eq.(9) identity");
        }
    }
}

// =============================================================================
// TEST 2: Exact Harmonic-Forcing Poisson Convergence (Constant + Harmonic Poly)
// =============================================================================
static void test_harmonic_poisson_convergence() {
    std::cout << "Running Test 2: Exact Harmonic-Forcing Poisson Convergence...\n";

    // Exact solution on unit circle R = 1 (also verifying Gamma-contour R_0 invariance for Poisson!):
    //   u(x,y) = -1.0*(x^2 + y^2) + 0.5*x^3 - 0.25*y^3 + 1.5 + 0.8*x - 0.6*y
    //   f(x,y) = nabla^2 u = -4.0 + 3.0*x - 1.5*y  (harmonic: nabla^2 f = 0!)
    auto exact_u = [](const Vec2& p) {
        return -(p.x * p.x + p.y * p.y) + 0.5 * p.x * p.x * p.x - 0.25 * p.y * p.y * p.y
             + 1.5 + 0.8 * p.x - 0.6 * p.y;
    };
    auto exact_grad_u = [](const Vec2& p) -> Vec2 {
        return {-2.0 * p.x + 1.5 * p.x * p.x + 0.8,
                -2.0 * p.y - 0.75 * p.y * p.y - 0.6};
    };
    auto f_func = [](const Vec2& p) { return Complex(-4.0 + 3.0 * p.x - 1.5 * p.y, 0.0); };
    auto grad_f = [](const Vec2&) -> std::pair<Complex, Complex> {
        return {Complex(3.0, 0.0), Complex(-1.5, 0.0)};
    };

    auto solve_circle = [&](ElementType met, std::size_t Ne, double& out_q_err) {
        const std::size_t N = (met == ElementType::Linear) ? Ne : 2 * Ne;
        std::vector<Vec2> pts(N);
        std::vector<BCType> bc(N, BCType::Dirichlet);
        std::vector<double> bv(N);
        for (std::size_t i = 0; i < N; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / N;
            pts[i] = {std::cos(th), std::sin(th)};
            bv[i] = exact_u(pts[i]);
        }
        const BoundaryMesh mesh = (met == ElementType::Linear)
                                      ? build_mesh_linear(pts)
                                      : build_mesh_quadratic(pts);
        const HarmonicForcingData forcing =
            make_harmonic_forcing(mesh, SymmetryGroup::None(), f_func, grad_f);
        const BoundarySolution sol = find_BEM_unknowns(mesh, bc, bv, forcing);

        out_q_err = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double q_ex = exact_grad_u(pts[i]).dot(pts[i]);  // on unit circle n == p
            out_q_err = std::max(out_q_err, std::abs(sol.q[0][i] - q_ex));
        }

        const Vec2 probe{0.35, -0.25};
        return std::abs(find_BEM_domain(mesh, sol, probe, SymmetryGroup::None(), forcing) -
                        exact_u(probe));
    };

    double lq1 = 0.0, lq2 = 0.0;
    const double lu1 = solve_circle(ElementType::Linear, 24, lq1);
    const double lu2 = solve_circle(ElementType::Linear, 48, lq2);
    const double l_ord = std::log2(lu1 / lu2);
    std::cout << "  Poisson Linear    Ne=24->48: u_err=" << std::scientific << std::setprecision(2)
              << lu2 << " (u_ord=" << std::fixed << l_ord << ")\n";
    check(l_ord > 1.85, "Harmonic Poisson Linear achieves ~O(h^2) convergence");

    double qq1 = 0.0, qq2 = 0.0;
    const double qu1 = solve_circle(ElementType::Quadratic, 24, qq1);
    const double qu2 = solve_circle(ElementType::Quadratic, 48, qq2);
    const double q_u_ord = std::log2(qu1 / qu2);
    const double q_q_ord = std::log2(qq1 / qq2);
    std::cout << "  Poisson Quadratic Ne=24->48: u_err=" << std::scientific << std::setprecision(2)
              << qu2 << " q_err=" << qq2 << " (u_ord=" << std::fixed << q_u_ord
              << ", q_ord=" << q_q_ord << ")\n";
    check(q_u_ord > 3.7, "Harmonic Poisson Quadratic achieves ~O(h^4) interior convergence");
    check(q_q_ord > 3.5, "Harmonic Poisson Quadratic achieves ~O(h^4) flux convergence");
    check(qu2 < 1e-6, "Harmonic Poisson Quadratic achieves <1e-6 error at Ne=48");
}

// =============================================================================
// TEST 3: Exact Symmetry Equivalence for Harmonic Poisson (Lobry & Broche Eq. 9)
//         Tests Cs, C4, D3 (Table 3 Real), D3 (Table 2 Complex), Mixed BC & Complex f!
// =============================================================================
static void test_harmonic_poisson_symmetry() {
    std::cout << "Running Test 3: Symmetry Equivalence for Harmonic Poisson (Eq. 9)...\n";

    // Complex non-symmetric harmonic source:
    //   f(x,y) = (2 - i) + (3 + 2i)*x + (-1.5 + i)*y + (0.8 - 0.4i)*(x^2 - y^2) + 1.2*x*y
    auto exact_u = [](const Vec2& p) -> Complex {
        const double x = p.x, y = p.y;
        const Complex c0(2.0, -1.0), cx(3.0, 2.0), cy(-1.5, 1.0), c2(0.8, -0.4), cxy(1.2, 0.0);
        return Complex(1.0 + x - 1.5 * y, 0.5 - 0.8 * x + 0.4 * y)
             + c0 * (0.25 * (x * x + y * y))
             + cx * (x * x * x / 6.0)
             + cy * (y * y * y / 6.0)
             + c2 * ((x * x * x * x - y * y * y * y) / 12.0)
             + cxy * ((x * x * x * y + x * y * y * y) / 12.0);
    };
    auto exact_grad_u = [](const Vec2& p) -> std::pair<Complex, Complex> {
        const double x = p.x, y = p.y;
        const Complex c0(2.0, -1.0), cx(3.0, 2.0), cy(-1.5, 1.0), c2(0.8, -0.4), cxy(1.2, 0.0);
        const Complex ux = Complex(1.0, -0.8) + c0 * (0.5 * x) + cx * (0.5 * x * x)
                         + c2 * (x * x * x / 3.0) + cxy * ((3.0 * x * x * y + y * y * y) / 12.0);
        const Complex uy = Complex(-1.5, 0.4) + c0 * (0.5 * y) + cy * (0.5 * y * y)
                         - c2 * (y * y * y / 3.0) + cxy * ((x * x * x + 3.0 * x * y * y) / 12.0);
        return {ux, uy};
    };
    auto f_func = [](const Vec2& p) -> Complex {
        const double x = p.x, y = p.y;
        return Complex(2.0, -1.0) + Complex(3.0, 2.0) * x + Complex(-1.5, 1.0) * y
             + Complex(0.8, -0.4) * (x * x - y * y) + Complex(1.2, 0.0) * (x * y);
    };
    auto grad_f = [](const Vec2& p) -> std::pair<Complex, Complex> {
        const double x = p.x, y = p.y;
        return {Complex(3.0, 2.0) + Complex(1.6, -0.8) * x + Complex(1.2, 0.0) * y,
                Complex(-1.5, 1.0) - Complex(1.6, -0.8) * y + Complex(1.2, 0.0) * x};
    };

    auto run_case = [&](const std::string& label, const SymmetryGroup& grp,
                        ElementType met, int k_lobes, double amp,
                        std::size_t Ne_sector, bool mixed_bc) {
        const std::size_t npe = (met == ElementType::Linear) ? 1 : 2;
        const std::size_t n_cell = grp.is_cyclic_only ? (npe * Ne_sector) : (npe * Ne_sector + 1);
        std::vector<Vec2> cell_pts(n_cell);
        for (std::size_t i = 0; i < n_cell; ++i) {
            const double frac = grp.is_cyclic_only
                                    ? static_cast<double>(i) / n_cell
                                    : static_cast<double>(i) / (n_cell - 1);
            cell_pts[i] = star_point(grp.cell_angle * frac, k_lobes, amp);
        }
        const BoundaryMesh cell_mesh = (met == ElementType::Linear)
                                           ? build_mesh_linear(cell_pts, grp)
                                           : build_mesh_quadratic(cell_pts, grp);
        std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);
        if (mixed_bc) {
            for (std::size_t j = 1; j + 1 < n_cell; ++j) {
                if (j >= n_cell / 2) cell_bc[j] = BCType::Neumann;
            }
        }

        auto exact_n = [&](const Vec2& p) {
            double th = std::atan2(p.y, p.x);
            if (th < 0.0) th += kTwoPi;
            return star_normal(th, k_lobes, amp);
        };

        std::vector<std::vector<Complex>> cell_bv(grp.order(), std::vector<Complex>(n_cell));
        HarmonicForcingData cell_forcing;
        cell_forcing.f.assign(grp.order(), std::vector<Complex>(n_cell));
        cell_forcing.dfdn.assign(grp.order(), std::vector<Complex>(n_cell));

        for (std::size_t g = 0; g < grp.order(); ++g) {
            for (std::size_t j = 0; j < n_cell; ++j) {
                const Vec2 pt = grp.ops[g].apply(cell_mesh.nodes[j]);
                const Vec2 n = exact_n(pt);
                if (cell_bc[j] == BCType::Dirichlet) {
                    cell_bv[g][j] = exact_u(pt);
                } else {
                    const auto [ux, uy] = exact_grad_u(pt);
                    cell_bv[g][j] = ux * n.x + uy * n.y;
                }
                cell_forcing.f[g][j] = f_func(pt);
                const auto [fx, fy] = grad_f(pt);
                cell_forcing.dfdn[g][j] = fx * n.x + fy * n.y;
            }
        }

        const ComplexBoundarySolution sol_sym =
            find_BEM_unknowns_complex(cell_mesh, cell_bc, cell_bv, grp, cell_forcing);

        // Equivalent Full C1 mesh
        const std::size_t n_full = npe * grp.order() * Ne_sector;
        std::vector<Vec2> full_pts(n_full);
        std::vector<BCType> full_bc(n_full);
        std::vector<std::vector<Complex>> full_bv(1, std::vector<Complex>(n_full));
        HarmonicForcingData full_forcing;
        full_forcing.f.assign(1, std::vector<Complex>(n_full));
        full_forcing.dfdn.assign(1, std::vector<Complex>(n_full));

        for (std::size_t i = 0; i < n_full; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / n_full;
            full_pts[i] = star_point(th, k_lobes, amp);
            const CellMapping cm = grp.map_to_fundamental_cell(full_pts[i]);
            std::size_t best_j = 0;
            double best_d = 1e99;
            for (std::size_t j = 0; j < n_cell; ++j) {
                const double d = (cell_mesh.nodes[j] - cm.x0).norm();
                if (d < best_d) { best_d = d; best_j = j; }
            }
            full_bc[i] = cell_bc[best_j];
            const Vec2 n = exact_n(full_pts[i]);
            if (full_bc[i] == BCType::Dirichlet) {
                full_bv[0][i] = exact_u(full_pts[i]);
            } else {
                const auto [ux, uy] = exact_grad_u(full_pts[i]);
                full_bv[0][i] = ux * n.x + uy * n.y;
            }
            full_forcing.f[0][i] = f_func(full_pts[i]);
            const auto [fx, fy] = grad_f(full_pts[i]);
            full_forcing.dfdn[0][i] = fx * n.x + fy * n.y;
        }

        const BoundaryMesh full_mesh = (met == ElementType::Linear)
                                           ? build_mesh_linear(full_pts)
                                           : build_mesh_quadratic(full_pts);
        const ComplexBoundarySolution sol_full =
            find_BEM_unknowns_complex(full_mesh, full_bc, full_bv, SymmetryGroup::None(), full_forcing);

        double max_dom_diff = 0.0, max_dom_err = 0.0;
        for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.4, 0.15}, {-0.3, 0.45}, {-0.4, -0.3}, {0.35, -0.4}}) {
            const Complex vs = find_BEM_domain_complex(cell_mesh, sol_sym, pt, grp, cell_forcing);
            const Complex vf = find_BEM_domain_complex(full_mesh, sol_full, pt, SymmetryGroup::None(), full_forcing);
            max_dom_diff = std::max(max_dom_diff, std::abs(vs - vf));
            max_dom_err = std::max(max_dom_err, std::abs(vs - exact_u(pt)));
        }

        std::cout << "  " << std::left << std::setw(36) << label
                  << " | |sym-full|=" << std::scientific << std::setprecision(2) << max_dom_diff
                  << " |sym-exact|=" << max_dom_err << "\n";
        check(max_dom_diff < 1e-11, label + ": matches Full C1 to machine precision");
        check(max_dom_err < (met == ElementType::Quadratic ? 1e-3 : 3e-2),
              label + ": matches exact analytical complex Poisson solution");
    };

    run_case("Cs Complex Poisson (Quad, Mixed)", SymmetryGroup::ReflectionX(), ElementType::Quadratic, 2, 0.12, 8, true);
    run_case("C4 Complex Poisson (Quad, Dir)",   SymmetryGroup::Cyclic(4), ElementType::Quadratic, 4, 0.10, 6, false);
    run_case("D3 Table-3 Poisson (Lin, Dir)",    SymmetryGroup::Dihedral(3), ElementType::Linear, 3, 0.15, 6, false);
    run_case("D3 Table-3 Poisson (Quad, Mixed)", SymmetryGroup::Dihedral(3), ElementType::Quadratic, 3, 0.15, 5, true);
    run_case("D3 Table-2 Poisson (Quad, Mixed)", SymmetryGroup::Dihedral3Complex(), ElementType::Quadratic, 3, 0.15, 5, true);
}

// =============================================================================
// TEST 4: General Non-Harmonic Forcing Poisson BEM (MPS / Augmented Quartic TPS)
// =============================================================================
static void test_general_nonharmonic_poisson() {
    std::cout << "Running Test 4: General Non-Harmonic Poisson (MPS / Quartic TPS RBF)...\n";

    // 4a. Non-harmonic polynomial forcing f(x,y) = 2*(x^2 + y^2)  [nabla^2 f = 8 != 0!]
    //     Exact u(x,y) = (1/16)*(x^2+y^2)^2 + 0.5*x^2*y^2 + 1.2*x - 0.8*y
    //     Check: nabla^2[(x^2+y^2)^2 / 16] = x^2 + y^2; nabla^2[0.5*x^2*y^2] = x^2 + y^2 -> sum = 2(x^2+y^2)!
    {
        auto u_ex = [](const Vec2& p) {
            const double r2 = p.norm2();
            return (r2 * r2) / 16.0 + 0.5 * p.x * p.x * p.y * p.y + 1.2 * p.x - 0.8 * p.y;
        };
        auto f_fn = [](const Vec2& p) { return 2.0 * p.norm2(); };

        const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);
        const std::size_t Ne_sec = 6, n_cell = 2 * Ne_sec + 1;
        std::vector<Vec2> cell_pts(n_cell);
        for (std::size_t i = 0; i < n_cell; ++i) {
            cell_pts[i] = star_point(d3.cell_angle * static_cast<double>(i) / (n_cell - 1), 3, 0.12);
        }
        const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d3);
        const std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);
        std::vector<std::vector<double>> cell_bv(d3.order(), std::vector<double>(n_cell));
        for (std::size_t g = 0; g < d3.order(); ++g) {
            for (std::size_t k = 0; k < n_cell; ++k) {
                cell_bv[g][k] = u_ex(d3.ops[g].apply(cell_mesh.nodes[k]));
            }
        }

        const PoissonSolution sol = solve_poisson_general(cell_mesh, cell_bc, cell_bv, f_fn, d3);

        double max_err = 0.0;
        for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.4, 0.2}, {-0.3, 0.45}, {-0.4, -0.3}, {0.35, -0.45}}) {
            max_err = std::max(max_err, std::abs(find_poisson_domain(cell_mesh, sol, pt, d3) - u_ex(pt)));
        }
        std::cout << "  Non-harmonic polynomial f=2(x^2+y^2) [D3 Quad] max interior err: "
                  << std::scientific << std::setprecision(2) << max_err << "\n";
        check(max_err < 5e-6, "General Poisson MPS reproduces quadratic non-harmonic forcing to <5e-6");
    }

    // 4b. Non-harmonic, non-symmetric transcendental forcing with D3 vs Full C1 & Mixed BC!
    //     u(x,y) = sin(1.2x + 0.4)*cos(0.9y - 0.3) + 0.5*exp(0.5x)*cos(0.5y)
    //     f(x,y) = -2.25*sin(1.2x + 0.4)*cos(0.9y - 0.3)
    {
        auto u_ex = [](const Vec2& p) {
            return std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3)
                 + 0.5 * std::exp(0.5 * p.x) * std::cos(0.5 * p.y);
        };
        auto grad_u_ex = [](const Vec2& p) -> Vec2 {
            return {1.2 * std::cos(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3)
                        + 0.25 * std::exp(0.5 * p.x) * std::cos(0.5 * p.y),
                    -0.9 * std::sin(1.2 * p.x + 0.4) * std::sin(0.9 * p.y - 0.3)
                        - 0.25 * std::exp(0.5 * p.x) * std::sin(0.5 * p.y)};
        };
        auto f_fn = [](const Vec2& p) {
            return -2.25 * std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3);
        };

        const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);
        const std::size_t Ne_sec = 6, n_cell = 2 * Ne_sec + 1;
        std::vector<Vec2> cell_pts(n_cell);
        std::vector<BCType> cell_bc(n_cell, BCType::Dirichlet);
        for (std::size_t i = 0; i < n_cell; ++i) {
            cell_pts[i] = star_point(d3.cell_angle * static_cast<double>(i) / (n_cell - 1), 3, 0.12);
            if (i >= n_cell / 2 && i + 1 < n_cell) cell_bc[i] = BCType::Neumann;  // Mixed BC!
        }
        const BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d3);
        const std::vector<Vec2> normals = compute_nodal_outward_normals(cell_mesh, d3);
        std::vector<std::vector<double>> cell_bv(d3.order(), std::vector<double>(n_cell));
        for (std::size_t g = 0; g < d3.order(); ++g) {
            for (std::size_t k = 0; k < n_cell; ++k) {
                const Vec2 pt = d3.ops[g].apply(cell_mesh.nodes[k]);
                if (cell_bc[k] == BCType::Dirichlet) {
                    cell_bv[g][k] = u_ex(pt);
                } else {
                    const Vec2 n = d3.ops[g].apply(normals[k]);
                    cell_bv[g][k] = grad_u_ex(pt).dot(n);
                }
            }
        }

        // Generate shared interior RBF centers so Full C1 and D3 fit the EXACT same u_p
        const std::vector<Vec2> interior_pts = generate_interior_points(cell_mesh, d3, 5);
        const PoissonSolution sol_d3 =
            solve_poisson_general(cell_mesh, cell_bc, cell_bv, f_fn, d3, interior_pts);

        // Equivalent Full C1 solve with same mesh & interior centers
        const std::size_t n_full = 2 * 6 * Ne_sec;
        std::vector<Vec2> full_pts(n_full);
        std::vector<BCType> full_bc(n_full);
        for (std::size_t i = 0; i < n_full; ++i) {
            full_pts[i] = star_point(kTwoPi * static_cast<double>(i) / n_full, 3, 0.12);
            const CellMapping cm = d3.map_to_fundamental_cell(full_pts[i]);
            std::size_t best_j = 0;
            double best_d = 1e99;
            for (std::size_t j = 0; j < n_cell; ++j) {
                const double d = (cell_mesh.nodes[j] - cm.x0).norm();
                if (d < best_d) { best_d = d; best_j = j; }
            }
            full_bc[i] = cell_bc[best_j];
        }
        const BoundaryMesh full_mesh = build_mesh_quadratic(full_pts);
        const std::vector<Vec2> full_normals = compute_nodal_outward_normals(full_mesh);
        std::vector<double> full_bv(n_full);
        for (std::size_t i = 0; i < n_full; ++i) {
            full_bv[i] = (full_bc[i] == BCType::Dirichlet)
                             ? u_ex(full_pts[i])
                             : grad_u_ex(full_pts[i]).dot(full_normals[i]);
        }
        const PoissonSolution sol_full =
            solve_poisson_general(full_mesh, full_bc, full_bv, f_fn, interior_pts);

        double max_err = 0.0, max_sym_diff = 0.0;
        for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.4, 0.2}, {-0.3, 0.45}, {-0.4, -0.3}, {0.35, -0.45}}) {
            const double vd = find_poisson_domain(cell_mesh, sol_d3, pt, d3);
            const double vf = find_poisson_domain(full_mesh, sol_full, pt);
            max_err = std::max(max_err, std::abs(vd - u_ex(pt)));
            max_sym_diff = std::max(max_sym_diff, std::abs(vd - vf));
        }

        std::cout << "  Transcendental non-harmonic f [D3 Quad, Mixed BC]: |D3-Full|="
                  << std::scientific << std::setprecision(2) << max_sym_diff
                  << " |D3-Exact|=" << max_err << "\n";
        check(max_sym_diff < 1e-10, "General transcendental Poisson: D3 matches Full C1 to machine precision");
        check(max_err < 2e-4, "General transcendental Poisson (Mixed BC): matches exact u to <2e-4");
    }

    // 4c. Direct unit verification of ParticularSolution::fit_symmetric vs ParticularSolution::fit
    //     across Cs, C4, D3 (Table 3 Real), D3 (Table 2 Complex), and D4 with complex non-symmetric f!
    {
        auto f_cplx = [](const Vec2& p) -> Complex {
            return Complex(std::sin(1.3 * p.x + 0.2) * std::cos(0.8 * p.y - 0.5) + 0.4 * p.x * p.x,
                           std::exp(0.4 * p.x - 0.3 * p.y) + 0.7 * p.x * p.y);
        };

        const std::vector<std::pair<SymmetryGroup, int>> rbf_groups = {
            {SymmetryGroup::ReflectionX(), 2},
            {SymmetryGroup::Cyclic(4), 4},
            {SymmetryGroup::Dihedral(3), 3},
            {SymmetryGroup::Dihedral3Complex(), 3},
            {SymmetryGroup::Dihedral(4), 4}
        };

        for (const auto& [grp, k_lobes] : rbf_groups) {
            const std::size_t Ne_sec = 4;
            const std::size_t n_cell = grp.is_cyclic_only ? Ne_sec : (Ne_sec + 1);
            std::vector<Vec2> cell_pts(n_cell);
            for (std::size_t i = 0; i < n_cell; ++i) {
                const double frac = grp.is_cyclic_only
                                        ? static_cast<double>(i) / n_cell
                                        : static_cast<double>(i) / (n_cell - 1);
                cell_pts[i] = star_point(grp.cell_angle * frac, k_lobes, 0.12);
            }
            const BoundaryMesh cell_mesh = build_mesh_linear(cell_pts, grp);
            std::vector<Vec2> cell_centers = cell_mesh.nodes;
            const std::vector<Vec2> cell_int = generate_cell_interior_points(cell_mesh, grp, 3);
            cell_centers.insert(cell_centers.end(), cell_int.begin(), cell_int.end());

            // Expand to full-domain cloud for reference non-symmetric fit()
            std::vector<Vec2> full_centers;
            for (std::size_t g = 0; g < grp.order(); ++g) {
                for (const Vec2& c : cell_centers) {
                    full_centers.push_back(grp.ops[g].apply(c));
                }
            }

            const ParticularSolution ps_sym =
                ParticularSolution::fit_symmetric(cell_centers, grp, f_cplx);
            const ParticularSolution ps_full = ParticularSolution::fit(full_centers, f_cplx);

            double max_u_diff = 0.0, max_f_diff = 0.0, max_poly_diff = 0.0;
            for (std::size_t r = 0; r < ps_sym.poly_coeff.size(); ++r) {
                max_poly_diff = std::max(max_poly_diff,
                                         std::abs(ps_sym.poly_coeff[r] - ps_full.poly_coeff[r]));
            }
            for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.35, 0.22}, {-0.41, 0.33}, {-0.28, -0.44}, {0.45, -0.19}}) {
                max_u_diff = std::max(max_u_diff, std::abs(ps_sym.eval_u(pt) - ps_full.eval_u(pt)));
                max_f_diff = std::max(max_f_diff, std::abs(ps_sym.eval_forcing(pt) - ps_full.eval_forcing(pt)));
            }
            std::cout << "  RBF fit_symmetric vs fit [" << std::left << std::setw(32) << grp.name
                      << "] |u_p diff|=" << std::scientific << std::setprecision(2) << max_u_diff
                      << " |poly diff|=" << max_poly_diff << "\n";
            check(max_u_diff < 1e-11, grp.name + ": fit_symmetric u_p matches full fit()");
            check(max_f_diff < 1e-11, grp.name + ": fit_symmetric forcing matches full fit()");
            check(max_poly_diff < 1e-11, grp.name + ": fit_symmetric poly coeffs match full fit()");
        }
    }
}

int main() {
    try {
        test_biharmonic_kernels();
        test_harmonic_poisson_convergence();
        test_harmonic_poisson_symmetry();
        test_general_nonharmonic_poisson();
    } catch (const std::exception& ex) {
        std::cerr << "[EXCEPTION] " << ex.what() << "\n";
        return 1;
    }

    std::cout << "\n========================================\n";
    std::cout << "Tests passed: " << g_passed << ", failed: " << g_failed << "\n";
    std::cout << "========================================\n";
    return (g_failed == 0) ? 0 : 1;
}
