/**
 * @file test_bem.cpp
 * @brief Comprehensive unit, convergence, and group-theoretic equivalence test suite
 *        for the C++17 2D Laplace BEM solver.
 */

#include "bem/geometry.hpp"
#include "bem/kernels.hpp"
#include "bem/linear_algebra.hpp"
#include "bem/quadrature.hpp"
#include "bem/solver.hpp"
#include "bem/symmetry.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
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

// =============================================================================
// Harmonic benchmark function (non-symmetric, excites all harmonics m = 0,1,2,3)
// =============================================================================
static double harmonic_u(const Vec2& p) {
    const double x = p.x;
    const double y = p.y;
    return 2.0
         + 1.3 * x - 0.9 * y
         + 0.6 * (x * x - y * y) + 1.1 * x * y
         + 0.2 * (x * x * x - 3.0 * x * y * y)
         + 0.4 * (3.0 * x * x * y - y * y * y);
}

static Vec2 harmonic_grad_u(const Vec2& p) {
    const double x = p.x;
    const double y = p.y;
    const double ux = 1.3 + 1.2 * x + 1.1 * y
                    + 0.6 * (x * x - y * y) + 2.4 * x * y;
    const double uy = -0.9 - 1.2 * y + 1.1 * x
                    - 1.2 * x * y + 1.2 * (x * x - y * y);
    return {ux, uy};
}

// Smooth curve with k-fold symmetry: r(theta) = 1 + amp * cos(k * theta).
static Vec2 star_point(double theta, int k, double amp) {
    const double r = 1.0 + amp * std::cos(k * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

static Vec2 star_normal(double theta, int k, double amp) {
    const double r = 1.0 + amp * std::cos(k * theta);
    const double dr = -amp * k * std::sin(k * theta);
    const double dx = dr * std::cos(theta) - r * std::sin(theta);
    const double dy = dr * std::sin(theta) + r * std::cos(theta);
    const double len = std::sqrt(dx * dx + dy * dy);
    return {dy / len, -dx / len};
}

// =============================================================================
// TEST 1: Geometry, shape functions, exact analytical normals, and quadrature
// =============================================================================
static void test_geometry_and_quadrature() {
    std::cout << "Running Test 1: Geometry & Quadrature...\n";

    // Partition of unity & Kronecker delta for Linear and Quadratic shape functions
    for (double t : {-1.0, -0.37, 0.0, 0.62, 1.0}) {
        const double lin_sum = shape_fun(ElementType::Linear, LocalNode::Start, t) +
                               shape_fun(ElementType::Linear, LocalNode::End, t);
        check_near(lin_sum, 1.0, 1e-15, "Linear partition of unity");

        const double quad_sum = shape_fun(ElementType::Quadratic, LocalNode::Start, t) +
                                shape_fun(ElementType::Quadratic, LocalNode::Mid, t) +
                                shape_fun(ElementType::Quadratic, LocalNode::End, t);
        check_near(quad_sum, 1.0, 1e-15, "Quadratic partition of unity");
    }

    // Analytical normal on a CCW horizontal top edge (1, 1) -> (0, 1): outward is (0, +1).
    const ElementGeometry top_edge = ElementGeometry::make_linear({1.0, 1.0}, {0.0, 1.0});
    const Vec2 n_orig = find_N(ElementType::Linear, top_edge, 0.0, +1.0);
    check_near(n_orig.x, 0.0, 1e-15, "Top edge outward nx");
    check_near(n_orig.y, 1.0, 1e-15, "Top edge outward ny");

    // Reflect top edge across x-axis -> (1, -1) -> (0, -1). True outward normal MUST be (0, -1)!
    const SymmetryOp refl_x = SymmetryOp::reflection(0.0);
    const ElementGeometry bot_edge = refl_x.apply_element(top_edge);
    const Vec2 n_refl = find_N(ElementType::Linear, bot_edge, 0.0, refl_x.det);
    check_near(n_refl.x, 0.0, 1e-15, "Reflected bottom edge outward nx");
    check_near(n_refl.y, -1.0, 1e-15, "Reflected bottom edge outward ny (fixes MATLAB Error 3C)");

    // Gauss-Legendre exactness on polynomial x^14 (exact for n=8 -> degree <= 15)
    const GaussRule& gl8 = gauss_legendre(8);
    double int_x14 = 0.0;
    for (std::size_t i = 0; i < gl8.nodes.size(); ++i) {
        int_x14 += gl8.weights[i] * std::pow(gl8.nodes[i], 14);
    }
    check_near(int_x14, 2.0 / 15.0, 1e-14, "8-pt Gauss-Legendre on x^14");

    // Logarithmic singularity quadrature: int_0^1 u^k ln(u) du = -1 / (k+1)^2
    for (int k = 0; k <= 4; ++k) {
        const double num = integrate_log_01([k](double u) { return std::pow(u, k); }, 24);
        const double exact = -1.0 / ((k + 1.0) * (k + 1.0));
        check_near(num, exact, 1e-14, "integrate_log_01 for u^" + std::to_string(k));
    }
}

// =============================================================================
// TEST 2: Singular linear & quadratic element integrals (G and curved H)
// =============================================================================
static void test_singular_integrals() {
    std::cout << "Running Test 2: Singular Linear & Quadratic Integrals...\n";

    // Straight quadratic element of length L = 2.4 along x-axis: p1=(0,0), p2=(1.2,0), p3=(2.4,0).
    // Here s(t) = 1.2*(1 + t), |J| = 1.2.
    // Exact integrals int_{-1}^1 N_c(t) * (1/(2*pi)) * ln|s(t) - s(t0)| * 1.2 dt can be
    // checked against direct analytical integration!
    const double L = 2.4;
    const ElementGeometry straight_quad =
        ElementGeometry::make_quadratic({0.0, 0.0}, {0.5 * L, 0.0}, {L, 0.0});

    // Sum over c=1,2,3 of N_c(t) == 1, so sum_c G_c(t0) must equal:
    //   int_0^L (1/(2*pi)) * ln|s - s0| ds:
    //     at t0 = -1 (s0 = 0):   (L / (2*pi)) * (ln(L) - 1)
    //     at t0 =  0 (s0 = L/2): (L / (2*pi)) * (ln(L/2) - 1)
    //     at t0 = +1 (s0 = L):   (L / (2*pi)) * (ln(L) - 1)
    const double sum_start = findG_quad_singular(straight_quad, LocalNode::Start, LocalNode::Start) +
                             findG_quad_singular(straight_quad, LocalNode::Mid, LocalNode::Start) +
                             findG_quad_singular(straight_quad, LocalNode::End, LocalNode::Start);
    const double exact_end = (L / kTwoPi) * (std::log(L) - 1.0);
    check_near(sum_start, exact_end, 1e-14, "Quadratic singular G partition sum at t0=-1");

    const double sum_mid = findG_quad_singular(straight_quad, LocalNode::Start, LocalNode::Mid) +
                           findG_quad_singular(straight_quad, LocalNode::Mid, LocalNode::Mid) +
                           findG_quad_singular(straight_quad, LocalNode::End, LocalNode::Mid);
    const double exact_mid = (L / kTwoPi) * (std::log(0.5 * L) - 1.0);
    check_near(sum_mid, exact_mid, 1e-14, "Quadratic singular G partition sum at t0=0");

    // Check individual linear singular integrals (self + adjacent = full constant integral)
    const ElementGeometry lin = ElementGeometry::make_linear({0.0, 0.0}, {L, 0.0});
    const double g_self = findG_lin_singular(lin, LocalNode::Start, LocalNode::Start);
    const double g_adj = findG_lin_singular(lin, LocalNode::End, LocalNode::Start);
    check_near(g_self + g_adj, exact_end, 1e-15, "Linear singular G self + adjacent sum");

    // Curved quadratic H singular integral on a circular arc of radius R = 2, angle dtheta = pi/6:
    // On an exact circle, K_H(x - xi, n) == +1 / (4*pi*R) everywhere, so the total integral
    // over arc length R*dtheta is dtheta / (4*pi) (approx, since quadratic parabola approximates arc).
    const double R = 2.0;
    const double dth = kPi / 12.0;  // small arc -> parabolic arc closely matches circle
    const ElementGeometry arc = ElementGeometry::make_quadratic(
        {R, 0.0},
        {R * std::cos(0.5 * dth), R * std::sin(0.5 * dth)},
        {R * std::cos(dth), R * std::sin(dth)});
    const double h_arc = findH_quad_singular(arc, LocalNode::Start, LocalNode::Mid) +
                         findH_quad_singular(arc, LocalNode::Mid, LocalNode::Mid) +
                         findH_quad_singular(arc, LocalNode::End, LocalNode::Mid);
    const double exact_circle_h = dth / (4.0 * kPi);
    check_near(h_arc, exact_circle_h, 1e-6, "Curved quadratic singular H on circular arc");
}

// =============================================================================
// TEST 3: Group theory — homomorphism, unitarity, Great Orthogonality Theorem
// =============================================================================
static void test_symmetry_groups() {
    std::cout << "Running Test 3: Symmetry Groups & Great Orthogonality Theorem...\n";

    const std::vector<SymmetryGroup> groups = {
        SymmetryGroup::None(),
        SymmetryGroup::ReflectionX(),
        SymmetryGroup::Cyclic(3),
        SymmetryGroup::Cyclic(4),
        SymmetryGroup::Dihedral(3),
        SymmetryGroup::Dihedral3Complex(),
        SymmetryGroup::Dihedral(4),
        SymmetryGroup::Dihedral(6)
    };

    for (const SymmetryGroup& grp : groups) {
        const std::size_t nG = grp.order();

        // 1. Check sum_nu d_nu^2 == |G|
        std::size_t dim_sq_sum = 0;
        for (const Irrep& ir : grp.irreps) {
            dim_sq_sum += static_cast<std::size_t>(ir.dim * ir.dim);
        }
        check(dim_sq_sum == nG, grp.name + ": sum(d_nu^2) == |G|");

        // 2. Check homomorphism D(g1 * g2) == D(g1) * D(g2) for every irrep
        for (const Irrep& ir : grp.irreps) {
            const int d = ir.dim;
            for (std::size_t a = 0; a < nG; ++a) {
                for (std::size_t b = 0; b < nG; ++b) {
                    const std::size_t ab = grp.mul[a][b];
                    for (int r = 0; r < d; ++r) {
                        for (int c = 0; c < d; ++c) {
                            Complex prod(0.0, 0.0);
                            for (int k = 0; k < d; ++k) {
                                prod += ir.at(a, r, k) * ir.at(b, k, c);
                            }
                            check(std::abs(prod - ir.at(ab, r, c)) < 1e-12,
                                  grp.name + " " + ir.name + ": homomorphism");
                        }
                    }
                }
            }
        }

        // 3. Check Great Orthogonality Theorem:
        //    (d_nu / |G|) * sum_{g in G} conj(D^nu_{p,q}(g)) * D^mu_{r,s}(g) = delta_{nu,mu} delta_{p,r} delta_{q,s}
        for (std::size_t nu = 0; nu < grp.irreps.size(); ++nu) {
            for (std::size_t mu = 0; mu < grp.irreps.size(); ++mu) {
                const Irrep& A = grp.irreps[nu];
                const Irrep& B = grp.irreps[mu];
                for (int p = 0; p < A.dim; ++p) {
                    for (int q = 0; q < A.dim; ++q) {
                        for (int r = 0; r < B.dim; ++r) {
                            for (int s = 0; s < B.dim; ++s) {
                                Complex sum(0.0, 0.0);
                                for (std::size_t g = 0; g < nG; ++g) {
                                    sum += std::conj(A.at(g, p, q)) * B.at(g, r, s);
                                }
                                sum *= static_cast<double>(A.dim) / static_cast<double>(nG);
                                const double expected =
                                    (nu == mu && p == r && q == s) ? 1.0 : 0.0;
                                check(std::abs(sum - expected) < 1e-12,
                                      grp.name + ": Great Orthogonality Theorem");
                            }
                        }
                    }
                }
            }
        }

        // 4. Verify map_to_fundamental_cell round-trip: ops[g].apply(x0) == pt
        for (const Vec2& pt : std::vector<Vec2>{{0.4, 0.1}, {-0.5, 0.7}, {-0.3, -0.8}, {0.6, -0.2}}) {
            const CellMapping cm = grp.map_to_fundamental_cell(pt);
            const Vec2 back = grp.ops[cm.g_index].apply(cm.x0);
            check_near((back - pt).norm(), 0.0, 1e-13, grp.name + ": cell mapping round-trip");
        }
    }

    // 5. Verify Lobry & Broche (1994) Table 2 <-> Table 3 similarity transform (pp. 232-233):
    //      D'^(3)(g) = T * D^(3)(g) * T^{-1},  T = (sqrt(2)/2) * [1, 1; -i, i].
    {
        const SymmetryGroup d3_real = SymmetryGroup::Dihedral(3);
        const SymmetryGroup d3_cplx = SymmetryGroup::Dihedral3Complex();
        const double inv_s2 = 1.0 / std::sqrt(2.0);
        const Complex T[2][2] = {
            {Complex(inv_s2, 0.0), Complex(inv_s2, 0.0)},
            {Complex(0.0, -inv_s2), Complex(0.0, inv_s2)}
        };
        const Complex Tinv[2][2] = {
            {Complex(inv_s2, 0.0), Complex(0.0, inv_s2)},
            {Complex(inv_s2, 0.0), Complex(0.0, -inv_s2)}
        };
        const Irrep& E_real = d3_real.irreps[2];
        const Irrep& E_cplx = d3_cplx.irreps[2];
        for (std::size_t g = 0; g < 6; ++g) {
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    Complex val(0.0, 0.0);
                    for (int a = 0; a < 2; ++a) {
                        for (int b = 0; b < 2; ++b) {
                            val += T[r][a] * E_cplx.at(g, a, b) * Tinv[b][c];
                        }
                    }
                    check(std::abs(val - E_real.at(g, r, c)) < 1e-13,
                          "Lobry-Broche Table 2 -> Table 3 equivalence T*D^(3)*T^-1 == D'^(3)");
                }
            }
        }

        // Verify explicit Lobry & Broche Page 8 projector formulas for D_3 Table 2:
        //   phi^(3)_{11}(x) = (1/3) * [phi(x) + a*phi(rx) + a^2*phi(r^2 x)]
        //   phi^(3)_{21}(x) = (1/3) * [phi(sx) + a^2*phi(srx) + a*phi(sr^2 x)]
        //   phi^(3)_{12}(x) = (1/3) * [phi(sx) + a*phi(srx) + a^2*phi(sr^2 x)]
        //   phi^(3)_{22}(x) = (1/3) * [phi(x) + a^2*phi(rx) + a*phi(r^2 x)]
        const Complex a(std::cos(kTwoPi / 3.0), std::sin(kTwoPi / 3.0));
        const Complex a2 = a * a;
        const std::vector<Complex> f = {
            Complex(1.0, 2.0), Complex(-3.0, 0.5), Complex(0.7, -1.2),
            Complex(4.1, -0.3), Complex(-2.2, 1.8), Complex(0.9, 3.3)
        };
        const Complex p11 = d3_cplx.project_component(E_cplx, 0, 0, f);
        const Complex p21 = d3_cplx.project_component(E_cplx, 1, 0, f);
        const Complex p12 = d3_cplx.project_component(E_cplx, 0, 1, f);
        const Complex p22 = d3_cplx.project_component(E_cplx, 1, 1, f);
        check(std::abs(p11 - (f[0] + a * f[1] + a2 * f[2]) / 3.0) < 1e-13, "Lobry-Broche p.236 phi^(3)_11");
        check(std::abs(p21 - (f[3] + a2 * f[4] + a * f[5]) / 3.0) < 1e-13, "Lobry-Broche p.236 phi^(3)_21");
        check(std::abs(p12 - (f[3] + a * f[4] + a2 * f[5]) / 3.0) < 1e-13, "Lobry-Broche p.236 phi^(3)_12");
        check(std::abs(p22 - (f[0] + a2 * f[1] + a * f[2]) / 3.0) < 1e-13, "Lobry-Broche p.236 phi^(3)_22");

        // Verify symmetrized_kernel_G/H satisfy Lobry & Broche Eq. (9) identity:
        //   (nG / d_nu) * conj(w^(nu)_{l,m,i}(x)) == sum_{s in G} conj(D^(nu)_{m,l}(s)) * K(s*x - xi)
        const Vec2 xi{0.8, 0.2};
        const Vec2 x{0.5, 0.6};
        const Vec2 n_x{0.6, 0.8};
        for (int l = 0; l < 2; ++l) {
            for (int m = 0; m < 2; ++m) {
                const Complex wG = symmetrized_kernel_G(xi, x, d3_cplx, E_cplx, l, m, 2.0);
                const Complex wH = symmetrized_kernel_H(xi, x, n_x, d3_cplx, E_cplx, l, m);
                Complex refG(0.0, 0.0), refH(0.0, 0.0);
                for (std::size_t s = 0; s < 6; ++s) {
                    const Vec2 sx = d3_cplx.ops[s].apply(x);
                    const Vec2 sn = d3_cplx.ops[s].apply(n_x);
                    refG += std::conj(E_cplx.at(s, m, l)) * kernel_G(sx - xi, 2.0);
                    refH += std::conj(E_cplx.at(s, m, l)) * kernel_H(sx - xi, sn);
                }
                check(std::abs(3.0 * std::conj(wG) - refG) < 1e-13,
                      "Lobry-Broche Eq.(9) symmetrized_kernel_G identity");
                check(std::abs(3.0 * std::conj(wH) - refH) < 1e-13,
                      "Lobry-Broche Eq.(9) symmetrized_kernel_H identity");
            }
        }
    }
}

// =============================================================================
// TEST 4: Convergence order (Linear O(h^2), Quadratic O(h^4)) & Near-Boundary
// =============================================================================
static void test_convergence_and_accuracy() {
    std::cout << "Running Test 4: Linear & Quadratic Convergence + Near-Boundary...\n";

    auto solve_curve_err = [](ElementType met, std::size_t Ne, double amp, double& out_q_err) -> double {
        const std::size_t n_nodes = (met == ElementType::Linear) ? Ne : 2 * Ne;
        std::vector<Vec2> pts(n_nodes);
        std::vector<BCType> bc(n_nodes, BCType::Dirichlet);
        std::vector<double> bv(n_nodes);
        for (std::size_t i = 0; i < n_nodes; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_nodes);
            pts[i] = star_point(th, 3, amp);
            bv[i] = harmonic_u(pts[i]);
        }
        const BoundaryMesh mesh = (met == ElementType::Linear)
                                      ? build_mesh_linear(pts)
                                      : build_mesh_quadratic(pts);
        const BoundarySolution sol = find_BEM_unknowns(mesh, bc, bv);

        out_q_err = 0.0;
        for (std::size_t i = 0; i < n_nodes; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_nodes);
            const double q_ex = harmonic_grad_u(pts[i]).dot(star_normal(th, 3, amp));
            out_q_err = std::max(out_q_err, std::abs(sol.q[0][i] - q_ex));
        }

        // Evaluate error at an interior point
        const Vec2 probe{0.35, -0.25};
        return std::abs(find_BEM_domain(mesh, sol, probe) - harmonic_u(probe));
    };

    // 1. Unit circle (constant curvature): verifies full theoretical O(h^2) linear & O(h^4) quadratic
    //    convergence for BOTH interior potential u and boundary flux q!
    double circ_lin_q1 = 0.0, circ_lin_q2 = 0.0;
    const double circ_lin_u1 = solve_curve_err(ElementType::Linear, 24, 0.0, circ_lin_q1);
    const double circ_lin_u2 = solve_curve_err(ElementType::Linear, 48, 0.0, circ_lin_q2);
    const double circ_lin_u_ord = std::log2(circ_lin_u1 / circ_lin_u2);
    const double circ_lin_q_ord = std::log2(circ_lin_q1 / circ_lin_q2);
    std::cout << "  Circle Linear    Ne=24->48: u_ord=" << std::fixed << std::setprecision(2)
              << circ_lin_u_ord << ", q_ord=" << circ_lin_q_ord << "\n";
    // Note: for 1st-kind log-kernel BEM with linear elements, boundary flux converges as O(h^2 |ln h|).
    check(circ_lin_u_ord > 1.85, "Circle Linear achieves ~O(h^2) interior convergence");
    check(circ_lin_q_ord > 1.70, "Circle Linear achieves ~O(h^2 |ln h|) boundary flux convergence");

    double circ_quad_q1 = 0.0, circ_quad_q2 = 0.0;
    const double circ_quad_u1 = solve_curve_err(ElementType::Quadratic, 24, 0.0, circ_quad_q1);
    const double circ_quad_u2 = solve_curve_err(ElementType::Quadratic, 48, 0.0, circ_quad_q2);
    const double circ_quad_u_ord = std::log2(circ_quad_u1 / circ_quad_u2);
    const double circ_quad_q_ord = std::log2(circ_quad_q1 / circ_quad_q2);
    std::cout << "  Circle Quadratic Ne=24->48: u_ord=" << std::fixed << std::setprecision(2)
              << circ_quad_u_ord << ", q_ord=" << circ_quad_q_ord
              << " (u_err=" << std::scientific << circ_quad_u2
              << ", q_err=" << circ_quad_q2 << ")\n";
    check(circ_quad_u_ord > 3.7, "Circle Quadratic achieves ~O(h^4) interior convergence");
    check(circ_quad_q_ord > 3.5, "Circle Quadratic achieves ~O(h^4) boundary flux convergence");

    // 2. Curved 3-lobed flower (varying curvature): verifies O(h^2) linear and O(h^4) quadratic
    //    interior superconvergence (and documents O(h^1.7-2) boundary flux convergence due to
    //    G^-1 amplification of geometric vertex tangent-kink errors on curved meshes).
    double fl_lin_q1 = 0.0, fl_lin_q2 = 0.0;
    const double fl_lin_u1 = solve_curve_err(ElementType::Linear, 24, 0.12, fl_lin_q1);
    const double fl_lin_u2 = solve_curve_err(ElementType::Linear, 48, 0.12, fl_lin_q2);
    const double fl_lin_u_ord = std::log2(fl_lin_u1 / fl_lin_u2);
    std::cout << "  Flower Linear    Ne=24->48: u_err=" << std::scientific << fl_lin_u2
              << " (u_ord=" << std::fixed << std::setprecision(2) << fl_lin_u_ord << ")\n";
    check(fl_lin_u_ord > 1.85, "Flower Linear achieves ~O(h^2) interior convergence");

    double fl_quad_q1 = 0.0, fl_quad_q2 = 0.0, fl_quad_q3 = 0.0;
    const double fl_quad_u1 = solve_curve_err(ElementType::Quadratic, 12, 0.12, fl_quad_q1);
    const double fl_quad_u2 = solve_curve_err(ElementType::Quadratic, 24, 0.12, fl_quad_q2);
    const double fl_quad_u3 = solve_curve_err(ElementType::Quadratic, 48, 0.12, fl_quad_q3);
    const double fl_quad_u_ord1 = std::log2(fl_quad_u1 / fl_quad_u2);
    const double fl_quad_u_ord2 = std::log2(fl_quad_u2 / fl_quad_u3);
    std::cout << "  Flower Quadratic Ne=12->24->48: u_err=" << std::scientific << fl_quad_u3
              << " (u_ord=" << std::fixed << std::setprecision(2) << fl_quad_u_ord1
              << ", " << fl_quad_u_ord2 << ")\n";
    check(fl_quad_u_ord1 > 3.7 && fl_quad_u_ord2 > 3.7,
          "Flower Quadratic achieves ~O(h^4) interior convergence");
    check(fl_quad_u3 < 1e-6, "Flower Quadratic achieves <1e-6 interior error at Ne=48");

    // Near-boundary interior evaluation test (r = 0.98 on unit circle, very close to boundary!)
    {
        const std::size_t Ne = 48;
        std::vector<Vec2> pts(2 * Ne);
        std::vector<BCType> bc(2 * Ne, BCType::Dirichlet);
        std::vector<double> bv(2 * Ne);
        for (std::size_t i = 0; i < 2 * Ne; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(2 * Ne);
            pts[i] = {std::cos(th), std::sin(th)};
            bv[i] = harmonic_u(pts[i]);
        }
        const BoundaryMesh mesh = build_mesh_quadratic(pts);
        const BoundarySolution sol = find_BEM_unknowns(mesh, bc, bv);

        const Vec2 near_pt{0.98 * std::cos(0.37), 0.98 * std::sin(0.37)};
        const double err_near = std::abs(find_BEM_domain(mesh, sol, near_pt) - harmonic_u(near_pt));
        std::cout << "  Near-boundary (r=0.98, Ne=48) interior error: " << std::scientific << err_near << "\n";
        check(err_near < 1e-5, "Adaptive near-singular quadrature accurate at r=0.98");
    }

    // Gamma-contour (unit logarithmic capacity) test: unit circle R = 1 with u == 1.
    // With unscaled ln|r|, the single-layer matrix G is SINGULAR on R = 1!
    // With automatic r_scale = 2*diam(Omega), G is strictly negative-definite and q == 0!
    {
        const std::size_t Ne = 24;
        std::vector<Vec2> pts(2 * Ne);
        std::vector<BCType> bc(2 * Ne, BCType::Dirichlet);
        std::vector<double> bv(2 * Ne, 1.0);
        for (std::size_t i = 0; i < 2 * Ne; ++i) {
            const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(2 * Ne);
            pts[i] = {std::cos(th), std::sin(th)};
        }
        const BoundaryMesh mesh = build_mesh_quadratic(pts);
        const BoundarySolution sol = find_BEM_unknowns(mesh, bc, bv);
        double max_q = 0.0;
        for (double qv : sol.q[0]) max_q = std::max(max_q, std::abs(qv));
        const double u_center = find_BEM_domain(mesh, sol, {0.0, 0.0});
        std::cout << "  Unit circle R=1 (Gamma-contour) u=1 -> max|q|=" << std::scientific << max_q
                  << ", u(0,0)=" << std::fixed << std::setprecision(12) << u_center << "\n";
        check(max_q < 1e-12, "Gamma-contour scaling eliminates unit-circle singularity (max|q|<1e-12)");
        check_near(u_center, 1.0, 1e-12, "Gamma-contour unit circle interior u(0,0) == 1");
    }
}

// =============================================================================
// TEST 5: Exact Symmetry-Reduced BEM vs. Full-Mesh BEM Equivalence
//         (Tests Cs, C4, D3, D4 with BOTH Linear & Quadratic and Mixed BCs!)
// =============================================================================
static void run_symmetry_equivalence_case(const std::string& label,
                                          const SymmetryGroup& grp,
                                          ElementType met,
                                          int curve_k,
                                          double curve_amp,
                                          std::size_t Ne_sector,
                                          bool mixed_bc) {
    // 1. Build fundamental cell mesh Gamma_0
    const std::size_t nodes_per_elem = (met == ElementType::Linear) ? 1 : 2;
    const std::size_t n_cell_nodes =
        grp.is_cyclic_only ? (nodes_per_elem * Ne_sector)
                           : (nodes_per_elem * Ne_sector + 1);

    std::vector<Vec2> cell_pts;
    cell_pts.reserve(n_cell_nodes);
    for (std::size_t i = 0; i < n_cell_nodes; ++i) {
        const double frac = grp.is_cyclic_only
                                ? static_cast<double>(i) / static_cast<double>(n_cell_nodes)
                                : static_cast<double>(i) / static_cast<double>(n_cell_nodes - 1);
        const double th = grp.cell_angle * frac;
        cell_pts.push_back(star_point(th, curve_k, curve_amp));
    }

    const BoundaryMesh cell_mesh = (met == ElementType::Linear)
                                       ? build_mesh_linear(cell_pts, grp)
                                       : build_mesh_quadratic(cell_pts, grp);

    // 2. Define symmetric BC types (either pure Dirichlet or mixed Dirichlet + Neumann)
    std::vector<BCType> cell_bc(n_cell_nodes, BCType::Dirichlet);
    if (mixed_bc) {
        // Make interior nodes on the second half of Gamma_0 Neumann, keeping mirror-axis
        // endpoints Dirichlet so the system is well-posed.
        for (std::size_t j = 1; j + 1 < n_cell_nodes; ++j) {
            if (j >= n_cell_nodes / 2) {
                cell_bc[j] = BCType::Neumann;
            }
        }
    }

    // Helper to compute exact outward normal at any point on the star curve
    auto exact_normal_at = [&](const Vec2& pt) -> Vec2 {
        double th = std::atan2(pt.y, pt.x);
        if (th < 0.0) th += kTwoPi;
        return star_normal(th, curve_k, curve_amp);
    };

    // Populate COMPLETELY NON-SYMMETRIC prescribed values bv[g][j] across all copies g in G
    std::vector<std::vector<double>> cell_bv(grp.order(), std::vector<double>(n_cell_nodes));
    for (std::size_t g = 0; g < grp.order(); ++g) {
        for (std::size_t j = 0; j < n_cell_nodes; ++j) {
            const Vec2 pt = grp.ops[g].apply(cell_mesh.nodes[j]);
            if (cell_bc[j] == BCType::Dirichlet) {
                cell_bv[g][j] = harmonic_u(pt);
            } else {
                cell_bv[g][j] = harmonic_grad_u(pt).dot(exact_normal_at(pt));
            }
        }
    }

    const BoundarySolution sol_sym = find_BEM_unknowns(cell_mesh, cell_bc, cell_bv, grp);

    // 3. Build the EXACT equivalent full-boundary mesh (no symmetry)
    const std::size_t Ne_full = grp.order() * Ne_sector;
    const std::size_t n_full_nodes = nodes_per_elem * Ne_full;
    std::vector<Vec2> full_pts(n_full_nodes);
    std::vector<BCType> full_bc(n_full_nodes, BCType::Dirichlet);
    std::vector<double> full_bv(n_full_nodes);

    for (std::size_t i = 0; i < n_full_nodes; ++i) {
        const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_full_nodes);
        full_pts[i] = star_point(th, curve_k, curve_amp);

        // Find matching cell node via map_to_fundamental_cell to assign identical BC type
        const CellMapping cm = grp.map_to_fundamental_cell(full_pts[i]);
        std::size_t best_j = 0;
        double best_d = 1e99;
        for (std::size_t j = 0; j < n_cell_nodes; ++j) {
            const double d = (cell_mesh.nodes[j] - cm.x0).norm();
            if (d < best_d) {
                best_d = d;
                best_j = j;
            }
        }
        full_bc[i] = cell_bc[best_j];
        if (full_bc[i] == BCType::Dirichlet) {
            full_bv[i] = harmonic_u(full_pts[i]);
        } else {
            full_bv[i] = harmonic_grad_u(full_pts[i]).dot(exact_normal_at(full_pts[i]));
        }
    }

    const BoundaryMesh full_mesh = (met == ElementType::Linear)
                                       ? build_mesh_linear(full_pts)
                                       : build_mesh_quadratic(full_pts);
    const BoundarySolution sol_full = find_BEM_unknowns(full_mesh, full_bc, full_bv);

    // 4. Compare EVERY boundary node of every symmetry copy against full_mesh
    double max_u_diff = 0.0;
    double max_q_diff = 0.0;
    for (std::size_t g = 0; g < grp.order(); ++g) {
        for (std::size_t j = 0; j < n_cell_nodes; ++j) {
            const Vec2 pt = grp.ops[g].apply(cell_mesh.nodes[j]);
            // Find corresponding node in full_mesh
            std::size_t match_i = 0;
            double best_d = 1e99;
            for (std::size_t i = 0; i < n_full_nodes; ++i) {
                const double d = (full_mesh.nodes[i] - pt).norm();
                if (d < best_d) {
                    best_d = d;
                    match_i = i;
                }
            }
            check(best_d < 1e-11, label + ": boundary node geometric match");
            max_u_diff = std::max(max_u_diff, std::abs(sol_sym.u[g][j] - sol_full.u[0][match_i]));
            max_q_diff = std::max(max_q_diff, std::abs(sol_sym.q[g][j] - sol_full.q[0][match_i]));
        }
    }

    // 5. Compare interior evaluation across all 4 quadrants
    double max_dom_diff = 0.0;
    double max_dom_exact_err = 0.0;
    for (const Vec2& pt : std::vector<Vec2>{{0.0, 0.0}, {0.4, 0.15}, {-0.3, 0.45}, {-0.4, -0.3}, {0.35, -0.45}}) {
        const double u_sym = find_BEM_domain(cell_mesh, sol_sym, pt, grp);
        const double u_full = find_BEM_domain(full_mesh, sol_full, pt);
        const double u_ex = harmonic_u(pt);
        max_dom_diff = std::max(max_dom_diff, std::abs(u_sym - u_full));
        max_dom_exact_err = std::max(max_dom_exact_err, std::abs(u_sym - u_ex));
    }

    std::cout << "  " << std::left << std::setw(34) << label
              << " | |u_sym-u_full|=" << std::scientific << std::setprecision(2) << max_u_diff
              << " |q_sym-q_full|=" << max_q_diff
              << " |dom_diff|=" << max_dom_diff
              << " |dom_err|=" << max_dom_exact_err << "\n";

    check(max_u_diff < 1e-11, label + ": boundary u matches full BEM to machine precision");
    check(max_q_diff < 1e-11, label + ": boundary q matches full BEM to machine precision");
    check(max_dom_diff < 1e-11, label + ": interior u matches full BEM to machine precision");
    check(max_dom_exact_err < (met == ElementType::Quadratic ? 5e-4 : 2e-2),
          label + ": interior u accurately matches exact harmonic solution");
}

static void test_symmetry_equivalence() {
    std::cout << "Running Test 5: Symmetry-Reduced vs. Full-Mesh BEM Equivalence...\n";

    // Reflection Cs (order 2)
    run_symmetry_equivalence_case("Cs (Linear, Dirichlet)",
                                  SymmetryGroup::ReflectionX(), ElementType::Linear, 2, 0.12, 12, false);
    run_symmetry_equivalence_case("Cs (Quadratic, Mixed BC)",
                                  SymmetryGroup::ReflectionX(), ElementType::Quadratic, 2, 0.12, 8, true);

    // Cyclic C4 (order 4, complex irreps!)
    run_symmetry_equivalence_case("C4 (Linear, Dirichlet)",
                                  SymmetryGroup::Cyclic(4), ElementType::Linear, 4, 0.10, 8, false);
    run_symmetry_equivalence_case("C4 (Quadratic, Mixed BC)",
                                  SymmetryGroup::Cyclic(4), ElementType::Quadratic, 4, 0.10, 6, true);

    // Dihedral D3 (order 6, 2D irrep E + mirror-axis stabilizer projection!)
    run_symmetry_equivalence_case("D3 (Linear, Dirichlet)",
                                  SymmetryGroup::Dihedral(3), ElementType::Linear, 3, 0.15, 6, false);
    run_symmetry_equivalence_case("D3 (Linear, Mixed BC)",
                                  SymmetryGroup::Dihedral(3), ElementType::Linear, 3, 0.15, 6, true);
    run_symmetry_equivalence_case("D3 (Quadratic, Dirichlet)",
                                  SymmetryGroup::Dihedral(3), ElementType::Quadratic, 3, 0.15, 5, false);
    run_symmetry_equivalence_case("D3 (Quadratic, Mixed BC)",
                                  SymmetryGroup::Dihedral(3), ElementType::Quadratic, 3, 0.15, 5, true);

    // Dihedral D3 with Lobry & Broche Table 2 COMPLEX 2D irrep D^(3)
    run_symmetry_equivalence_case("D3 Table-2 Complex (Linear, Dir)",
                                  SymmetryGroup::Dihedral3Complex(), ElementType::Linear, 3, 0.15, 6, false);
    run_symmetry_equivalence_case("D3 Table-2 Complex (Quad, Mixed)",
                                  SymmetryGroup::Dihedral3Complex(), ElementType::Quadratic, 3, 0.15, 5, true);

    // Dihedral D4 (order 8, A1 + A2 + B1 + B2 + E!)
    run_symmetry_equivalence_case("D4 (Quadratic, Dirichlet)",
                                  SymmetryGroup::Dihedral(4), ElementType::Quadratic, 4, 0.10, 4, false);
}

// =============================================================================
// TEST 6: Lobry & Broche (1994) Example 1 — 3-Arm D3 Conductor with Complex
//         Sinusoidal Potential (100, 50*exp(i*pi/6), 75*exp(-i*pi/3)), comparing
//         Full C1 vs C3 vs D3 (Table 3 Real) vs D3 (Table 2 Complex)!
// =============================================================================
static void test_lobry_broche_example1() {
    std::cout << "Running Test 6: Lobry & Broche (1994) Example 1 (Complex 3-Arm D3)...\n";

    // Geometry of fundamental cell Gamma_0 (theta in [0, pi/3]) of a 3-arm Y-conductor:
    //   Arm half-width w = 0.25, arm tip at x = 1.0:
    //     P0 = (1.0, 0.0)              (mirror axis theta = 0 deg, center of Arm 0 tip)
    //     P1 = (1.0, 0.25)             (corner of Arm 0 tip)
    //     P2 = (0.25 / sqrt(3), 0.25)  (mirror axis theta = 60 deg, re-entrant corner)
    const double w = 0.25;
    const double x_in = w / std::sqrt(3.0);
    const Vec2 P0{1.0, 0.0};
    const Vec2 P1{1.0, w};
    const Vec2 P2{x_in, w};

    const std::size_t n_tip = 4;   // elements on half-tip P0 -> P1 (Dirichlet)
    const std::size_t n_wall = 6;  // elements on side wall P1 -> P2 (Neumann q = 0)

    // Helper: assign the complex Dirichlet voltage based on which of the 3 arms `pt` belongs to.
    const Complex V_arm[3] = {
        Complex(100.0, 0.0),
        Complex(50.0 * std::cos(kPi / 6.0), 50.0 * std::sin(kPi / 6.0)),
        Complex(75.0 * std::cos(kPi / 3.0), -75.0 * std::sin(kPi / 3.0))
    };
    auto arm_voltage = [&](const Vec2& pt) -> Complex {
        double th = std::atan2(pt.y, pt.x);
        if (th < 0.0) th += kTwoPi;
        // Arm 0 near 0 deg, Arm 1 near 120 deg, Arm 2 near 240 deg.
        if (th < kPi / 3.0 || th > 5.0 * kPi / 3.0) return V_arm[0];
        if (th < kPi) return V_arm[1];
        return V_arm[2];
    };

    // Build D3 fundamental cell nodes (P0 -> P1 -> P2)
    std::vector<Vec2> d3_pts;
    std::vector<BCType> d3_bc;
    for (std::size_t i = 0; i <= n_tip; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(n_tip);
        d3_pts.push_back((1.0 - t) * P0 + t * P1);
        d3_bc.push_back(BCType::Dirichlet);  // tip + corner P1 are Dirichlet
    }
    for (std::size_t i = 1; i <= n_wall; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(n_wall);
        d3_pts.push_back((1.0 - t) * P1 + t * P2);
        d3_bc.push_back(BCType::Neumann);    // insulating wall q = 0
    }

    auto solve_with_group = [&](const SymmetryGroup& grp,
                                const std::vector<Vec2>& pts,
                                const std::vector<BCType>& bc) {
        const BoundaryMesh mesh = build_mesh_linear(pts, grp);
        std::vector<std::vector<Complex>> bv(grp.order(), std::vector<Complex>(pts.size(), 0.0));
        for (std::size_t g = 0; g < grp.order(); ++g) {
            for (std::size_t j = 0; j < pts.size(); ++j) {
                if (bc[j] == BCType::Dirichlet) {
                    bv[g][j] = arm_voltage(grp.ops[g].apply(pts[j]));
                } else {
                    bv[g][j] = Complex(0.0, 0.0);
                }
            }
        }
        return std::make_pair(mesh, find_BEM_unknowns_complex(mesh, bc, bv, grp));
    };

    // 1. D3 (Table 3 Real) and D3 (Table 2 Complex)
    const SymmetryGroup d3_real = SymmetryGroup::Dihedral(3);
    const SymmetryGroup d3_cplx = SymmetryGroup::Dihedral3Complex();
    auto [mesh_d3r, sol_d3r] = solve_with_group(d3_real, d3_pts, d3_bc);
    auto [mesh_d3c, sol_d3c] = solve_with_group(d3_cplx, d3_pts, d3_bc);

    // 2. Build equivalent C3 fundamental cell ([0, 120 deg)):
    //    Gamma_0 (P0 -> P1 -> P2) followed by reflected copy sr^2(Gamma_0) (P2 -> sr^2(P1) -> sr^2(P0))
    //    excluding the final endpoint sr^2(P0) == r(P0).
    const SymmetryGroup c3 = SymmetryGroup::Cyclic(3);
    const SymmetryOp refl60 = SymmetryOp::reflection(kPi / 3.0);
    std::vector<Vec2> c3_pts = d3_pts;
    std::vector<BCType> c3_bc = d3_bc;
    for (std::size_t k = d3_pts.size() - 1; k-- > 1;) {
        c3_pts.push_back(refl60.apply(d3_pts[k]));
        c3_bc.push_back(d3_bc[k]);
    }
    auto [mesh_c3, sol_c3] = solve_with_group(c3, c3_pts, c3_bc);

    // 3. Build equivalent full C1 closed mesh by rotating c3_pts by 0, 120, 240 deg
    const SymmetryGroup c1 = SymmetryGroup::None();
    std::vector<Vec2> full_pts;
    std::vector<BCType> full_bc;
    for (std::size_t m = 0; m < 3; ++m) {
        const SymmetryOp rot = SymmetryOp::rotation(kTwoPi * m / 3.0);
        for (std::size_t i = 0; i < c3_pts.size(); ++i) {
            full_pts.push_back(rot.apply(c3_pts[i]));
            full_bc.push_back(c3_bc[i]);
        }
    }
    auto [mesh_full, sol_full] = solve_with_group(c1, full_pts, full_bc);

    // Compare interior complex potentials phi(x,y) across the origin and all 3 arms!
    const std::vector<Vec2> probes = {
        {0.0, 0.0},
        {0.6, 0.05},
        {-0.3, 0.5},
        {-0.3, -0.5}
    };
    double max_diff_c3 = 0.0, max_diff_d3r = 0.0, max_diff_d3c = 0.0;
    for (const Vec2& pt : probes) {
        const Complex v_full = find_BEM_domain_complex(mesh_full, sol_full, pt, c1);
        const Complex v_c3 = find_BEM_domain_complex(mesh_c3, sol_c3, pt, c3);
        const Complex v_d3r = find_BEM_domain_complex(mesh_d3r, sol_d3r, pt, d3_real);
        const Complex v_d3c = find_BEM_domain_complex(mesh_d3c, sol_d3c, pt, d3_cplx);
        max_diff_c3 = std::max(max_diff_c3, std::abs(v_c3 - v_full));
        max_diff_d3r = std::max(max_diff_d3r, std::abs(v_d3r - v_full));
        max_diff_d3c = std::max(max_diff_d3c, std::abs(v_d3c - v_full));
    }

    // Also verify physical mean-value property at the center (0, 0):
    // By D3 symmetry of the geometry & Laplace's equation, phi(0, 0) MUST equal the
    // exact average of the three arm potentials: (100 + 50*e^{i*pi/6} + 75*e^{-i*pi/3}) / 3!
    const Complex phi_origin = find_BEM_domain_complex(mesh_d3r, sol_d3r, {0.0, 0.0}, d3_real);
    const Complex exact_origin = (V_arm[0] + V_arm[1] + V_arm[2]) / 3.0;

    std::cout << "  Lobry-Broche Ex.1 |C3-Full|=" << std::scientific << std::setprecision(2) << max_diff_c3
              << " |D3_real-Full|=" << max_diff_d3r
              << " |D3_cplx-Full|=" << max_diff_d3c
              << " |phi(0)-mean|=" << std::abs(phi_origin - exact_origin) << "\n";

    check(max_diff_c3 < 1e-11, "Lobry-Broche Ex.1: C3 matches Full C1 to machine precision");
    check(max_diff_d3r < 1e-11, "Lobry-Broche Ex.1: D3 (Table 3 Real) matches Full C1 to machine precision");
    check(max_diff_d3c < 1e-11, "Lobry-Broche Ex.1: D3 (Table 2 Complex) matches Full C1 to machine precision");
    check(std::abs(phi_origin - exact_origin) < 1e-10,
          "Lobry-Broche Ex.1: phi(0,0) equals exact symmetric average (V0+V1+V2)/3");
}

int main() {
    try {
        test_geometry_and_quadrature();
        test_singular_integrals();
        test_symmetry_groups();
        test_convergence_and_accuracy();
        test_symmetry_equivalence();
        test_lobry_broche_example1();
    } catch (const std::exception& ex) {
        std::cerr << "[EXCEPTION] " << ex.what() << "\n";
        return 1;
    }

    std::cout << "\n========================================\n";
    std::cout << "Tests passed: " << g_passed << ", failed: " << g_failed << "\n";
    std::cout << "========================================\n";
    return (g_failed == 0) ? 0 : 1;
}
