/**
 * @file test_polygon_robin_bem.cpp
 * @brief Verification tests for the 2D Robin Laplacian & Inhomogeneous Helmholtz equation
 *        on POLYGONS with sharp corners: Square (D_4) and Equilateral Triangle (D_3).
 *
 * Theoretical References Tested Against:
 *   1. Exact Cartesian Separation of Variables on the Square [-L/2, L/2]^2 (D_4):
 *      - Homogeneous attractive Robin BC (du/dn - alpha*u = 0 on all 4 sides):
 *        Exact principal eigenvalue is E_1(square, -alpha) = -2 * kappa_0^2 where kappa_0 > alpha
 *        is the unique positive root of:
 *            kappa_0 * tanh(kappa_0 * L / 2) = alpha.
 *        As alpha*L -> inf, kappa_0 -> alpha, so E_1(square, -alpha) -> -2 * alpha^2
 *        (EXACTLY twice the flat half-plane threshold -alpha^2, bound to the 4 right-angle corners!).
 *
 *   2. M. Levitin & L. Parnovski (2008), Math. Nachr. 281; M. Khalile & K. Pankrashkin (2018),
 *      Ann. Henri Poincare 19; B. J. McCartin (2004), "Eigenstructure of the Equilateral Triangle,
 *      Part III: The Robin Problem":
 *      - For a polygon with smallest interior corner angle theta < pi, the corner-bound-state
 *        asymptotic is:
 *            E_1(Omega, -alpha) ~ -alpha^2 / sin^2(theta / 2)   (as alpha -> +inf).
 *        For the square (theta = pi/2):       -alpha^2 / sin^2(pi/4) = -2 * alpha^2.
 *        For the equilateral triangle (pi/3): -alpha^2 / sin^2(pi/6) = -4 * alpha^2!
 *      - Strong eigenmode localization at the sharp corners vs edge midpoints!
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

/// Exact root kappa_0 > alpha of kappa * tanh(kappa * half_L) = alpha (Square Robin ground state).
double exact_square_robin_kappa0(double half_L, double alpha) {
    double kap = alpha + 0.5 / half_L;
    for (int iter = 0; iter < 40; ++iter) {
        const double th = std::tanh(kap * half_L);
        const double sech2 = 1.0 - th * th;
        const double f = kap * th - alpha;
        const double df = th + kap * half_L * sech2;
        const double step = f / df;
        kap -= step;
        if (std::abs(step) < 1e-14 * kap) break;
    }
    return kap;
}

/// Graded parameter s in [0, 1] clustered toward the endpoint s = 1 (the corner!)
/// via quadratic grading: t(u) = 1 - (1 - u)^1.6 for high corner resolution.
double corner_grade(double u) {
    return 1.0 - std::pow(1.0 - u, 1.5);
}

/// Builds the fundamental cell Gamma_0 of a regular N-gon with D_N symmetry:
///   Segment from edge midpoint (r_in, 0) at theta = 0 up to corner (r_in, r_in * tan(pi/N))
///   at theta = pi / N!
std::vector<Vec2> build_regular_ngon_cell_pts(int N, double r_in, std::size_t n_elems) {
    const Vec2 mid{r_in, 0.0};
    const Vec2 corner{r_in, r_in * std::tan(kPi / static_cast<double>(N))};
    const std::size_t n_pts = 2 * n_elems + 1;
    std::vector<Vec2> pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n_pts - 1);
        const double s = corner_grade(u);
        pts[i] = mid + s * (corner - mid);
    }
    return pts;
}

/// Builds full closed CCW boundary of regular N-gon matching the graded D_N cell exactly.
std::vector<Vec2> build_regular_ngon_full_pts(int N, double r_in, std::size_t n_elems_half_edge) {
    const SymmetryGroup dn = SymmetryGroup::Dihedral(N);
    const auto cell = build_regular_ngon_cell_pts(N, r_in, n_elems_half_edge);
    const std::size_t m = cell.size();  // 2*n_elems + 1: [0]=midpoint .. [m-1]=corner
    std::vector<Vec2> full;
    full.reserve(static_cast<std::size_t>(N) * 2 * (m - 1));

    for (int side = 0; side < N; ++side) {
        const SymmetryOp rot = SymmetryOp::rotation(kTwoPi * static_cast<double>(side) /
                                                    static_cast<double>(N));
        // Upper half of side: midpoint -> corner (indices 0 .. m-1)
        for (std::size_t i = 0; i < m - 1; ++i) {
            full.push_back(rot.apply(cell[i]));
        }
        // Corner itself + lower half of NEXT side (reflected, going from corner to next midpoint)
        const SymmetryOp rot_next = SymmetryOp::rotation(
            kTwoPi * static_cast<double>((side + 1) % N) / static_cast<double>(N));
        const SymmetryOp refl = SymmetryOp::reflection(0.0);
        for (std::size_t i = m - 1; i > 0; --i) {
            full.push_back(rot_next.apply(refl.apply(cell[i])));
        }
    }
    return full;
}

/// Locates principal attractive Robin eigenvalue E_1 = -lam_1^2 on a regular N-gon via D_N BEM.
double locate_polygon_robin_lambda1(const BoundaryMesh& cell_mesh,
                                    const SymmetryGroup& group,
                                    double alpha,
                                    double lam_lo,
                                    double lam_hi) {
    const std::size_t N0 = cell_mesh.num_nodes();
    const std::vector<BCType> bc(N0, BCType::Robin);
    const std::vector<double> sig(N0, -alpha);
    const std::vector<std::vector<double>> bv(group.order(), std::vector<double>(N0, 0.0));
    const EigenmodeForcingData forcing = make_constant_forcing(cell_mesh, group, Complex(-1.0, 0.0));

    // Evaluate response at the corner node (N0 - 1) where the corner-bound state peaks!
    auto inv_resp = [&](double lam) -> double {
        const BoundarySolution sol = find_helmholtz_unknowns(
            cell_mesh, bc, bv, Complex(0.0, lam), group, forcing, sig, 16);
        return 1.0 / sol.u[0][N0 - 1];
    };

    double a = lam_lo, b = lam_hi;
    double fa = inv_resp(a), fb = inv_resp(b);
    if (fa * fb > 0.0) {
        throw std::runtime_error("locate_polygon_robin_lambda1: bracket does not straddle pole.");
    }
    for (int iter = 0; iter < 18; ++iter) {
        double c = (a * fb - b * fa) / (fb - fa);
        if (c <= a + 0.05 * (b - a) || c >= b - 0.05 * (b - a)) c = 0.5 * (a + b);
        const double fc = inv_resp(c);
        if (std::abs(b - a) < 1e-7 * std::max(1.0, c) || std::abs(fc) < 1e-12) return c;
        if (fa * fc < 0.0) { b = c; fb = fc; }
        else { a = c; fa = fc; }
    }
    return 0.5 * (a + b);
}

// =============================================================================
// TEST 1: Square [-1, 1]^2 (D_4) — Exact Cartesian Separation + Corner-Bound E_1
// =============================================================================
void test_square_robin() {
    std::cout << "--- Test 1: Square [-1, 1]^2 (D_4) Exact Robin Spectrum & Inhomogeneous BVP ---\n";

    const double half_L = 1.0;  // L = 2, r_in = 1
    const SymmetryGroup d4 = SymmetryGroup::Dihedral(4);
    const std::size_t elems_half = 8;
    const BoundaryMesh cell_mesh =
        build_mesh_quadratic(build_regular_ngon_cell_pts(4, half_L, elems_half), d4);
    const BoundaryMesh full_mesh =
        build_mesh_quadratic(build_regular_ngon_full_pts(4, half_L, elems_half));

    // 1a. Exact analytical inhomogeneous Robin BVP on [-1, 1]^2 with homogeneous Robin BC:
    //     Take u(x, y) = cosh(a*x)*cosh(b*y) with a*tanh(a) = -sigma, b*tanh(b) = -sigma
    //     OR simpler: repulsive Robin du/dn + sigma*u = 0 on all 4 sides with exact product
    //     eigenmode u(x, y) = cos(mu_0*x)*cos(mu_0*y) where mu_0*tan(mu_0) = sigma!
    //     Then nabla^2 u = -2*mu_0^2 * u, so (nabla^2 + k^2) u = (k^2 - 2*mu_0^2)*u = f!
    {
        const double sigma = 1.5;
        // Exact first positive root mu_0 of mu * tan(mu) = sigma on (0, pi/2)
        double mu0 = 0.95;
        for (int it = 0; it < 30; ++it) {
            const double t = std::tan(mu0);
            const double f = mu0 * t - sigma;
            const double df = t + mu0 * (1.0 + t * t);
            mu0 -= f / df;
        }
        const Complex k(2.1, 0.0);
        const double eig_scale = k.real() * k.real() - 2.0 * mu0 * mu0;
        auto u_exact = [&](const Vec2& p) -> double {
            return std::cos(mu0 * p.x) * std::cos(mu0 * p.y);
        };
        auto f_func = [&](const Vec2& p) -> double { return eig_scale * u_exact(p); };

        // Since (nabla^2 + 2*mu_0^2) f = 0 (eigenmode forcing with mu = sqrt(2)*mu_0!),
        // test BOTH exact eigenmode forcing AND full D_4 vs C_1 equivalence!
        auto grad_f = [&](const Vec2& p) -> std::pair<Complex, Complex> {
            return {Complex(-eig_scale * mu0 * std::sin(mu0 * p.x) * std::cos(mu0 * p.y), 0.0),
                    Complex(-eig_scale * mu0 * std::cos(mu0 * p.x) * std::sin(mu0 * p.y), 0.0)};
        };
        const Complex mu_f(std::sqrt(2.0) * mu0, 0.0);
        auto forcing_c = make_eigenmode_forcing(
            cell_mesh, d4, mu_f, [&](const Vec2& p) { return Complex(f_func(p), 0.0); }, grad_f);
        auto forcing_f = make_eigenmode_forcing(
            full_mesh, SymmetryGroup::None(), mu_f,
            [&](const Vec2& p) { return Complex(f_func(p), 0.0); }, grad_f);
        // Since u_exact satisfies du/dn = -sigma*u on EVERY side (continuous across 90-deg corners!),
        // f = eig_scale * u_exact satisfies df/dn = -sigma * f identically at every boundary node!
        for (std::size_t g = 0; g < d4.order(); ++g)
            for (std::size_t j = 0; j < cell_mesh.num_nodes(); ++j)
                forcing_c.dfdn[g][j] = -sigma * forcing_c.f[g][j];
        for (std::size_t i = 0; i < full_mesh.num_nodes(); ++i)
            forcing_f.dfdn[0][i] = -sigma * forcing_f.f[0][i];

        std::vector<BCType> c_bc(cell_mesh.num_nodes(), BCType::Robin);
        std::vector<BCType> f_bc(full_mesh.num_nodes(), BCType::Robin);
        std::vector<double> c_sig(cell_mesh.num_nodes(), sigma);
        std::vector<double> f_sig(full_mesh.num_nodes(), sigma);
        std::vector<std::vector<double>> c_bv(d4.order(), std::vector<double>(cell_mesh.num_nodes(), 0.0));
        std::vector<std::vector<double>> f_bv(1, std::vector<double>(full_mesh.num_nodes(), 0.0));

        const auto sol_d4 = find_helmholtz_unknowns(cell_mesh, c_bc, c_bv, k, d4, forcing_c, c_sig);
        const auto sol_c1 = find_helmholtz_unknowns(
            full_mesh, f_bc, f_bv, k, SymmetryGroup::None(), forcing_f, f_sig);

        const Vec2 probe{0.37, -0.51};
        const double u_d4 = find_helmholtz_domain(cell_mesh, sol_d4, probe, d4, forcing_c);
        const double u_c1 = find_helmholtz_domain(full_mesh, sol_c1, probe, SymmetryGroup::None(), forcing_f);
        std::cout << "  1a Square exact Robin product mode (mu0=" << std::fixed << std::setprecision(5)
                  << mu0 << "): err = " << std::scientific << std::setprecision(2)
                  << std::abs(u_d4 - u_exact(probe))
                  << " | D_4 vs C_1 diff = " << std::abs(u_d4 - u_c1) << "\n";
        check(std::abs(u_d4 - u_exact(probe)) < 5e-6, "1a Square exact Robin mode accuracy");
        check(std::abs(u_d4 - u_c1) < 1e-13, "1a Square Robin D_4 vs Full C_1 equivalence");
    }

    // 1b. Exact Square Attractive Robin Principal Eigenvalue E_1 = -2 * kappa_0^2 -> -2 * alpha^2!
    for (double alpha : {2.0, 4.0}) {
        const double kap0 = exact_square_robin_kappa0(half_L, alpha);
        const double lam_exact = std::sqrt(2.0) * kap0;
        const double E1_exact = -lam_exact * lam_exact;
        const double lam_bem = locate_polygon_robin_lambda1(
            cell_mesh, d4, alpha, lam_exact - 0.15, lam_exact + 0.15);
        const double E1_bem = -lam_bem * lam_bem;
        const double rel_err = std::abs(E1_bem - E1_exact) / std::abs(E1_exact);

        std::cout << "  1b Square alpha=" << std::fixed << std::setprecision(1) << alpha
                  << " | -2*alpha^2=" << std::setprecision(3) << (-2.0 * alpha * alpha)
                  << " | Exact E_1=" << std::setprecision(6) << E1_exact
                  << " | BEM E_1=" << E1_bem
                  << " | rel err=" << std::scientific << std::setprecision(2) << rel_err << "\n";
        check(rel_err < 2e-4, "1b Square attractive Robin E_1 BEM vs exact -2*kappa_0^2");
    }

    // 1c. Corner localization on Square at alpha = 4.0:
    //     Exact eigenfunction cosh(kap0*x)*cosh(kap0*y) has corner/midpoint ratio cosh(kap0) ~ 27.3!
    {
        const double alpha = 4.0;
        const double kap0 = exact_square_robin_kappa0(half_L, alpha);
        const double lam_near = std::sqrt(2.0) * kap0 + 0.08;
        const std::size_t N0 = cell_mesh.num_nodes();
        const std::vector<BCType> bc(N0, BCType::Robin);
        const std::vector<double> sig(N0, -alpha);
        const std::vector<std::vector<double>> bv(d4.order(), std::vector<double>(N0, 0.0));
        const auto forcing = make_constant_forcing(cell_mesh, d4, Complex(-1.0, 0.0));
        const auto sol = find_helmholtz_unknowns(cell_mesh, bc, bv, Complex(0.0, lam_near), d4, forcing, sig);
        const double ratio = sol.u[0][N0 - 1] / sol.u[0][0];
        std::cout << "  1c Square corner localization (alpha=4.0): u(corner)/u(mid) = "
                  << std::fixed << std::setprecision(2) << ratio
                  << "x (exact eigenmode cosh(kap0) = " << std::cosh(kap0) << "x)\n";
        check(ratio > 15.0, "1c Strong 4-corner localization on Square");
    }
}

// =============================================================================
// TEST 2: Equilateral Triangle (D_3, 60-degree corners)
//         Levitin-Parnovski (2008) / Khalile-Pankrashkin (2018): E_1 ~ -4 * alpha^2!
//         Plus McCartin (2004) symmetric exact Robin check & D_3 vs Full C_1!
// =============================================================================
void test_equilateral_triangle_robin() {
    std::cout << "\n--- Test 2: Equilateral Triangle (D_3, 60-deg corners — Levitin-Parnovski / McCartin) ---\n";

    // Inradius r_in = 1.0 -> side length L = 2*sqrt(3) ~ 3.464, vertices at distance 2.0 from origin.
    const double r_in = 1.0;
    const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);
    const std::size_t elems_half = 10;
    const BoundaryMesh cell_mesh =
        build_mesh_quadratic(build_regular_ngon_cell_pts(3, r_in, elems_half), d3);
    const BoundaryMesh full_mesh =
        build_mesh_quadratic(build_regular_ngon_full_pts(3, r_in, elems_half));

    // 2a. Exact inhomogeneous Helmholtz BVP on Equilateral Triangle with D_3 vs Full C_1 check
    {
        const Complex k(1.8, 0.2);
        const double sigma = 1.4;
        auto u_ex = [](const Vec2& p) -> Complex {
            return Complex(std::exp(0.3 * p.x - 0.25 * p.y) * std::cos(0.9 * p.x + 0.7 * p.y),
                           std::sin(0.8 * p.x - 0.6 * p.y));
        };
        auto grad_ex = [](const Vec2& p) -> std::pair<Complex, Complex> {
            const double e = std::exp(0.3 * p.x - 0.25 * p.y);
            const double c = std::cos(0.9 * p.x + 0.7 * p.y);
            const double s = std::sin(0.9 * p.x + 0.7 * p.y);
            const double c2 = std::cos(0.8 * p.x - 0.6 * p.y);
            return {{e * (0.3 * c - 0.9 * s), 0.8 * c2},
                    {e * (-0.25 * c - 0.7 * s), -0.6 * c2}};
        };
        auto f_ex = [&](const Vec2& p) -> Complex {
            const double e = std::exp(0.3 * p.x - 0.25 * p.y);
            const double c = std::cos(0.9 * p.x + 0.7 * p.y);
            const double s = std::sin(0.9 * p.x + 0.7 * p.y);
            const double lap_re = e * ((0.09 + 0.0625 - 0.81 - 0.49) * c - 2.0 * (0.27 - 0.175) * s);
            const double lap_im = -(0.64 + 0.36) * std::sin(0.8 * p.x - 0.6 * p.y);
            return Complex(lap_re, lap_im) + (k * k) * u_ex(p);
        };

        // Use Dirichlet at the 3 vertices (normal jumps across 60-deg corner for non-homogeneous flux)
        // and Robin on all interior edge nodes!
        const std::size_t N0 = cell_mesh.num_nodes();
        const std::size_t Nf = full_mesh.num_nodes();
        const auto c_norm = compute_nodal_outward_normals(cell_mesh, d3);
        const auto f_norm = compute_nodal_outward_normals(full_mesh);

        std::vector<BCType> c_bc(N0, BCType::Robin), f_bc(Nf, BCType::Robin);
        std::vector<Complex> c_sig(N0, sigma), f_sig(Nf, sigma);
        c_bc[N0 - 1] = BCType::Dirichlet;  // vertex

        std::vector<std::vector<Complex>> c_bv(d3.order(), std::vector<Complex>(N0));
        for (std::size_t j = 0; j < N0; ++j) {
            for (std::size_t g = 0; g < d3.order(); ++g) {
                const Vec2 pt = d3.ops[g].apply(cell_mesh.nodes[j]);
                const Vec2 n = d3.ops[g].apply(c_norm[j]);
                const auto [gx, gy] = grad_ex(pt);
                c_bv[g][j] = (c_bc[j] == BCType::Dirichlet) ? u_ex(pt)
                                                            : (gx * n.x + gy * n.y) + c_sig[j] * u_ex(pt);
            }
        }
        std::vector<std::vector<Complex>> f_bv(1, std::vector<Complex>(Nf));
        for (std::size_t i = 0; i < Nf; ++i) {
            const Vec2 pt = full_mesh.nodes[i];
            const bool is_vertex = (pt.norm() > 1.99);
            f_bc[i] = is_vertex ? BCType::Dirichlet : BCType::Robin;
            const auto [gx, gy] = grad_ex(pt);
            f_bv[0][i] = is_vertex ? u_ex(pt) : (gx * f_norm[i].x + gy * f_norm[i].y) + f_sig[i] * u_ex(pt);
        }

        const auto int_cloud = generate_interior_points(cell_mesh, d3, 4);
        const auto sol_d3 = solve_helmholtz_general_complex(cell_mesh, c_bc, c_bv, k, f_ex, d3, int_cloud, c_sig);
        const auto sol_c1 = solve_helmholtz_general_complex(
            full_mesh, f_bc, f_bv, k, f_ex, SymmetryGroup::None(), int_cloud, f_sig);

        const Vec2 probe{0.25, -0.31};
        const Complex u_d3 = find_helmholtz_general_domain_complex(cell_mesh, sol_d3, probe, d3);
        const Complex u_c1 = find_helmholtz_general_domain_complex(full_mesh, sol_c1, probe);
        std::cout << "  2a Triangle inhomogeneous Robin: exact err = " << std::scientific
                  << std::setprecision(2) << std::abs(u_d3 - u_ex(probe))
                  << " | D_3 vs C_1 diff = " << std::abs(u_d3 - u_c1) << "\n";
        check(std::abs(u_d3 - u_ex(probe)) < 2e-4, "2a Triangle inhomogeneous Robin accuracy");
        check(std::abs(u_d3 - u_c1) < 1e-12, "2a Triangle D_3 vs Full C_1 equivalence");
    }

    // 2b. Levitin-Parnovski / Khalile-Pankrashkin 60-degree Corner-Bound Eigenvalue:
    //     E_1(equilateral triangle, -alpha) -> -alpha^2 / sin^2(pi/6) = -4 * alpha^2!
    //     (Notice: for homogeneous Robin BC q - alpha*u = 0, q is continuous at every vertex!)
    for (double alpha : {2.5, 4.0}) {
        const double lam_asymp = 2.0 * alpha;  // sqrt(4 * alpha^2) = 2*alpha
        const double E_asymp = -4.0 * alpha * alpha;
        // For finite triangle of side L = 2*sqrt(3), E_1 is slightly below -4*alpha^2!
        const double lam_bem = locate_polygon_robin_lambda1(
            cell_mesh, d3, alpha, lam_asymp - 0.15, lam_asymp + 0.35);
        const double E1_bem = -lam_bem * lam_bem;
        const double ratio_to_asymp = E1_bem / E_asymp;

        std::cout << "  2b Triangle alpha=" << std::fixed << std::setprecision(1) << alpha
                  << " | -alpha^2/sin^2(pi/6) = " << std::setprecision(3) << E_asymp
                  << " | BEM E_1 = " << std::setprecision(5) << E1_bem
                  << " (ratio = " << std::setprecision(4) << ratio_to_asymp << ")\n";
        check(ratio_to_asymp > 0.98 && ratio_to_asymp < 1.05,
              "2b Triangle corner-bound eigenvalue matches -4*alpha^2 (Levitin-Parnovski)");
        check(E1_bem < -2.5 * alpha * alpha, "2b Triangle E_1 strictly more negative than Square -2*alpha^2");
    }
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  Polygon & Sharp-Corner Robin Laplacian Test Suite (Square D_4, Triangle D_3)\n";
    std::cout << "=============================================================================\n";

    test_square_robin();
    test_equilateral_triangle_robin();

    std::cout << "\n=============================================================================\n";
    std::cout << "  POLYGON ROBIN TESTS: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
