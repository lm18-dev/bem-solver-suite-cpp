#include "bem/bessel.hpp"
#include "bem/forcing.hpp"
#include "bem/geometry.hpp"
#include "bem/kernels.hpp"
#include "bem/solver.hpp"
#include "bem/symmetry.hpp"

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

void check_near(double a, double b, double tol, const std::string& msg) {
    const double err = std::abs(a - b);
    if (err <= tol) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << " (got=" << std::setprecision(15) << a
                  << ", expected=" << b << ", err=" << err << ", tol=" << tol << ")\n";
    }
}

void check_near_c(Complex a, Complex b, double tol, const std::string& msg) {
    const double err = std::abs(a - b);
    if (err <= tol) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << " (got=" << std::setprecision(12) << a
                  << ", expected=" << b << ", err=" << err << ", tol=" << tol << ")\n";
    }
}

/// Star-shaped curve r(theta) = R0 + amp * cos(m * theta), which has exact D_m symmetry.
Vec2 star_point(double theta, int lobes, double amp, double r0 = 1.0) {
    const double r = r0 + amp * std::cos(static_cast<double>(lobes) * theta);
    return {r * std::cos(theta), r * std::sin(theta)};
}

std::vector<Vec2> sample_star_full(std::size_t n_pts, int lobes, double amp, double r0 = 1.0) {
    std::vector<Vec2> pts(n_pts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double th = kTwoPi * static_cast<double>(i) / static_cast<double>(n_pts);
        pts[i] = star_point(th, lobes, amp, r0);
    }
    return pts;
}

std::vector<Vec2> sample_star_cell(std::size_t n_cell_pts, const SymmetryGroup& grp,
                                   int lobes, double amp, double r0 = 1.0) {
    std::vector<Vec2> pts(n_cell_pts);
    if (grp.is_cyclic_only) {
        for (std::size_t i = 0; i < n_cell_pts; ++i) {
            const double th = grp.cell_angle * static_cast<double>(i) /
                              static_cast<double>(n_cell_pts);
            pts[i] = star_point(th, lobes, amp, r0);
        }
    } else {
        for (std::size_t i = 0; i < n_cell_pts; ++i) {
            const double th = grp.cell_angle * static_cast<double>(i) /
                              static_cast<double>(n_cell_pts - 1);
            pts[i] = star_point(th, lobes, amp, r0);
        }
    }
    return pts;
}

// =============================================================================
// TEST 1: Complex Bessel & Hankel Accuracy (Wronskian, Zeros, Smooth Split)
// =============================================================================
void test_bessel_hankel() {
    std::cout << "--- Test 1: Complex Bessel & Hankel Functions ---\n";

    // High-precision zeros of J_0(x)
    const double j0_zeros[5] = {
        2.4048255576957727686,
        5.5200781102863106496,
        8.6537279129110122170,
        11.7915344390142816138,
        14.9309177084877859478
    };
    for (int i = 0; i < 5; ++i) {
        check_near_c(bessel_J0(Complex(j0_zeros[i], 0.0)), Complex(0.0, 0.0), 1e-13,
                     "J_0 zero #" + std::to_string(i + 1));
    }

    // Known modified Bessel values: (i/4)*H_0^(1)(i*x) = (1/2pi)*K_0(x)
    // K_0(1.0) = 0.42102443824070833333, K_1(1.0) = 0.60190723019723457474
    // K_0(6.0) = 0.0012439943280131903,  K_1(6.0) = 0.0013439197187255174
    check_near_c(Complex(0.0, 0.25) * hankel_H0_1(Complex(0.0, 1.0)),
                 Complex(0.42102443824070833333 / kTwoPi, 0.0), 1e-14, "K_0(1) via H_0^(1)(i)");
    check_near_c(-0.5 * kPi * hankel_H1_1(Complex(0.0, 1.0)),
                 Complex(0.60190723019723457474, 0.0), 1e-14, "K_1(1) via H_1^(1)(i)");
    check_near_c(Complex(0.0, 0.25) * hankel_H0_1(Complex(0.0, 6.0)),
                 Complex(0.00124399432801312 / kTwoPi, 0.0), 1e-14, "K_0(6) via H_0^(1)(6i)");
    check_near_c(-0.5 * kPi * hankel_H1_1(Complex(0.0, 6.0)),
                 Complex(0.00134391971773551, 0.0), 1e-14, "K_1(6) via H_1^(1)(6i)");

    // Exact Wronskian J_0(z)*Y_1(z) - J_1(z)*Y_0(z) = -2/(pi*z) across real, imag, complex z
    const std::vector<Complex> test_z = {
        {0.02, 0.0}, {1.3, 0.0}, {4.49, 0.0}, {4.51, 0.0}, {9.5, 0.0}, {22.0, 0.0},
        {0.0, 0.5},  {0.0, 4.49}, {0.0, 4.51}, {0.0, 10.0},
        {1.8, 1.2},  {4.0, 2.0},  {5.0, 1.5},  {10.0, 3.0}
    };
    for (std::size_t idx = 0; idx < test_z.size(); ++idx) {
        const Complex z = test_z[idx];
        const Complex wr_jy = bessel_J0(z) * bessel_Y1(z) - bessel_J1(z) * bessel_Y0(z);
        const Complex expected_jy = Complex(-2.0 / kPi, 0.0) / z;
        check_near_c(wr_jy, expected_jy, 1e-12 * std::max(1.0, std::abs(expected_jy)),
                     "Wronskian(J, Y) at idx " + std::to_string(idx));

        const Complex wr_hj = hankel_H0_1(z) * bessel_J1(z) - hankel_H1_1(z) * bessel_J0(z);
        const Complex expected_hj = Complex(0.0, 2.0 / kPi) / z;
        check_near_c(wr_hj, expected_hj, 1e-12 * std::max(1.0, std::abs(expected_hj)),
                     "Wronskian(H^(1), J) at idx " + std::to_string(idx));
    }

    // Verify smooth-split identities for K_G, K_H, K_V across threshold
    const std::vector<Complex> ks = {{2.3, 0.0}, {0.0, 2.1}, {1.8, 0.7}};
    const std::vector<double> rs = {1e-4, 0.5, 2.0, 3.5};
    for (Complex k : ks) {
        for (double r : rs) {
            const Vec2 rv{r, 0.0};
            const Vec2 nv{1.0, 0.0};
            const Complex KG_rec = (1.0 / kTwoPi) * bessel_J0(k * r) * std::log(r) +
                                   helmholtz_G_smooth(k, r);
            check_near_c(KG_rec, kernel_G(rv, k), 1e-13, "K_G smooth split");

            const Complex KH_rec = Complex(1.0 / (kTwoPi * r), 0.0) -
                                   (k / kTwoPi) * bessel_J1(k * r) * std::log(r) +
                                   helmholtz_H_smooth_factor(k, r) * r;
            check_near_c(KH_rec, kernel_H(rv, nv, k), 1e-11 * std::max(1.0, 1.0 / r),
                         "K_H smooth split");

            const Complex KV_rec = -(r / (4.0 * kPi * k)) * bessel_J1(k * r) * std::log(r) +
                                   helmholtz_V_smooth(k, r);
            check_near_c(KV_rec, kernel_V(rv, k), 1e-13, "K_V smooth split");
        }
    }
}

// =============================================================================
// TEST 2: Exact Helmholtz RBF Basis Functions ((nabla^2 + k^2) u_hat = r^{2n} ln r)
// =============================================================================
void test_helmholtz_rbf_basis() {
    std::cout << "--- Test 2: Exact Helmholtz RBF Particular Solution Basis ---\n";

    const std::vector<std::pair<Complex, bool>> cases = {
        {Complex(2.4, 0.0), false},
        {Complex(2.4, 0.0), true},
        {Complex(0.0, 2.8), true},
        {Complex(0.0, 2.8), false},
        {Complex(1.9, 0.9), true},
        {Complex(0.05, 0.0), false},
        {Complex(0.0, 0.0), false}
    };
    const std::vector<double> test_r = {0.35, 1.2, 2.4};
    const double h = 1e-4;

    for (const auto& item : cases) {
        const Complex k = item.first;
        const bool use_hankel = item.second;
        for (double r : test_r) {
            // Check Quartic TPS: (nabla^2 + k^2) u_hat_2 = r^4 * ln(r)
            auto u2 = [&](double rv) {
                return eval_quartic_tps_helmholtz_basis(rv, k, use_hankel).first;
            };
            const auto [u0, gfac] = eval_quartic_tps_helmholtz_basis(r, k, use_hankel);
            const Complex ur = (u2(r + h) - u2(r - h)) / (2.0 * h);
            const Complex urr = (u2(r + h) - 2.0 * u0 + u2(r - h)) / (h * h);
            const Complex helm_op = urr + ur / r + (k * k) * u0;
            const Complex expected_f(r * r * r * r * std::log(r), 0.0);

            check_near_c(gfac * r, ur, 1e-6 * std::max(1.0, std::abs(ur)),
                         "Quartic TPS radial derivative check");
            check_near_c(helm_op, expected_f, 2e-5 * std::max(1.0, std::abs(u0) + std::abs(expected_f)),
                         "Quartic TPS (nabla^2 + k^2) u_hat_2 == r^4 ln r");

            // Check Quadratic TPS: (nabla^2 + k^2) u_hat_1 = r^2 * ln(r)
            auto u1 = [&](double rv) {
                return eval_quadratic_tps_helmholtz_basis(rv, k, use_hankel).first;
            };
            const auto [v0, vgfac] = eval_quadratic_tps_helmholtz_basis(r, k, use_hankel);
            const Complex vr = (u1(r + h) - u1(r - h)) / (2.0 * h);
            const Complex vrr = (u1(r + h) - 2.0 * v0 + u1(r - h)) / (h * h);
            const Complex helm_op1 = vrr + vr / r + (k * k) * v0;
            const Complex expected_f1(r * r * std::log(r), 0.0);

            check_near_c(vgfac * r, vr, 1e-6 * std::max(1.0, std::abs(vr)),
                         "Quadratic TPS radial derivative check");
            check_near_c(helm_op1, expected_f1, 2e-5 * std::max(1.0, std::abs(v0) + std::abs(expected_f1)),
                         "Quadratic TPS (nabla^2 + k^2) u_hat_1 == r^2 ln r");
        }
    }

    // Verify exact continuity across the |k*r| = 4.5 series/closed-form threshold!
    for (bool use_hankel : {false, true}) {
        const Complex k(2.5, 0.6);
        const double r_lo = 4.4999 / std::abs(k);
        const double r_hi = 4.5001 / std::abs(k);
        const auto [u_lo, g_lo] = eval_quartic_tps_helmholtz_basis(r_lo, k, use_hankel);
        const auto [u_hi, g_hi] = eval_quartic_tps_helmholtz_basis(r_hi, k, use_hankel);
        const double dr = r_hi - r_lo;
        check_near_c(u_hi - u_lo, g_lo * r_lo * dr, 1e-6 * std::max(1.0, std::abs(u_lo)),
                     "Quartic TPS continuity across |k*r|=4.5");
    }
}

// =============================================================================
// TEST 3: Homogeneous Helmholtz Convergence (Linear O(h^2) & Quadratic O(h^4))
// =============================================================================
void test_homogeneous_convergence() {
    std::cout << "--- Test 3: Homogeneous Helmholtz Convergence (Linear & Quadratic) ---\n";

    // Exact oblique plane wave: u(x,y) = exp(i * k * (x cos a + y sin a))
    const Complex k(2.1, 0.0);
    const double alpha = 0.65;
    const Vec2 dir{std::cos(alpha), std::sin(alpha)};
    auto u_exact = [&](const Vec2& p) -> Complex {
        return std::exp(Complex(0.0, 1.0) * k * dir.dot(p));
    };
    auto grad_exact = [&](const Vec2& p) -> std::pair<Complex, Complex> {
        const Complex ik_u = Complex(0.0, 1.0) * k * u_exact(p);
        return {ik_u * dir.x, ik_u * dir.y};
    };

    const Vec2 probe{0.31, -0.27};
    const Complex u_ref = u_exact(probe);

    // Linear convergence on 3-lobed curved flower (r = 1 + 0.12 cos(3 theta))
    std::vector<double> lin_err;
    for (std::size_t n_elem : {24, 48, 96}) {
        const auto pts = sample_star_full(n_elem, 3, 0.12);
        const BoundaryMesh mesh = build_mesh_linear(pts);
        std::vector<BCType> bc(n_elem, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv(1, std::vector<Complex>(n_elem));
        for (std::size_t i = 0; i < n_elem; ++i) bv[0][i] = u_exact(mesh.nodes[i]);

        const ComplexBoundarySolution sol = find_helmholtz_unknowns_complex(mesh, bc, bv, k);
        const Complex u_num = find_helmholtz_domain_complex(mesh, sol, probe);
        lin_err.push_back(std::abs(u_num - u_ref));
    }
    const double p_lin = std::log2(lin_err[1] / lin_err[2]);
    std::cout << "  Linear interior error (N=24,48,96): " << lin_err[0] << ", " << lin_err[1]
              << ", " << lin_err[2] << " (order = " << std::fixed << std::setprecision(2) << p_lin
              << ")\n";
    check(p_lin > 1.85 && lin_err[2] < 2e-3, "Linear Helmholtz O(h^2) convergence");

    // Quadratic convergence on 3-lobed curved flower
    std::vector<double> quad_u_err, quad_q_err;
    for (std::size_t n_elem : {12, 24, 48}) {
        const auto pts = sample_star_full(2 * n_elem, 3, 0.12);
        const BoundaryMesh mesh = build_mesh_quadratic(pts);
        const auto normals = compute_nodal_outward_normals(mesh);
        std::vector<BCType> bc(2 * n_elem, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv(1, std::vector<Complex>(2 * n_elem));
        for (std::size_t i = 0; i < 2 * n_elem; ++i) bv[0][i] = u_exact(mesh.nodes[i]);

        const ComplexBoundarySolution sol = find_helmholtz_unknowns_complex(mesh, bc, bv, k);
        const Complex u_num = find_helmholtz_domain_complex(mesh, sol, probe);
        quad_u_err.push_back(std::abs(u_num - u_ref));

        double max_qe = 0.0;
        for (std::size_t i = 0; i < 2 * n_elem; ++i) {
            const auto [gx, gy] = grad_exact(mesh.nodes[i]);
            const Complex q_ref = gx * normals[i].x + gy * normals[i].y;
            max_qe = std::max(max_qe, std::abs(sol.q[0][i] - q_ref));
        }
        quad_q_err.push_back(max_qe);
    }
    const double p_quad_u = std::log2(quad_u_err[1] / quad_u_err[2]);
    const double p_quad_q = std::log2(quad_q_err[1] / quad_q_err[2]);
    std::cout << "  Quadratic interior error (Ne=12,24,48): " << std::scientific << quad_u_err[0]
              << ", " << quad_u_err[1] << ", " << quad_u_err[2]
              << " (order = " << std::fixed << p_quad_u << ")\n";
    std::cout << "  Quadratic flux error     (Ne=12,24,48): " << std::scientific << quad_q_err[0]
              << ", " << quad_q_err[1] << ", " << quad_q_err[2]
              << " (order = " << std::fixed << p_quad_q << ")\n";
    check(p_quad_u > 3.7 && quad_u_err[2] < 2e-6, "Quadratic Helmholtz O(h^4) interior convergence");
    check(p_quad_q > 3.5 && quad_q_err[2] < 1e-3, "Quadratic Helmholtz flux convergence");
}

// =============================================================================
// TEST 4: Symmetry-Reduced vs Full-Mesh Equivalence (C_s, C_3, C_4, D_3 T2/T3, D_4, D_6)
// =============================================================================
void test_symmetry_equivalence() {
    std::cout << "--- Test 4: Symmetry-Reduced vs Full-Mesh Equivalence (Dirichlet/Mixed/Robin) ---\n";

    // Non-symmetric complex Helmholtz field: sum of two plane waves + exterior Hankel point source
    const Complex k(2.15, 0.25);
    const Vec2 ext_src{2.4, -1.7};
    auto u_exact = [&](const Vec2& p) -> Complex {
        return std::exp(Complex(0.0, 1.0) * k * (0.8 * p.x + 0.6 * p.y)) +
               Complex(0.4, -0.7) * std::exp(Complex(0.0, 1.0) * k * (-0.3 * p.x + 0.9539392014169457 * p.y)) +
               Complex(0.5, 0.2) * hankel_H0_1(k * (p - ext_src).norm());
    };
    auto grad_exact = [&](const Vec2& p) -> std::pair<Complex, Complex> {
        const Complex e1 = Complex(0.0, 1.0) * k *
                           std::exp(Complex(0.0, 1.0) * k * (0.8 * p.x + 0.6 * p.y));
        const double s2y = 0.9539392014169457;
        const Complex e2 = Complex(0.4, -0.7) * Complex(0.0, 1.0) * k *
                           std::exp(Complex(0.0, 1.0) * k * (-0.3 * p.x + s2y * p.y));
        const Vec2 r = p - ext_src;
        const double rn = r.norm();
        const Complex dh = -Complex(0.5, 0.2) * k * hankel_H1_1(k * rn) / rn;
        return {0.8 * e1 - 0.3 * e2 + dh * r.x, 0.6 * e1 + s2y * e2 + dh * r.y};
    };

    struct SymCase {
        std::string label;
        SymmetryGroup group;
        int lobes;
        std::size_t elems_per_cell;
        int bc_mode;  // 0: Dirichlet, 1: Mixed D/N, 2: Mixed D/N/Robin
    };

    const std::vector<SymCase> cases = {
        {"C_s (Mixed)",           SymmetryGroup::ReflectionX(),   1, 6, 1},
        {"C_3 (Dirichlet)",       SymmetryGroup::Cyclic(3),       3, 4, 0},
        {"C_4 (Robin/Impedance)", SymmetryGroup::Cyclic(4),       4, 6, 2},
        {"D_3 Table 2 Complex",   SymmetryGroup::Dihedral3Complex(), 3, 4, 1},
        {"D_3 Table 3 Real",      SymmetryGroup::Dihedral(3),     3, 4, 2},
        {"D_4 (Mixed)",           SymmetryGroup::Dihedral(4),     4, 3, 1},
        {"D_6 (Robin/Impedance)", SymmetryGroup::Dihedral(6),     6, 2, 2}
    };

    const Vec2 probe{-0.33, 0.41};

    for (const auto& sc : cases) {
        const std::size_t nG = sc.group.order();
        const std::size_t n_cell_pts =
            sc.group.is_cyclic_only ? (2 * sc.elems_per_cell) : (2 * sc.elems_per_cell + 1);
        const std::size_t n_full_elems = nG * sc.elems_per_cell;

        const BoundaryMesh cell_mesh = build_mesh_quadratic(
            sample_star_cell(n_cell_pts, sc.group, sc.lobes, 0.14), sc.group);
        const BoundaryMesh full_mesh = build_mesh_quadratic(
            sample_star_full(2 * n_full_elems, sc.lobes, 0.14), SymmetryGroup::None());

        const auto cell_normals = compute_nodal_outward_normals(cell_mesh, sc.group);
        const auto full_normals = compute_nodal_outward_normals(full_mesh);

        auto assign_bc = [&](std::size_t local_idx) -> BCType {
            if (sc.bc_mode == 0) return BCType::Dirichlet;
            if (sc.bc_mode == 1) return (local_idx % 2 == 0) ? BCType::Dirichlet : BCType::Neumann;
            if (local_idx % 3 == 0) return BCType::Dirichlet;
            if (local_idx % 3 == 1) return BCType::Neumann;
            return BCType::Robin;
        };

        const Complex sigma_val = Complex(0.3, -1.0) * k;  // acoustic impedance sigma = (0.3 - i)*k

        // Setup cell BCs & BVs
        std::vector<BCType> cell_bc(n_cell_pts);
        std::vector<Complex> cell_sig(n_cell_pts, sigma_val);
        std::vector<std::vector<Complex>> cell_bv(nG, std::vector<Complex>(n_cell_pts));
        for (std::size_t j = 0; j < n_cell_pts; ++j) {
            cell_bc[j] = assign_bc(j);
            for (std::size_t g = 0; g < nG; ++g) {
                const Vec2 pt = sc.group.ops[g].apply(cell_mesh.nodes[j]);
                const Vec2 n_out = sc.group.ops[g].apply(cell_normals[j]);
                const Complex uv = u_exact(pt);
                const auto [gx, gy] = grad_exact(pt);
                const Complex qv = gx * n_out.x + gy * n_out.y;
                if (cell_bc[j] == BCType::Dirichlet) cell_bv[g][j] = uv;
                else if (cell_bc[j] == BCType::Neumann) cell_bv[g][j] = qv;
                else cell_bv[g][j] = qv + cell_sig[j] * uv;
            }
        }

        // Match full-mesh BCs to each orbit node identically (exact orbit search handles cyclic wrap)!
        const std::size_t N_full = full_mesh.num_nodes();
        std::vector<BCType> full_bc(N_full, BCType::Dirichlet);
        std::vector<Complex> full_sig(N_full, sigma_val);
        std::vector<std::vector<Complex>> full_bv(1, std::vector<Complex>(N_full));
        for (std::size_t fi = 0; fi < N_full; ++fi) {
            const Vec2 pt = full_mesh.nodes[fi];
            std::size_t match_j = 0;
            double best_d = 1e300;
            for (std::size_t g = 0; g < nG; ++g) {
                for (std::size_t j = 0; j < n_cell_pts; ++j) {
                    const double d = (sc.group.ops[g].apply(cell_mesh.nodes[j]) - pt).norm();
                    if (d < best_d) { best_d = d; match_j = j; }
                }
            }
            full_bc[fi] = cell_bc[match_j];
            const Complex uv = u_exact(pt);
            const auto [gx, gy] = grad_exact(pt);
            const Complex qv = gx * full_normals[fi].x + gy * full_normals[fi].y;
            if (full_bc[fi] == BCType::Dirichlet) full_bv[0][fi] = uv;
            else if (full_bc[fi] == BCType::Neumann) full_bv[0][fi] = qv;
            else full_bv[0][fi] = qv + full_sig[fi] * uv;
        }

        const ComplexBoundarySolution sol_sym = find_helmholtz_unknowns_complex(
            cell_mesh, cell_bc, cell_bv, k, sc.group, {}, cell_sig);
        const ComplexBoundarySolution sol_full = find_helmholtz_unknowns_complex(
            full_mesh, full_bc, full_bv, k, SymmetryGroup::None(), {}, full_sig);

        // Compare boundary u, q across ALL orbit copies!
        double max_diff = 0.0;
        for (std::size_t g = 0; g < nG; ++g) {
            for (std::size_t j = 0; j < n_cell_pts; ++j) {
                const Vec2 pt = sc.group.ops[g].apply(cell_mesh.nodes[j]);
                std::size_t fi_match = 0;
                double best_d = 1e300;
                for (std::size_t fi = 0; fi < N_full; ++fi) {
                    const double d = (full_mesh.nodes[fi] - pt).norm();
                    if (d < best_d) { best_d = d; fi_match = fi; }
                }
                max_diff = std::max(max_diff, std::abs(sol_sym.u[g][j] - sol_full.u[0][fi_match]));
                max_diff = std::max(max_diff, std::abs(sol_sym.q[g][j] - sol_full.q[0][fi_match]));
            }
        }

        const Complex u_dom_sym = find_helmholtz_domain_complex(cell_mesh, sol_sym, probe, sc.group);
        const Complex u_dom_full = find_helmholtz_domain_complex(full_mesh, sol_full, probe);
        const double dom_diff = std::abs(u_dom_sym - u_dom_full);
        const double exact_err = std::abs(u_dom_sym - u_exact(probe));

        std::cout << "  " << std::left << std::setw(22) << sc.label
                  << " | bnd diff = " << std::scientific << std::setprecision(2) << max_diff
                  << " | dom diff = " << dom_diff
                  << " | exact err = " << exact_err << "\n";
        check(max_diff < 1e-11, sc.label + " boundary symmetry vs full match");
        check(dom_diff < 1e-11, sc.label + " interior symmetry vs full match");
        check(exact_err < 2e-3, sc.label + " interior exact accuracy");
    }
}

// =============================================================================
// TEST 5: Exact Boundary-Only Inhomogeneous Helmholtz (Off-Resonant & Resonant!)
// =============================================================================
void test_exact_eigenmode_forcing() {
    std::cout << "--- Test 5: Exact Boundary-Only Eigenmode Forcing (Off-Resonant & Resonant) ---\n";

    const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);
    const std::size_t elems_per_cell = 6;
    const std::size_t n_cell = 2 * elems_per_cell + 1;
    const BoundaryMesh cell_mesh = build_mesh_quadratic(sample_star_cell(n_cell, d3, 3, 0.14), d3);
    const BoundaryMesh full_mesh = build_mesh_quadratic(sample_star_full(12 * elems_per_cell, 3, 0.14));
    const Vec2 probe{0.28, -0.35};

    // 5a. Off-resonant harmonic forcing (mu = 0, k = 1.85): f = (1+2i) + 2x - 3y + (x^2 - y^2)
    {
        const Complex k(1.85, 0.0);
        auto f_func = [](const Vec2& p) -> Complex {
            return Complex(1.0, 2.0) + 2.0 * p.x - 3.0 * p.y + (p.x * p.x - p.y * p.y);
        };
        auto grad_f = [](const Vec2& p) -> std::pair<Complex, Complex> {
            return {Complex(2.0 + 2.0 * p.x, 0.0), Complex(-3.0 - 2.0 * p.y, 0.0)};
        };
        auto u_exact = [&](const Vec2& p) -> Complex {
            return std::exp(Complex(0.0, 1.0) * k * (0.6 * p.x - 0.8 * p.y)) + f_func(p) / (k * k);
        };

        const auto forcing_cell = make_eigenmode_forcing(cell_mesh, d3, Complex(0.0, 0.0), f_func, grad_f);
        const auto forcing_full = make_eigenmode_forcing(full_mesh, SymmetryGroup::None(),
                                                         Complex(0.0, 0.0), f_func, grad_f);

        std::vector<BCType> bc_cell(n_cell, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_cell(d3.order(), std::vector<Complex>(n_cell));
        for (std::size_t g = 0; g < d3.order(); ++g)
            for (std::size_t j = 0; j < n_cell; ++j)
                bv_cell[g][j] = u_exact(d3.ops[g].apply(cell_mesh.nodes[j]));

        std::vector<BCType> bc_full(full_mesh.num_nodes(), BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_full(1, std::vector<Complex>(full_mesh.num_nodes()));
        for (std::size_t i = 0; i < full_mesh.num_nodes(); ++i) bv_full[0][i] = u_exact(full_mesh.nodes[i]);

        const auto sol_sym = find_helmholtz_unknowns_complex(cell_mesh, bc_cell, bv_cell, k, d3, forcing_cell);
        const auto sol_full = find_helmholtz_unknowns_complex(full_mesh, bc_full, bv_full, k,
                                                              SymmetryGroup::None(), forcing_full);

        const Complex u_sym = find_helmholtz_domain_complex(cell_mesh, sol_sym, probe, d3, forcing_cell);
        const Complex u_full = find_helmholtz_domain_complex(full_mesh, sol_full, probe,
                                                             SymmetryGroup::None(), forcing_full);
        std::cout << "  5a Off-resonant harmonic (mu=0, k=1.85): err=" << std::scientific
                  << std::abs(u_sym - u_exact(probe)) << ", D3-vs-C1 diff="
                  << std::abs(u_sym - u_full) << "\n";
        check(std::abs(u_sym - u_exact(probe)) < 1e-5, "5a off-resonant harmonic accuracy");
        check(std::abs(u_sym - u_full) < 1e-11, "5a off-resonant harmonic D3 == C1");
    }

    // 5b. Off-resonant plane-wave forcing (mu = 1.25, k = 2.65)
    {
        const Complex k(2.65, 0.0);
        const Complex mu(1.25, 0.0);
        const Vec2 dm{0.8, 0.6};
        auto f_func = [&](const Vec2& p) -> Complex {
            return std::exp(Complex(0.0, 1.0) * mu * dm.dot(p));
        };
        auto grad_f = [&](const Vec2& p) -> std::pair<Complex, Complex> {
            const Complex c = Complex(0.0, 1.0) * mu * f_func(p);
            return {c * dm.x, c * dm.y};
        };
        auto u_exact = [&](const Vec2& p) -> Complex {
            return Complex(1.2, -0.5) * std::exp(Complex(0.0, 1.0) * k * (-0.5 * p.x + 0.8660254037844386 * p.y)) +
                   f_func(p) / (k * k - mu * mu);
        };

        const auto forcing_cell = make_eigenmode_forcing(cell_mesh, d3, mu, f_func, grad_f);
        std::vector<BCType> bc_cell(n_cell, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_cell(d3.order(), std::vector<Complex>(n_cell));
        for (std::size_t g = 0; g < d3.order(); ++g)
            for (std::size_t j = 0; j < n_cell; ++j)
                bv_cell[g][j] = u_exact(d3.ops[g].apply(cell_mesh.nodes[j]));

        const auto sol_sym = find_helmholtz_unknowns_complex(cell_mesh, bc_cell, bv_cell, k, d3, forcing_cell);
        const Complex u_sym = find_helmholtz_domain_complex(cell_mesh, sol_sym, probe, d3, forcing_cell);
        std::cout << "  5b Off-resonant wave (mu=1.25, k=2.65):  err=" << std::scientific
                  << std::abs(u_sym - u_exact(probe)) << "\n";
        check(std::abs(u_sym - u_exact(probe)) < 5e-5, "5b off-resonant plane-wave accuracy");
    }

    // 5c. RESONANT forcing (mu == k == 1.95): (nabla^2 + k^2) f = 0 using meta-Helmholtz K_V^(k), K_W^(k)!
    // Exact particular solution of (nabla^2 + k^2) u_p = exp(i*k*(d.x)) is (d.x)/(2*i*k) * exp(i*k*(d.x))!
    {
        const Complex k(1.95, 0.0);
        const Vec2 dk{0.6, 0.8};
        auto f_func = [&](const Vec2& p) -> Complex {
            return std::exp(Complex(0.0, 1.0) * k * dk.dot(p));
        };
        auto grad_f = [&](const Vec2& p) -> std::pair<Complex, Complex> {
            const Complex c = Complex(0.0, 1.0) * k * f_func(p);
            return {c * dk.x, c * dk.y};
        };
        auto u_exact = [&](const Vec2& p) -> Complex {
            const double s = dk.dot(p);
            const Complex u_hom = Complex(0.7, 0.3) * std::exp(Complex(0.0, 1.0) * k * (-0.8 * p.x + 0.6 * p.y));
            const Complex u_part = (s / (Complex(0.0, 2.0) * k)) * std::exp(Complex(0.0, 1.0) * k * s);
            return u_hom + u_part;
        };

        const auto forcing_cell = make_eigenmode_forcing(cell_mesh, d3, k, f_func, grad_f);
        const auto forcing_full = make_eigenmode_forcing(full_mesh, SymmetryGroup::None(), k, f_func, grad_f);

        std::vector<BCType> bc_cell(n_cell, BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_cell(d3.order(), std::vector<Complex>(n_cell));
        for (std::size_t g = 0; g < d3.order(); ++g)
            for (std::size_t j = 0; j < n_cell; ++j)
                bv_cell[g][j] = u_exact(d3.ops[g].apply(cell_mesh.nodes[j]));

        std::vector<BCType> bc_full(full_mesh.num_nodes(), BCType::Dirichlet);
        std::vector<std::vector<Complex>> bv_full(1, std::vector<Complex>(full_mesh.num_nodes()));
        for (std::size_t i = 0; i < full_mesh.num_nodes(); ++i) bv_full[0][i] = u_exact(full_mesh.nodes[i]);

        const auto sol_sym = find_helmholtz_unknowns_complex(cell_mesh, bc_cell, bv_cell, k, d3, forcing_cell);
        const auto sol_full = find_helmholtz_unknowns_complex(full_mesh, bc_full, bv_full, k,
                                                              SymmetryGroup::None(), forcing_full);

        const Complex u_sym = find_helmholtz_domain_complex(cell_mesh, sol_sym, probe, d3, forcing_cell);
        const Complex u_full = find_helmholtz_domain_complex(full_mesh, sol_full, probe,
                                                             SymmetryGroup::None(), forcing_full);
        std::cout << "  5c Resonant meta-Helmholtz (mu=k=1.95):  err=" << std::scientific
                  << std::abs(u_sym - u_exact(probe)) << ", D3-vs-C1 diff="
                  << std::abs(u_sym - u_full) << "\n";
        check(std::abs(u_sym - u_exact(probe)) < 2e-5, "5c resonant meta-Helmholtz K_V/K_W accuracy");
        check(std::abs(u_sym - u_full) < 1e-11, "5c resonant meta-Helmholtz D3 == C1");
    }
}

// =============================================================================
// TEST 6: General Arbitrary Inhomogeneous Helmholtz (Symmetry-Reduced RBF + BEM)
// =============================================================================
void test_general_inhomogeneous_helmholtz() {
    std::cout << "--- Test 6: General Arbitrary Inhomogeneous Helmholtz (Symmetry RBF + BEM) ---\n";

    // 6a. Exact equivalence between fit_symmetric() and fit() on D_6 for oscillatory,
    //     modified (imaginary k), and damped complex k!
    {
        const SymmetryGroup d6 = SymmetryGroup::Dihedral(6);
        const BoundaryMesh cell_mesh = build_mesh_quadratic(sample_star_cell(9, d6, 6, 0.12), d6);
        auto cell_centers = cell_mesh.nodes;
        const auto cell_int = generate_cell_interior_points(cell_mesh, d6, 3);
        cell_centers.insert(cell_centers.end(), cell_int.begin(), cell_int.end());

        std::vector<Vec2> full_centers;
        for (std::size_t g = 0; g < d6.order(); ++g)
            for (const Vec2& p : cell_centers) full_centers.push_back(d6.ops[g].apply(p));

        auto f_arb = [](const Vec2& p) -> Complex {
            return Complex(std::exp(0.5 * p.x - 0.3 * p.y) * std::sin(1.4 * p.x + 0.7 * p.y),
                           std::cos(1.2 * p.x - 0.9 * p.y) + 0.4 * p.x * p.y * p.y);
        };

        const Vec2 probe{0.37, -0.29};
        const Vec2 nrm{0.6, 0.8};
        for (Complex k : {Complex(2.3, 0.0), Complex(0.0, 2.6), Complex(1.8, 0.9), Complex(0.0, 0.0)}) {
            const auto ps_sym = HelmholtzParticularSolution::fit_symmetric(cell_centers, d6, k, f_arb);
            const auto ps_full = HelmholtzParticularSolution::fit(full_centers, k, f_arb);
            const double du = std::abs(ps_sym.eval_u(probe) - ps_full.eval_u(probe));
            const double dq = std::abs(ps_sym.eval_q(probe, nrm) - ps_full.eval_q(probe, nrm));
            check(du < 1e-10 && dq < 1e-10, "6a fit_symmetric == fit on D6");
        }
        std::cout << "  6a fit_symmetric == fit on D_6 verified across real, imag, complex, and k=0.\n";
    }

    // Helper for manufactured general inhomogeneous solution:
    //   u(x,y) = exp(a*x + b*y) * sin(c*x + d*y) + i * cos(p*x + q*y)
    //   nabla^2 u = [(a^2 + b^2 - c^2 - d^2)*sin + 2*(a*c + b*d)*cos]*exp
    //             - i * (p^2 + q^2) * cos(p*x + q*y)
    auto run_manufactured = [&](const std::string& label, const SymmetryGroup& grp, int lobes,
                                std::size_t elems_per_cell, Complex k, bool use_robin) {
        const double a = 0.45, b = -0.35, cx = 1.25, cy = 0.75, px = 0.95, py = -1.15;
        auto u_exact = [&](const Vec2& p) -> Complex {
            const double e = std::exp(a * p.x + b * p.y);
            const double re = e * std::sin(cx * p.x + cy * p.y);
            const double im = std::cos(px * p.x + py * p.y);
            return {re, im};
        };
        auto grad_exact = [&](const Vec2& p) -> std::pair<Complex, Complex> {
            const double e = std::exp(a * p.x + b * p.y);
            const double s = std::sin(cx * p.x + cy * p.y);
            const double c = std::cos(cx * p.x + cy * p.y);
            const double gx_re = e * (a * s + cx * c);
            const double gy_re = e * (b * s + cy * c);
            const double s2 = std::sin(px * p.x + py * p.y);
            return {{gx_re, -px * s2}, {gy_re, -py * s2}};
        };
        auto f_func = [&](const Vec2& p) -> Complex {
            const double e = std::exp(a * p.x + b * p.y);
            const double s = std::sin(cx * p.x + cy * p.y);
            const double c = std::cos(cx * p.x + cy * p.y);
            const double lap_re =
                e * ((a * a + b * b - cx * cx - cy * cy) * s + 2.0 * (a * cx + b * cy) * c);
            const double lap_im = -(px * px + py * py) * std::cos(px * p.x + py * p.y);
            return Complex(lap_re, lap_im) + (k * k) * u_exact(p);
        };

        const std::size_t nG = grp.order();
        const std::size_t n_cell = 2 * elems_per_cell + 1;
        const BoundaryMesh cell_mesh =
            build_mesh_quadratic(sample_star_cell(n_cell, grp, lobes, 0.13), grp);
        const BoundaryMesh full_mesh =
            build_mesh_quadratic(sample_star_full(2 * nG * elems_per_cell, lobes, 0.13));

        const auto cell_normals = compute_nodal_outward_normals(cell_mesh, grp);
        const auto full_normals = compute_nodal_outward_normals(full_mesh);
        const Complex sig_val = Complex(0.5, -1.0) * (std::abs(k) > 0.1 ? k : Complex(1.0, 0.0));

        std::vector<BCType> cell_bc(n_cell);
        std::vector<Complex> cell_sig(n_cell, sig_val);
        std::vector<std::vector<Complex>> cell_bv(nG, std::vector<Complex>(n_cell));
        for (std::size_t j = 0; j < n_cell; ++j) {
            if (use_robin) {
                cell_bc[j] = (j % 2 == 0) ? BCType::Robin : BCType::Dirichlet;
            } else {
                cell_bc[j] = (j % 3 == 1) ? BCType::Neumann : BCType::Dirichlet;
            }
            for (std::size_t g = 0; g < nG; ++g) {
                const Vec2 pt = grp.ops[g].apply(cell_mesh.nodes[j]);
                const Vec2 n_out = grp.ops[g].apply(cell_normals[j]);
                const Complex uv = u_exact(pt);
                const auto [gx, gy] = grad_exact(pt);
                const Complex qv = gx * n_out.x + gy * n_out.y;
                if (cell_bc[j] == BCType::Dirichlet) cell_bv[g][j] = uv;
                else if (cell_bc[j] == BCType::Neumann) cell_bv[g][j] = qv;
                else cell_bv[g][j] = qv + cell_sig[j] * uv;
            }
        }

        const std::size_t N_full = full_mesh.num_nodes();
        std::vector<BCType> full_bc(N_full);
        std::vector<Complex> full_sig(N_full, sig_val);
        std::vector<std::vector<Complex>> full_bv(1, std::vector<Complex>(N_full));
        for (std::size_t fi = 0; fi < N_full; ++fi) {
            const Vec2 pt = full_mesh.nodes[fi];
            const Vec2 x0 = grp.map_to_fundamental_cell(pt).x0;
            std::size_t match_j = 0;
            double best_d = 1e300;
            for (std::size_t j = 0; j < n_cell; ++j) {
                const double d = (cell_mesh.nodes[j] - x0).norm();
                if (d < best_d) { best_d = d; match_j = j; }
            }
            full_bc[fi] = cell_bc[match_j];
            const Complex uv = u_exact(pt);
            const auto [gx, gy] = grad_exact(pt);
            const Complex qv = gx * full_normals[fi].x + gy * full_normals[fi].y;
            if (full_bc[fi] == BCType::Dirichlet) full_bv[0][fi] = uv;
            else if (full_bc[fi] == BCType::Neumann) full_bv[0][fi] = qv;
            else full_bv[0][fi] = qv + full_sig[fi] * uv;
        }

        // Use identical interior cloud for exact sym-vs-full equivalence check
        const std::vector<Vec2> int_cloud = generate_interior_points(cell_mesh, grp, 4);

        const auto sol_sym = solve_helmholtz_general_complex(
            cell_mesh, cell_bc, cell_bv, k, f_func, grp, int_cloud, cell_sig);
        const auto sol_full = solve_helmholtz_general_complex(
            full_mesh, full_bc, full_bv, k, f_func, SymmetryGroup::None(), int_cloud, full_sig);

        const std::vector<Vec2> probes = {{0.0, 0.0}, {0.32, -0.26}, {-0.41, 0.35}, {0.15, 0.52}};
        double max_exact_err = 0.0;
        double max_sym_diff = 0.0;
        for (const Vec2& pr : probes) {
            const Complex u_s = find_helmholtz_general_domain_complex(cell_mesh, sol_sym, pr, grp);
            const Complex u_f = find_helmholtz_general_domain_complex(full_mesh, sol_full, pr);
            max_exact_err = std::max(max_exact_err, std::abs(u_s - u_exact(pr)));
            max_sym_diff = std::max(max_sym_diff, std::abs(u_s - u_f));
        }

        std::cout << "  " << std::left << std::setw(32) << label
                  << " | max exact err = " << std::scientific << std::setprecision(2) << max_exact_err
                  << " | sym-vs-full diff = " << max_sym_diff << "\n";
        check(max_exact_err < 2e-4, label + " interior exact accuracy");
        check(max_sym_diff < 1e-9, label + " sym-vs-full equivalence");
    };

    // 6b. Oscillatory Helmholtz (real k = 2.1) on D_6 with Mixed D/N BCs
    run_manufactured("6b Oscillatory k=2.1 (D_6 Mixed)", SymmetryGroup::Dihedral(6), 6, 3,
                     Complex(2.1, 0.0), false);

    // 6c. Modified / Screened Helmholtz (k = 2.5i, nabla^2 u - 6.25 u = f) on D_4
    run_manufactured("6c Modified k=2.5i (D_4 Mixed)", SymmetryGroup::Dihedral(4), 4, 4,
                     Complex(0.0, 2.5), false);

    // 6d. Damped Complex Helmholtz (k = 2.0 + 0.8i) on D_3 with Robin/Impedance BCs
    run_manufactured("6d Damped k=2+0.8i (D_3 Robin)", SymmetryGroup::Dihedral(3), 3, 5,
                     Complex(2.0, 0.8), true);

    // 6e. Smooth k -> 0 Poisson limit (k = 1e-4 & k = 0) on D_3
    run_manufactured("6e Small-k limit k=1e-4 (D_3)", SymmetryGroup::Dihedral(3), 3, 5,
                     Complex(1e-4, 0.0), false);
    run_manufactured("6f Exact Poisson limit k=0 (D_3)", SymmetryGroup::Dihedral(3), 3, 5,
                     Complex(0.0, 0.0), false);
}

}  // namespace

int main() {
    std::cout << "=====================================================================\n";
    std::cout << "  2D Inhomogeneous Helmholtz BEM Test Suite (Lobry & Broche Symmetry)\n";
    std::cout << "=====================================================================\n";

    test_bessel_hankel();
    test_helmholtz_rbf_basis();
    test_homogeneous_convergence();
    test_symmetry_equivalence();
    test_exact_eigenmode_forcing();
    test_general_inhomogeneous_helmholtz();

    std::cout << "\n=====================================================================\n";
    std::cout << "  PASSED: " << g_passed << "   |   FAILED: " << g_failed << "\n";
    std::cout << "=====================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
