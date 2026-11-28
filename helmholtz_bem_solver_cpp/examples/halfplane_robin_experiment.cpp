/**
 * @file halfplane_robin_experiment.cpp
 * @brief Experimental verification of the 2D Half-Plane Robin Laplacian & Inhomogeneous
 *        Helmholtz problem using Lobry & Broche C_s reflection symmetry decomposition!
 *
 * Domain: Right half-plane R^2_+ = { (x, y) : x > 0 } with boundary x = 0
 *         (outward unit normal n = (-1, 0), so du/dn = -du/dx).
 *
 * Robin Boundary Condition on x = 0:
 *         du/dn + sigma * u = -du/dx + sigma * u = 0.
 *
 * Reference Theoretical Solutions (exact Fourier-transform Robin resolvent & Green's function):
 *   1. Robin Laplacian Resolvent Green's function on R^2_+:
 *        (-Delta + lambda^2) G_sigma(x, x0) = delta(x - x0)  <=>  (nabla^2 - lambda^2) G = -delta
 *        G_sigma(x, y; x0, y0; lambda)
 *          = (1/2pi)*K_0(lambda*|x - x0|) + (1/2pi)*K_0(lambda*|x - x0_img|)
 *            - (sigma/pi) * int_0^inf [exp(-gamma*(x + x0)) / (gamma*(gamma + sigma))]
 *                                      * cos(xi*(y - y0)) dxi,
 *        where gamma(xi) = sqrt(xi^2 + lambda^2).
 *      - Repulsive Robin (sigma > 0):   spec(-Delta_sigma) = [0, inf), R(xi) < 1.
 *      - Neumann limit   (sigma = 0):   R(xi) = +1 (positive image).
 *      - Attractive Robin (sigma = -alpha < 0, Exner-Krejcirik-Pankrashkin regime):
 *        spec(-Delta_{-alpha}) = [-alpha^2, inf) due to boundary-guided modes exp(-alpha*x + i*xi*y).
 *        For lambda > alpha, R(xi) = (gamma + alpha)/(gamma - alpha) > 1 (surface amplification!).
 *
 *   2. Inhomogeneous Robin Laplacian with Non-Symmetric Localized Gaussian Forcing:
 *        (nabla^2 - lambda^2) u = -g(x, y),  g(x, y) = exp(-((x-x0)^2 + (y-y0)^2) / (2*w^2))
 *      solved on truncated semi-disks D_R^+ (x > 0, x^2 + y^2 < R^2) using C_s reflection
 *      symmetry (SymmetryGroup::ReflectionX()) across y = 0, testing:
 *        (a) Exponential convergence to the unbounded half-plane solution as R increases;
 *        (b) Exact C_s vs Full C_1 equivalence (~1e-14) for non-symmetric forcing (y0 != 0);
 *        (c) Both repulsive (sigma > 0) and attractive (sigma < 0) boundary amplification!
 *
 *   3. Oscillatory Acoustic Impedance Half-Plane (Chandler-Wilde, 1997):
 *        (nabla^2 + k^2) u = f,  -du/dx - i*k*beta*u = 0 on x = 0,
 *      verifying both the exact Fresnel impedance reflection coefficient R(theta) = (cos t - beta)/(cos t + beta)
 *      and Chandler-Wilde's evanescent surface wave u_surf = exp(-i*k*beta*x + i*k*sqrt(1-beta^2)*y)!
 */

#include "bem/bessel.hpp"
#include "bem/forcing.hpp"
#include "bem/geometry.hpp"
#include "bem/solver.hpp"
#include "bem/symmetry.hpp"

#include <algorithm>
#include <chrono>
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

/// Overflow-free scaled complementary error function erfcx(z) = exp(z^2) * erfc(z) for z >= 0.
double erfcx_pos(double z) {
    if (z <= 4.0) {
        return std::exp(z * z) * std::erfc(z);
    }
    // Laplace continued fraction for erfcx(z) = (1/sqrt(pi)) * 1 / (z + (1/2)/(z + 1/(z + (3/2)/...)))
    double cf = 0.0;
    for (int n = 24; n >= 1; --n) {
        cf = (0.5 * static_cast<double>(n)) / (z + cf);
    }
    return (1.0 / std::sqrt(kPi)) / (z + cf);
}

/// Real modified Bessel functions K_0(x), K_1(x) via our 15-digit Hankel module:
///   K_0(x) = (i*pi/2) * H_0^(1)(i*x),  K_1(x) = -(pi/2) * H_1^(1)(i*x).
double bessel_K0(double x) {
    return (Complex(0.0, 0.5 * kPi) * hankel_H0_1(Complex(0.0, x))).real();
}
double bessel_K1(double x) {
    return (-0.5 * kPi * hankel_H1_1(Complex(0.0, x))).real();
}

// =============================================================================
// Reference 1: Exact Half-Plane Robin Resolvent Green's Function G_sigma(x, x0; lambda)
// =============================================================================
// Computes the smooth reflected/reaction part G_refl = G_sigma - (1/2pi)*K_0(lambda*|x - x0|):
//   G_refl(x, y; x0, y0) = (1/2pi)*K_0(lambda*|x - x0_img|)
//                        - (sigma/pi) * int_0^inf [exp(-gamma*(x+x0)) / (gamma*(gamma+sigma))]
//                                                  * cos(xi*(y - y0)) dxi.
// Requires x + x0 > 0 and lambda + sigma > 0 (i.e., -lambda^2 strictly below essential spectrum!).
double exact_halfplane_robin_green_refl(const Vec2& pt, const Vec2& src,
                                        double lambda, double sigma) {
    const double sx = pt.x + src.x;
    const double dy = pt.y - src.y;
    const double r_img = std::hypot(sx, dy);
    const double image_term = (1.0 / kTwoPi) * bessel_K0(lambda * r_img);

    if (std::abs(sigma) < 1e-15) {
        return image_term;  // Pure Neumann: exact positive image
    }

    // Substitute xi = lambda * sinh(t) -> gamma = lambda * cosh(t), dxi / gamma = dt!
    // Integral becomes:
    //   int_0^inf [exp(-lambda * sx * cosh(t)) / (lambda * cosh(t) + sigma)]
    //             * cos(lambda * dy * sinh(t)) dt
    // Exponentially decaying in t (double-exponential decay exp(-c * e^t))!
    // Uniform trapezoidal rule on [0, t_max] converges to ~1e-15 in ~120 steps!
    const double t_max = std::asinh(std::max(15.0, 45.0 / std::max(0.2, lambda * sx)));
    constexpr int kN = 400;
    const double h = t_max / static_cast<double>(kN);

    double sum = 0.5 * (std::exp(-lambda * sx) / (lambda + sigma));  // t = 0, weight 1/2
    for (int m = 1; m <= kN; ++m) {
        const double t = static_cast<double>(m) * h;
        const double ch = std::cosh(t);
        const double sh = std::sinh(t);
        const double arg = lambda * sx * ch;
        if (arg > 700.0) break;
        sum += (std::exp(-arg) / (lambda * ch + sigma)) * std::cos(lambda * dy * sh);
    }
    const double corr = (sigma / kPi) * h * sum;
    return image_term - corr;
}

double exact_halfplane_robin_green_total(const Vec2& pt, const Vec2& src,
                                         double lambda, double sigma) {
    const double r = (pt - src).norm();
    return (1.0 / kTwoPi) * bessel_K0(lambda * r) +
           exact_halfplane_robin_green_refl(pt, src, lambda, sigma);
}

// =============================================================================
// Reference 2: Exact Half-Plane Robin Solution for Localized Gaussian Source
//   (-Delta + lambda^2) u = exp(-((x - x0)^2 + (y - y0)^2) / (2*w^2))  in x > 0
//   (-du/dx + sigma * u)|_{x=0} = 0
// =============================================================================
double exact_halfplane_robin_gaussian(const Vec2& pt, const Vec2& src,
                                      double w, double lambda, double sigma) {
    const double x = pt.x;
    const double y = pt.y;
    const double x0 = src.x;
    const double y0 = src.y;
    const double inv_sqrt2_w = 1.0 / (std::sqrt(2.0) * w);
    const double pre_x = w * std::sqrt(0.5 * kPi);
    const double w2 = w * w;
    const double dx = x - x0;
    const double dx2_norm = 0.5 * (dx * dx) / w2;
    const double x02_norm = 0.5 * (x0 * x0) / w2;

    // For each xi >= 0, compute the real symmetric 1D x-integral multiplied by
    // Gaussian y-transform weight sqrt(2*pi)*w * exp(-0.5 * w^2 * xi^2):
    auto eval_mode = [&](double xi) -> double {
        const double gam = std::sqrt(xi * xi + lambda * lambda);
        const double gw2 = gam * w2;

        // I1 = int_0^x exp(-gam*(x - x')) exp(-(x'-x0)^2/(2w^2)) dx'
        const double u0 = (x0 + gw2) * inv_sqrt2_w;  // always > 0
        const double ux = (x0 - x + gw2) * inv_sqrt2_w;
        double I1 = 0.0;
        if (ux >= 0.0) {
            I1 = pre_x * (std::exp(-dx2_norm) * erfcx_pos(ux) -
                          std::exp(-gam * x - x02_norm) * erfcx_pos(u0));
        } else {
            I1 = pre_x * (2.0 * std::exp(-gam * dx + 0.5 * gam * gw2) -
                          std::exp(-dx2_norm) * erfcx_pos(-ux) -
                          std::exp(-gam * x - x02_norm) * erfcx_pos(u0));
        }

        // I2 = int_x^inf exp(-gam*(x' - x)) exp(-(x'-x0)^2/(2w^2)) dx'
        const double vx = (dx + gw2) * inv_sqrt2_w;
        double I2 = 0.0;
        if (vx >= 0.0) {
            I2 = pre_x * std::exp(-dx2_norm) * erfcx_pos(vx);
        } else {
            I2 = pre_x * (2.0 * std::exp(gam * dx + 0.5 * gam * gw2) -
                          std::exp(-dx2_norm) * erfcx_pos(-vx));
        }

        // I3 = int_0^inf exp(-gam*(x + x')) exp(-(x'-x0)^2/(2w^2)) dx'
        const double v0 = (-x0 + gw2) * inv_sqrt2_w;
        double I3 = 0.0;
        if (v0 >= 0.0) {
            I3 = pre_x * std::exp(-gam * x - x02_norm) * erfcx_pos(v0);
        } else {
            I3 = pre_x * (2.0 * std::exp(-gam * (x + x0) + 0.5 * gam * gw2) -
                          std::exp(-gam * x - x02_norm) * erfcx_pos(-v0));
        }

        const double R_coeff = (gam - sigma) / (gam + sigma);
        const double u_hat_mag = (0.5 / gam) * (I1 + I2 + R_coeff * I3);
        const double gauss_y = std::sqrt(kTwoPi) * w * std::exp(-0.5 * w2 * xi * xi);
        return u_hat_mag * gauss_y * std::cos(xi * (y - y0));
    };

    // Because integrand decays as exp(-0.5 * w^2 * xi^2), xi_max = 10 / w gives < 1e-22 truncation!
    const double xi_max = 10.0 / w;
    constexpr int kN = 320;
    const double h = xi_max / static_cast<double>(kN);

    double sum = 0.5 * eval_mode(0.0);
    for (int m = 1; m <= kN; ++m) {
        sum += eval_mode(static_cast<double>(m) * h);
    }
    // u(x, y) = (1 / 2pi) * int_{-inf}^{inf} ... = (1 / pi) * int_0^{inf} ...
    return (h / kPi) * sum;
}

// =============================================================================
// Semi-Disk Mesh Builder for Truncated Right Half-Plane D_R^+ = {x > 0, r < R}
//   - SymmetryGroup::ReflectionX() (C_s): fundamental cell Gamma_0 is Quadrant I:
//       1) Quarter-circle arc from (R, 0) CCW to (0, R)  (n_arc quadratic elements)
//       2) Straight Robin wall from (0, R) down to (0, 0) (n_wall quadratic elements)
//     Note: wall elements are graded toward the origin for high accuracy near the source!
//   - SymmetryGroup::None() (Full C_1): full CCW boundary of D_R^+.
// =============================================================================
struct SemiDiskMesh {
    BoundaryMesh mesh;
    std::vector<bool> on_robin_wall;  ///< true for interior nodes of straight wall x == 0
};

SemiDiskMesh build_semidisk_cell_Cs(double R, std::size_t n_arc, std::size_t n_wall) {
    const SymmetryGroup cs = SymmetryGroup::ReflectionX();
    std::vector<Vec2> pts;
    std::vector<bool> is_wall;
    pts.reserve(2 * (n_arc + n_wall) + 1);
    is_wall.reserve(2 * (n_arc + n_wall) + 1);

    // 1. Quarter-circle arc: theta from 0 to pi/2
    for (std::size_t i = 0; i < 2 * n_arc; ++i) {
        const double th = (0.5 * kPi) * static_cast<double>(i) / static_cast<double>(2 * n_arc);
        pts.push_back({R * std::cos(th), R * std::sin(th)});
        is_wall.push_back(false);
    }
    // Corner at (0, R) -> kept on arc side (Dirichlet) to avoid normal jump at 90-deg corner
    pts.push_back({0.0, R});
    is_wall.push_back(false);

    // 2. Straight Robin wall x = 0: y from R down to 0 (graded quadratically toward y = 0!)
    //    y(s) = R * (0.4 * s + 0.6 * s^2) for s from 1 down to 0
    auto wall_y = [&](double s) { return R * (0.4 * s + 0.6 * s * s); };
    for (std::size_t i = 1; i <= 2 * n_wall; ++i) {
        const double s = 1.0 - static_cast<double>(i) / static_cast<double>(2 * n_wall);
        pts.push_back({0.0, wall_y(s)});
        is_wall.push_back(true);  // includes (0, 0) where boundary is smooth straight x = 0!
    }

    return {build_mesh_quadratic(pts, cs), is_wall};
}

SemiDiskMesh build_semidisk_full_C1(double R, std::size_t n_arc, std::size_t n_wall) {
    // Full CCW closed boundary of D_R^+:
    //   1) Semicircle arc from (0, -R) -> (R, 0) -> (0, +R)   (2*n_arc elements)
    //   2) Straight wall from (0, +R) -> (0, 0) -> (0, -R)    (2*n_wall elements)
    std::vector<Vec2> pts;
    std::vector<bool> is_wall;
    pts.reserve(4 * (n_arc + n_wall));
    is_wall.reserve(4 * (n_arc + n_wall));

    auto wall_y = [&](double s) { return R * (0.4 * s + 0.6 * s * s); };

    // Arc: theta from -pi/2 to +pi/2 (excluding end +pi/2 which starts wall)
    for (std::size_t i = 0; i < 4 * n_arc; ++i) {
        const double th = -0.5 * kPi + kPi * static_cast<double>(i) / static_cast<double>(4 * n_arc);
        pts.push_back({R * std::cos(th), R * std::sin(th)});
        is_wall.push_back(false);
    }
    // Corner at (0, +R)
    pts.push_back({0.0, R});
    is_wall.push_back(false);

    // Upper wall: (0, R) -> (0, 0)
    for (std::size_t i = 1; i <= 2 * n_wall; ++i) {
        const double s = 1.0 - static_cast<double>(i) / static_cast<double>(2 * n_wall);
        pts.push_back({0.0, wall_y(s)});
        is_wall.push_back(true);
    }
    // Lower wall: (0, 0) -> (0, -R) (excluding (0, -R) which is index 0!)
    for (std::size_t i = 1; i < 2 * n_wall; ++i) {
        const double s = static_cast<double>(i) / static_cast<double>(2 * n_wall);
        pts.push_back({0.0, -wall_y(s)});
        is_wall.push_back(true);
    }

    return {build_mesh_quadratic(pts, SymmetryGroup::None()), is_wall};
}

/// Generates a C_s-symmetric interior RBF cloud with a fixed-resolution dense patch over
/// the localized Gaussian source support (r <= 2.3) plus sparse outer rings up to R, so
/// increasing truncation radius R does NOT coarsen RBF resolution on the source!
std::vector<Vec2> build_semidisk_cell_interior_pts(double R, int n_rad_inner, int n_ang) {
    std::vector<Vec2> pts;
    const double r_core = std::min(2.3, 0.88 * R);
    for (int ir = 1; ir <= n_rad_inner; ++ir) {
        const double r = r_core * static_cast<double>(ir) / static_cast<double>(n_rad_inner);
        for (int ia = 0; ia <= n_ang; ++ia) {
            const double th = (0.5 * kPi) * (static_cast<double>(ia) / static_cast<double>(n_ang + 1));
            pts.push_back({r * std::cos(th), r * std::sin(th)});
        }
    }
    if (R > r_core + 0.5) {
        const int n_outer = 2;
        for (int io = 1; io <= n_outer; ++io) {
            const double frac = static_cast<double>(io) / static_cast<double>(n_outer + 1);
            const double r = r_core + frac * (R - r_core);
            for (int ia = 0; ia <= 4; ++ia) {
                const double th = (0.5 * kPi) * (static_cast<double>(ia) / 5.0);
                pts.push_back({r * std::cos(th), r * std::sin(th)});
            }
        }
    }
    return pts;
}

}  // namespace

int main() {
    std::cout << "=============================================================================\n";
    std::cout << "  2D Half-Plane Robin Laplacian & Helmholtz Experiment (C_s Symmetry BEM)\n";
    std::cout << "=============================================================================\n\n";

    // =========================================================================
    // STEP 0: Independent Self-Verification of the Reference Analytical Formulas
    // =========================================================================
    {
        std::cout << "[Step 0] Independent PDE & Robin-BC Self-Check of Theoretical Reference\n";
        const Vec2 src{1.0, 0.35};
        const double w = 0.35;
        const double lambda = 2.0;
        const double h = 1e-4;

        for (double sigma : {+1.5, 0.0, -1.2}) {
            // Check PDE (-Delta + lambda^2) u = g at interior point (0.85, -0.25)
            const Vec2 p{0.85, -0.25};
            const double u0 = exact_halfplane_robin_gaussian(p, src, w, lambda, sigma);
            const double uxx = (exact_halfplane_robin_gaussian({p.x + h, p.y}, src, w, lambda, sigma) -
                                2.0 * u0 +
                                exact_halfplane_robin_gaussian({p.x - h, p.y}, src, w, lambda, sigma)) / (h * h);
            const double uyy = (exact_halfplane_robin_gaussian({p.x, p.y + h}, src, w, lambda, sigma) -
                                2.0 * u0 +
                                exact_halfplane_robin_gaussian({p.x, p.y - h}, src, w, lambda, sigma)) / (h * h);
            const double g_val = std::exp(-((p.x - src.x) * (p.x - src.x) + (p.y - src.y) * (p.y - src.y)) / (2.0 * w * w));
            const double pde_res = std::abs(-(uxx + uyy) + lambda * lambda * u0 - g_val);

            // Check Robin BC (-du/dx + sigma * u)|_{x=0} = 0 at (0, 0.25) using 2nd-order one-sided FD
            const double y_wall = 0.25;
            const double uw0 = exact_halfplane_robin_gaussian({0.0, y_wall}, src, w, lambda, sigma);
            const double uw1 = exact_halfplane_robin_gaussian({h, y_wall}, src, w, lambda, sigma);
            const double uw2 = exact_halfplane_robin_gaussian({2.0 * h, y_wall}, src, w, lambda, sigma);
            const double dudx = (-3.0 * uw0 + 4.0 * uw1 - uw2) / (2.0 * h);
            const double bc_res = std::abs(-dudx + sigma * uw0);

            // Check Green's function Robin BC at (0, 0.25)
            const double g0 = exact_halfplane_robin_green_total({0.0, y_wall}, src, lambda, sigma);
            const double g1 = exact_halfplane_robin_green_total({h, y_wall}, src, lambda, sigma);
            const double g2 = exact_halfplane_robin_green_total({2.0 * h, y_wall}, src, lambda, sigma);
            const double dgdx = (-3.0 * g0 + 4.0 * g1 - g2) / (2.0 * h);
            const double g_bc_res = std::abs(-dgdx + sigma * g0);

            std::cout << "  sigma = " << std::showpos << std::fixed << std::setprecision(1) << sigma
                      << std::noshowpos << " | PDE res = " << std::scientific << std::setprecision(2)
                      << pde_res << " | Gauss BC res = " << bc_res
                      << " | Green BC res = " << g_bc_res << "\n";
            check(pde_res < 1e-6, "Reference Gaussian PDE residual");
            check(bc_res < 1e-7, "Reference Gaussian Robin BC residual");
            check(g_bc_res < 1e-7, "Reference Green Robin BC residual");
        }
        std::cout << "\n";
    }

    // =========================================================================
    // EXPERIMENT 1: Exact Half-Plane Robin Green's Function (Pure Boundary-Only BEM!)
    //   Point source at x0 = (1.0, 0.4) -> solve for reaction field u_refl satisfying:
    //     (nabla^2 - lambda^2) u_refl = 0  in D_R^+,
    //     (-du_refl/dx + sigma*u_refl) = -(-du_inc/dx + sigma*u_inc) on x = 0,
    //     u_refl = 0 (homogeneous artificial far-field!) on r = R.
    //   Compares Repulsive (sigma=+1.5), Neumann (sigma=0), Dirichlet-like (sigma=+100),
    //   and Attractive Exner-Krejcirik-Pankrashkin (sigma=-1.2) vs exact Fourier integral!
    // =========================================================================
    {
        std::cout << "[Experiment 1] Half-Plane Robin Green's Function Reaction Field (lambda = 2.0)\n";
        std::cout << "               Source at (1.0, 0.4), truncated semi-disk R = 6.5 (u_refl = 0 on r = R)\n";
        std::cout << "               Solved via C_s Reflection Symmetry vs Full C_1!\n";

        const double R = 6.5;
        const double lambda = 2.0;
        const Complex k(0.0, lambda);  // k^2 = -lambda^2
        const Vec2 src{1.0, 0.4};      // off-axis -> breaks y -> -y symmetry, uses BOTH A1 & A2!
        const SymmetryGroup cs = SymmetryGroup::ReflectionX();

        const SemiDiskMesh sd_cell = build_semidisk_cell_Cs(R, 14, 18);
        const SemiDiskMesh sd_full = build_semidisk_full_C1(R, 14, 18);
        const std::size_t N0 = sd_cell.mesh.num_nodes();
        const std::size_t N_full = sd_full.mesh.num_nodes();

        auto u_inc = [&](const Vec2& p) -> double {
            return (1.0 / kTwoPi) * bessel_K0(lambda * (p - src).norm());
        };
        auto du_inc_dn_wall = [&](const Vec2& p) -> double {
            // On x = 0, n = (-1, 0), so du_inc/dn = -du_inc/dx.
            // d/dx [K_0(lam*r)/(2pi)] = -(lam/(2pi)) * K_1(lam*r) * (x - x0)/r
            // => -du_inc/dx = +(lam/(2pi)) * K_1(lam*r) * (0 - x0)/r = -(lam/(2pi)) * K_1(lam*r) * x0/r
            const Vec2 d = p - src;
            const double r = d.norm();
            return (lambda / kTwoPi) * bessel_K1(lambda * r) * (d.x / r);
        };

        const std::vector<Vec2> probes = {{0.25, 0.40}, {0.60, -0.35}, {1.40, 0.15}, {0.15, -0.10}};

        for (double sigma : {+1.5, 0.0, +100.0, -1.2}) {
            std::vector<BCType> bc_cell(N0);
            std::vector<double> sig_cell(N0, sigma);
            std::vector<std::vector<double>> bv_cell(cs.order(), std::vector<double>(N0, 0.0));
            for (std::size_t j = 0; j < N0; ++j) {
                bc_cell[j] = sd_cell.on_robin_wall[j] ? BCType::Robin : BCType::Dirichlet;
                for (std::size_t g = 0; g < cs.order(); ++g) {
                    const Vec2 pt = cs.ops[g].apply(sd_cell.mesh.nodes[j]);
                    if (bc_cell[j] == BCType::Robin) {
                        bv_cell[g][j] = -(du_inc_dn_wall(pt) + sigma * u_inc(pt));
                    } else {
                        // Homogeneous artificial truncation u_refl = 0 on r = R!
                        bv_cell[g][j] = 0.0;
                    }
                }
            }

            std::vector<BCType> bc_full(N_full);
            std::vector<double> sig_full(N_full, sigma);
            std::vector<std::vector<double>> bv_full(1, std::vector<double>(N_full, 0.0));
            for (std::size_t i = 0; i < N_full; ++i) {
                bc_full[i] = sd_full.on_robin_wall[i] ? BCType::Robin : BCType::Dirichlet;
                if (bc_full[i] == BCType::Robin) {
                    bv_full[0][i] = -(du_inc_dn_wall(sd_full.mesh.nodes[i]) +
                                      sigma * u_inc(sd_full.mesh.nodes[i]));
                } else {
                    bv_full[0][i] = 0.0;
                }
            }

            const auto sol_cs = find_helmholtz_unknowns(sd_cell.mesh, bc_cell, bv_cell, k, cs, {}, sig_cell);
            const auto sol_c1 = find_helmholtz_unknowns(sd_full.mesh, bc_full, bv_full, k,
                                                        SymmetryGroup::None(), {}, sig_full);

            double max_theory_err = 0.0;
            double max_sym_diff = 0.0;
            for (const Vec2& pr : probes) {
                const double u_cs = find_helmholtz_domain(sd_cell.mesh, sol_cs, pr, cs);
                const double u_c1 = find_helmholtz_domain(sd_full.mesh, sol_c1, pr);
                const double u_ref = exact_halfplane_robin_green_refl(pr, src, lambda, sigma);
                max_theory_err = std::max(max_theory_err, std::abs(u_cs - u_ref));
                max_sym_diff = std::max(max_sym_diff, std::abs(u_cs - u_c1));
            }

            const double wall_total =
                u_inc({0.0, 0.4}) + sol_cs.u[0][N0 - 1];  // sample value on wall near y=0
            const double probe0_ref = exact_halfplane_robin_green_refl(probes[0], src, lambda, sigma);
            const double probe0_bem = find_helmholtz_domain(sd_cell.mesh, sol_cs, probes[0], cs);

            std::cout << "  sigma = " << std::setw(6) << std::showpos << std::fixed
                      << std::setprecision(1) << sigma << std::noshowpos
                      << " | G_refl(0.25,0.4): BEM=" << std::setprecision(7) << probe0_bem
                      << " vs Exact=" << probe0_ref
                      << " | max err=" << std::scientific << std::setprecision(2) << max_theory_err
                      << " | C_s vs C_1=" << max_sym_diff << "\n";
            (void)wall_total;
            check(max_sym_diff < 1e-12, "Exp 1 C_s vs C_1 equivalence");
            check(max_theory_err < 1e-5, "Exp 1 match against exact half-plane Robin Green's function");
        }
        std::cout << "\n";
    }

    // =========================================================================
    // EXPERIMENT 2: Full Inhomogeneous Robin Laplacian on Half-Plane with
    //               Symmetry-Reduced RBF + C_s BEM — Truncation Convergence &
    //               Attractive Surface-Mode Amplification!
    // =========================================================================
    {
        std::cout << "[Experiment 2] Inhomogeneous Robin Laplacian: (-Delta + lambda^2) u = g(x, y)\n";
        std::cout << "               Localized non-symmetric Gaussian source at (0.9, 0.3), w = 0.35\n";

        const Vec2 src{0.9, 0.3};
        const double w = 0.35;
        const double lambda = 2.0;
        const Complex k(0.0, lambda);
        const SymmetryGroup cs = SymmetryGroup::ReflectionX();

        // Remember our solver solves (nabla^2 + k^2) u = f, so (-Delta + lam^2) u = g <=> f = -g!
        auto f_func = [&](const Vec2& p) -> double {
            const double d2 = (p - src).norm2();
            return -std::exp(-d2 / (2.0 * w * w));
        };

        const std::vector<Vec2> probes = {{0.25, 0.30}, {0.75, 0.15}, {0.50, -0.40}, {1.20, 0.20}};

        // 2a. Repulsive Robin (sigma = +1.5): Truncation radius convergence R = 2.0 -> 3.2 -> 5.0
        //     with homogeneous artificial BC u = 0 on r = R!
        std::cout << "\n  2a. Domain-Truncation Convergence to Unbounded Half-Plane (sigma = +1.5):\n";
        double prev_err = 1e10;
        for (double R : {2.0, 3.2, 5.0}) {
            const SemiDiskMesh sd_cell = build_semidisk_cell_Cs(R, 12, 16);
            const std::size_t N0 = sd_cell.mesh.num_nodes();
            std::vector<BCType> bc_cell(N0);
            std::vector<double> sig_cell(N0, 1.5);
            std::vector<std::vector<double>> bv_cell(cs.order(), std::vector<double>(N0, 0.0));
            for (std::size_t j = 0; j < N0; ++j) {
                bc_cell[j] = sd_cell.on_robin_wall[j] ? BCType::Robin : BCType::Dirichlet;
            }

            const auto cell_int = build_semidisk_cell_interior_pts(R, 9, 8);
            std::vector<Vec2> int_cloud;
            for (std::size_t g = 0; g < cs.order(); ++g)
                for (const Vec2& p : cell_int) int_cloud.push_back(cs.ops[g].apply(p));

            const auto sol = solve_helmholtz_general(sd_cell.mesh, bc_cell, bv_cell, k, f_func, cs,
                                                     int_cloud, sig_cell);
            double max_err = 0.0;
            for (const Vec2& pr : probes) {
                const double u_bem = find_helmholtz_general_domain(sd_cell.mesh, sol, pr, cs);
                const double u_ref = exact_halfplane_robin_gaussian(pr, src, w, lambda, 1.5);
                max_err = std::max(max_err, std::abs(u_bem - u_ref));
            }
            std::cout << "      R = " << std::fixed << std::setprecision(1) << R
                      << " | max err vs unbounded half-plane = " << std::scientific
                      << std::setprecision(3) << max_err << "\n";
            check(max_err < prev_err, "Exp 2a monotonic truncation convergence");
            prev_err = max_err;
        }
        check(prev_err < 1e-4, "Exp 2a repulsive half-plane inhomogeneous accuracy at R=5.0");

        // 2b. Attractive Robin (sigma = -1.2, Exner-Krejcirik-Pankrashkin regime):
        //     Compare C_s vs Full C_1 timing & accuracy, and verify boundary amplification!
        std::cout << "\n  2b. Attractive Robin Boundary Amplification (sigma = -1.2, spec = [-1.44, inf)):\n";
        const double R = 5.5;
        const SemiDiskMesh sd_cell = build_semidisk_cell_Cs(R, 12, 16);
        const SemiDiskMesh sd_full = build_semidisk_full_C1(R, 12, 16);
        const std::size_t N0 = sd_cell.mesh.num_nodes();
        const std::size_t N_full = sd_full.mesh.num_nodes();

        const double sigma_attr = -1.2;
        std::vector<BCType> bc_cell(N0);
        std::vector<double> sig_cell(N0, sigma_attr);
        std::vector<std::vector<double>> bv_cell(cs.order(), std::vector<double>(N0, 0.0));
        for (std::size_t j = 0; j < N0; ++j)
            bc_cell[j] = sd_cell.on_robin_wall[j] ? BCType::Robin : BCType::Dirichlet;

        std::vector<BCType> bc_full(N_full);
        std::vector<double> sig_full(N_full, sigma_attr);
        std::vector<std::vector<double>> bv_full(1, std::vector<double>(N_full, 0.0));
        for (std::size_t i = 0; i < N_full; ++i)
            bc_full[i] = sd_full.on_robin_wall[i] ? BCType::Robin : BCType::Dirichlet;

        const auto cell_int = build_semidisk_cell_interior_pts(R, 9, 8);
        std::vector<Vec2> int_cloud;
        for (std::size_t g = 0; g < cs.order(); ++g)
            for (const Vec2& p : cell_int) int_cloud.push_back(cs.ops[g].apply(p));

        auto t0 = std::chrono::steady_clock::now();
        const auto sol_c1 = solve_helmholtz_general(sd_full.mesh, bc_full, bv_full, k, f_func,
                                                    SymmetryGroup::None(), int_cloud, sig_full);
        auto t1 = std::chrono::steady_clock::now();
        const auto sol_cs = solve_helmholtz_general(sd_cell.mesh, bc_cell, bv_cell, k, f_func, cs,
                                                    int_cloud, sig_cell);
        auto t2 = std::chrono::steady_clock::now();

        const double ms_c1 = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double ms_cs = std::chrono::duration<double, std::milli>(t2 - t1).count();

        double max_err_attr = 0.0;
        double max_sym_diff = 0.0;
        for (const Vec2& pr : probes) {
            const double u_cs = find_helmholtz_general_domain(sd_cell.mesh, sol_cs, pr, cs);
            const double u_c1 = find_helmholtz_general_domain(sd_full.mesh, sol_c1, pr);
            const double u_ref = exact_halfplane_robin_gaussian(pr, src, w, lambda, sigma_attr);
            max_err_attr = std::max(max_err_attr, std::abs(u_cs - u_ref));
            max_sym_diff = std::max(max_sym_diff, std::abs(u_cs - u_c1));
        }

        const double u_wall_attr =
            find_helmholtz_general_domain(sd_cell.mesh, sol_cs, {0.10, 0.30}, cs);
        const double u_wall_attr_ref =
            exact_halfplane_robin_gaussian({0.10, 0.30}, src, w, lambda, sigma_attr);
        const double u_wall_rep_ref =
            exact_halfplane_robin_gaussian({0.10, 0.30}, src, w, lambda, +1.5);

        std::cout << "      Near-wall u(0.1, 0.3): Repulsive(+1.5)=" << std::fixed
                  << std::setprecision(6) << u_wall_rep_ref
                  << "  ->  Attractive(-1.2): BEM=" << u_wall_attr
                  << " vs Exact=" << u_wall_attr_ref
                  << " (amplification " << std::setprecision(2)
                  << (u_wall_attr_ref / u_wall_rep_ref) << "x!)\n";
        std::cout << "      Max err vs exact half-plane = " << std::scientific << std::setprecision(3)
                  << max_err_attr << " | C_s vs C_1 diff = " << max_sym_diff << "\n";
        std::cout << "      Timing: Full C_1 = " << std::fixed << std::setprecision(1) << ms_c1
                  << " ms  |  Sym C_s = " << ms_cs << " ms  (speedup = "
                  << std::setprecision(2) << (ms_c1 / ms_cs) << "x)\n\n";

        check(max_err_attr < 2e-4, "Exp 2b attractive half-plane inhomogeneous accuracy");
        check(max_sym_diff < 1e-12, "Exp 2b C_s vs C_1 equivalence");
        check(u_wall_attr > 2.5 * u_wall_rep_ref, "Exp 2b attractive Robin boundary amplification");
    }

    // =========================================================================
    // EXPERIMENT 3: Oscillatory Acoustic Impedance Half-Plane (Chandler-Wilde 1997)
    //   (nabla^2 + k^2) u = 0,  -du/dx - i*k*beta*u = 0 on x = 0,
    //   Exact superposition of:
    //     (1) Oblique plane wave + exact Fresnel reflection R(theta) = (cos t - beta)/(cos t + beta)
    //     (2) Chandler-Wilde evanescent surface wave exp(-i*k*beta*x + i*k*sqrt(1-beta^2)*y)
    //         for inductive impedance beta = 0.35 - 0.55i (Im(beta) < 0)!
    // =========================================================================
    {
        std::cout << "[Experiment 3] Oscillatory Acoustic Impedance Half-Plane (Chandler-Wilde 1997)\n";
        std::cout << "               k = 2.0, inductive impedance beta = 0.35 - 0.55i (surface wave!)\n";

        const double k_val = 2.0;
        const Complex k(k_val, 0.0);
        const Complex beta(0.35, -0.55);            // Im(beta) < 0 -> supports decaying surface wave!
        const Complex sigma = Complex(0.0, -k_val) * beta;  // du/dn + (-i*k*beta)*u = 0 on x = 0
        const double theta = 0.55;
        const Complex R_fresnel = (std::cos(theta) - beta) / (std::cos(theta) + beta);
        const Complex s_y = std::sqrt(Complex(1.0, 0.0) - beta * beta);

        auto u_exact = [&](const Vec2& p) -> Complex {
            const Complex u_pw =
                std::exp(Complex(0.0, k_val) * (-p.x * std::cos(theta) + p.y * std::sin(theta))) +
                R_fresnel * std::exp(Complex(0.0, k_val) * (p.x * std::cos(theta) + p.y * std::sin(theta)));
            const Complex u_surf =
                Complex(0.6, -0.3) * std::exp(Complex(0.0, k_val) * (-beta * p.x + s_y * p.y));
            return u_pw + u_surf;
        };

        const double R = 2.0;
        const SymmetryGroup cs = SymmetryGroup::ReflectionX();
        const SemiDiskMesh sd_cell = build_semidisk_cell_Cs(R, 14, 14);
        const SemiDiskMesh sd_full = build_semidisk_full_C1(R, 14, 14);
        const std::size_t N0 = sd_cell.mesh.num_nodes();
        const std::size_t N_full = sd_full.mesh.num_nodes();

        std::vector<BCType> bc_cell(N0);
        std::vector<Complex> sig_cell(N0, sigma);
        std::vector<std::vector<Complex>> bv_cell(cs.order(), std::vector<Complex>(N0, 0.0));
        for (std::size_t j = 0; j < N0; ++j) {
            bc_cell[j] = sd_cell.on_robin_wall[j] ? BCType::Robin : BCType::Dirichlet;
            for (std::size_t g = 0; g < cs.order(); ++g) {
                const Vec2 pt = cs.ops[g].apply(sd_cell.mesh.nodes[j]);
                bv_cell[g][j] = (bc_cell[j] == BCType::Robin) ? Complex(0.0, 0.0) : u_exact(pt);
            }
        }

        std::vector<BCType> bc_full(N_full);
        std::vector<Complex> sig_full(N_full, sigma);
        std::vector<std::vector<Complex>> bv_full(1, std::vector<Complex>(N_full, 0.0));
        for (std::size_t i = 0; i < N_full; ++i) {
            bc_full[i] = sd_full.on_robin_wall[i] ? BCType::Robin : BCType::Dirichlet;
            bv_full[0][i] = (bc_full[i] == BCType::Robin) ? Complex(0.0, 0.0)
                                                          : u_exact(sd_full.mesh.nodes[i]);
        }

        const auto sol_cs = find_helmholtz_unknowns_complex(sd_cell.mesh, bc_cell, bv_cell, k, cs,
                                                            {}, sig_cell);
        const auto sol_c1 = find_helmholtz_unknowns_complex(sd_full.mesh, bc_full, bv_full, k,
                                                            SymmetryGroup::None(), {}, sig_full);

        const std::vector<Vec2> probes = {{0.20, 0.45}, {0.65, -0.55}, {1.10, 0.30}};
        double max_err = 0.0, max_sym_diff = 0.0;
        for (const Vec2& pr : probes) {
            const Complex u_cs = find_helmholtz_domain_complex(sd_cell.mesh, sol_cs, pr, cs);
            const Complex u_c1 = find_helmholtz_domain_complex(sd_full.mesh, sol_c1, pr);
            max_err = std::max(max_err, std::abs(u_cs - u_exact(pr)));
            max_sym_diff = std::max(max_sym_diff, std::abs(u_cs - u_c1));
        }

        std::cout << "  Fresnel + Surface-Wave exact error = " << std::scientific
                  << std::setprecision(3) << max_err
                  << " | C_s vs C_1 diff = " << max_sym_diff << "\n\n";
        check(max_err < 1e-4, "Exp 3 Chandler-Wilde Fresnel + surface wave accuracy");
        check(max_sym_diff < 1e-12, "Exp 3 C_s vs C_1 equivalence");
    }

    std::cout << "=============================================================================\n";
    std::cout << "  HALF-PLANE ROBIN EXPERIMENT: PASSED " << g_passed << " | FAILED " << g_failed << "\n";
    std::cout << "=============================================================================\n";
    return (g_failed == 0) ? 0 : 1;
}
