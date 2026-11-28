#include "bem/forcing.hpp"
#include "bem/bessel.hpp"
#include "bem/geometry.hpp"
#include "bem/linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bem {

namespace {

constexpr double kBasisSeriesThreshold = 4.5;

double rbf_psi_quartic(double r2) {
    if (r2 < 1e-28) return 0.0;
    return 0.5 * r2 * r2 * std::log(r2);
}

double rbf_psi_quadratic(double r2) {
    if (r2 < 1e-28) return 0.0;
    return 0.5 * r2 * std::log(r2);
}

double eval_poly_monomial(const Vec2& x, std::size_t k) {
    switch (k) {
        case 0: return 1.0;
        case 1: return x.x;
        case 2: return x.y;
        case 3: return x.x * x.x;
        case 4: return x.x * x.y;
        case 5: return x.y * x.y;
        default: return 0.0;
    }
}

std::vector<Vec2> deduplicate_points(const std::vector<Vec2>& in) {
    std::vector<Vec2> pts;
    pts.reserve(in.size());
    for (const Vec2& p : in) {
        bool dup = false;
        for (const Vec2& q : pts) {
            if ((p - q).norm2() < 1e-18) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            pts.push_back(p);
        }
    }
    return pts;
}

double compute_cloud_diameter(const std::vector<Vec2>& pts) {
    double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
    for (const Vec2& p : pts) {
        min_x = std::min(min_x, p.x);
        max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y);
        max_y = std::max(max_y, p.y);
    }
    return std::hypot(max_x - min_x, max_y - min_y);
}

/// Evaluates the smooth small-k particular solution u_p(x, y) and its gradient (gx, gy)
/// for the polynomial part sum_{r=0}^{P-1} poly_coeff[r] * p_r(x, y), valid all the way
/// down to k == 0 via zero-cancellation power series!
void eval_poly_particular_small_k(const Vec2& pt,
                                  const std::vector<Complex>& c,
                                  Complex k,
                                  bool quartic_tps,
                                  Complex& u_out,
                                  Complex& gx_out,
                                  Complex& gy_out) {
    const double x = pt.x;
    const double y = pt.y;
    const Complex k2 = k * k;

    // 1. p_0 = 1 -> u_{p0} = (1 - J_0(k*r)) / k^2 = sum_{m=1}^inf (-1)^{m-1} (k^{2m-2} r^{2m}) / (4^m (m!)^2)
    {
        const double r2 = x * x + y * y;
        Complex term(r2 / 4.0, 0.0);
        Complex u0 = term;
        Complex gfac(0.5, 0.0);  // (1/r) d(u0)/dr: m=1 gives 2*r/(4*r) = 1/2
        Complex gterm(0.5, 0.0);
        for (int m = 2; m <= 24; ++m) {
            const double dm = static_cast<double>(m);
            const Complex step = (-k2 * r2) / (4.0 * dm * dm);
            term *= step;
            u0 += term;
            gterm *= (-k2 * r2) / (4.0 * dm * (dm - 1.0));
            gfac += gterm;
            if (std::abs(term) < 1e-17 * std::max(1.0, std::abs(u0))) break;
        }
        u_out += c[0] * u0;
        gx_out += c[0] * gfac * x;
        gy_out += c[0] * gfac * y;
    }

    // Helper: S1(s) = (s - sin(k*s)/k) / k^2 = sum_{m=1}^inf (-1)^{m-1} k^{2m-2} s^{2m+1} / (2m+1)!
    //   S1'(s) = (1 - cos(k*s)) / k^2 = sum_{m=1}^inf (-1)^{m-1} k^{2m-2} s^{2m} / (2m)!
    auto eval_S1 = [&](double s) -> std::pair<Complex, Complex> {
        const double s2 = s * s;
        Complex t_u(s * s2 / 6.0, 0.0);
        Complex t_d(s2 / 2.0, 0.0);
        Complex su = t_u;
        Complex sd = t_d;
        for (int m = 2; m <= 24; ++m) {
            const double d2m = static_cast<double>(2 * m);
            t_u *= (-k2 * s2) / (d2m * (d2m + 1.0));
            t_d *= (-k2 * s2) / ((d2m - 1.0) * d2m);
            su += t_u;
            sd += t_d;
            if (std::abs(t_u) < 1e-17 * std::max(1.0, std::abs(su)) &&
                std::abs(t_d) < 1e-17 * std::max(1.0, std::abs(sd))) {
                break;
            }
        }
        return {su, sd};
    };

    // 2. p_1 = x -> S1(x), p_2 = y -> S1(y)
    const auto [s1x, ds1x] = eval_S1(x);
    const auto [s1y, ds1y] = eval_S1(y);
    u_out += c[1] * s1x + c[2] * s1y;
    gx_out += c[1] * ds1x;
    gy_out += c[2] * ds1y;

    if (!quartic_tps) {
        return;
    }

    // Helper: S2(s) = s^2/k^2 - 2*(1 - cos(k*s))/k^4
    //               = 2 * sum_{m=2}^inf (-1)^m k^{2m-4} s^{2m} / (2m)!  [leading term: s^4 / 12]
    //   S2'(s) = 2 * sum_{m=2}^inf (-1)^m k^{2m-4} s^{2m-1} / (2m-1)!   [leading term: s^3 / 3]
    auto eval_S2 = [&](double s) -> std::pair<Complex, Complex> {
        const double s2 = s * s;
        Complex t_u(s2 * s2 / 12.0, 0.0);
        Complex t_d(s * s2 / 3.0, 0.0);
        Complex su = t_u;
        Complex sd = t_d;
        for (int m = 3; m <= 24; ++m) {
            const double d2m = static_cast<double>(2 * m);
            t_u *= (-k2 * s2) / ((d2m - 1.0) * d2m);
            t_d *= (-k2 * s2) / ((d2m - 2.0) * (d2m - 1.0));
            su += t_u;
            sd += t_d;
            if (std::abs(t_u) < 1e-17 * std::max(1.0, std::abs(su)) &&
                std::abs(t_d) < 1e-17 * std::max(1.0, std::abs(sd))) {
                break;
            }
        }
        return {su, sd};
    };

    // 3. p_3 = x^2 -> S2(x), p_5 = y^2 -> S2(y)
    const auto [s2x, ds2x] = eval_S2(x);
    const auto [s2y, ds2y] = eval_S2(y);
    u_out += c[3] * s2x + c[5] * s2y;
    gx_out += c[3] * ds2x;
    gy_out += c[5] * ds2y;

    // 4. p_4 = x*y -> 0.5 * (y * S1(x) + x * S1(y))  [leading term: (x^3*y + x*y^3)/12]
    u_out += c[4] * (0.5 * (y * s1x + x * s1y));
    gx_out += c[4] * (0.5 * (y * ds1x + s1y));
    gy_out += c[4] * (0.5 * (s1x + x * ds1y));
}

}  // namespace

// =============================================================================
// 1. Exact Analytical Helmholtz Particular Solution Basis Functions
// =============================================================================

std::pair<Complex, Complex> eval_quartic_tps_helmholtz_basis(double r, Complex k,
                                                             bool use_hankel_basis) {
    const Complex kn = normalize_wavenumber(k);
    const double kr_abs = std::abs(kn) * r;

    // Zero-cancellation limit at r = 0
    if (r < 1e-14) {
        if (!use_hankel_basis || std::abs(kn) < 1e-14) {
            return {Complex(0.0, 0.0), Complex(0.0, 0.0)};
        }
        const Complex k2 = kn * kn;
        const Complex k6 = k2 * k2 * k2;
        const Complex C2 = (64.0 / k6) *
                           (Complex(0.0, 0.5 * kPi) - std::log(0.5 * kn) - kEulerGamma + 1.5);
        // u_hat^H(0) = C2 * J_0(0) = C2;  (1/r) d(u_hat^H)/dr|_{r=0} = -C2 * k^2 / 2
        return {C2, -0.5 * C2 * k2};
    }

    const double r2 = r * r;
    const double ln_r = std::log(r);

    if (kr_abs <= kBasisSeriesThreshold) {
        // Exact zero-cancellation telescoping power series (smooth all the way to k == 0!):
        //   u_ser(r)    = r^6 * sum_{j=0}^inf (-1)^j / ((j+3)!)^2 * (k*r/2)^{2j} * (ln r + 3/2 - H_{j+3})
        //   (1/r) u_ser'= r^4 * sum_{j=0}^inf (-1)^j / ((j+3)!)^2 * (k*r/2)^{2j} * [(6+2j)*(ln r + 3/2 - H_{j+3}) + 1]
        const Complex neg_w = -0.25 * kn * kn * r2;
        Complex coeff(1.0 / 36.0, 0.0);  // 1 / (3!)^2
        double H_m = 11.0 / 6.0;         // H_3 = 1 + 1/2 + 1/3
        double alpha = ln_r + 1.5 - H_m;

        Complex sum_u = coeff * alpha;
        Complex sum_g = coeff * (6.0 * alpha + 1.0);

        for (int j = 1; j <= 45; ++j) {
            const int m = j + 3;
            const double dm = static_cast<double>(m);
            H_m += 1.0 / dm;
            coeff *= neg_w / (dm * dm);
            alpha = ln_r + 1.5 - H_m;

            const Complex du = coeff * alpha;
            const Complex dg = coeff * (2.0 * dm * alpha + 1.0);
            sum_u += du;
            sum_g += dg;
            if (std::abs(du) < 1e-17 * std::max(1.0, std::abs(sum_u)) &&
                std::abs(dg) < 1e-17 * std::max(1.0, std::abs(sum_g))) {
                break;
            }
        }

        const double r4 = r2 * r2;
        Complex u = (r4 * r2) * sum_u;
        Complex gfac = r4 * sum_g;

        if (use_hankel_basis && std::abs(kn) > 1e-14) {
            const Complex k2 = kn * kn;
            const Complex k6 = k2 * k2 * k2;
            const Complex C2 = (64.0 / k6) *
                               (Complex(0.0, 0.5 * kPi) - std::log(0.5 * kn) - kEulerGamma + 1.5);
            u += C2 * bessel_J0(kn * r);
            gfac -= C2 * kn * bessel_J1_over_r(kn, r);
        }
        return {u, gfac};
    }

    // Closed form for |k*r| > 4.5 (well-conditioned, zero small-k cancellation!)
    const Complex z = kn * r;
    const Complex k2 = kn * kn;
    const Complex k4 = k2 * k2;
    const Complex k5 = k4 * kn;
    const Complex k6 = k4 * k2;
    const double r4 = r2 * r2;

    const Complex poly_u = (64.0 / k6) * (ln_r + 1.5) - (16.0 * r2 / k4) * (ln_r + 0.5) +
                           (r4 * ln_r / k2);
    const Complex poly_g = (64.0 / (k6 * r2)) - (16.0 / k4) * (2.0 * ln_r + 2.0) +
                           (r2 / k2) * (4.0 * ln_r + 1.0);

    if (use_hankel_basis) {
        const Complex H0 = hankel_H0_1(z);
        const Complex H1 = hankel_H1_1(z);
        const Complex u = (Complex(0.0, 32.0 * kPi) / k6) * H0 + poly_u;
        const Complex gfac = (Complex(0.0, -32.0 * kPi) / (k5 * r)) * H1 + poly_g;
        return {u, gfac};
    }

    const Complex J0 = bessel_J0(z);
    const Complex J1 = bessel_J1(z);
    const Complex Y0 = bessel_Y0(z);
    const Complex Y1 = bessel_Y1(z);
    const Complex c2 = std::log(0.5 * kn) + kEulerGamma - 1.5;

    const Complex u = (-32.0 * kPi / k6) * Y0 + (64.0 / k6) * c2 * J0 + poly_u;
    const Complex gfac = (32.0 * kPi / (k5 * r)) * Y1 - (64.0 / (k5 * r)) * c2 * J1 + poly_g;
    return {u, gfac};
}

std::pair<Complex, Complex> eval_quadratic_tps_helmholtz_basis(double r, Complex k,
                                                               bool use_hankel_basis) {
    const Complex kn = normalize_wavenumber(k);
    const double kr_abs = std::abs(kn) * r;

    if (r < 1e-14) {
        if (!use_hankel_basis || std::abs(kn) < 1e-14) {
            return {Complex(0.0, 0.0), Complex(0.0, 0.0)};
        }
        const Complex k2 = kn * kn;
        const Complex k4 = k2 * k2;
        const Complex C1 = (4.0 / k4) *
                           (std::log(0.5 * kn) + kEulerGamma - 1.0 - Complex(0.0, 0.5 * kPi));
        return {C1, -0.5 * C1 * k2};
    }

    const double r2 = r * r;
    const double ln_r = std::log(r);

    if (kr_abs <= kBasisSeriesThreshold) {
        // u_ser(r)    = (r^4 / 4) * sum_{j=0}^inf (-1)^j / ((j+2)!)^2 * (k*r/2)^{2j} * (ln r + 1 - H_{j+2})
        // (1/r) u_ser'= (r^2 / 4) * sum_{j=0}^inf (-1)^j / ((j+2)!)^2 * (k*r/2)^{2j} * [(4+2j)*(ln r + 1 - H_{j+2}) + 1]
        const Complex neg_w = -0.25 * kn * kn * r2;
        Complex coeff(0.25, 0.0);  // 1 / (2!)^2
        double H_m = 1.5;          // H_2 = 1 + 1/2
        double alpha = ln_r + 1.0 - H_m;

        Complex sum_u = coeff * alpha;
        Complex sum_g = coeff * (4.0 * alpha + 1.0);

        for (int j = 1; j <= 45; ++j) {
            const int m = j + 2;
            const double dm = static_cast<double>(m);
            H_m += 1.0 / dm;
            coeff *= neg_w / (dm * dm);
            alpha = ln_r + 1.0 - H_m;

            const Complex du = coeff * alpha;
            const Complex dg = coeff * (2.0 * dm * alpha + 1.0);
            sum_u += du;
            sum_g += dg;
            if (std::abs(du) < 1e-17 * std::max(1.0, std::abs(sum_u)) &&
                std::abs(dg) < 1e-17 * std::max(1.0, std::abs(sum_g))) {
                break;
            }
        }

        Complex u = (0.25 * r2 * r2) * sum_u;
        Complex gfac = (0.25 * r2) * sum_g;

        if (use_hankel_basis && std::abs(kn) > 1e-14) {
            const Complex k2 = kn * kn;
            const Complex k4 = k2 * k2;
            const Complex C1 = (4.0 / k4) *
                               (std::log(0.5 * kn) + kEulerGamma - 1.0 - Complex(0.0, 0.5 * kPi));
            u += C1 * bessel_J0(kn * r);
            gfac -= C1 * kn * bessel_J1_over_r(kn, r);
        }
        return {u, gfac};
    }

    const Complex z = kn * r;
    const Complex k2 = kn * kn;
    const Complex k3 = k2 * kn;
    const Complex k4 = k2 * k2;

    const Complex poly_u = (-4.0 / k4) * (ln_r + 1.0) + (r2 * ln_r / k2);
    const Complex poly_g = (-4.0 / (k4 * r2)) + (1.0 / k2) * (2.0 * ln_r + 1.0);

    if (use_hankel_basis) {
        const Complex H0 = hankel_H0_1(z);
        const Complex H1 = hankel_H1_1(z);
        const Complex u = (Complex(0.0, -2.0 * kPi) / k4) * H0 + poly_u;
        const Complex gfac = (Complex(0.0, 2.0 * kPi) / (k3 * r)) * H1 + poly_g;
        return {u, gfac};
    }

    const Complex J0 = bessel_J0(z);
    const Complex J1 = bessel_J1(z);
    const Complex Y0 = bessel_Y0(z);
    const Complex Y1 = bessel_Y1(z);
    const Complex c1 = std::log(0.5 * kn) + kEulerGamma - 1.0;

    const Complex u = (2.0 * kPi / k4) * Y0 - (4.0 / k4) * c1 * J0 + poly_u;
    const Complex gfac = (-2.0 * kPi / (k3 * r)) * Y1 + (4.0 / (k3 * r)) * c1 * J1 + poly_g;
    return {u, gfac};
}

// =============================================================================
// 2. Standard Full-Domain RBF Fit (No Symmetry)
// =============================================================================

HelmholtzParticularSolution HelmholtzParticularSolution::fit(
    const std::vector<Vec2>& centers_in,
    Complex wavenumber,
    const std::function<Complex(const Vec2&)>& f_func) {
    std::vector<Vec2> pts = deduplicate_points(centers_in);
    const std::size_t M = pts.size();
    if (M < 3) {
        throw std::invalid_argument(
            "HelmholtzParticularSolution::fit: need at least 3 distinct points.");
    }

    const Complex kn = normalize_wavenumber(wavenumber);
    const double diam = std::max(1e-6, compute_cloud_diameter(pts));

    HelmholtzParticularSolution ps;
    ps.centers = std::move(pts);
    ps.wavenumber = kn;
    ps.quartic_tps = (M >= 10);
    ps.use_hankel_basis = (kn.imag() * diam > 2.5);
    ps.use_small_k_poly = (std::abs(kn) * diam < 0.5);

    const std::size_t P = ps.quartic_tps ? 6 : 3;
    const std::size_t N = M + P;

    ComplexMatrix A(N);
    std::vector<Complex> rhs(N, Complex(0.0, 0.0));

    for (std::size_t i = 0; i < M; ++i) {
        rhs[i] = f_func(ps.centers[i]);
        for (std::size_t j = 0; j < M; ++j) {
            const double r2 = (ps.centers[i] - ps.centers[j]).norm2();
            const double val = ps.quartic_tps ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2);
            A(i, j) = Complex(val, 0.0);
        }
        for (std::size_t r = 0; r < P; ++r) {
            const double pr = eval_poly_monomial(ps.centers[i], r);
            A(i, M + r) = Complex(pr, 0.0);
            A(M + r, i) = Complex(pr, 0.0);
        }
    }

    const LUFactorization lu = LUFactorization::factorize(A);
    const std::vector<Complex> sol = lu.solve(rhs);

    ps.weights.assign(sol.begin(), sol.begin() + static_cast<std::ptrdiff_t>(M));
    ps.poly_coeff.assign(sol.begin() + static_cast<std::ptrdiff_t>(M), sol.end());
    return ps;
}

// =============================================================================
// 3. Group-Theoretically Symmetry-Reduced RBF Fit (Lobry & Broche Reduction!)
// =============================================================================

HelmholtzParticularSolution HelmholtzParticularSolution::fit_symmetric(
    const std::vector<Vec2>& cell_centers_in,
    const SymmetryGroup& group,
    Complex wavenumber,
    const std::function<Complex(const Vec2&)>& f_func) {
    if (group.order() == 1) {
        return fit(cell_centers_in, wavenumber, f_func);
    }

    // Deduplicate fundamental-cell centers so no two lie in the same G-orbit.
    std::vector<Vec2> cell_pts;
    cell_pts.reserve(cell_centers_in.size());
    for (const Vec2& p : cell_centers_in) {
        bool same_orbit = false;
        for (const Vec2& q : cell_pts) {
            for (const SymmetryOp& op : group.ops) {
                if ((op.apply(p) - q).norm2() < 1e-16) {
                    same_orbit = true;
                    break;
                }
            }
            if (same_orbit) break;
        }
        if (!same_orbit) {
            cell_pts.push_back(p);
        }
    }

    const std::size_t M0 = cell_pts.size();
    const std::size_t nG = group.order();

    std::vector<std::size_t> stab_order(M0, 1);
    std::size_t M_total = 0;
    for (std::size_t k = 0; k < M0; ++k) {
        std::size_t cnt = 0;
        for (std::size_t s = 0; s < nG; ++s) {
            if ((group.ops[s].apply(cell_pts[k]) - cell_pts[k]).norm() <= 1e-10) {
                ++cnt;
            }
        }
        stab_order[k] = std::max<std::size_t>(1, cnt);
        M_total += nG / stab_order[k];
    }

    if (M_total < 3) {
        throw std::invalid_argument(
            "HelmholtzParticularSolution::fit_symmetric: need >= 3 distinct points.");
    }

    const bool use_quartic = (M_total >= 10);
    const std::size_t P = use_quartic ? 6 : 3;

    std::vector<std::vector<Complex>> f_grid(nG, std::vector<Complex>(M0));
    std::vector<std::vector<std::vector<Complex>>> poly_grid(
        P, std::vector<std::vector<Complex>>(nG, std::vector<Complex>(M0)));

    for (std::size_t g = 0; g < nG; ++g) {
        for (std::size_t k = 0; k < M0; ++k) {
            const Vec2 pt = group.ops[g].apply(cell_pts[k]);
            f_grid[g][k] = f_func(pt);
            for (std::size_t r = 0; r < P; ++r) {
                poly_grid[r][g][k] = Complex(eval_poly_monomial(pt, r), 0.0);
            }
        }
    }

    std::vector<std::vector<std::vector<double>>> Psi_geom(
        nG, std::vector<std::vector<double>>(M0, std::vector<double>(M0, 0.0)));
    for (std::size_t s = 0; s < nG; ++s) {
        for (std::size_t i = 0; i < M0; ++i) {
            for (std::size_t k = 0; k < M0; ++k) {
                const double r2 = (cell_pts[i] - group.ops[s].apply(cell_pts[k])).norm2();
                const double val = use_quartic ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2);
                Psi_geom[s][i][k] = val / static_cast<double>(stab_order[i] * stab_order[k]);
            }
        }
    }

    std::vector<std::vector<Complex>> alpha_recon(nG, std::vector<Complex>(M0, 0.0));
    std::vector<std::vector<Complex>> poly_val_recon(nG, std::vector<Complex>(M0, 0.0));

    for (const Irrep& irrep : group.irreps) {
        const std::size_t d = static_cast<std::size_t>(irrep.dim);

        struct ActiveDof {
            std::size_t center_idx;
            std::vector<Complex> basis_vec;
        };
        std::vector<ActiveDof> active_dofs;
        active_dofs.reserve(M0 * d);
        for (std::size_t k = 0; k < M0; ++k) {
            auto basis = group.stabilizer_basis(irrep, cell_pts[k]);
            for (auto& vec : basis) {
                active_dofs.push_back({k, std::move(vec)});
            }
        }
        const std::size_t N_act = active_dofs.size();
        if (N_act == 0) continue;

        std::vector<Complex> tmp_at_gx(nG);
        auto project_field = [&](const std::vector<std::vector<Complex>>& grid,
                                 std::size_t j_idx) {
            std::vector<Complex> out(N_act, Complex(0.0, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].center_idx;
                const auto& vb = active_dofs[b].basis_vec;
                for (std::size_t s = 0; s < nG; ++s) tmp_at_gx[s] = grid[s][k];
                Complex coord(0.0, 0.0);
                for (std::size_t l = 0; l < d; ++l) {
                    const Complex comp = group.project_component(
                        irrep, static_cast<int>(l), static_cast<int>(j_idx), tmp_at_gx);
                    coord += std::conj(vb[l]) * comp;
                }
                out[b] = coord;
            }
            return out;
        };

        std::vector<std::vector<Complex>> Q_poly;
        for (std::size_t r = 0; r < P; ++r) {
            for (std::size_t j_scan = 0; j_scan < d; ++j_scan) {
                std::vector<Complex> v = project_field(poly_grid[r], j_scan);
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& q : Q_poly) {
                        Complex dot(0.0, 0.0);
                        for (std::size_t a = 0; a < N_act; ++a) dot += std::conj(q[a]) * v[a];
                        for (std::size_t a = 0; a < N_act; ++a) v[a] -= dot * q[a];
                    }
                }
                double norm2 = 0.0;
                for (std::size_t a = 0; a < N_act; ++a) norm2 += std::norm(v[a]);
                if (norm2 > 1e-18) {
                    const double inv_n = 1.0 / std::sqrt(norm2);
                    for (std::size_t a = 0; a < N_act; ++a) v[a] *= inv_n;
                    Q_poly.push_back(std::move(v));
                }
            }
        }
        const std::size_t R_nu = Q_poly.size();

        std::vector<std::vector<Complex>> Psi_blocks(M0 * M0, std::vector<Complex>(d * d, 0.0));
        for (std::size_t i = 0; i < M0; ++i) {
            for (std::size_t k = 0; k < M0; ++k) {
                auto& Pb = Psi_blocks[i * M0 + k];
                for (std::size_t s = 0; s < nG; ++s) {
                    const double val = Psi_geom[s][i][k];
                    for (std::size_t m = 0; m < d; ++m) {
                        for (std::size_t l = 0; l < d; ++l) {
                            Pb[m * d + l] +=
                                std::conj(irrep.at(s, static_cast<int>(m), static_cast<int>(l))) * val;
                        }
                    }
                }
            }
        }

        const std::size_t N_sys = N_act + R_nu;
        ComplexMatrix K_sys(N_sys);
        for (std::size_t a = 0; a < N_act; ++a) {
            const std::size_t i = active_dofs[a].center_idx;
            const auto& va = active_dofs[a].basis_vec;
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].center_idx;
                const auto& vb = active_dofs[b].basis_vec;
                const auto& Pb = Psi_blocks[i * M0 + k];
                Complex sum(0.0, 0.0);
                for (std::size_t m = 0; m < d; ++m) {
                    const Complex va_c = std::conj(va[m]);
                    for (std::size_t l = 0; l < d; ++l) {
                        sum += (va_c * vb[l]) * Pb[m * d + l];
                    }
                }
                K_sys(a, b) = sum;
            }
        }

        for (std::size_t a = 0; a < N_act; ++a) {
            const double w_stab = 1.0 / static_cast<double>(stab_order[active_dofs[a].center_idx]);
            for (std::size_t r = 0; r < R_nu; ++r) {
                const Complex q_val = Q_poly[r][a];
                K_sys(a, N_act + r) = w_stab * q_val;
                K_sys(N_act + r, a) = w_stab * std::conj(q_val);
            }
        }

        const LUFactorization lu = LUFactorization::factorize(K_sys);

        for (std::size_t j = 0; j < d; ++j) {
            const std::vector<Complex> f_red = project_field(f_grid, j);
            std::vector<Complex> rhs(N_sys, Complex(0.0, 0.0));
            for (std::size_t a = 0; a < N_act; ++a) {
                const double w_stab =
                    1.0 / static_cast<double>(stab_order[active_dofs[a].center_idx]);
                rhs[a] = w_stab * f_red[a];
            }

            const std::vector<Complex> sol = lu.solve(rhs);

            std::vector<Complex> p_red(N_act, Complex(0.0, 0.0));
            for (std::size_t r = 0; r < R_nu; ++r) {
                const Complex cr = sol[N_act + r];
                for (std::size_t a = 0; a < N_act; ++a) {
                    p_red[a] += Q_poly[r][a] * cr;
                }
            }

            std::vector<std::vector<Complex>> alpha_lj(M0, std::vector<Complex>(d, 0.0));
            std::vector<std::vector<Complex>> pval_lj(M0, std::vector<Complex>(d, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].center_idx;
                const auto& vb = active_dofs[b].basis_vec;
                for (std::size_t l = 0; l < d; ++l) {
                    alpha_lj[k][l] += sol[b] * vb[l];
                    pval_lj[k][l] += p_red[b] * vb[l];
                }
            }

            for (std::size_t h = 0; h < nG; ++h) {
                for (std::size_t k = 0; k < M0; ++k) {
                    for (std::size_t l = 0; l < d; ++l) {
                        const Complex conj_Djl =
                            std::conj(irrep.at(h, static_cast<int>(j), static_cast<int>(l)));
                        alpha_recon[h][k] += conj_Djl * alpha_lj[k][l];
                        poly_val_recon[h][k] += conj_Djl * pval_lj[k][l];
                    }
                }
            }
        }
    }

    const Complex kn = normalize_wavenumber(wavenumber);

    HelmholtzParticularSolution ps;
    ps.wavenumber = kn;
    ps.quartic_tps = use_quartic;
    ps.centers.reserve(M_total);
    ps.weights.reserve(M_total);
    std::vector<Complex> p_vals;
    p_vals.reserve(M_total);

    for (std::size_t k = 0; k < M0; ++k) {
        std::vector<Vec2> orbit_seen;
        for (std::size_t h = 0; h < nG; ++h) {
            const Vec2 pt = group.ops[h].apply(cell_pts[k]);
            bool dup = false;
            for (const Vec2& q : orbit_seen) {
                if ((pt - q).norm2() < 1e-16) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                orbit_seen.push_back(pt);
                ps.centers.push_back(pt);
                ps.weights.push_back(alpha_recon[h][k]);
                p_vals.push_back(poly_val_recon[h][k]);
            }
        }
    }

    const double diam = std::max(1e-6, compute_cloud_diameter(ps.centers));
    ps.use_hankel_basis = (kn.imag() * diam > 2.5);
    ps.use_small_k_poly = (std::abs(kn) * diam < 0.5);

    ComplexMatrix PtP(P);
    std::vector<Complex> Ptp(P, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < ps.centers.size(); ++i) {
        double m[6];
        for (std::size_t r = 0; r < P; ++r) m[r] = eval_poly_monomial(ps.centers[i], r);
        for (std::size_t r = 0; r < P; ++r) {
            Ptp[r] += m[r] * p_vals[i];
            for (std::size_t c = 0; c < P; ++c) {
                PtP(r, c) += Complex(m[r] * m[c], 0.0);
            }
        }
    }
    ps.poly_coeff = LUFactorization::factorize(PtP).solve(Ptp);

    return ps;
}

// =============================================================================
// 4. Analytical Evaluation of Fitted Helmholtz Particular Solution u_p and grad(u_p)
// =============================================================================

Complex HelmholtzParticularSolution::eval_forcing(const Vec2& x) const {
    Complex val(0.0, 0.0);
    for (std::size_t k = 0; k < centers.size(); ++k) {
        const double r2 = (x - centers[k]).norm2();
        const double psi = quartic_tps ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2);
        val += weights[k] * psi;
    }
    val += poly_coeff[0] + poly_coeff[1] * x.x + poly_coeff[2] * x.y;
    if (quartic_tps) {
        val += poly_coeff[3] * (x.x * x.x) + poly_coeff[4] * (x.x * x.y) +
               poly_coeff[5] * (x.y * x.y);
    }
    return val;
}

Complex HelmholtzParticularSolution::eval_u(const Vec2& x) const {
    Complex u(0.0, 0.0);
    for (std::size_t idx = 0; idx < centers.size(); ++idx) {
        const double r = (x - centers[idx]).norm();
        const auto [u_b, g_b] =
            quartic_tps ? eval_quartic_tps_helmholtz_basis(r, wavenumber, use_hankel_basis)
                        : eval_quadratic_tps_helmholtz_basis(r, wavenumber, use_hankel_basis);
        (void)g_b;
        u += weights[idx] * u_b;
    }

    if (use_small_k_poly) {
        Complex gx_unused(0.0, 0.0), gy_unused(0.0, 0.0);
        eval_poly_particular_small_k(x, poly_coeff, wavenumber, quartic_tps, u, gx_unused,
                                     gy_unused);
        return u;
    }

    const Complex inv_k2 = 1.0 / (wavenumber * wavenumber);
    const Complex inv_k4 = inv_k2 * inv_k2;
    const double xx = x.x;
    const double yy = x.y;

    u += (poly_coeff[0] + poly_coeff[1] * xx + poly_coeff[2] * yy) * inv_k2;
    if (quartic_tps) {
        u += poly_coeff[3] * (xx * xx * inv_k2 - 2.0 * inv_k4);
        u += poly_coeff[4] * (xx * yy * inv_k2);
        u += poly_coeff[5] * (yy * yy * inv_k2 - 2.0 * inv_k4);
    }
    return u;
}

std::pair<Complex, Complex> HelmholtzParticularSolution::eval_grad_u(const Vec2& x) const {
    Complex gx(0.0, 0.0);
    Complex gy(0.0, 0.0);

    for (std::size_t idx = 0; idx < centers.size(); ++idx) {
        const Vec2 d = x - centers[idx];
        const double r = d.norm();
        const auto [u_b, gfac] =
            quartic_tps ? eval_quartic_tps_helmholtz_basis(r, wavenumber, use_hankel_basis)
                        : eval_quadratic_tps_helmholtz_basis(r, wavenumber, use_hankel_basis);
        (void)u_b;
        gx += weights[idx] * gfac * d.x;
        gy += weights[idx] * gfac * d.y;
    }

    if (use_small_k_poly) {
        Complex u_unused(0.0, 0.0);
        eval_poly_particular_small_k(x, poly_coeff, wavenumber, quartic_tps, u_unused, gx, gy);
        return {gx, gy};
    }

    const Complex inv_k2 = 1.0 / (wavenumber * wavenumber);
    const double xx = x.x;
    const double yy = x.y;

    gx += poly_coeff[1] * inv_k2;
    gy += poly_coeff[2] * inv_k2;
    if (quartic_tps) {
        gx += (2.0 * poly_coeff[3] * xx + poly_coeff[4] * yy) * inv_k2;
        gy += (poly_coeff[4] * xx + 2.0 * poly_coeff[5] * yy) * inv_k2;
    }
    return {gx, gy};
}

Complex HelmholtzParticularSolution::eval_q(const Vec2& x, const Vec2& outward_normal) const {
    const auto [gx, gy] = eval_grad_u(x);
    return gx * outward_normal.x + gy * outward_normal.y;
}

// =============================================================================
// 5. Symmetric Cell Interior Point Generator & Nodal Outward Normals
// =============================================================================

std::vector<Vec2> generate_cell_interior_points(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group,
                                                int num_rings) {
    Vec2 center{0.0, 0.0};
    if (group.order() == 1) {
        for (const Vec2& p : mesh.nodes) center = center + p;
        center = center / static_cast<double>(mesh.nodes.size());
    }

    std::vector<Vec2> cell_int;
    cell_int.push_back(center);

    const std::size_t N0 = mesh.num_nodes();
    for (int r = 1; r <= num_rings; ++r) {
        const double frac = static_cast<double>(r) / static_cast<double>(num_rings + 1);
        const std::size_t target_pts =
            std::max<std::size_t>(2, (N0 * static_cast<std::size_t>(r)) /
                                         static_cast<std::size_t>(num_rings));
        const std::size_t stride = std::max<std::size_t>(1, N0 / target_pts);

        for (std::size_t i = 0; i < N0; i += stride) {
            cell_int.push_back(center + frac * (mesh.nodes[i] - center));
        }
        if (group.order() > 1 && !group.is_cyclic_only && (N0 - 1) % stride != 0) {
            cell_int.push_back(center + frac * (mesh.nodes[N0 - 1] - center));
        }
    }
    return cell_int;
}

std::vector<Vec2> generate_interior_points(const BoundaryMesh& mesh,
                                           const SymmetryGroup& group,
                                           int num_rings) {
    const std::vector<Vec2> cell_int = generate_cell_interior_points(mesh, group, num_rings);
    std::vector<Vec2> all_int;
    all_int.reserve(group.order() * cell_int.size());
    for (std::size_t g = 0; g < group.order(); ++g) {
        for (const Vec2& p : cell_int) {
            all_int.push_back(group.ops[g].apply(p));
        }
    }
    return deduplicate_points(all_int);
}

std::vector<Vec2> compute_nodal_outward_normals(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group) {
    const std::size_t N0 = mesh.num_nodes();
    std::vector<Vec2> acc(N0, {0.0, 0.0});

    for (std::size_t g = 0; g < group.order(); ++g) {
        const double orient = group.ops[g].det;
        for (std::size_t e = 0; e < mesh.num_elements(); ++e) {
            const ElementGeometry elem_t = group.ops[g].apply_element(mesh.element_geoms[e]);
            const ElementConnectivity& conn = mesh.elements[e];

            auto add_if_cell_node = [&](const ElementNodeRef& ref, double t) {
                const Vec2 pt_t = eval_point(mesh.type, elem_t, t);
                if ((pt_t - mesh.nodes[ref.node_index]).norm() < 1e-10) {
                    acc[ref.node_index] = acc[ref.node_index] + find_N(mesh.type, elem_t, t, orient);
                }
            };

            add_if_cell_node(conn.start, -1.0);
            if (mesh.type == ElementType::Quadratic) {
                add_if_cell_node(conn.mid, 0.0);
            }
            add_if_cell_node(conn.end, +1.0);
        }
    }

    for (std::size_t k = 0; k < N0; ++k) {
        const double len = acc[k].norm();
        if (len > 1e-15) {
            acc[k] = acc[k] / len;
        }
    }
    return acc;
}

}  // namespace bem
