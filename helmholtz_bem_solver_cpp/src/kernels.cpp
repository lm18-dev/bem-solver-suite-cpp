#include "bem/kernels.hpp"
#include "bem/bessel.hpp"
#include "bem/geometry.hpp"
#include "bem/quadrature.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bem {

namespace {

constexpr double kZeroWavenumberTol = 1e-14;

bool is_zero_k(Complex k) {
    return std::abs(k) < kZeroWavenumberTol;
}

bool detect_singular_node(ElementType met,
                          const Vec2& xi,
                          const ElementGeometry& elem,
                          LocalNode& out_node) {
    const double scale = std::max(1.0, (elem.p3 - elem.p1).norm());
    const double tol = 1e-11 * scale;

    if ((xi - elem.p1).norm() <= tol) {
        out_node = LocalNode::Start;
        return true;
    }
    if ((xi - elem.p3).norm() <= tol) {
        out_node = LocalNode::End;
        return true;
    }
    if (met == ElementType::Quadratic && (xi - elem.p2).norm() <= tol) {
        out_node = LocalNode::Mid;
        return true;
    }
    return false;
}

template <typename Integrand>
double adaptive_gl_interval_real(ElementType met,
                                 const Vec2& xi,
                                 const ElementGeometry& elem,
                                 double a,
                                 double b,
                                 int depth,
                                 int n_gl,
                                 const Integrand& fn) {
    const Vec2 pa = eval_point(met, elem, a);
    const Vec2 pm = eval_point(met, elem, 0.5 * (a + b));
    const Vec2 pb = eval_point(met, elem, b);
    const double sub_len = (pa - pm).norm() + (pm - pb).norm();
    const double min_dist = std::min({(xi - pa).norm(), (xi - pm).norm(), (xi - pb).norm()});

    constexpr int kMaxDepth = 6;
    if (depth < kMaxDepth && min_dist < 0.75 * sub_len) {
        const double mid = 0.5 * (a + b);
        return adaptive_gl_interval_real(met, xi, elem, a, mid, depth + 1, n_gl, fn) +
               adaptive_gl_interval_real(met, xi, elem, mid, b, depth + 1, n_gl, fn);
    }

    const GaussRule& rule = gauss_legendre(n_gl);
    const double half = 0.5 * (b - a);
    const double center = 0.5 * (a + b);
    double sum = 0.0;
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = center + half * rule.nodes[i];
        sum += rule.weights[i] * fn(t);
    }
    return half * sum;
}

template <typename Integrand>
Complex adaptive_gl_interval_complex(ElementType met,
                                     const Vec2& xi,
                                     const ElementGeometry& elem,
                                     double k_abs,
                                     double a,
                                     double b,
                                     int depth,
                                     int n_gl,
                                     const Integrand& fn) {
    const Vec2 pa = eval_point(met, elem, a);
    const Vec2 pm = eval_point(met, elem, 0.5 * (a + b));
    const Vec2 pb = eval_point(met, elem, b);
    const double sub_len = (pa - pm).norm() + (pm - pb).norm();
    const double min_dist = std::min({(xi - pa).norm(), (xi - pm).norm(), (xi - pb).norm()});

    constexpr int kMaxDepth = 6;
    // Subdivide both for near-singular points AND for high-wavenumber oscillatory elements.
    if (depth < kMaxDepth && (min_dist < 0.75 * sub_len || k_abs * sub_len > 2.5)) {
        const double mid = 0.5 * (a + b);
        return adaptive_gl_interval_complex(met, xi, elem, k_abs, a, mid, depth + 1, n_gl, fn) +
               adaptive_gl_interval_complex(met, xi, elem, k_abs, mid, b, depth + 1, n_gl, fn);
    }

    const GaussRule& rule = gauss_legendre(n_gl);
    const double half = 0.5 * (b - a);
    const double center = 0.5 * (a + b);
    Complex sum(0.0, 0.0);
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = center + half * rule.nodes[i];
        sum += rule.weights[i] * fn(t);
    }
    return half * sum;
}

/// Evaluates int_0^1 f(u) * ln(u) du to ~1e-15 precision for Complex-valued smooth f
/// via the cubic Duffy substitution u = s^3 (du = 3*s^2 ds, ln(u) = 3*ln(s)).
template <typename Func>
Complex integrate_log_01_complex(const Func& f, int n_gl = 24) {
    const GaussRule& rule = gauss_legendre(n_gl);
    Complex sum(0.0, 0.0);
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double s = 0.5 * (rule.nodes[i] + 1.0);
        const double w = 0.5 * rule.weights[i];
        const double s2 = s * s;
        const double s3 = s2 * s;
        if (s > 0.0) {
            sum += w * (9.0 * s2 * std::log(s)) * f(s3);
        }
    }
    return sum;
}

/// Evaluates int_{-1}^{+1} f(t) * ln|t - t0| dt to ~1e-15 precision for t0 in {-1, 0, +1}.
template <typename Func>
Complex integrate_weighted_log_m1_1_complex(LocalNode singular_node, const Func& f, int n_gl) {
    const GaussRule& rule = gauss_legendre(n_gl);
    if (singular_node == LocalNode::Start) {
        Complex const_ln2(0.0, 0.0);
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const_ln2 += rule.weights[i] * f(rule.nodes[i]);
        }
        return std::log(2.0) * const_ln2 +
               2.0 * integrate_log_01_complex([&](double u) { return f(-1.0 + 2.0 * u); }, 24);
    }
    if (singular_node == LocalNode::End) {
        Complex const_ln2(0.0, 0.0);
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const_ln2 += rule.weights[i] * f(rule.nodes[i]);
        }
        return std::log(2.0) * const_ln2 +
               2.0 * integrate_log_01_complex([&](double u) { return f(1.0 - 2.0 * u); }, 24);
    }
    // t0 = 0: int_{-1}^{1} f(t) ln|t| dt = int_0^1 [f(u) + f(-u)] ln(u) du.
    return integrate_log_01_complex([&](double u) { return f(u) + f(-u); }, 24);
}

/// Laplace/Poisson singular integrals (used when k == 0).
double findH_quad_laplace_singular(const ElementGeometry& elem, LocalNode c,
                                   LocalNode singular_node, double orientation_sign, int n_gl) {
    const double t0 = local_node_param(singular_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);
    if (p0_sd.norm2() < 1e-28) {
        return 0.0;
    }

    const GaussRule& rule = gauss_legendre(n_gl);
    double sum = 0.0;
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const Vec2 q = p0_fd + (0.5 * (t - t0)) * p0_sd;
        const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
        const double Nc = shape_fun(ElementType::Quadratic, c, t);
        const double J = abs_J(ElementType::Quadratic, elem, t);
        sum += rule.weights[i] * Nc * (-(n.dot(p0_sd)) / (4.0 * kPi * q.norm2())) * J;
    }
    return sum;
}

/// Helper: exact r(t) = (t - t0) * q(t) factorization vector q(t) for Linear or Quadratic elements.
Vec2 factored_q_vec(ElementType met, const ElementGeometry& elem, double t0, double t) {
    if (met == ElementType::Linear) {
        return 0.5 * (elem.p3 - elem.p1);
    }
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);
    return p0_fd + (0.5 * (t - t0)) * p0_sd;
}

/// Exact all-order log-factored singular integral of K_G^(k) on Linear or Quadratic elements!
/// Uses:
///   K_G^(k)(r(t)) = [helmholtz_G_smooth(k, r(t)) + (1/2pi)*J_0(k*r(t))*ln|q(t)|]
///                 + (1/2pi)*J_0(k*r(t)) * ln|t - t0|
/// Both bracketed parts are C^infinity entire analytic in t!
Complex findG_helmholtz_singular(ElementType met, const ElementGeometry& elem, LocalNode c,
                                 LocalNode singular_node, Complex k, int n_gl, double r_scale) {
    const double t0 = local_node_param(singular_node);
    const int ng = std::max(n_gl, 20);

    if (is_zero_k(k)) {
        if (met == ElementType::Linear) {
            const double L = (elem.p3 - elem.p1).norm();
            if (c == singular_node) {
                return Complex((L / (4.0 * kPi)) * (std::log(L / r_scale) - 1.5), 0.0);
            }
            return Complex((L / (4.0 * kPi)) * (std::log(L / r_scale) - 0.5), 0.0);
        }
        const GaussRule& rule = gauss_legendre(ng);
        double smooth_part = 0.0;
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const double t = rule.nodes[i];
            const Vec2 q = factored_q_vec(met, elem, t0, t);
            smooth_part += rule.weights[i] * shape_fun(met, c, t) *
                           std::log(q.norm() / r_scale) * abs_J(met, elem, t);
        }
        const Complex log_part = integrate_weighted_log_m1_1_complex(
            singular_node,
            [&](double t) { return Complex(shape_fun(met, c, t) * abs_J(met, elem, t), 0.0); },
            ng);
        return (Complex(smooth_part, 0.0) + log_part) / kTwoPi;
    }

    const GaussRule& rule = gauss_legendre(ng);
    Complex smooth_part(0.0, 0.0);
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const Vec2 q = factored_q_vec(met, elem, t0, t);
        const double q_norm = q.norm();
        const double r = std::abs(t - t0) * q_norm;
        const double Nc = shape_fun(met, c, t);
        const double J = abs_J(met, elem, t);
        const Complex K_smooth =
            helmholtz_G_smooth(k, r) + (1.0 / kTwoPi) * bessel_J0(k * r) * std::log(q_norm);
        smooth_part += rule.weights[i] * (Nc * J) * K_smooth;
    }

    const Complex log_part = integrate_weighted_log_m1_1_complex(
        singular_node,
        [&](double t) {
            const double q_norm = factored_q_vec(met, elem, t0, t).norm();
            const double r = std::abs(t - t0) * q_norm;
            const double Nc = shape_fun(met, c, t);
            const double J = abs_J(met, elem, t);
            return (Nc * J / kTwoPi) * bessel_J0(k * r);
        },
        ng);

    return smooth_part + log_part;
}

/// Exact all-order log-factored singular integral of K_H^(k) on curved quadratic elements.
/// (Identically 0 on straight linear elements because r(t) . n(t) == 0!)
Complex findH_helmholtz_quad_singular(const ElementGeometry& elem, LocalNode c,
                                      LocalNode singular_node, Complex k,
                                      double orientation_sign, int n_gl) {
    const double t0 = local_node_param(singular_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);
    if (p0_sd.norm2() < 1e-28) {
        return Complex(0.0, 0.0);
    }

    if (is_zero_k(k)) {
        return Complex(findH_quad_laplace_singular(elem, c, singular_node, orientation_sign, n_gl),
                       0.0);
    }

    const int ng = std::max(n_gl, 20);
    const GaussRule& rule = gauss_legendre(ng);
    Complex smooth_part(0.0, 0.0);
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const double dt = t - t0;
        const Vec2 q = p0_fd + (0.5 * dt) * p0_sd;
        const double q2 = q.norm2();
        const double q_norm = std::sqrt(q2);
        const double r = std::abs(dt) * q_norm;
        const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
        const double np = n.dot(p0_sd);
        const double r_dot_n = -0.5 * dt * dt * np;
        const double Nc = shape_fun(ElementType::Quadratic, c, t);
        const double J = abs_J(ElementType::Quadratic, elem, t);

        const Complex lap_term(-np / (4.0 * kPi * q2), 0.0);
        const Complex smooth_rem =
            r_dot_n * (helmholtz_H_smooth_factor(k, r) -
                       (k / kTwoPi) * bessel_J1_over_r(k, r) * std::log(q_norm));
        smooth_part += rule.weights[i] * (Nc * J) * (lap_term + smooth_rem);
    }

    const Complex log_part = integrate_weighted_log_m1_1_complex(
        singular_node,
        [&](double t) {
            const double dt = t - t0;
            const Vec2 q = p0_fd + (0.5 * dt) * p0_sd;
            const double r = std::abs(dt) * q.norm();
            const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
            const double r_dot_n = -0.5 * dt * dt * n.dot(p0_sd);
            const double Nc = shape_fun(ElementType::Quadratic, c, t);
            const double J = abs_J(ElementType::Quadratic, elem, t);
            return -(Nc * J * r_dot_n * k / kTwoPi) * bessel_J1_over_r(k, r);
        },
        ng);

    return smooth_part + log_part;
}

/// Exact all-order log-factored singular integral of resonant meta-Helmholtz kernel K_V^(k).
Complex findV_helmholtz_singular(ElementType met, const ElementGeometry& elem, LocalNode c,
                                 LocalNode singular_node, Complex k, int n_gl, double r_scale) {
    const double t0 = local_node_param(singular_node);
    const int ng = std::max(n_gl, 20);

    if (is_zero_k(k)) {
        if (met == ElementType::Linear) {
            const double L = (elem.p3 - elem.p1).norm();
            const double L3 = L * L * L;
            const double ln_ratio = std::log(L / r_scale);
            if (c == singular_node) {
                return Complex((L3 / (96.0 * kPi)) * (19.0 / 12.0 - ln_ratio), 0.0);
            }
            return Complex((L3 / (32.0 * kPi)) * (1.25 - ln_ratio), 0.0);
        }
        const GaussRule& rule = gauss_legendre(ng);
        double smooth_part = 0.0;
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const double t = rule.nodes[i];
            const double dt = t - t0;
            const double q2 = factored_q_vec(met, elem, t0, t).norm2();
            const double Nc = shape_fun(met, c, t);
            const double J = abs_J(met, elem, t);
            smooth_part += rule.weights[i] * Nc * J *
                           ((dt * dt * q2 / (8.0 * kPi)) * (1.0 - 0.5 * std::log(q2) + std::log(r_scale)));
        }
        const Complex log_part = integrate_weighted_log_m1_1_complex(
            singular_node,
            [&](double t) {
                const double dt = t - t0;
                const double q2 = factored_q_vec(met, elem, t0, t).norm2();
                return Complex(-shape_fun(met, c, t) * (dt * dt * q2 / (8.0 * kPi)) * abs_J(met, elem, t),
                               0.0);
            },
            ng);
        return Complex(smooth_part, 0.0) + log_part;
    }

    const GaussRule& rule = gauss_legendre(ng);
    Complex smooth_part(0.0, 0.0);
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const Vec2 q = factored_q_vec(met, elem, t0, t);
        const double q_norm = q.norm();
        const double r = std::abs(t - t0) * q_norm;
        const double Nc = shape_fun(met, c, t);
        const double J = abs_J(met, elem, t);
        const Complex K_smooth =
            helmholtz_V_smooth(k, r) -
            (r * r / (4.0 * kPi * k)) * bessel_J1_over_r(k, r) * std::log(q_norm);
        smooth_part += rule.weights[i] * (Nc * J) * K_smooth;
    }

    const Complex log_part = integrate_weighted_log_m1_1_complex(
        singular_node,
        [&](double t) {
            const double q_norm = factored_q_vec(met, elem, t0, t).norm();
            const double r = std::abs(t - t0) * q_norm;
            const double Nc = shape_fun(met, c, t);
            const double J = abs_J(met, elem, t);
            return -(Nc * J * r * r / (4.0 * kPi * k)) * bessel_J1_over_r(k, r);
        },
        ng);

    return smooth_part + log_part;
}

/// Exact all-order log-factored singular integral of resonant meta-Helmholtz kernel K_W^(k).
/// Notice K_W^(k)(r, n) = (i / 8) * H_0^(1)(kr) * (r . n) = -0.5 * (r . n) * K_G^(k)(r)!
Complex findW_helmholtz_quad_singular(const ElementGeometry& elem, LocalNode c,
                                      LocalNode singular_node, Complex k,
                                      double orientation_sign, int n_gl, double r_scale) {
    const double t0 = local_node_param(singular_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);
    if (p0_sd.norm2() < 1e-28) {
        return Complex(0.0, 0.0);
    }

    const int ng = std::max(n_gl, 20);
    const GaussRule& rule = gauss_legendre(ng);

    if (is_zero_k(k)) {
        double smooth_part = 0.0;
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const double t = rule.nodes[i];
            const double dt = t - t0;
            const double q2 = (p0_fd + (0.5 * dt) * p0_sd).norm2();
            const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
            const double np = n.dot(p0_sd);
            smooth_part += rule.weights[i] * shape_fun(ElementType::Quadratic, c, t) *
                           (-(dt * dt * np / (16.0 * kPi)) * (1.0 - std::log(q2) + 2.0 * std::log(r_scale))) *
                           abs_J(ElementType::Quadratic, elem, t);
        }
        const Complex log_part = integrate_weighted_log_m1_1_complex(
            singular_node,
            [&](double t) {
                const double dt = t - t0;
                const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
                return Complex(shape_fun(ElementType::Quadratic, c, t) *
                                   (dt * dt * n.dot(p0_sd) / (8.0 * kPi)) *
                                   abs_J(ElementType::Quadratic, elem, t),
                               0.0);
            },
            ng);
        return Complex(smooth_part, 0.0) + log_part;
    }

    Complex smooth_part(0.0, 0.0);
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const double dt = t - t0;
        const Vec2 q = p0_fd + (0.5 * dt) * p0_sd;
        const double q_norm = q.norm();
        const double r = std::abs(dt) * q_norm;
        const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
        const double r_dot_n = -0.5 * dt * dt * n.dot(p0_sd);
        const double Nc = shape_fun(ElementType::Quadratic, c, t);
        const double J = abs_J(ElementType::Quadratic, elem, t);
        const Complex KG_smooth =
            helmholtz_G_smooth(k, r) + (1.0 / kTwoPi) * bessel_J0(k * r) * std::log(q_norm);
        smooth_part += rule.weights[i] * (Nc * J) * (-0.5 * r_dot_n * KG_smooth);
    }

    const Complex log_part = integrate_weighted_log_m1_1_complex(
        singular_node,
        [&](double t) {
            const double dt = t - t0;
            const Vec2 q = p0_fd + (0.5 * dt) * p0_sd;
            const double r = std::abs(dt) * q.norm();
            const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
            const double r_dot_n = -0.5 * dt * dt * n.dot(p0_sd);
            const double Nc = shape_fun(ElementType::Quadratic, c, t);
            const double J = abs_J(ElementType::Quadratic, elem, t);
            return -(Nc * J * r_dot_n / (4.0 * kPi)) * bessel_J0(k * r);
        },
        ng);

    return smooth_part + log_part;
}

}  // namespace

// =============================================================================
// 1. Pointwise Helmholtz & Laplace Kernels
// =============================================================================

Complex kernel_G(const Vec2& r, Complex k, double r_scale) {
    const double rn = r.norm();
    if (is_zero_k(k)) {
        return Complex((1.0 / kTwoPi) * std::log(rn / r_scale), 0.0);
    }
    const Complex kn = normalize_wavenumber(k);
    return Complex(0.0, -0.25) * hankel_H0_1(kn * rn);
}

Complex kernel_H(const Vec2& r, const Vec2& n, Complex k) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) {
        return Complex(0.0, 0.0);
    }
    if (is_zero_k(k)) {
        return Complex((1.0 / kTwoPi) * (r.dot(n) / r2), 0.0);
    }
    const Complex kn = normalize_wavenumber(k);
    const double rn = std::sqrt(r2);
    return (Complex(0.0, 0.25) * kn) * hankel_H1_1(kn * rn) * (r.dot(n) / rn);
}

Complex kernel_V(const Vec2& r, Complex k, double r_scale) {
    const double r2 = r.norm2();
    if (is_zero_k(k)) {
        if (r2 < 1e-28) return Complex(0.0, 0.0);
        return Complex((r2 / (8.0 * kPi)) * (1.0 - 0.5 * std::log(r2) + std::log(r_scale)), 0.0);
    }
    const Complex kn = normalize_wavenumber(k);
    if (r2 < 1e-28) {
        return 1.0 / (4.0 * kPi * kn * kn);
    }
    const double rn = std::sqrt(r2);
    return (Complex(0.0, 0.125) * rn / kn) * hankel_H1_1(kn * rn);
}

Complex kernel_W(const Vec2& r, const Vec2& n, Complex k, double r_scale) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) {
        return Complex(0.0, 0.0);
    }
    if (is_zero_k(k)) {
        return Complex((r.dot(n) / (8.0 * kPi)) * (1.0 - std::log(r2) + 2.0 * std::log(r_scale)),
                       0.0);
    }
    const Complex kn = normalize_wavenumber(k);
    const double rn = std::sqrt(r2);
    return Complex(0.0, 0.125) * hankel_H0_1(kn * rn) * r.dot(n);
}

double kernel_H_laplace(const Vec2& r, const Vec2& n) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) {
        return 0.0;
    }
    return (1.0 / kTwoPi) * (r.dot(n) / r2);
}

// =============================================================================
// 2. Lobry & Broche (1994) Pointwise Symmetrized Helmholtz Kernels
// =============================================================================

Complex symmetrized_kernel_G(const Vec2& xi, const Vec2& x, Complex k,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale) {
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const Vec2 x_t = group.ops[group.inv[g]].apply(x);
        sum += std::conj(irrep.at(g, l, m)) * kernel_G(x_t - xi, k, r_scale);
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

Complex symmetrized_kernel_H(const Vec2& xi, const Vec2& x, const Vec2& n_at_x, Complex k,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m) {
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const std::size_t g_inv = group.inv[g];
        const Vec2 x_t = group.ops[g_inv].apply(x);
        const Vec2 n_t = group.ops[g_inv].apply(n_at_x);
        sum += std::conj(irrep.at(g, l, m)) * kernel_H(x_t - xi, n_t, k);
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

Complex symmetrized_kernel_V(const Vec2& xi, const Vec2& x, Complex k,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale) {
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const Vec2 x_t = group.ops[group.inv[g]].apply(x);
        sum += std::conj(irrep.at(g, l, m)) * kernel_V(x_t - xi, k, r_scale);
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

Complex symmetrized_kernel_W(const Vec2& xi, const Vec2& x, const Vec2& n_at_x, Complex k,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale) {
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const std::size_t g_inv = group.inv[g];
        const Vec2 x_t = group.ops[g_inv].apply(x);
        const Vec2 n_t = group.ops[g_inv].apply(n_at_x);
        sum += std::conj(irrep.at(g, l, m)) * kernel_W(x_t - xi, n_t, k, r_scale);
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

// =============================================================================
// 3. Unified Single-Element Integrators
// =============================================================================

Complex integrate_element_G(ElementType met, LocalNode c, const Vec2& xi,
                            const ElementGeometry& elem, Complex k,
                            int n_gl, double r_scale) {
    const Complex kn = normalize_wavenumber(k);
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        return findG_helmholtz_singular(met, elem, c, sing_node, kn, n_gl, r_scale);
    }

    return adaptive_gl_interval_complex(met, xi, elem, std::abs(kn), -1.0, 1.0, 0, n_gl,
                                        [&](double t) {
                                            return shape_fun(met, c, t) *
                                                   kernel_G(find_R(met, xi, elem, t), kn, r_scale) *
                                                   abs_J(met, elem, t);
                                        });
}

Complex integrate_element_H(ElementType met, LocalNode c, const Vec2& xi,
                            const ElementGeometry& elem, Complex k,
                            double orientation_sign, int n_gl) {
    const Complex kn = normalize_wavenumber(k);
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return Complex(0.0, 0.0);
        }
        return findH_helmholtz_quad_singular(elem, c, sing_node, kn, orientation_sign, n_gl);
    }

    return adaptive_gl_interval_complex(
        met, xi, elem, std::abs(kn), -1.0, 1.0, 0, n_gl, [&](double t) {
            const Vec2 r = find_R(met, xi, elem, t);
            const Vec2 n = find_N(met, elem, t, orientation_sign);
            return shape_fun(met, c, t) * kernel_H(r, n, kn) * abs_J(met, elem, t);
        });
}

Complex integrate_element_V(ElementType met, LocalNode c, const Vec2& xi,
                            const ElementGeometry& elem, Complex k,
                            int n_gl, double r_scale) {
    const Complex kn = normalize_wavenumber(k);
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        return findV_helmholtz_singular(met, elem, c, sing_node, kn, n_gl, r_scale);
    }

    return adaptive_gl_interval_complex(met, xi, elem, std::abs(kn), -1.0, 1.0, 0, n_gl,
                                        [&](double t) {
                                            return shape_fun(met, c, t) *
                                                   kernel_V(find_R(met, xi, elem, t), kn, r_scale) *
                                                   abs_J(met, elem, t);
                                        });
}

Complex integrate_element_W(ElementType met, LocalNode c, const Vec2& xi,
                            const ElementGeometry& elem, Complex k,
                            double orientation_sign, int n_gl, double r_scale) {
    const Complex kn = normalize_wavenumber(k);
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return Complex(0.0, 0.0);
        }
        return findW_helmholtz_quad_singular(elem, c, sing_node, kn, orientation_sign, n_gl,
                                             r_scale);
    }

    return adaptive_gl_interval_complex(
        met, xi, elem, std::abs(kn), -1.0, 1.0, 0, n_gl, [&](double t) {
            const Vec2 r = find_R(met, xi, elem, t);
            const Vec2 n = find_N(met, elem, t, orientation_sign);
            return shape_fun(met, c, t) * kernel_W(r, n, kn, r_scale) * abs_J(met, elem, t);
        });
}

double integrate_element_H_laplace(ElementType met, LocalNode c, const Vec2& xi,
                                   const ElementGeometry& elem,
                                   double orientation_sign, int n_gl) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return 0.0;
        }
        return findH_quad_laplace_singular(elem, c, sing_node, orientation_sign, n_gl);
    }

    return adaptive_gl_interval_real(met, xi, elem, -1.0, 1.0, 0, n_gl, [&](double t) {
        const Vec2 r = find_R(met, xi, elem, t);
        const Vec2 n = find_N(met, elem, t, orientation_sign);
        return shape_fun(met, c, t) * kernel_H_laplace(r, n) * abs_J(met, elem, t);
    });
}

}  // namespace bem
