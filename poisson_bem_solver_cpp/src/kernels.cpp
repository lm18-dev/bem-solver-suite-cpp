#include "bem/kernels.hpp"
#include "bem/geometry.hpp"
#include "bem/quadrature.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bem {

namespace {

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
double adaptive_gl_interval(ElementType met,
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
        return adaptive_gl_interval(met, xi, elem, a, mid, depth + 1, n_gl, fn) +
               adaptive_gl_interval(met, xi, elem, mid, b, depth + 1, n_gl, fn);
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

/// Evaluates int_{-1}^{+1} f(t) * ln|t - t0| dt to ~1e-15 precision for t0 in {-1, 0, +1}.
template <typename Func>
double integrate_weighted_log_m1_1(LocalNode singular_node, const Func& f, int n_gl) {
    const GaussRule& rule = gauss_legendre(n_gl);
    if (singular_node == LocalNode::Start) {
        double const_ln2 = 0.0;
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const_ln2 += rule.weights[i] * f(rule.nodes[i]);
        }
        return std::log(2.0) * const_ln2 +
               2.0 * integrate_log_01([&](double u) { return f(-1.0 + 2.0 * u); }, 24);
    }
    if (singular_node == LocalNode::End) {
        double const_ln2 = 0.0;
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const_ln2 += rule.weights[i] * f(rule.nodes[i]);
        }
        return std::log(2.0) * const_ln2 +
               2.0 * integrate_log_01([&](double u) { return f(1.0 - 2.0 * u); }, 24);
    }
    // t0 = 0: split [-1, 0] and [0, 1] -> int_0^1 [f(u) + f(-u)] ln(u) du.
    return integrate_log_01([&](double u) { return f(u) + f(-u); }, 24);
}

}  // namespace

// =============================================================================
// 1. Pointwise Laplace & Poisson Kernels
// =============================================================================

double kernel_G(const Vec2& r, double r_scale) {
    return (1.0 / kTwoPi) * std::log(r.norm() / r_scale);
}

double kernel_H(const Vec2& r, const Vec2& n) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) {
        return 0.0;
    }
    return (1.0 / kTwoPi) * (r.dot(n) / r2);
}

double kernel_V(const Vec2& r, double r_scale) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) {
        // lim_{r -> 0} r^2 * (1 - ln(r / R_0)) = 0
        return 0.0;
    }
    return (r2 / (8.0 * kPi)) * (1.0 - 0.5 * std::log(r2) + std::log(r_scale));
}

double kernel_W(const Vec2& r, const Vec2& n, double r_scale) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) {
        // lim_{r -> 0} r * (1 - 2*ln(r / R_0)) = 0
        return 0.0;
    }
    return (r.dot(n) / (8.0 * kPi)) * (1.0 - std::log(r2) + 2.0 * std::log(r_scale));
}

// =============================================================================
// 2. Lobry & Broche (1994) Pointwise Symmetrized Kernels
// =============================================================================

Complex symmetrized_kernel_G(const Vec2& xi, const Vec2& x,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale) {
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const Vec2 x_t = group.ops[group.inv[g]].apply(x);
        sum += std::conj(irrep.at(g, l, m)) * kernel_G(x_t - xi, r_scale);
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

Complex symmetrized_kernel_H(const Vec2& xi, const Vec2& x, const Vec2& n_at_x,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m) {
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const std::size_t g_inv = group.inv[g];
        const Vec2 x_t = group.ops[g_inv].apply(x);
        const Vec2 n_t = group.ops[g_inv].apply(n_at_x);
        sum += std::conj(irrep.at(g, l, m)) * kernel_H(x_t - xi, n_t);
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

Complex symmetrized_kernel_V(const Vec2& xi, const Vec2& x,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale) {
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const Vec2 x_t = group.ops[group.inv[g]].apply(x);
        sum += std::conj(irrep.at(g, l, m)) * kernel_V(x_t - xi, r_scale);
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

Complex symmetrized_kernel_W(const Vec2& xi, const Vec2& x, const Vec2& n_at_x,
                             const SymmetryGroup& group, const Irrep& irrep,
                             int l, int m, double r_scale) {
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const std::size_t g_inv = group.inv[g];
        const Vec2 x_t = group.ops[g_inv].apply(x);
        const Vec2 n_t = group.ops[g_inv].apply(n_at_x);
        sum += std::conj(irrep.at(g, l, m)) * kernel_W(x_t - xi, n_t, r_scale);
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

// =============================================================================
// 3. Singular Element Integrals (Linear Analytical & Quadratic Factored)
// =============================================================================

double findG_lin_singular(const ElementGeometry& elem, LocalNode c,
                          LocalNode singular_node, double r_scale) {
    const double L = (elem.p3 - elem.p1).norm();
    if (L < 1e-15) {
        throw std::runtime_error("findG_lin_singular: degenerate element of length 0.");
    }
    if (c == LocalNode::Mid || singular_node == LocalNode::Mid) {
        throw std::invalid_argument("findG_lin_singular: Mid node invalid for linear element.");
    }
    if (c == singular_node) {
        return (L / (4.0 * kPi)) * (std::log(L / r_scale) - 1.5);
    }
    return (L / (4.0 * kPi)) * (std::log(L / r_scale) - 0.5);
}

double findG_quad_singular(const ElementGeometry& elem, LocalNode c,
                           LocalNode singular_node, int n_gl, double r_scale) {
    const double t0 = local_node_param(singular_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);

    auto q_vec = [&](double t) -> Vec2 { return p0_fd + (0.5 * (t - t0)) * p0_sd; };

    const GaussRule& rule = gauss_legendre(n_gl);
    double smooth_part = 0.0;
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const double Nc = shape_fun(ElementType::Quadratic, c, t);
        const double J = abs_J(ElementType::Quadratic, elem, t);
        smooth_part += rule.weights[i] * Nc * std::log(q_vec(t).norm() / r_scale) * J;
    }

    const double log_part = integrate_weighted_log_m1_1(
        singular_node,
        [&](double t) {
            return shape_fun(ElementType::Quadratic, c, t) *
                   abs_J(ElementType::Quadratic, elem, t);
        },
        n_gl);

    return (smooth_part + log_part) / kTwoPi;
}

double findH_quad_singular(const ElementGeometry& elem, LocalNode c,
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

double findV_lin_singular(const ElementGeometry& elem, LocalNode c,
                          LocalNode singular_node, double r_scale) {
    const double L = (elem.p3 - elem.p1).norm();
    if (L < 1e-15) {
        throw std::runtime_error("findV_lin_singular: degenerate element of length 0.");
    }
    if (c == LocalNode::Mid || singular_node == LocalNode::Mid) {
        throw std::invalid_argument("findV_lin_singular: Mid node invalid for linear element.");
    }
    const double L3 = L * L * L;
    const double ln_ratio = std::log(L / r_scale);
    if (c == singular_node) {
        // int_0^L (1 - s/L) * (s^2 / 8*pi) * (1 - ln(s/R_0)) ds = L^3/(96*pi)*(19/12 - ln(L/R_0))
        return (L3 / (96.0 * kPi)) * (19.0 / 12.0 - ln_ratio);
    }
    // int_0^L (s/L) * (s^2 / 8*pi) * (1 - ln(s/R_0)) ds = L^3/(32*pi)*(5/4 - ln(L/R_0))
    return (L3 / (32.0 * kPi)) * (1.25 - ln_ratio);
}

double findV_quad_singular(const ElementGeometry& elem, LocalNode c,
                           LocalNode singular_node, int n_gl, double r_scale) {
    // Using exact r(t) = (t - t0) * q(t):
    //   K_V(t) = ((t-t0)^2 |q(t)|^2 / 8*pi) * [ (1 - ln(|q(t)|/R_0)) - ln|t - t0| ]
    const double t0 = local_node_param(singular_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);

    auto q_vec = [&](double t) -> Vec2 { return p0_fd + (0.5 * (t - t0)) * p0_sd; };

    const GaussRule& rule = gauss_legendre(n_gl);
    double smooth_part = 0.0;
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const double dt = t - t0;
        const double q2 = q_vec(t).norm2();
        const double Nc = shape_fun(ElementType::Quadratic, c, t);
        const double J = abs_J(ElementType::Quadratic, elem, t);
        const double smooth_k =
            (dt * dt * q2 / (8.0 * kPi)) * (1.0 - 0.5 * std::log(q2) + std::log(r_scale));
        smooth_part += rule.weights[i] * Nc * smooth_k * J;
    }

    const double log_part = integrate_weighted_log_m1_1(
        singular_node,
        [&](double t) {
            const double dt = t - t0;
            const double q2 = q_vec(t).norm2();
            const double Nc = shape_fun(ElementType::Quadratic, c, t);
            const double J = abs_J(ElementType::Quadratic, elem, t);
            return -Nc * (dt * dt * q2 / (8.0 * kPi)) * J;
        },
        n_gl);

    return smooth_part + log_part;
}

double findW_quad_singular(const ElementGeometry& elem, LocalNode c,
                           LocalNode singular_node, double orientation_sign,
                           int n_gl, double r_scale) {
    // Using exact r(t) . n(t) = -0.5 * (t - t0)^2 * (n(t) . p''):
    //   K_W(t) = -((t-t0)^2 * (n(t).p'') / 16*pi) * (1 - 2*ln(|q(t)|/R_0))
    //          + ((t-t0)^2 * (n(t).p'') / 8*pi)  * ln|t - t0|
    const double t0 = local_node_param(singular_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);
    if (p0_sd.norm2() < 1e-28) {
        return 0.0;
    }

    auto q_vec = [&](double t) -> Vec2 { return p0_fd + (0.5 * (t - t0)) * p0_sd; };

    const GaussRule& rule = gauss_legendre(n_gl);
    double smooth_part = 0.0;
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const double dt = t - t0;
        const double q2 = q_vec(t).norm2();
        const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
        const double np = n.dot(p0_sd);
        const double Nc = shape_fun(ElementType::Quadratic, c, t);
        const double J = abs_J(ElementType::Quadratic, elem, t);
        const double smooth_k =
            -(dt * dt * np / (16.0 * kPi)) * (1.0 - std::log(q2) + 2.0 * std::log(r_scale));
        smooth_part += rule.weights[i] * Nc * smooth_k * J;
    }

    const double log_part = integrate_weighted_log_m1_1(
        singular_node,
        [&](double t) {
            const double dt = t - t0;
            const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
            const double np = n.dot(p0_sd);
            const double Nc = shape_fun(ElementType::Quadratic, c, t);
            const double J = abs_J(ElementType::Quadratic, elem, t);
            return Nc * (dt * dt * np / (8.0 * kPi)) * J;
        },
        n_gl);

    return smooth_part + log_part;
}

// =============================================================================
// 4. Unified Single-Element Integrators
// =============================================================================

double integrate_element_G(ElementType met, LocalNode c, const Vec2& xi,
                           const ElementGeometry& elem, int n_gl, double r_scale) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return findG_lin_singular(elem, c, sing_node, r_scale);
        }
        return findG_quad_singular(elem, c, sing_node, std::max(n_gl, 20), r_scale);
    }

    return adaptive_gl_interval(met, xi, elem, -1.0, 1.0, 0, n_gl, [&](double t) {
        return shape_fun(met, c, t) * kernel_G(find_R(met, xi, elem, t), r_scale) *
               abs_J(met, elem, t);
    });
}

double integrate_element_H(ElementType met, LocalNode c, const Vec2& xi,
                           const ElementGeometry& elem, double orientation_sign, int n_gl) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return 0.0;
        }
        return findH_quad_singular(elem, c, sing_node, orientation_sign, n_gl);
    }

    return adaptive_gl_interval(met, xi, elem, -1.0, 1.0, 0, n_gl, [&](double t) {
        const Vec2 r = find_R(met, xi, elem, t);
        const Vec2 n = find_N(met, elem, t, orientation_sign);
        return shape_fun(met, c, t) * kernel_H(r, n) * abs_J(met, elem, t);
    });
}

double integrate_element_V(ElementType met, LocalNode c, const Vec2& xi,
                           const ElementGeometry& elem, int n_gl, double r_scale) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return findV_lin_singular(elem, c, sing_node, r_scale);
        }
        return findV_quad_singular(elem, c, sing_node, std::max(n_gl, 20), r_scale);
    }

    return adaptive_gl_interval(met, xi, elem, -1.0, 1.0, 0, n_gl, [&](double t) {
        return shape_fun(met, c, t) * kernel_V(find_R(met, xi, elem, t), r_scale) *
               abs_J(met, elem, t);
    });
}

double integrate_element_W(ElementType met, LocalNode c, const Vec2& xi,
                           const ElementGeometry& elem, double orientation_sign,
                           int n_gl, double r_scale) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return 0.0;
        }
        return findW_quad_singular(elem, c, sing_node, orientation_sign, std::max(n_gl, 20), r_scale);
    }

    return adaptive_gl_interval(met, xi, elem, -1.0, 1.0, 0, n_gl, [&](double t) {
        const Vec2 r = find_R(met, xi, elem, t);
        const Vec2 n = find_N(met, elem, t, orientation_sign);
        return shape_fun(met, c, t) * kernel_W(r, n, r_scale) * abs_J(met, elem, t);
    });
}

}  // namespace bem
