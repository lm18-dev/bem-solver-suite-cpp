#include "bem/kernels.hpp"
#include "bem/geometry.hpp"
#include "bem/quadrature.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bem {

namespace {

/// Checks whether collocation point `xi` coincides with one of the element's nodes.
/// Returns true and sets `out_node` if matched within relative geometric tolerance.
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

/// Recursive Gauss-Legendre integration on parameter subinterval [a, b] in [-1, 1],
/// bisecting automatically whenever `xi` is close to the sub-element (near-singular).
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

    // If the evaluation point is closer than 0.75 * sub-element length, bisect.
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

}  // namespace

double kernel_G(const Vec2& r, double r_scale) {
    return (1.0 / kTwoPi) * std::log(r.norm() / r_scale);
}

double kernel_H(const Vec2& r, const Vec2& n) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) {
        return 0.0;
    }
    // Exact equivalent of (1/(2*pi)) * cos(angle(n) - angle(r)) / |r|
    return (1.0 / kTwoPi) * (r.dot(n) / r2);
}

Complex symmetrized_kernel_G(const Vec2& xi,
                             const Vec2& x,
                             const SymmetryGroup& group,
                             const Irrep& irrep,
                             int l,
                             int m,
                             double r_scale) {
    // Lobry & Broche (1994) p. 235:
    //   w^(nu)_{l,m,i}(x) = (d_nu / n_G) * sum_{g in G} conj(D^(nu)_{l,m}(g)) * K_G(g^{-1}*x - xi)
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const std::size_t g_inv = group.inv[g];
        const Vec2 x_t = group.ops[g_inv].apply(x);
        const double k_val = kernel_G(x_t - xi, r_scale);
        sum += std::conj(irrep.at(g, l, m)) * k_val;
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

Complex symmetrized_kernel_H(const Vec2& xi,
                             const Vec2& x,
                             const Vec2& n_at_x,
                             const SymmetryGroup& group,
                             const Irrep& irrep,
                             int l,
                             int m) {
    // Lobry & Broche (1994) p. 235:
    //   dw^(nu)_{l,m,i}/dn(x) = (d_nu / n_G) * sum_{g in G} conj(D^(nu)_{l,m}(g)) *
    //                           K_H(g^{-1}*x - xi, g^{-1}*n_at_x).
    // Note: Applying the orthogonal matrix g^{-1} directly to the outward normal n_at_x
    // automatically yields the true OUTWARD normal at g^{-1}*x for both rotations and reflections!
    Complex sum(0.0, 0.0);
    const std::size_t nG = group.order();
    for (std::size_t g = 0; g < nG; ++g) {
        const std::size_t g_inv = group.inv[g];
        const Vec2 x_t = group.ops[g_inv].apply(x);
        const Vec2 n_t = group.ops[g_inv].apply(n_at_x);
        const double k_val = kernel_H(x_t - xi, n_t);
        sum += std::conj(irrep.at(g, l, m)) * k_val;
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(nG)) * sum;
}

double findG_lin_singular(const ElementGeometry& elem,
                          LocalNode c,
                          LocalNode singular_node,
                          double r_scale) {
    const double L = (elem.p3 - elem.p1).norm();
    if (L < 1e-15) {
        throw std::runtime_error("findG_lin_singular: degenerate element of length 0.");
    }
    if (c == LocalNode::Mid || singular_node == LocalNode::Mid) {
        throw std::invalid_argument("findG_lin_singular: Mid node invalid for linear element.");
    }

    // Analytical integration over s in [0, L]:
    //   Same node (N = 1 - s/L):  L/(4*pi) * (ln(L / r_scale) - 1.5)
    //   Other node (N = s/L):     L/(4*pi) * (ln(L / r_scale) - 0.5)
    if (c == singular_node) {
        return (L / (4.0 * kPi)) * (std::log(L / r_scale) - 1.5);
    }
    return (L / (4.0 * kPi)) * (std::log(L / r_scale) - 0.5);
}

double findG_quad_singular(const ElementGeometry& elem,
                           LocalNode c,
                           LocalNode singular_node,
                           int n_gl,
                           double r_scale) {
    const double t0 = local_node_param(singular_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);

    // Exact factorization: p(t) - p(t0) = (t - t0) * q(t),
    // where q(t) = p'(t0) + 0.5 * (t - t0) * p'' is strictly non-zero on [-1, 1].
    auto q_vec = [&](double t) -> Vec2 {
        return p0_fd + (0.5 * (t - t0)) * p0_sd;
    };

    // Part 1: Smooth integral (1 / 2*pi) * int_{-1}^{+1} N_c(t) * ln(|q(t)| / r_scale) * |J(t)| dt
    const GaussRule& rule = gauss_legendre(n_gl);
    double smooth_part = 0.0;
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const double Nc = shape_fun(ElementType::Quadratic, c, t);
        const double J = abs_J(ElementType::Quadratic, elem, t);
        smooth_part += rule.weights[i] * Nc * std::log(q_vec(t).norm() / r_scale) * J;
    }

    // Part 2: Pure logarithmic integral int_{-1}^{+1} f(t) * ln|t - t0| dt,
    // where f(t) = N_c(t) * |J(t)|.
    auto f = [&](double t) -> double {
        return shape_fun(ElementType::Quadratic, c, t) *
               abs_J(ElementType::Quadratic, elem, t);
    };

    double log_part = 0.0;
    if (singular_node == LocalNode::Start) {
        // t0 = -1: substitute t = -1 + 2u, u in [0, 1], dt = 2 du, ln(t+1) = ln(2) + ln(u).
        double const_ln2 = 0.0;
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const_ln2 += rule.weights[i] * f(rule.nodes[i]);
        }
        log_part = std::log(2.0) * const_ln2 +
                   2.0 * integrate_log_01([&](double u) { return f(-1.0 + 2.0 * u); }, 24);
    } else if (singular_node == LocalNode::End) {
        // t0 = +1: substitute t = 1 - 2u, u in [0, 1], dt = 2 du, ln(1-t) = ln(2) + ln(u).
        double const_ln2 = 0.0;
        for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
            const_ln2 += rule.weights[i] * f(rule.nodes[i]);
        }
        log_part = std::log(2.0) * const_ln2 +
                   2.0 * integrate_log_01([&](double u) { return f(1.0 - 2.0 * u); }, 24);
    } else {
        // t0 = 0: split into [-1, 0] and [0, 1], combine as int_0^1 [f(u) + f(-u)] ln(u) du.
        log_part = integrate_log_01([&](double u) { return f(u) + f(-u); }, 24);
    }

    return (smooth_part + log_part) / kTwoPi;
}

double findH_quad_singular(const ElementGeometry& elem,
                           LocalNode c,
                           LocalNode singular_node,
                           double orientation_sign,
                           int n_gl) {
    const double t0 = local_node_param(singular_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);

    // If the element is straight (p'' == 0), r(t) . n(t) == 0 everywhere -> exact 0.
    if (p0_sd.norm2() < 1e-28) {
        return 0.0;
    }

    // Exact factored smooth kernel:
    //   K_H(t) = -(1 / (4*pi)) * (n(t) . p'') / |q(t)|^2
    // where q(t) = p'(t0) + 0.5*(t - t0)*p''.
    const GaussRule& rule = gauss_legendre(n_gl);
    double sum = 0.0;
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const Vec2 q = p0_fd + (0.5 * (t - t0)) * p0_sd;
        const Vec2 n = find_N(ElementType::Quadratic, elem, t, orientation_sign);
        const double Nc = shape_fun(ElementType::Quadratic, c, t);
        const double J = abs_J(ElementType::Quadratic, elem, t);
        const double kH = -(n.dot(p0_sd)) / (4.0 * kPi * q.norm2());
        sum += rule.weights[i] * Nc * kH * J;
    }
    return sum;
}

double integrate_element_G(ElementType met,
                           LocalNode c,
                           const Vec2& xi,
                           const ElementGeometry& elem,
                           int n_gl,
                           double r_scale) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return findG_lin_singular(elem, c, sing_node, r_scale);
        }
        return findG_quad_singular(elem, c, sing_node, std::max(n_gl, 20), r_scale);
    }

    // Regular or near-singular element: adaptive Gauss-Legendre quadrature.
    return adaptive_gl_interval(met, xi, elem, -1.0, 1.0, 0, n_gl, [&](double t) {
        const Vec2 r = find_R(met, xi, elem, t);
        const double Nc = shape_fun(met, c, t);
        const double J = abs_J(met, elem, t);
        return Nc * kernel_G(r, r_scale) * J;
    });
}

double integrate_element_H(ElementType met,
                           LocalNode c,
                           const Vec2& xi,
                           const ElementGeometry& elem,
                           double orientation_sign,
                           int n_gl) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            // Straight element passing through xi: r(t) is parallel to tangent -> r.n == 0.
            return 0.0;
        }
        return findH_quad_singular(elem, c, sing_node, orientation_sign, n_gl);
    }

    // Regular or near-singular element: adaptive Gauss-Legendre quadrature.
    return adaptive_gl_interval(met, xi, elem, -1.0, 1.0, 0, n_gl, [&](double t) {
        const Vec2 r = find_R(met, xi, elem, t);
        const Vec2 n = find_N(met, elem, t, orientation_sign);
        const double Nc = shape_fun(met, c, t);
        const double J = abs_J(met, elem, t);
        return Nc * kernel_H(r, n) * J;
    });
}

double integrate_element_H_unit(ElementType met,
                                const Vec2& xi,
                                const ElementGeometry& elem,
                                double orientation_sign,
                                int n_gl) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return 0.0;
        }
        // Curvature-factored smooth integral with weight N(t) = 1.
        const double t0 = local_node_param(sing_node);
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
            const double J = abs_J(ElementType::Quadratic, elem, t);
            sum += rule.weights[i] * (-(n.dot(p0_sd)) / (4.0 * kPi * q.norm2())) * J;
        }
        return sum;
    }

    return adaptive_gl_interval(met, xi, elem, -1.0, 1.0, 0, n_gl, [&](double t) {
        const Vec2 r = find_R(met, xi, elem, t);
        const Vec2 n = find_N(met, elem, t, orientation_sign);
        const double J = abs_J(met, elem, t);
        return kernel_H(r, n) * J;
    });
}

}  // namespace bem
