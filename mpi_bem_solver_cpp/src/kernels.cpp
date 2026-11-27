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
    return integrate_log_01([&](double u) { return f(u) + f(-u); }, 24);
}

/// Accumulates all local shape-function contributions and all active kernels in ONE
/// shared Gauss-Legendre pass over parameter interval [a, b] (with adaptive bisection).
void adaptive_gl_pack(ElementType met,
                      const Vec2& xi,
                      const ElementGeometry& elem,
                      double orient,
                      bool include_poisson,
                      double a,
                      double b,
                      int depth,
                      int n_gl,
                      double r_scale,
                      ElementKernelPack& acc) {
    const Vec2 pa = eval_point(met, elem, a);
    const Vec2 pm = eval_point(met, elem, 0.5 * (a + b));
    const Vec2 pb = eval_point(met, elem, b);
    const double sub_len = (pa - pm).norm() + (pm - pb).norm();
    const double min_dist = std::min({(xi - pa).norm(), (xi - pm).norm(), (xi - pb).norm()});

    constexpr int kMaxDepth = 6;
    if (depth < kMaxDepth && min_dist < 0.75 * sub_len) {
        const double mid = 0.5 * (a + b);
        adaptive_gl_pack(met, xi, elem, orient, include_poisson, a, mid, depth + 1, n_gl, r_scale, acc);
        adaptive_gl_pack(met, xi, elem, orient, include_poisson, mid, b, depth + 1, n_gl, r_scale, acc);
        return;
    }

    const GaussRule& rule = gauss_legendre(n_gl);
    const double half = 0.5 * (b - a);
    const double center = 0.5 * (a + b);
    const double ln_r_scale = std::log(r_scale);

    for (std::size_t q = 0; q < rule.nodes.size(); ++q) {
        const double t = center + half * rule.nodes[q];
        const double w_dt = half * rule.weights[q];

        // Compute element geometry, tangent, Jacobian, and normal ONLY ONCE per Gauss point!
        const Vec2 tang = eval_tangent(met, elem, t);
        const double J = tang.norm();
        const double inv_J = orient / J;
        const Vec2 n{inv_J * tang.y, -inv_J * tang.x};

        const Vec2 r = eval_point(met, elem, t) - xi;
        const double r2 = r.norm2();
        const double r_dot_n = r.dot(n);
        const double ln_r = (r2 > 1e-28) ? (0.5 * std::log(r2) - ln_r_scale) : 0.0;

        // Evaluate all kernels from shared (r2, r_dot_n, ln_r)
        const double wJ = w_dt * J;
        const double kH = (r2 > 1e-28) ? ((1.0 / kTwoPi) * (r_dot_n / r2)) : 0.0;
        const double kG = (1.0 / kTwoPi) * ln_r;
        const double kW = include_poisson ? ((r_dot_n / (8.0 * kPi)) * (1.0 - 2.0 * ln_r)) : 0.0;
        const double kV = include_poisson ? ((r2 / (8.0 * kPi)) * (1.0 - ln_r)) : 0.0;

        // Accumulate into all active local shape functions simultaneously
        if (met == ElementType::Linear) {
            const double N0 = 0.5 * (1.0 - t);
            const double N2 = 0.5 * (1.0 + t);
            acc.H[0] += wJ * N0 * kH;
            acc.H[2] += wJ * N2 * kH;
            acc.G[0] += wJ * N0 * kG;
            acc.G[2] += wJ * N2 * kG;
            if (include_poisson) {
                acc.W[0] += wJ * N0 * kW;
                acc.W[2] += wJ * N2 * kW;
                acc.V[0] += wJ * N0 * kV;
                acc.V[2] += wJ * N2 * kV;
            }
        } else {
            const double N0 = 0.5 * t * (t - 1.0);
            const double N1 = 1.0 - t * t;
            const double N2 = 0.5 * t * (t + 1.0);
            acc.H[0] += wJ * N0 * kH;
            acc.H[1] += wJ * N1 * kH;
            acc.H[2] += wJ * N2 * kH;
            acc.G[0] += wJ * N0 * kG;
            acc.G[1] += wJ * N1 * kG;
            acc.G[2] += wJ * N2 * kG;
            if (include_poisson) {
                acc.W[0] += wJ * N0 * kW;
                acc.W[1] += wJ * N1 * kW;
                acc.W[2] += wJ * N2 * kW;
                acc.V[0] += wJ * N0 * kV;
                acc.V[1] += wJ * N1 * kV;
                acc.V[2] += wJ * N2 * kV;
            }
        }
    }
}

/// Exact singular pack for a straight linear element containing xi.
ElementKernelPack singular_linear_pack(const ElementGeometry& elem,
                                       LocalNode sing_node,
                                       bool include_poisson,
                                       double r_scale) {
    ElementKernelPack pack;
    const double L = (elem.p3 - elem.p1).norm();
    const double ln_ratio = std::log(L / r_scale);

    // H and W vanish identically on straight elements passing through xi (r . n == 0).
    const double g_self = (L / (4.0 * kPi)) * (ln_ratio - 1.5);
    const double g_adj  = (L / (4.0 * kPi)) * (ln_ratio - 0.5);

    if (sing_node == LocalNode::Start) {
        pack.G[0] = g_self;
        pack.G[2] = g_adj;
    } else {
        pack.G[0] = g_adj;
        pack.G[2] = g_self;
    }

    if (include_poisson) {
        const double L3 = L * L * L;
        const double v_self = (L3 / (96.0 * kPi)) * (19.0 / 12.0 - ln_ratio);
        const double v_adj  = (L3 / (32.0 * kPi)) * (1.25 - ln_ratio);
        if (sing_node == LocalNode::Start) {
            pack.V[0] = v_self;
            pack.V[2] = v_adj;
        } else {
            pack.V[0] = v_adj;
            pack.V[2] = v_self;
        }
    }
    return pack;
}

/// Exact factored singular pack for a curved quadratic element containing xi at t0.
ElementKernelPack singular_quadratic_pack(const ElementGeometry& elem,
                                          LocalNode sing_node,
                                          double orient,
                                          bool include_poisson,
                                          int n_gl,
                                          double r_scale) {
    ElementKernelPack pack;
    const int n_sing = std::max(n_gl, 20);
    const double t0 = local_node_param(sing_node);
    const Vec2 p0_fd = eval_tangent(ElementType::Quadratic, elem, t0);
    const Vec2 p0_sd = eval_second_deriv(ElementType::Quadratic, elem);
    const bool is_curved = (p0_sd.norm2() >= 1e-28);
    const double ln_r_scale = std::log(r_scale);

    auto q_vec = [&](double t) -> Vec2 { return p0_fd + (0.5 * (t - t0)) * p0_sd; };

    // Part 1: Single shared Gauss-Legendre pass for ALL smooth parts (H, G_smooth, W_smooth, V_smooth)
    const GaussRule& rule = gauss_legendre(n_sing);
    for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double t = rule.nodes[i];
        const double dt = t - t0;
        const double dt2 = dt * dt;
        const double w = rule.weights[i];

        const Vec2 tang = eval_tangent(ElementType::Quadratic, elem, t);
        const double J = tang.norm();
        const double inv_J = orient / J;
        const Vec2 n{inv_J * tang.y, -inv_J * tang.x};
        const double q2 = q_vec(t).norm2();
        const double ln_q = 0.5 * std::log(q2) - ln_r_scale;
        const double np = is_curved ? n.dot(p0_sd) : 0.0;

        const double kH = is_curved ? (-np / (4.0 * kPi * q2)) : 0.0;
        const double kG_s = ln_q / kTwoPi;
        const double kW_s = (include_poisson && is_curved)
                                ? (-(dt2 * np / (16.0 * kPi)) * (1.0 - 2.0 * ln_q))
                                : 0.0;
        const double kV_s = include_poisson ? ((dt2 * q2 / (8.0 * kPi)) * (1.0 - ln_q)) : 0.0;

        const double N[3] = {0.5 * t * (t - 1.0), 1.0 - t * t, 0.5 * t * (t + 1.0)};
        const double wJ = w * J;
        for (int loc = 0; loc < 3; ++loc) {
            pack.H[loc] += wJ * N[loc] * kH;
            pack.G[loc] += wJ * N[loc] * kG_s;
            if (include_poisson) {
                pack.W[loc] += wJ * N[loc] * kW_s;
                pack.V[loc] += wJ * N[loc] * kV_s;
            }
        }
    }

    // Part 2: Pure logarithmic ln|t - t0| integrals via cubic-Duffy quadrature for each local node
    const LocalNode nodes[3] = {LocalNode::Start, LocalNode::Mid, LocalNode::End};
    for (int loc = 0; loc < 3; ++loc) {
        const LocalNode c = nodes[loc];
        pack.G[loc] += integrate_weighted_log_m1_1(
                           sing_node,
                           [&](double t) {
                               return shape_fun(ElementType::Quadratic, c, t) *
                                      abs_J(ElementType::Quadratic, elem, t);
                           },
                           n_sing) /
                       kTwoPi;

        if (include_poisson) {
            pack.V[loc] += integrate_weighted_log_m1_1(
                sing_node,
                [&](double t) {
                    const double dt = t - t0;
                    const double q2 = q_vec(t).norm2();
                    return -shape_fun(ElementType::Quadratic, c, t) *
                           (dt * dt * q2 / (8.0 * kPi)) *
                           abs_J(ElementType::Quadratic, elem, t);
                },
                n_sing);

            if (is_curved) {
                pack.W[loc] += integrate_weighted_log_m1_1(
                    sing_node,
                    [&](double t) {
                        const double dt = t - t0;
                        const Vec2 n = find_N(ElementType::Quadratic, elem, t, orient);
                        return shape_fun(ElementType::Quadratic, c, t) *
                               (dt * dt * n.dot(p0_sd) / (8.0 * kPi)) *
                               abs_J(ElementType::Quadratic, elem, t);
                    },
                    n_sing);
            }
        }
    }

    return pack;
}

}  // namespace

// =============================================================================
// Pointwise Fundamental Kernels
// =============================================================================

double kernel_G(const Vec2& r, double r_scale) {
    return (1.0 / kTwoPi) * std::log(r.norm() / r_scale);
}

double kernel_H(const Vec2& r, const Vec2& n) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) return 0.0;
    return (1.0 / kTwoPi) * (r.dot(n) / r2);
}

double kernel_V(const Vec2& r, double r_scale) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) return 0.0;
    return (r2 / (8.0 * kPi)) * (1.0 - 0.5 * std::log(r2) + std::log(r_scale));
}

double kernel_W(const Vec2& r, const Vec2& n, double r_scale) {
    const double r2 = r.norm2();
    if (r2 < 1e-28) return 0.0;
    return (r.dot(n) / (8.0 * kPi)) * (1.0 - std::log(r2) + 2.0 * std::log(r_scale));
}

// =============================================================================
// Refactored Single-Pass & Irrep-Direct Batched Integrators
// =============================================================================

ElementKernelPack integrate_element_pack(ElementType met,
                                         const Vec2& xi,
                                         const ElementGeometry& elem,
                                         double orientation_sign,
                                         bool include_poisson,
                                         int n_gl,
                                         double r_scale) {
    LocalNode sing_node;
    if (detect_singular_node(met, xi, elem, sing_node)) {
        if (met == ElementType::Linear) {
            return singular_linear_pack(elem, sing_node, include_poisson, r_scale);
        }
        return singular_quadratic_pack(elem, sing_node, orientation_sign, include_poisson, n_gl, r_scale);
    }

    ElementKernelPack acc;
    adaptive_gl_pack(met, xi, elem, orientation_sign, include_poisson,
                     -1.0, 1.0, 0, n_gl, r_scale, acc);
    return acc;
}

IrrepElementKernelPack integrate_irrep_element_pack(ElementType met,
                                                    const Vec2& xi,
                                                    const ElementGeometry& cell_elem,
                                                    const ElementConnectivity& conn,
                                                    const SymmetryGroup& group,
                                                    const Irrep& irrep,
                                                    bool include_poisson,
                                                    int n_gl,
                                                    double r_scale) {
    const int d = irrep.dim;
    const std::size_t nG = group.order();
    IrrepElementKernelPack out(d);

    const std::size_t shifts[3] = {
        conn.start.group_shift,
        conn.mid.group_shift,
        conn.end.group_shift
    };
    const int active_slots[3] = {0, (met == ElementType::Quadratic) ? 1 : -1, 2};

    for (std::size_t g = 0; g < nG; ++g) {
        const SymmetryOp& op = group.ops[g];
        const ElementGeometry elem_t = op.apply_element(cell_elem);

        // Single-pass physical element kernel evaluation for transformed copy g(cell_elem)
        const ElementKernelPack phys =
            integrate_element_pack(met, xi, elem_t, op.det, include_poisson, n_gl, r_scale);

        // Accumulate Lobry & Broche Eq. (9) Fourier-weighted symmetrized kernels:
        //   (n_G / d_nu) * conj(K^(nu)_{l,m}) = sum_{s in G} conj(D^(nu)_{m,l}(s)) * K(s*x - xi)
        for (int loc : active_slots) {
            if (loc < 0) continue;
            const std::size_t s_eff = group.mul[g][shifts[loc]];
            for (int m = 0; m < d; ++m) {
                for (int l = 0; l < d; ++l) {
                    const Complex w = std::conj(irrep.at(s_eff, m, l));
                    out.at(out.H, loc, m, l) += w * phys.H[loc];
                    out.at(out.G, loc, m, l) += w * phys.G[loc];
                    if (include_poisson) {
                        out.at(out.W, loc, m, l) += w * phys.W[loc];
                        out.at(out.V, loc, m, l) += w * phys.V[loc];
                    }
                }
            }
        }
    }

    return out;
}

}  // namespace bem
