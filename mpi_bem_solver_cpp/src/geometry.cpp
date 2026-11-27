#include "bem/geometry.hpp"

#include <cmath>
#include <stdexcept>

namespace bem {

double shape_fun(ElementType met, LocalNode c, double t) {
    if (met == ElementType::Linear) {
        switch (c) {
            case LocalNode::Start:
                // N_1(t) = (1 - t) / 2
                return 0.5 * (1.0 - t);
            case LocalNode::End:
                // N_3(t) = (1 + t) / 2
                return 0.5 * (1.0 + t);
            case LocalNode::Mid:
                throw std::invalid_argument(
                    "shape_fun: LocalNode::Mid (c=2) is invalid for linear elements.");
        }
    } else if (met == ElementType::Quadratic) {
        switch (c) {
            case LocalNode::Start:
                // N_1(t) = -0.5 * t * (1 - t) = 0.5 * t * (t - 1)
                return 0.5 * t * (t - 1.0);
            case LocalNode::Mid:
                // N_2(t) = (1 - t) * (1 + t) = 1 - t^2
                return 1.0 - t * t;
            case LocalNode::End:
                // N_3(t) = +0.5 * t * (1 + t)
                return 0.5 * t * (t + 1.0);
        }
    }
    throw std::invalid_argument("shape_fun: unsupported ElementType.");
}

double shape_fun_deriv(ElementType met, LocalNode c, double t) {
    if (met == ElementType::Linear) {
        switch (c) {
            case LocalNode::Start:
                return -0.5;
            case LocalNode::End:
                return +0.5;
            case LocalNode::Mid:
                throw std::invalid_argument(
                    "shape_fun_deriv: LocalNode::Mid (c=2) is invalid for linear elements.");
        }
    } else if (met == ElementType::Quadratic) {
        switch (c) {
            case LocalNode::Start:
                // d/dt [0.5 * (t^2 - t)] = t - 0.5
                return t - 0.5;
            case LocalNode::Mid:
                // d/dt [1 - t^2] = -2t
                return -2.0 * t;
            case LocalNode::End:
                // d/dt [0.5 * (t^2 + t)] = t + 0.5
                return t + 0.5;
        }
    }
    throw std::invalid_argument("shape_fun_deriv: unsupported ElementType.");
}

Vec2 eval_point(ElementType met, const ElementGeometry& elem, double t) {
    if (met == ElementType::Linear) {
        const double n1 = shape_fun(met, LocalNode::Start, t);
        const double n3 = shape_fun(met, LocalNode::End, t);
        return n1 * elem.p1 + n3 * elem.p3;
    }
    // Quadratic isoparametric mapping: x(t) = N1(t)*p1 + N2(t)*p2 + N3(t)*p3
    const double n1 = shape_fun(met, LocalNode::Start, t);
    const double n2 = shape_fun(met, LocalNode::Mid, t);
    const double n3 = shape_fun(met, LocalNode::End, t);
    return n1 * elem.p1 + n2 * elem.p2 + n3 * elem.p3;
}

Vec2 eval_tangent(ElementType met, const ElementGeometry& elem, double t) {
    if (met == ElementType::Linear) {
        // Exact constant derivative dx/dt = (p3 - p1) / 2.
        // Note: independent of p2, making linear elements immune to midpoint bugs.
        return 0.5 * (elem.p3 - elem.p1);
    }
    // For quadratic elements:
    //   x'(t) = (t - 0.5)*p1 - 2t*p2 + (t + 0.5)*p3
    //         = 0.5*(p3 - p1) + t*(p1 - 2*p2 + p3)
    // Notice this matches b1 + 2*b2*t in the original abs_J.m.
    const Vec2 b1 = 0.5 * (elem.p3 - elem.p1);
    const Vec2 b2 = 0.5 * (elem.p1 - 2.0 * elem.p2 + elem.p3);
    return b1 + (2.0 * t) * b2;
}

Vec2 eval_second_deriv(ElementType met, const ElementGeometry& elem) {
    if (met == ElementType::Linear) {
        return {0.0, 0.0};
    }
    // d^2x/dt^2 = p1 - 2*p2 + p3 (constant across the quadratic element).
    return elem.p1 - 2.0 * elem.p2 + elem.p3;
}

double abs_J(ElementType met, const ElementGeometry& elem, double t) {
    return eval_tangent(met, elem, t).norm();
}

Vec2 find_R(ElementType met, const Vec2& xi, const ElementGeometry& elem, double t) {
    // Radius vector pointing FROM collocation point xi TO boundary point x(t):
    //   r(t) = x(t) - xi
    return eval_point(met, elem, t) - xi;
}

Vec2 find_N(ElementType met, const ElementGeometry& elem, double t,
            double orientation_sign) {
    // Exact analytical tangent vector (dx/dt, dy/dt).
    const Vec2 tang = eval_tangent(met, elem, t);
    const double len = tang.norm();
    if (len < 1e-15) {
        throw std::runtime_error("find_N: degenerate boundary element with zero Jacobian.");
    }
    // Rotate CCW tangent 90 deg clockwise -> outward normal (dy/dt, -dx/dt) / ||dx/dt||.
    // Multiply by orientation_sign (+1 for proper isometries, -1 for reflections).
    const double s = orientation_sign / len;
    return {s * tang.y, -s * tang.x};
}

double local_node_param(LocalNode c) {
    switch (c) {
        case LocalNode::Start: return -1.0;
        case LocalNode::Mid:   return  0.0;
        case LocalNode::End:   return +1.0;
    }
    throw std::invalid_argument("local_node_param: invalid LocalNode.");
}

}  // namespace bem
