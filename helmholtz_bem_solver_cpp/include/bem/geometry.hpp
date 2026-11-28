#pragma once

/**
 * @file geometry.hpp
 * @brief Isoparametric element geometry: shape functions, Jacobian, radius vector,
 *        and analytical outward unit normal.
 *
 * Ports and corrects the original MATLAB functions:
 *   - `shape_fun.m` -> `shape_fun()` (plus `shape_fun_deriv()`)
 *   - `abs_J.m`     -> `abs_J()`
 *   - `find_R.m`    -> `find_R()`
 *   - `find_N.m`    -> `find_N()`
 *
 * Key improvements over the original MATLAB implementation:
 *   1. `find_N` uses EXACT analytical derivatives of the shape functions instead of
 *      finite differences (`dt = 1e-5`), eliminating truncation/cancellation error.
 *   2. `find_N` accepts `orientation_sign` (= det(g) in {+1, -1}) so that reflected
 *      symmetry elements still produce the true OUTWARD normal vector.
 *   3. `abs_J` explicitly dispatches on `ElementType` so linear elements always use
 *      their exact constant half-length L/2, immune to midpoint bugs.
 *   4. Invalid arguments throw `std::invalid_argument` instead of printing a message
 *      and returning uninitialized values.
 */

#include "bem/types.hpp"

namespace bem {

/**
 * @brief Evaluates the 1D Lagrange shape function N_c(t) on the reference interval [-1, 1].
 *
 * Linear elements (ElementType::Linear):
 *   - Start (c=1): N_1(t) = 0.5 * (1 - t)   [= 1 at t=-1, 0 at t=+1]
 *   - End   (c=3): N_3(t) = 0.5 * (1 + t)   [= 0 at t=-1, 1 at t=+1]
 *   - Mid   (c=2): invalid -> throws std::invalid_argument
 *
 * Quadratic elements (ElementType::Quadratic):
 *   - Start (c=1): N_1(t) = 0.5 * t * (t - 1)   [= 1 at t=-1, 0 at t=0, +1]
 *   - Mid   (c=2): N_2(t) = (1 - t) * (1 + t)   [= 1 at t= 0, 0 at t=-1,+1]
 *   - End   (c=3): N_3(t) = 0.5 * t * (t + 1)   [= 1 at t=+1, 0 at t=-1, 0]
 */
double shape_fun(ElementType met, LocalNode c, double t);

/**
 * @brief Evaluates the analytical derivative dN_c/dt on [-1, 1].
 */
double shape_fun_deriv(ElementType met, LocalNode c, double t);

/**
 * @brief Evaluates the physical boundary point x(t) = sum_c N_c(t) * p_c.
 */
Vec2 eval_point(ElementType met, const ElementGeometry& elem, double t);

/**
 * @brief Evaluates the exact unnormalized tangent vector dx/dt = sum_c N'_c(t) * p_c.
 */
Vec2 eval_tangent(ElementType met, const ElementGeometry& elem, double t);

/**
 * @brief Evaluates the exact second derivative d^2x/dt^2 (zero for linear elements;
 *        constant p1 - 2*p2 + p3 for quadratic elements).
 */
Vec2 eval_second_deriv(ElementType met, const ElementGeometry& elem);

/**
 * @brief Evaluates the arc-length Jacobian |J(t)| = ||dx/dt|| so that dGamma = |J(t)| dt.
 *
 * Port of `abs_J.m`.
 */
double abs_J(ElementType met, const ElementGeometry& elem, double t);

/**
 * @brief Evaluates the relative position vector r(t) = x(t) - xi from the collocation
 *        point xi to the boundary integration point x(t).
 *
 * Port of `find_R.m`.
 */
Vec2 find_R(ElementType met, const Vec2& xi, const ElementGeometry& elem, double t);

/**
 * @brief Evaluates the exact outward unit normal vector n(t) = (nx, ny) at parameter t.
 *
 * Port of `find_N.m`, upgraded from finite differences to exact analytical derivatives.
 *
 * Orientation rule:
 *   For a counter-clockwise (CCW) boundary, rotating the tangent (x'(t), y'(t)) clockwise
 *   by 90 degrees gives (y'(t), -x'(t)), which points OUTWARD.
 *   When an element has been mapped by an improper isometry (a reflection, det(g) = -1),
 *   its parametrization runs clockwise; pass `orientation_sign = -1.0` so that the returned
 *   vector is flipped back to the true OUTWARD normal.
 */
Vec2 find_N(ElementType met, const ElementGeometry& elem, double t,
            double orientation_sign = 1.0);

/**
 * @brief Returns the reference parameter t0 in {-1, 0, +1} corresponding to a LocalNode.
 */
double local_node_param(LocalNode c);

}  // namespace bem
