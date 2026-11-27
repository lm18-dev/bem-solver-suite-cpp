#pragma once

/**
 * @file types.hpp
 * @brief Core data structures for the 2D Laplace & Poisson Boundary Element Method (BEM) solver.
 *
 * Mathematical convention:
 *   We solve the 2D interior Poisson (or Laplace when f == 0) equation:
 *       nabla^2 u(x, y) = f(x, y)   in Omega
 *   with boundary Gamma = dOmega oriented COUNTER-CLOCKWISE (CCW), so that rotating
 *   the tangent vector 90 degrees clockwise yields the OUTWARD unit normal n = (nx, ny).
 *   The normal flux is defined as q = du/dn = grad(u) . n.
 */

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace bem {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

using Complex = std::complex<double>;

/**
 * @brief 2D Cartesian point or vector.
 */
struct Vec2 {
    double x = 0.0;
    double y = 0.0;

    constexpr Vec2() = default;
    constexpr Vec2(double x_, double y_) : x(x_), y(y_) {}

    constexpr Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator*(double s) const { return {x * s, y * s}; }
    constexpr Vec2 operator/(double s) const { return {x / s, y / s}; }

    double dot(const Vec2& o) const { return x * o.x + y * o.y; }
    double norm2() const { return x * x + y * y; }
    double norm() const { return std::sqrt(norm2()); }
};

inline constexpr Vec2 operator*(double s, const Vec2& v) { return {s * v.x, s * v.y}; }

/**
 * @brief Geometric and interpolation order of boundary elements.
 */
enum class ElementType {
    Linear = 1,
    Quadratic = 2
};

/**
 * @brief Local node index within an element:
 *   - Start (1): t = -1
 *   - Mid   (2): t =  0 (quadratic elements only)
 *   - End   (3): t = +1
 */
enum class LocalNode : int {
    Start = 1,
    Mid   = 2,
    End   = 3
};

/**
 * @brief Geometry of a single 1D boundary element embedded in 2D space.
 */
struct ElementGeometry {
    Vec2 p1;  ///< Node at t = -1
    Vec2 p2;  ///< Node at t =  0 (midpoint for linear elements)
    Vec2 p3;  ///< Node at t = +1

    static ElementGeometry make_linear(const Vec2& a, const Vec2& b) {
        return {a, 0.5 * (a + b), b};
    }

    static ElementGeometry make_quadratic(const Vec2& a, const Vec2& mid, const Vec2& b) {
        return {a, mid, b};
    }
};

/**
 * @brief Boundary condition type prescribed at a boundary node.
 */
enum class BCType : int {
    Dirichlet = 0,
    Neumann   = 1
};

/**
 * @brief Reference from a local node of a fundamental-cell element to a cell node,
 *        plus an optional symmetry group shift (used for cyclic groups C_n).
 */
struct ElementNodeRef {
    std::size_t node_index = 0;
    std::size_t group_shift = 0;
};

/**
 * @brief Connectivity of one boundary element in terms of cell nodes.
 */
struct ElementConnectivity {
    ElementNodeRef start;  ///< Local node c = 1 (t = -1)
    ElementNodeRef mid;    ///< Local node c = 2 (t =  0, quadratic only)
    ElementNodeRef end;    ///< Local node c = 3 (t = +1)
};

/**
 * @brief Discretized boundary mesh (either a full closed boundary or a fundamental
 *        symmetry cell Gamma_0).
 */
struct BoundaryMesh {
    ElementType type = ElementType::Linear;
    std::vector<Vec2> nodes;
    std::vector<ElementConnectivity> elements;
    std::vector<ElementGeometry> element_geoms;

    std::size_t num_nodes() const { return nodes.size(); }
    std::size_t num_elements() const { return elements.size(); }
};

/**
 * @brief Boundary data for an exact harmonic Poisson forcing term f (nabla^2 f = 0),
 *        following J. Lobry & C. Broche (1994), Equations (5), (6), and (9).
 *
 * When nabla^2 f = 0 in Omega (e.g., constant, linear, or any harmonic polynomial),
 * Green's identity transforms the volume integral int_Omega u* f dOmega into a pure
 * boundary integral requiring ONLY f and df/dn on the boundary nodes g(Gamma_0)!
 */
struct HarmonicForcingData {
    std::vector<std::vector<Complex>> f;     ///< f[g][node_idx]  = f(g(x_k))
    std::vector<std::vector<Complex>> dfdn;  ///< dfdn[g][node_idx] = (grad f . n)(g(x_k))

    bool empty() const { return f.empty(); }
};

/**
 * @brief Real-valued boundary solution on every symmetry copy g(Gamma_0).
 */
struct BoundarySolution {
    std::vector<std::vector<double>> u;  ///< u[g][node_idx]
    std::vector<std::vector<double>> q;  ///< q[g][node_idx]
    double r_scale = 1.0;                ///< Reference length R_0 used in ln(|r|/R_0)
};

/**
 * @brief Complex-valued boundary solution on every symmetry copy g(Gamma_0).
 */
struct ComplexBoundarySolution {
    std::vector<std::vector<Complex>> u;  ///< u[g][node_idx]
    std::vector<std::vector<Complex>> q;  ///< q[g][node_idx]
    double r_scale = 1.0;                 ///< Reference length R_0 used in ln(|r|/R_0)
};

}  // namespace bem
