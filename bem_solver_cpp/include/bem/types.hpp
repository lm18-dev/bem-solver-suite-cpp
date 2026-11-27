#pragma once

/**
 * @file types.hpp
 * @brief Core data structures for the 2D Laplace Boundary Element Method (BEM) solver.
 *
 * This header defines the geometric primitives, element types, boundary conditions,
 * mesh representation, and solution containers used throughout the solver.
 *
 * Mathematical convention:
 *   We solve the 2D interior Laplace equation:
 *       nabla^2 u(x, y) = 0   in Omega
 *   with boundary Gamma = dOmega oriented COUNTER-CLOCKWISE (CCW), so that rotating
 *   the tangent vector 90 degrees clockwise yields the OUTWARD unit normal n = (nx, ny).
 *   The normal flux is defined as q = du/dn = grad(u) . n.
 */

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace bem {

/// Mathematical constant pi (portable across C++17 toolchains without M_PI).
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

/// Complex scalar type used in general group-theoretic symmetry reductions
/// (e.g., cyclic groups C_n have complex 1D irreducible representations).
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
 *
 * Corresponds to `met` in the original MATLAB solver:
 *   - Linear    (met == 1): 2-node straight segment; node 2 is the geometric midpoint.
 *   - Quadratic (met == 2): 3-node parabolic (curved) element with nodes at t = -1, 0, +1.
 */
enum class ElementType {
    Linear = 1,
    Quadratic = 2
};

/**
 * @brief Local node index within an element, preserving the original MATLAB convention.
 *
 * In the original MATLAB code:
 *   - c = 1 -> parameter t = -1 (start node p1)
 *   - c = 2 -> parameter t =  0 (middle node p2; quadratic elements only)
 *   - c = 3 -> parameter t = +1 (end node p3)
 */
enum class LocalNode : int {
    Start = 1,
    Mid   = 2,
    End   = 3
};

/**
 * @brief Geometry of a single 1D boundary element embedded in 2D space.
 *
 * Every element is stored with three control points (p1, p2, p3):
 *   - For Linear elements, p2 MUST be the midpoint 0.5 * (p1 + p3).
 *     (Fixing the original MATLAB bug where xm(I), ym(I) were left as (0,0) on the
 *     first loop iteration and corrupted the Jacobian abs_J.)
 *   - For Quadratic elements, p2 is the actual middle node on the curved boundary.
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
 *
 * Matches the MATLAB `bc` array:
 *   - Dirichlet (bc == 0): potential u is known; normal flux q = du/dn is unknown.
 *   - Neumann   (bc == 1): normal flux q is known; potential u is unknown.
 */
enum class BCType : int {
    Dirichlet = 0,
    Neumann   = 1
};

/**
 * @brief Reference from a local node of a fundamental-cell element to a cell node,
 *        plus an optional symmetry group shift.
 *
 * Why `group_shift` exists:
 *   - For a full closed boundary (no symmetry) or dihedral/reflection symmetry (D_n, C_s),
 *     every element endpoint is directly a node inside the cell, so `group_shift = 0` (identity).
 *   - For cyclic rotational symmetry C_n (e.g., 4-fold rotation), the last element of the
 *     fundamental cell Gamma_0 ends at R_{2*pi/n}(node 0). That end node is NOT an independent
 *     unknown — it is the group-shifted image of cell node 0, so `node_index = 0` and
 *     `group_shift` is the index of R_{2*pi/n} in the symmetry group.
 */
struct ElementNodeRef {
    std::size_t node_index = 0;   ///< Index into the cell's unique node list [0, num_nodes)
    std::size_t group_shift = 0;  ///< Index into SymmetryGroup::elements (0 = identity)
};

/**
 * @brief Connectivity of one boundary element in terms of cell nodes.
 *
 * For Linear elements, only `nodes[0]` (Start, c=1) and `nodes[2]` (End, c=3) are active.
 * For Quadratic elements, all three `nodes[0]`, `nodes[1]`, `nodes[2]` are active.
 */
struct ElementConnectivity {
    ElementNodeRef start;  ///< Local node c = 1 (t = -1)
    ElementNodeRef mid;    ///< Local node c = 2 (t =  0, quadratic only)
    ElementNodeRef end;    ///< Local node c = 3 (t = +1)
};

/**
 * @brief Discretized boundary mesh (either a complete closed boundary or a fundamental
 *        symmetry cell Gamma_0).
 */
struct BoundaryMesh {
    ElementType type = ElementType::Linear;
    std::vector<Vec2> nodes;                       ///< Coordinates of unique nodes in Gamma_0 (or Gamma)
    std::vector<ElementConnectivity> elements;     ///< Element-to-node connectivity
    std::vector<ElementGeometry> element_geoms;    ///< Precomputed (p1, p2, p3) for every element

    std::size_t num_nodes() const { return nodes.size(); }
    std::size_t num_elements() const { return elements.size(); }
};

/**
 * @brief Complete real-valued boundary solution on every symmetry copy g(Gamma_0).
 *
 * Indexing: `u[g][j]` and `q[g][j]` hold the potential u and outward normal flux q
 * at the transformed node g(nodes[j]).
 *
 * For non-symmetric problems (|G| = 1), `u.size() == 1`, and `u[0][j]`, `q[0][j]` are
 * simply the boundary values on the full mesh.
 */
struct BoundarySolution {
    std::vector<std::vector<double>> u;  ///< u[g][node_idx]
    std::vector<std::vector<double>> q;  ///< q[g][node_idx]
    double r_scale = 1.0;                ///< Reference length R_0 used in ln(|r|/R_0) to avoid Gamma-contour singularity
};

/**
 * @brief Complete complex-valued boundary solution on every symmetry copy g(Gamma_0),
 *        supporting sinusoidal steady-state / harmonic phasor potentials (e.g.,
 *        Lobry & Broche 1994, Example 1, Fig. 6).
 */
struct ComplexBoundarySolution {
    std::vector<std::vector<Complex>> u;  ///< u[g][node_idx] (complex potential phi)
    std::vector<std::vector<Complex>> q;  ///< q[g][node_idx] (complex normal flux dphi/dn)
    double r_scale = 1.0;                 ///< Reference length R_0 used in ln(|r|/R_0)
};

}  // namespace bem
