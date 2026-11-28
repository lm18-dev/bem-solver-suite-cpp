#pragma once

/**
 * @file types.hpp
 * @brief Core data structures for the 2D Inhomogeneous Helmholtz Boundary Element Method
 *        (BEM) solver with Lobry & Broche (1994) group-theoretic symmetry reduction.
 *
 * Mathematical convention:
 *   We solve the 2D interior Inhomogeneous Helmholtz equation:
 *       (nabla^2 + k^2) u(x, y) = f(x, y)   in Omega
 *   for real k > 0 (oscillatory Helmholtz), purely imaginary k = i*kappa (modified /
 *   screened Helmholtz: nabla^2 u - kappa^2 u = f), complex k (damped / lossy Helmholtz),
 *   or k = 0 (Laplace / Poisson limit).
 *
 *   The boundary Gamma = dOmega is oriented COUNTER-CLOCKWISE (CCW), so rotating the
 *   tangent 90 degrees clockwise gives the OUTWARD unit normal n = (nx, ny).
 *   Normal flux is q = du/dn = grad(u) . n.
 */

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace bem {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kEulerGamma = 0.577215664901532860606512090082402431;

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
 * @brief Boundary condition type prescribed at a boundary node:
 *   - Dirichlet: u = bv
 *   - Neumann:   q = du/dn = bv
 *   - Robin:     q + sigma * u = bv  (acoustic impedance / mixed Robin BC)
 */
enum class BCType : int {
    Dirichlet = 0,
    Neumann   = 1,
    Robin     = 2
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
 * @brief Boundary data for an exact boundary-only Helmholtz forcing term f satisfying
 *        (nabla^2 + mu^2) f = 0 in Omega.
 *
 * Two exact zero-interior-point regimes:
 *   1. Off-resonant (mu^2 != k^2): u_p = f / (k^2 - mu^2) is an exact analytical particular
 *      solution (covers constant, linear, harmonic mu = 0, and non-resonant plane waves).
 *   2. Resonant (mu^2 == k^2): Green's identity with meta-Helmholtz kernels
 *      K_V^(k) = (i*r / 8k) * H_1^(1)(kr) and K_W^(k) = (i / 8) * H_0^(1)(kr) * (r . n)
 *      converts int_Omega u_k* f dOmega into an exact boundary integral (Lobry & Broche Eq. 9)!
 */
struct EigenmodeForcingData {
    std::vector<std::vector<Complex>> f;     ///< f[g][node_idx]    = f(g(x_k))
    std::vector<std::vector<Complex>> dfdn;  ///< dfdn[g][node_idx] = (grad f . n)(g(x_k))
    Complex mu = Complex(0.0, 0.0);          ///< Forcing wavenumber mu in (nabla^2 + mu^2) f = 0

    bool empty() const { return f.empty(); }
};

/**
 * @brief Complex-valued boundary solution on every symmetry copy g(Gamma_0).
 */
struct ComplexBoundarySolution {
    std::vector<std::vector<Complex>> u;  ///< u[g][node_idx]
    std::vector<std::vector<Complex>> q;  ///< q[g][node_idx]
    Complex wavenumber = Complex(0.0, 0.0);
    double r_scale = 1.0;                 ///< Reference length R_0 (used only in k == 0 limit)
};

/**
 * @brief Real-valued boundary solution container (for purely real problems such as
 *        modified Helmholtz k = i*kappa or real-BC oscillatory Helmholtz).
 */
struct BoundarySolution {
    std::vector<std::vector<double>> u;
    std::vector<std::vector<double>> q;
    Complex wavenumber = Complex(0.0, 0.0);
    double r_scale = 1.0;
};

}  // namespace bem
