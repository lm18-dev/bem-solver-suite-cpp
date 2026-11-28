#pragma once

/**
 * @file symmetry.hpp
 * @brief Finite 2D point symmetry groups and their unitary irreducible representations
 *        (irreps), following the exact group-theoretic formulation of:
 *
 *        J. Lobry & C. Broche, "Geometrical symmetry in the boundary element method",
 *        Engineering Analysis with Boundary Elements 14 (1994) 229-238.
 *
 * Group-theoretic conventions (Lobry & Broche 1994, pp. 231-235):
 *   - Point action:    g : x -> g*x   (2x2 orthogonal matrix in O(2), det = +/-1).
 *   - Function action: (O_g phi)(x) = phi(g^{-1} x)  <=>  (O_g phi)(g*x) = phi(x).
 *   - Projectors:      P^(nu)_{ij} = (d_nu / n_G) * sum_{g in G} conj(D^(nu)_{ij}(g)) * O_g.
 *   - Fourier analysis (Eq. 1 & 3):
 *       phi^(nu)_{ij}(x) = (P^(nu)_{ij} phi)(x)
 *                        = (d_nu / n_G) * sum_{s in G} D^(nu)_{ji}(s) * phi(s*x).
 *   - nu-symmetric set condition (Eq. 4):
 *       (O_g phi^(nu)_{ij})(x) = sum_{l=1}^{d_nu} D^(nu)_{li}(g) * phi^(nu)_{lj}(x),
 *       equivalently: phi^(nu)_{ij}(h*x) = sum_{l=1}^{d_nu} conj(D^(nu)_{il}(h)) * phi^(nu)_{lj}(x).
 *   - Fourier synthesis (Eq. 2 + Eq. 4):
 *       phi(h*x) = sum_{nu=1}^k sum_{j=1}^{d_nu} phi^(nu)_{jj}(h*x)
 *                = sum_{nu=1}^k sum_{j=1}^{d_nu} sum_{l=1}^{d_nu} conj(D^(nu)_{jl}(h)) * phi^(nu)_{lj}(x).
 *
 * Supported point groups:
 *   - None         (C_1, order 1): standard full-boundary BEM.
 *   - ReflectionX  (C_s, order 2): mirror symmetry across the x-axis (sector [0, pi]).
 *   - Cyclic(n)    (C_n, order n): n-fold rotational symmetry (sector [0, 2*pi/n]).
 *   - Dihedral(n)  (D_n, order 2n): n-fold rotations + n mirror axes (sector [0, pi/n]),
 *                                   with real 2D irreps (Lobry & Broche Table 3 for D_3).
 *   - Dihedral3Complex() (D_3, order 6): exact complex 2D irrep from Lobry & Broche Table 2
 *                                        (with a = exp(i*2*pi/3)), equivalent via T = sqrt(2)/2 * [1 1; -i i].
 */

#include "bem/types.hpp"

#include <string>
#include <vector>

namespace bem {

/**
 * @brief A single 2D orthogonal transformation g in O(2).
 */
struct SymmetryOp {
    double m00 = 1.0, m01 = 0.0;
    double m10 = 0.0, m11 = 1.0;
    double det = 1.0;  ///< +1.0 for rotations (proper), -1.0 for reflections (improper)

    /// Applies g to a 2D point: x' = M * x.
    Vec2 apply(const Vec2& p) const {
        return {m00 * p.x + m01 * p.y, m10 * p.x + m11 * p.y};
    }

    /// Applies g to all three control points of a boundary element.
    ElementGeometry apply_element(const ElementGeometry& e) const {
        return {apply(e.p1), apply(e.p2), apply(e.p3)};
    }

    /// Composes two symmetry operations: (this o other)(x) = this(other(x)).
    SymmetryOp compose(const SymmetryOp& o) const {
        return {
            m00 * o.m00 + m01 * o.m10, m00 * o.m01 + m01 * o.m11,
            m10 * o.m00 + m11 * o.m10, m10 * o.m01 + m11 * o.m11,
            det * o.det
        };
    }

    /// Rotation counter-clockwise by angle theta (radians).
    static SymmetryOp rotation(double theta);

    /// Reflection across the line through the origin at angle phi (radians).
    static SymmetryOp reflection(double phi);
};

/**
 * @brief One unitary irreducible representation (irrep) D^(nu) of a finite group G.
 */
struct Irrep {
    std::string name;
    int dim = 1;  ///< Degree d_nu (1 or 2 for 2D point groups)

    /// matrices[g] holds the d_nu x d_nu unitary matrix D^(nu)(g) in row-major order.
    std::vector<std::vector<Complex>> matrices;

    Complex at(std::size_t g, int row, int col) const {
        return matrices[g][static_cast<std::size_t>(row * dim + col)];
    }
};

/**
 * @brief Result of mapping an arbitrary 2D point x into the fundamental sector Omega_0.
 *
 * Satisfies: x = group.ops[g_index].apply(x0), with polar angle of x0 in [0, cell_angle].
 */
struct CellMapping {
    Vec2 x0;
    std::size_t g_index = 0;
};

/**
 * @brief Complete finite 2D point symmetry group with multiplication table, irreps,
 *        and Lobry & Broche (1994) projection / synthesis helpers.
 */
struct SymmetryGroup {
    std::string name;
    double cell_angle = kTwoPi;   ///< Angular extent of fundamental cell [0, cell_angle]
    bool is_cyclic_only = false;  ///< True for C_n (n >= 2): cell wraps via rotation r

    std::vector<SymmetryOp> ops;  ///< Group elements (ops[0] is always the identity e)
    std::vector<Irrep> irreps;    ///< Complete set of unitary irreps (sum d_nu^2 == |G|)

    std::vector<std::vector<std::size_t>> mul;  ///< mul[a][b] = index of (ops[a] o ops[b])
    std::vector<std::size_t> inv;               ///< inv[a]    = index of (ops[a])^{-1}

    std::size_t order() const { return ops.size(); }

    /// Trivial group C_1 (no symmetry reduction).
    static SymmetryGroup None();

    /// Mirror reflection symmetry across the x-axis (C_s = {e, s}, order 2, cell_angle = pi).
    static SymmetryGroup ReflectionX();

    /// Pure n-fold rotational symmetry (C_n = {e, r, ..., r^{n-1}}, order n, cell_angle = 2*pi/n).
    static SymmetryGroup Cyclic(int n);

    /// Full n-fold dihedral symmetry (D_n = {e, r, ..., r^{n-1}, s, s*r, ..., s*r^{n-1}},
    /// order 2n, cell_angle = pi/n) with real 2D irreps (matches Lobry & Broche Table 3 for n=3!).
    static SymmetryGroup Dihedral(int n);

    /// Dihedral group D_3 (order 6) using the EXACT complex 2D representation D^(3)
    /// from Lobry & Broche (1994), Table 2 (with a = exp(i*2*pi/3)).
    static SymmetryGroup Dihedral3Complex();

    /// Maps any point x in R^2 to x0 in the fundamental cell [0, cell_angle],
    /// returning g_index such that x = ops[g_index].apply(x0).
    CellMapping map_to_fundamental_cell(const Vec2& pt) const;

    /**
     * @brief Applies Lobry & Broche's projector P^(nu)_{i,j} to a scalar field sampled
     *        on all group images {phi(g*x) : g in G}:
     *          phi^(nu)_{i,j}(x) = (P^(nu)_{i,j} phi)(x)
     *                            = (d_nu / n_G) * sum_{g in G} conj(D^(nu)_{i,j}(g)) * phi(g^{-1}*x)
     *                            = (d_nu / n_G) * sum_{s in G} D^(nu)_{j,i}(s) * phi(s*x).
     *
     * Implements Eq. (1) (when i == j) and Eq. (3) (partner functions when i != j).
     */
    Complex project_component(const Irrep& irrep,
                              int i,
                              int j,
                              const std::vector<Complex>& phi_at_gx) const;

    /**
     * @brief Computes an orthonormal basis of the stabilizer-invariant subspace at point `pt`
     *        under Lobry & Broche's nu-symmetric transformation rule (Eq. 4):
     *          phi^(nu)_{mj}(s*pt) = sum_{l=1}^{d_nu} conj(D^(nu)_{ml}(s)) * phi^(nu)_{lj}(pt).
     *
     * For any stabilizer element s (s(pt) = pt), the vector v_m = phi^(nu)_{mj}(pt) must satisfy:
     *          conj(D^(nu)(s)) * v = v.
     * Forming the Hermitian projector P_stab = (1 / |S|) * sum_{s in S} conj(D^(nu)(s))
     * extracts the active DOFs at mirror-axis boundary nodes, preventing singular rows/columns.
     */
    std::vector<std::vector<Complex>> stabilizer_basis(const Irrep& irrep,
                                                       const Vec2& pt,
                                                       double tol = 1e-10) const;

private:
    void build_group_tables();
};

}  // namespace bem
