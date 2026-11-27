#pragma once

/**
 * @file kernels.hpp
 * @brief Refactored 2D Laplace & Poisson BEM kernel evaluation architecture designed for
 *        both single-pass quadrature efficiency and MPI-parallel symmetry reduction.
 *
 * Key architectural change ("changed kernel calls"):
 *   Instead of invoking four separate scalar integrators (H, G, W, V) independently for
 *   every local shape function (Start, Mid, End) — which redundantly recomputes element
 *   geometry, tangents, normals, distances, and logarithms 6x to 12x per element — we
 *   expose two batched, symmetry-aware kernel evaluators:
 *
 *   1. `integrate_element_pack(...)` -> `ElementKernelPack`:
 *        Computes ALL local shape-function integrals (c = Start, [Mid], End) and ALL
 *        requested kernels (H, G, and optionally Poisson W, V) in ONE shared quadrature
 *        pass over the physical element! Used in `MpiAssemblyMode::SharedGeometry` where
 *        all MPI ranks split (g, e) element pairs in parallel.
 *
 *   2. `integrate_irrep_element_pack(...)` -> `IrrepElementKernelPack`:
 *        Directly computes the Lobry & Broche (1994) Eq. (9) d_nu x d_nu symmetrized
 *        element integrals over all g in G for ONE irreducible representation nu in a
 *        single call! Used in `MpiAssemblyMode::IrrepDirect` where each MPI rank owns a
 *        disjoint subset of irreps and assembles only its own reduced blocks with ZERO
 *        inter-rank matrix communication!
 */

#include "bem/symmetry.hpp"
#include "bem/types.hpp"

#include <array>
#include <vector>

namespace bem {

// =============================================================================
// 1. Batched Element Integral Result Structures (New Refactored Kernel API)
// =============================================================================

/**
 * @brief Result of a SINGLE shared quadrature pass over one physical element for one
 *        collocation point xi, holding all local shape-function contributions:
 *          slot 0 -> LocalNode::Start (c = 1, t = -1)
 *          slot 1 -> LocalNode::Mid   (c = 2, t =  0, quadratic only)
 *          slot 2 -> LocalNode::End   (c = 3, t = +1)
 */
struct ElementKernelPack {
    std::array<double, 3> H = {0.0, 0.0, 0.0};  ///< int N_c * K_H * |J| dt
    std::array<double, 3> G = {0.0, 0.0, 0.0};  ///< int N_c * K_G * |J| dt
    std::array<double, 3> W = {0.0, 0.0, 0.0};  ///< int N_c * K_W * |J| dt (Poisson only)
    std::array<double, 3> V = {0.0, 0.0, 0.0};  ///< int N_c * K_V * |J| dt (Poisson only)
};

/**
 * @brief Result of integrating Lobry & Broche (1994) Eq. (9) symmetrized kernels for
 *        ONE irreducible representation nu over all symmetry copies g in G of a single
 *        fundamental-cell element e.
 *
 * Indexing: for local node slot `loc` in {0=Start, 1=Mid, 2=End} and irrep indices
 * `m, l` in [0, d_nu), access entry via `at(H, loc, m, l)`.
 */
struct IrrepElementKernelPack {
    int dim = 1;
    std::array<std::vector<Complex>, 3> H;  ///< (n_G/d_nu) * int N_c * conj(K_H^(nu)_{l,m}) dGamma
    std::array<std::vector<Complex>, 3> G;  ///< (n_G/d_nu) * int N_c * conj(K_G^(nu)_{l,m}) dGamma
    std::array<std::vector<Complex>, 3> W;  ///< (n_G/d_nu) * int N_c * conj(K_W^(nu)_{l,m}) dGamma
    std::array<std::vector<Complex>, 3> V;  ///< (n_G/d_nu) * int N_c * conj(K_V^(nu)_{l,m}) dGamma

    explicit IrrepElementKernelPack(int d = 1) : dim(d) {
        const std::size_t sz = static_cast<std::size_t>(d * d);
        for (int loc = 0; loc < 3; ++loc) {
            H[loc].assign(sz, Complex(0.0, 0.0));
            G[loc].assign(sz, Complex(0.0, 0.0));
            W[loc].assign(sz, Complex(0.0, 0.0));
            V[loc].assign(sz, Complex(0.0, 0.0));
        }
    }

    Complex& at(std::array<std::vector<Complex>, 3>& field, int loc, int m, int l) {
        return field[static_cast<std::size_t>(loc)][static_cast<std::size_t>(m * dim + l)];
    }
    const Complex& at(const std::array<std::vector<Complex>, 3>& field, int loc, int m, int l) const {
        return field[static_cast<std::size_t>(loc)][static_cast<std::size_t>(m * dim + l)];
    }
};

// =============================================================================
// 2. Pointwise Laplace & Poisson Fundamental Kernels
// =============================================================================

double kernel_G(const Vec2& r, double r_scale = 1.0);
double kernel_H(const Vec2& r, const Vec2& n);
double kernel_V(const Vec2& r, double r_scale = 1.0);
double kernel_W(const Vec2& r, const Vec2& n, double r_scale = 1.0);

// =============================================================================
// 3. New Single-Pass & Irrep-Direct Batched Element Integrators
// =============================================================================

/**
 * @brief Computes ALL local shape-function integrals (Start, [Mid], End) and ALL
 *        active kernels (H, G, plus W, V when `include_poisson == true`) in ONE
 *        shared quadrature pass over `elem`!
 *
 * Automatically dispatches to:
 *   - Exact closed-form singular formulas (Linear) or factored smooth + log quadrature (Quadratic)
 *     when `xi` coincides with a node of `elem`.
 *   - Recursive adaptive bisection when `xi` is near-singular (d < 0.75 * L_sub).
 *   - Single-pass Gauss-Legendre quadrature for regular elements.
 */
ElementKernelPack integrate_element_pack(ElementType met,
                                         const Vec2& xi,
                                         const ElementGeometry& elem,
                                         double orientation_sign = 1.0,
                                         bool include_poisson = false,
                                         int n_gl = 16,
                                         double r_scale = 1.0);

/**
 * @brief Directly evaluates Lobry & Broche (1994) Eq. (9) symmetrized element integrals
 *        for ONE irreducible representation `irrep` across all symmetry images g(cell_elem).
 *
 * Designed for `MpiAssemblyMode::IrrepDirect`: each MPI rank invokes this ONLY for the
 * irreps assigned to that rank, assembling its reduced blocks independently without
 * exchanging any O(n_G * N_0^2) geometric tensors across ranks!
 */
IrrepElementKernelPack integrate_irrep_element_pack(ElementType met,
                                                    const Vec2& xi,
                                                    const ElementGeometry& cell_elem,
                                                    const ElementConnectivity& conn,
                                                    const SymmetryGroup& group,
                                                    const Irrep& irrep,
                                                    bool include_poisson = false,
                                                    int n_gl = 16,
                                                    double r_scale = 1.0);

}  // namespace bem
