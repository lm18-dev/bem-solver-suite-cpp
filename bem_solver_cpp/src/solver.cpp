#include "bem/solver.hpp"
#include "bem/kernels.hpp"
#include "bem/linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace bem {

BoundaryMesh build_mesh_linear(const std::vector<Vec2>& pts,
                               const SymmetryGroup& group) {
    BoundaryMesh mesh;
    mesh.type = ElementType::Linear;
    mesh.nodes = pts;

    const std::size_t n_pts = pts.size();
    if (group.order() == 1) {
        // Full closed boundary: N nodes -> N elements, last element wraps to node 0.
        if (n_pts < 3) {
            throw std::invalid_argument("build_mesh_linear: closed boundary needs >= 3 nodes.");
        }
        mesh.elements.reserve(n_pts);
        mesh.element_geoms.reserve(n_pts);
        for (std::size_t i = 0; i < n_pts; ++i) {
            const std::size_t next = (i + 1) % n_pts;
            mesh.elements.push_back({{i, 0}, {0, 0}, {next, 0}});
            mesh.element_geoms.push_back(ElementGeometry::make_linear(pts[i], pts[next]));
        }
    } else if (group.is_cyclic_only) {
        // Pure cyclic symmetry C_n: N nodes on [0, 2*pi/n) -> N elements;
        // last element ends at r(pts[0]), which is ops[1].apply(pts[0]).
        if (n_pts < 1) {
            throw std::invalid_argument("build_mesh_linear: cyclic cell needs >= 1 node.");
        }
        mesh.elements.reserve(n_pts);
        mesh.element_geoms.reserve(n_pts);
        for (std::size_t i = 0; i < n_pts; ++i) {
            if (i + 1 < n_pts) {
                mesh.elements.push_back({{i, 0}, {0, 0}, {i + 1, 0}});
                mesh.element_geoms.push_back(ElementGeometry::make_linear(pts[i], pts[i + 1]));
            } else {
                const Vec2 end_pt = group.ops[1].apply(pts[0]);
                mesh.elements.push_back({{i, 0}, {0, 0}, {0, 1}});
                mesh.element_geoms.push_back(ElementGeometry::make_linear(pts[i], end_pt));
            }
        }
    } else {
        // Reflection / Dihedral symmetry (C_s, D_n):
        // Open symmetry cell Gamma_0 on [0, cell_angle] with N+1 nodes -> N elements, NO fake chord!
        if (n_pts < 2) {
            throw std::invalid_argument("build_mesh_linear: dihedral/reflection cell needs >= 2 nodes.");
        }
        const std::size_t n_elem = n_pts - 1;
        mesh.elements.reserve(n_elem);
        mesh.element_geoms.reserve(n_elem);
        for (std::size_t i = 0; i < n_elem; ++i) {
            mesh.elements.push_back({{i, 0}, {0, 0}, {i + 1, 0}});
            mesh.element_geoms.push_back(ElementGeometry::make_linear(pts[i], pts[i + 1]));
        }
    }

    return mesh;
}

BoundaryMesh build_mesh_quadratic(const std::vector<Vec2>& pts,
                                  const SymmetryGroup& group) {
    BoundaryMesh mesh;
    mesh.type = ElementType::Quadratic;
    mesh.nodes = pts;

    const std::size_t n_pts = pts.size();
    if (group.order() == 1) {
        if (n_pts < 6 || (n_pts % 2) != 0) {
            throw std::invalid_argument(
                "build_mesh_quadratic: closed boundary needs an even number >= 6 of nodes.");
        }
        const std::size_t n_elem = n_pts / 2;
        mesh.elements.reserve(n_elem);
        mesh.element_geoms.reserve(n_elem);
        for (std::size_t e = 0; e < n_elem; ++e) {
            const std::size_t i0 = 2 * e;
            const std::size_t i1 = 2 * e + 1;
            const std::size_t i2 = (2 * e + 2) % n_pts;
            mesh.elements.push_back({{i0, 0}, {i1, 0}, {i2, 0}});
            mesh.element_geoms.push_back(
                ElementGeometry::make_quadratic(pts[i0], pts[i1], pts[i2]));
        }
    } else if (group.is_cyclic_only) {
        if (n_pts < 2 || (n_pts % 2) != 0) {
            throw std::invalid_argument(
                "build_mesh_quadratic: cyclic cell needs an even number >= 2 of nodes.");
        }
        const std::size_t n_elem = n_pts / 2;
        mesh.elements.reserve(n_elem);
        mesh.element_geoms.reserve(n_elem);
        for (std::size_t e = 0; e < n_elem; ++e) {
            const std::size_t i0 = 2 * e;
            const std::size_t i1 = 2 * e + 1;
            if (e + 1 < n_elem) {
                const std::size_t i2 = 2 * e + 2;
                mesh.elements.push_back({{i0, 0}, {i1, 0}, {i2, 0}});
                mesh.element_geoms.push_back(
                    ElementGeometry::make_quadratic(pts[i0], pts[i1], pts[i2]));
            } else {
                const Vec2 end_pt = group.ops[1].apply(pts[0]);
                mesh.elements.push_back({{i0, 0}, {i1, 0}, {0, 1}});
                mesh.element_geoms.push_back(
                    ElementGeometry::make_quadratic(pts[i0], pts[i1], end_pt));
            }
        }
    } else {
        if (n_pts < 3 || (n_pts % 2) == 0) {
            throw std::invalid_argument(
                "build_mesh_quadratic: dihedral/reflection cell needs an odd number >= 3 of nodes.");
        }
        const std::size_t n_elem = (n_pts - 1) / 2;
        mesh.elements.reserve(n_elem);
        mesh.element_geoms.reserve(n_elem);
        for (std::size_t e = 0; e < n_elem; ++e) {
            const std::size_t i0 = 2 * e;
            const std::size_t i1 = 2 * e + 1;
            const std::size_t i2 = 2 * e + 2;
            mesh.elements.push_back({{i0, 0}, {i1, 0}, {i2, 0}});
            mesh.element_geoms.push_back(
                ElementGeometry::make_quadratic(pts[i0], pts[i1], pts[i2]));
        }
    }

    return mesh;
}

ComplexBoundarySolution find_BEM_unknowns_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const SymmetryGroup& group,
    int n_gl) {
    const std::size_t N0 = mesh.num_nodes();
    const std::size_t Ne = mesh.num_elements();
    const std::size_t nG = group.order();

    if (bc.size() != N0) {
        throw std::invalid_argument("find_BEM_unknowns: bc.size() must equal mesh.num_nodes().");
    }
    if (bv.size() != nG) {
        throw std::invalid_argument("find_BEM_unknowns: bv.size() must equal group.order().");
    }
    for (std::size_t g = 0; g < nG; ++g) {
        if (bv[g].size() != N0) {
            throw std::invalid_argument(
                "find_BEM_unknowns: every bv[g].size() must equal mesh.num_nodes().");
        }
    }

    // =========================================================================
    // SECTION 0: Automatic Logarithmic-Capacity Scaling (Prevents Gamma-Contour)
    // =========================================================================
    // Choose R_0 = 2 * diam(Omega) in K_G(r) = (1 / 2*pi) * ln(|r| / R_0).
    // Since |r| / R_0 <= 0.5 < 1 everywhere on Gamma, the 2D single-layer operator G
    // is strictly negative-definite and well-conditioned for domains of ANY size
    // (including the unit circle R = 1, where unscaled ln|r| is singular!).
    double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
    for (std::size_t g = 0; g < nG; ++g) {
        for (std::size_t j = 0; j < N0; ++j) {
            const Vec2 p = group.ops[g].apply(mesh.nodes[j]);
            min_x = std::min(min_x, p.x);
            max_x = std::max(max_x, p.x);
            min_y = std::min(min_y, p.y);
            max_y = std::max(max_y, p.y);
        }
    }
    const double domain_diam = std::hypot(max_x - min_x, max_y - min_y);
    const double r_scale = std::max(1.0, 2.0 * domain_diam);

    // =========================================================================
    // SECTION 1: Geometric Influence Tensor Assembly (Computed ONCE for all irreps)
    // =========================================================================
    // Following Lobry & Broche (1994) Eq. (7)-(8), the closed boundary is partitioned as
    //   dOmega = U_{s in G} s(Gamma_0).
    // We evaluate the purely geometric real-valued integrals between every collocation
    // point xi_i in Gamma_0 and every transformed element s(e) ONCE:
    //   H_geom[s][i][k] = sum_{g,e,c : node=k, g*shift=s} int_{g(e)} N_c K_H(x - xi_i, n(x)) dGamma
    //   G_geom[s][i][k] = sum_{g,e,c : node=k, g*shift=s} int_{g(e)} N_c K_G(x - xi_i)       dGamma
    //
    // Why this is both faster and cleaner than re-integrating per irrep:
    //   1. All singular and regular quadratures are performed only ONCE across all irreps.
    //   2. The geometric free-term c_i = alpha_i / (2*pi) is immediately obtained from
    //      rigid-body conservation (u == 1, q == 0): c_i = sum_{s, k} H_geom[s][i][k].
    //   3. For every irrep nu, Lobry & Broche's Eq. (9) symmetrized kernel integrals are
    //      simply linear combinations of H_geom and G_geom weighted by conj(D^(nu)_{m,l}(s))!
    std::vector<std::vector<std::vector<double>>> H_geom(
        nG, std::vector<std::vector<double>>(N0, std::vector<double>(N0, 0.0)));
    std::vector<std::vector<std::vector<double>>> G_geom(
        nG, std::vector<std::vector<double>>(N0, std::vector<double>(N0, 0.0)));

    const std::vector<LocalNode> active_local_nodes =
        (mesh.type == ElementType::Linear)
            ? std::vector<LocalNode>{LocalNode::Start, LocalNode::End}
            : std::vector<LocalNode>{LocalNode::Start, LocalNode::Mid, LocalNode::End};

    auto get_node_ref = [](const ElementConnectivity& conn, LocalNode c) -> ElementNodeRef {
        switch (c) {
            case LocalNode::Start: return conn.start;
            case LocalNode::Mid:   return conn.mid;
            case LocalNode::End:   return conn.end;
        }
        throw std::invalid_argument("Invalid LocalNode");
    };

    for (std::size_t g = 0; g < nG; ++g) {
        const SymmetryOp& op = group.ops[g];
        // Orientation sign det(g) = +1 (rotation) or -1 (reflection) ensures outward normal!
        const double orient = op.det;

        for (std::size_t e = 0; e < Ne; ++e) {
            const ElementGeometry elem_t = op.apply_element(mesh.element_geoms[e]);
            const ElementConnectivity& conn = mesh.elements[e];

            for (std::size_t i = 0; i < N0; ++i) {
                const Vec2& xi = mesh.nodes[i];
                for (LocalNode c : active_local_nodes) {
                    const ElementNodeRef ref = get_node_ref(conn, c);
                    const std::size_t k = ref.node_index;
                    const std::size_t s_eff = group.mul[g][ref.group_shift];

                    const double hik = integrate_element_H(mesh.type, c, xi, elem_t, orient, n_gl);
                    const double gik = integrate_element_G(mesh.type, c, xi, elem_t, n_gl, r_scale);

                    H_geom[s_eff][i][k] += hik;
                    G_geom[s_eff][i][k] += gik;
                }
            }
        }
    }

    // Exact geometric free-term c_i = alpha_i / (2*pi) at every node i of Gamma_0.
    std::vector<double> c_free(N0, 0.0);
    for (std::size_t i = 0; i < N0; ++i) {
        double sum_h = 0.0;
        for (std::size_t s = 0; s < nG; ++s) {
            for (std::size_t k = 0; k < N0; ++k) {
                sum_h += H_geom[s][i][k];
            }
        }
        c_free[i] = sum_h;
    }

    // =========================================================================
    // SECTION 2: Lobry & Broche (1994) Irrep-by-Irrep Coupled Subproblems (Eq. 9)
    // =========================================================================
    // Accumulator for Fourier synthesis (Eq. 2 + Eq. 4) on all copies h(Gamma_0).
    ComplexBoundarySolution sol;
    sol.u.assign(nG, std::vector<Complex>(N0, Complex(0.0, 0.0)));
    sol.q.assign(nG, std::vector<Complex>(N0, Complex(0.0, 0.0)));
    sol.r_scale = r_scale;

    for (const Irrep& irrep : group.irreps) {
        const std::size_t d = static_cast<std::size_t>(irrep.dim);

        // ---------------------------------------------------------------------
        // Step 2a: Stabilizer basis V_k at each node k of Gamma_0.
        //   At mirror-axis endpoints (stabilizer order 2), Eq. (4) forces
        //   conj(D^(nu)(s)) * v = v, eliminating symmetry-forbidden DOFs (e.g.,
        //   0 DOFs in A2, 1 DOF in E of D3) so the reduced system is nonsingular.
        // ---------------------------------------------------------------------
        struct ActiveDof {
            std::size_t node_idx;
            std::vector<Complex> basis_vec;  // Length d, unit vector in C^d
        };
        std::vector<ActiveDof> active_dofs;
        active_dofs.reserve(N0 * d);

        for (std::size_t k = 0; k < N0; ++k) {
            auto basis = group.stabilizer_basis(irrep, mesh.nodes[k]);
            for (auto& vec : basis) {
                active_dofs.push_back({k, std::move(vec)});
            }
        }

        const std::size_t N_act = active_dofs.size();
        if (N_act == 0) {
            continue;
        }

        // ---------------------------------------------------------------------
        // Step 2b: Assemble the coupled d_nu x d_nu irrep influence blocks from
        //          Lobry & Broche Eq. (9):
        //   -c_i * phi^(nu)_{m,j}(xi_i)
        //     + (n_G / d_nu) * sum_{l=1}^{d_nu} int_{Gamma_0} phi^(nu)_{l,j} * conj(K_H^(nu)_{l,m}) dGamma
        //     = (n_G / d_nu) * sum_{l=1}^{d_nu} int_{Gamma_0} q^(nu)_{l,j}   * conj(K_G^(nu)_{l,m}) dGamma
        //
        //   Because (n_G / d_nu) * conj(K^(nu)_{l,m}) = sum_{g in G} D^(nu)_{l,m}(g) * K(g^{-1}*x - xi)
        //                                             = sum_{s in G} conj(D^(nu)_{m,l}(s)) * K(s*x - xi)
        //   (with s = g^{-1} and unitarity), the (m, l) block entry is:
        //     H_blk(i, k)[m, l] = sum_{s in G} conj(D^(nu)_{m,l}(s)) * H_geom[s][i][k] - c_i * delta_{ik} delta_{ml}
        //     G_blk(i, k)[m, l] = sum_{s in G} conj(D^(nu)_{m,l}(s)) * G_geom[s][i][k].
        //
        //   Notice that this matrix is IDENTICAL for all j = 1..d_nu (Lobry & Broche p. 235),
        //   so only ONE LU factorization is required per irrep!
        // ---------------------------------------------------------------------
        std::vector<std::vector<Complex>> H_blocks(N0 * N0, std::vector<Complex>(d * d, 0.0));
        std::vector<std::vector<Complex>> G_blocks(N0 * N0, std::vector<Complex>(d * d, 0.0));

        for (std::size_t i = 0; i < N0; ++i) {
            for (std::size_t k = 0; k < N0; ++k) {
                auto& Hb = H_blocks[i * N0 + k];
                auto& Gb = G_blocks[i * N0 + k];
                for (std::size_t s = 0; s < nG; ++s) {
                    const double h_val = H_geom[s][i][k];
                    const double g_val = G_geom[s][i][k];
                    for (std::size_t m = 0; m < d; ++m) {
                        for (std::size_t l = 0; l < d; ++l) {
                            const Complex conj_Dml =
                                std::conj(irrep.at(s, static_cast<int>(m), static_cast<int>(l)));
                            Hb[m * d + l] += conj_Dml * h_val;
                            Gb[m * d + l] += conj_Dml * g_val;
                        }
                    }
                }
                if (i == k) {
                    for (std::size_t m = 0; m < d; ++m) {
                        Hb[m * d + m] -= c_free[i];
                    }
                }
            }
        }

        // Project onto the active stabilizer subspace: H_red = V^H * H * V, G_red = V^H * G * V.
        ComplexMatrix H_red(N_act);
        ComplexMatrix G_red(N_act);
        for (std::size_t a = 0; a < N_act; ++a) {
            const std::size_t i = active_dofs[a].node_idx;
            const auto& va = active_dofs[a].basis_vec;
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].node_idx;
                const auto& vb = active_dofs[b].basis_vec;
                const auto& Hb = H_blocks[i * N0 + k];
                const auto& Gb = G_blocks[i * N0 + k];

                Complex h_sum(0.0, 0.0);
                Complex g_sum(0.0, 0.0);
                for (std::size_t m = 0; m < d; ++m) {
                    const Complex va_conj = std::conj(va[m]);
                    for (std::size_t l = 0; l < d; ++l) {
                        const Complex weight = va_conj * vb[l];
                        h_sum += weight * Hb[m * d + l];
                        g_sum += weight * Gb[m * d + l];
                    }
                }
                H_red(a, b) = h_sum;
                G_red(a, b) = g_sum;
            }
        }

        // ---------------------------------------------------------------------
        // Step 2c: Assemble system matrix A_red (H*u - G*q = 0) and LU-factorize ONCE.
        // ---------------------------------------------------------------------
        ComplexMatrix A_red(N_act);
        for (std::size_t b = 0; b < N_act; ++b) {
            const BCType type_b = bc[active_dofs[b].node_idx];
            if (type_b == BCType::Dirichlet) {
                for (std::size_t a = 0; a < N_act; ++a) {
                    A_red(a, b) = -G_red(a, b);
                }
            } else {
                for (std::size_t a = 0; a < N_act; ++a) {
                    A_red(a, b) = +H_red(a, b);
                }
            }
        }

        const LUFactorization lu = LUFactorization::factorize(A_red);

        // ---------------------------------------------------------------------
        // Step 2d: Solve for each nu-symmetric set j = 0..d-1 (Lobry & Broche Eq. 1, 3, 9)
        //          and accumulate into Fourier synthesis (Eq. 2 + Eq. 4).
        // ---------------------------------------------------------------------
        std::vector<Complex> bv_at_gx(nG);

        for (std::size_t j = 0; j < d; ++j) {
            // Fourier analysis (Eq. 1 & 3): project prescribed BCs onto {bv^(nu)_{l,j} : l=0..d-1}.
            std::vector<Complex> bv_red(N_act, Complex(0.0, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].node_idx;
                const auto& vb = active_dofs[b].basis_vec;

                for (std::size_t s = 0; s < nG; ++s) {
                    bv_at_gx[s] = bv[s][k];
                }

                Complex projected_coord(0.0, 0.0);
                for (std::size_t l = 0; l < d; ++l) {
                    const Complex bv_lj = group.project_component(
                        irrep, static_cast<int>(l), static_cast<int>(j), bv_at_gx);
                    projected_coord += std::conj(vb[l]) * bv_lj;
                }
                bv_red[b] = projected_coord;
            }

            // Assemble right-hand side B_red directly (O(N_act) memory).
            std::vector<Complex> B_red(N_act, Complex(0.0, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const BCType type_b = bc[active_dofs[b].node_idx];
                const Complex val = bv_red[b];
                if (type_b == BCType::Dirichlet) {
                    for (std::size_t a = 0; a < N_act; ++a) {
                        B_red[a] += -H_red(a, b) * val;
                    }
                } else {
                    for (std::size_t a = 0; a < N_act; ++a) {
                        B_red[a] += +G_red(a, b) * val;
                    }
                }
            }

            // Back-substitute with the shared LU factorization.
            const std::vector<Complex> z_red = lu.solve(B_red);

            // Lift reduced active coordinates back to partner functions {u^(nu)_{l,j}, q^(nu)_{l,j}}.
            std::vector<std::vector<Complex>> u_lj(N0, std::vector<Complex>(d, Complex(0.0, 0.0)));
            std::vector<std::vector<Complex>> q_lj(N0, std::vector<Complex>(d, Complex(0.0, 0.0)));

            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].node_idx;
                const auto& vb = active_dofs[b].basis_vec;
                const Complex u_coord = (bc[k] == BCType::Dirichlet) ? bv_red[b] : z_red[b];
                const Complex q_coord = (bc[k] == BCType::Dirichlet) ? z_red[b] : bv_red[b];
                for (std::size_t l = 0; l < d; ++l) {
                    u_lj[k][l] += u_coord * vb[l];
                    q_lj[k][l] += q_coord * vb[l];
                }
            }

            // Fourier synthesis (Lobry & Broche Eq. 2 + Eq. 4):
            //   phi(h*x_k) = sum_{nu} sum_{j=0}^{d-1} phi^(nu)_{j,j}(h*x_k)
            //              = sum_{nu} sum_{j=0}^{d-1} sum_{l=0}^{d-1} conj(D^(nu)_{j,l}(h)) * phi^(nu)_{l,j}(x_k).
            for (std::size_t h = 0; h < nG; ++h) {
                for (std::size_t k = 0; k < N0; ++k) {
                    for (std::size_t l = 0; l < d; ++l) {
                        const Complex conj_Djl =
                            std::conj(irrep.at(h, static_cast<int>(j), static_cast<int>(l)));
                        sol.u[h][k] += conj_Djl * u_lj[k][l];
                        sol.q[h][k] += conj_Djl * q_lj[k][l];
                    }
                }
            }
        }
    }

    return sol;
}

BoundarySolution find_BEM_unknowns(const BoundaryMesh& mesh,
                                   const std::vector<BCType>& bc,
                                   const std::vector<std::vector<double>>& bv,
                                   const SymmetryGroup& group,
                                   int n_gl) {
    std::vector<std::vector<Complex>> bv_c(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        bv_c[g].resize(bv[g].size());
        for (std::size_t j = 0; j < bv[g].size(); ++j) {
            bv_c[g][j] = Complex(bv[g][j], 0.0);
        }
    }

    const ComplexBoundarySolution csol = find_BEM_unknowns_complex(mesh, bc, bv_c, group, n_gl);

    BoundarySolution sol;
    sol.r_scale = csol.r_scale;
    sol.u.resize(csol.u.size());
    sol.q.resize(csol.q.size());
    for (std::size_t g = 0; g < csol.u.size(); ++g) {
        sol.u[g].resize(csol.u[g].size());
        sol.q[g].resize(csol.q[g].size());
        for (std::size_t j = 0; j < csol.u[g].size(); ++j) {
            sol.u[g][j] = csol.u[g][j].real();
            sol.q[g][j] = csol.q[g][j].real();
        }
    }
    return sol;
}

BoundarySolution find_BEM_unknowns(const BoundaryMesh& mesh,
                                   const std::vector<BCType>& bc,
                                   const std::vector<double>& bv,
                                   int n_gl) {
    return find_BEM_unknowns(mesh, bc, {bv}, SymmetryGroup::None(), n_gl);
}

Complex find_BEM_domain_complex(const BoundaryMesh& mesh,
                                const ComplexBoundarySolution& sol,
                                const Vec2& pt,
                                const SymmetryGroup& group,
                                int n_gl) {
    const std::size_t Ne = mesh.num_elements();
    const std::size_t nG = group.order();

    // Step 1: Map pt into the fundamental sector Omega_0 such that pt = g_map(x0).
    const CellMapping mapped = group.map_to_fundamental_cell(pt);
    const Vec2& x0 = mapped.x0;
    const std::size_t g_map = mapped.g_index;

    const std::vector<LocalNode> active_local_nodes =
        (mesh.type == ElementType::Linear)
            ? std::vector<LocalNode>{LocalNode::Start, LocalNode::End}
            : std::vector<LocalNode>{LocalNode::Start, LocalNode::Mid, LocalNode::End};

    auto get_node_ref = [](const ElementConnectivity& conn, LocalNode c) -> ElementNodeRef {
        switch (c) {
            case LocalNode::Start: return conn.start;
            case LocalNode::Mid:   return conn.mid;
            case LocalNode::End:   return conn.end;
        }
        throw std::invalid_argument("Invalid LocalNode");
    };

    // Step 2: Evaluate Green's interior representation over ALL copies s(Gamma_0) of dOmega:
    //   phi(g_map * x0) = sum_{s in G} sum_{e in Gamma_0} int_{s(e)}
    //                       [ phi(g_map*s*y) * K_H(s*y - x0, n(s*y))
    //                       - q(g_map*s*y)   * K_G(s*y - x0) ] dGamma.
    Complex u_dom(0.0, 0.0);
    for (std::size_t s = 0; s < nG; ++s) {
        const SymmetryOp& op_s = group.ops[s];
        const double orient = op_s.det;

        for (std::size_t e = 0; e < Ne; ++e) {
            const ElementGeometry elem_s = op_s.apply_element(mesh.element_geoms[e]);
            const ElementConnectivity& conn = mesh.elements[e];

            for (LocalNode c : active_local_nodes) {
                const ElementNodeRef ref = get_node_ref(conn, c);
                const std::size_t k = ref.node_index;
                const std::size_t s_node = group.mul[s][ref.group_shift];
                const std::size_t g_data = group.mul[g_map][s_node];

                const double H_k = integrate_element_H(mesh.type, c, x0, elem_s, orient, n_gl);
                const double G_k = integrate_element_G(mesh.type, c, x0, elem_s, n_gl, sol.r_scale);

                u_dom += H_k * sol.u[g_data][k] - G_k * sol.q[g_data][k];
            }
        }
    }

    return u_dom;
}

double find_BEM_domain(const BoundaryMesh& mesh,
                       const BoundarySolution& sol,
                       const Vec2& pt,
                       const SymmetryGroup& group,
                       int n_gl) {
    ComplexBoundarySolution csol;
    csol.r_scale = sol.r_scale;
    csol.u.resize(sol.u.size());
    csol.q.resize(sol.q.size());
    for (std::size_t g = 0; g < sol.u.size(); ++g) {
        csol.u[g].resize(sol.u[g].size());
        csol.q[g].resize(sol.q[g].size());
        for (std::size_t k = 0; k < sol.u[g].size(); ++k) {
            csol.u[g][k] = Complex(sol.u[g][k], 0.0);
            csol.q[g][k] = Complex(sol.q[g][k], 0.0);
        }
    }
    return find_BEM_domain_complex(mesh, csol, pt, group, n_gl).real();
}

}  // namespace bem
