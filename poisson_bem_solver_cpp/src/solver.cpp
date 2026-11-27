#include "bem/solver.hpp"
#include "bem/kernels.hpp"
#include "bem/linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace bem {

// =============================================================================
// 1. Mesh Builders
// =============================================================================

BoundaryMesh build_mesh_linear(const std::vector<Vec2>& pts,
                               const SymmetryGroup& group) {
    BoundaryMesh mesh;
    mesh.type = ElementType::Linear;
    mesh.nodes = pts;

    const std::size_t n_pts = pts.size();
    if (group.order() == 1) {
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

// =============================================================================
// 2. Laplace & Exact Harmonic-Forcing Poisson Solver (Lobry & Broche Eqs. 6 & 9)
// =============================================================================

HarmonicForcingData make_constant_forcing(const BoundaryMesh& mesh,
                                          const SymmetryGroup& group,
                                          Complex f0) {
    HarmonicForcingData data;
    data.f.assign(group.order(), std::vector<Complex>(mesh.num_nodes(), f0));
    data.dfdn.assign(group.order(), std::vector<Complex>(mesh.num_nodes(), Complex(0.0, 0.0)));
    return data;
}

HarmonicForcingData make_harmonic_forcing(
    const BoundaryMesh& mesh,
    const SymmetryGroup& group,
    const std::function<Complex(const Vec2&)>& f_func,
    const std::function<std::pair<Complex, Complex>(const Vec2&)>& grad_f_func) {
    const std::vector<Vec2> normals_cell = compute_nodal_outward_normals(mesh, group);
    HarmonicForcingData data;
    data.f.assign(group.order(), std::vector<Complex>(mesh.num_nodes(), 0.0));
    data.dfdn.assign(group.order(), std::vector<Complex>(mesh.num_nodes(), 0.0));

    for (std::size_t g = 0; g < group.order(); ++g) {
        for (std::size_t k = 0; k < mesh.num_nodes(); ++k) {
            const Vec2 pt = group.ops[g].apply(mesh.nodes[k]);
            const Vec2 n_out = group.ops[g].apply(normals_cell[k]);
            data.f[g][k] = f_func(pt);
            const auto [gfx, gfy] = grad_f_func(pt);
            data.dfdn[g][k] = gfx * n_out.x + gfy * n_out.y;
        }
    }
    return data;
}

ComplexBoundarySolution find_BEM_unknowns_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const SymmetryGroup& group,
    const HarmonicForcingData& forcing,
    int n_gl) {
    const std::size_t N0 = mesh.num_nodes();
    const std::size_t Ne = mesh.num_elements();
    const std::size_t nG = group.order();
    const bool has_forcing = !forcing.empty();

    if (bc.size() != N0) {
        throw std::invalid_argument("find_BEM_unknowns: bc.size() must equal mesh.num_nodes().");
    }
    if (bv.size() != nG) {
        throw std::invalid_argument("find_BEM_unknowns: bv.size() must equal group.order().");
    }
    for (std::size_t g = 0; g < nG; ++g) {
        if (bv[g].size() != N0) {
            throw std::invalid_argument("find_BEM_unknowns: bv[g].size() mismatch.");
        }
    }
    if (has_forcing) {
        if (forcing.f.size() != nG || forcing.dfdn.size() != nG) {
            throw std::invalid_argument("find_BEM_unknowns: forcing.f/dfdn group size mismatch.");
        }
        for (std::size_t g = 0; g < nG; ++g) {
            if (forcing.f[g].size() != N0 || forcing.dfdn[g].size() != N0) {
                throw std::invalid_argument("find_BEM_unknowns: forcing[g].size() mismatch.");
            }
        }
    }

    // Automatic logarithmic-capacity scaling R_0 = 2 * diam(Omega) prevents Gamma-contour
    // singularity while remaining 100% exact for BOTH Laplace and Poisson equations!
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
    // SECTION 1: Geometric Influence Tensors (Computed ONCE for all irreps)
    // =========================================================================
    // H_geom, G_geom: Laplace kernels K_H, K_G.
    // W_geom, V_geom: Poisson biharmonic kernels K_W = dv*/dn, K_V = v* (only if has_forcing).
    std::vector<std::vector<std::vector<double>>> H_geom(
        nG, std::vector<std::vector<double>>(N0, std::vector<double>(N0, 0.0)));
    std::vector<std::vector<std::vector<double>>> G_geom(
        nG, std::vector<std::vector<double>>(N0, std::vector<double>(N0, 0.0)));
    std::vector<std::vector<std::vector<double>>> W_geom;
    std::vector<std::vector<std::vector<double>>> V_geom;
    if (has_forcing) {
        W_geom.assign(nG, std::vector<std::vector<double>>(N0, std::vector<double>(N0, 0.0)));
        V_geom.assign(nG, std::vector<std::vector<double>>(N0, std::vector<double>(N0, 0.0)));
    }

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

                    H_geom[s_eff][i][k] += integrate_element_H(mesh.type, c, xi, elem_t, orient, n_gl);
                    G_geom[s_eff][i][k] += integrate_element_G(mesh.type, c, xi, elem_t, n_gl, r_scale);
                    if (has_forcing) {
                        W_geom[s_eff][i][k] +=
                            integrate_element_W(mesh.type, c, xi, elem_t, orient, n_gl, r_scale);
                        V_geom[s_eff][i][k] +=
                            integrate_element_V(mesh.type, c, xi, elem_t, n_gl, r_scale);
                    }
                }
            }
        }
    }

    // Geometric free-term coefficient c_i = alpha_i / (2*pi)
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
    // SECTION 2: Lobry & Broche (1994) Eq. (9) Irrep-by-Irrep Coupled Solve
    // =========================================================================
    ComplexBoundarySolution sol;
    sol.u.assign(nG, std::vector<Complex>(N0, Complex(0.0, 0.0)));
    sol.q.assign(nG, std::vector<Complex>(N0, Complex(0.0, 0.0)));
    sol.r_scale = r_scale;

    for (const Irrep& irrep : group.irreps) {
        const std::size_t d = static_cast<std::size_t>(irrep.dim);

        struct ActiveDof {
            std::size_t node_idx;
            std::vector<Complex> basis_vec;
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

        // Precompute d x d node-pair blocks for H, G (and W, V if Poisson forcing is active)
        std::vector<std::vector<Complex>> H_blocks(N0 * N0, std::vector<Complex>(d * d, 0.0));
        std::vector<std::vector<Complex>> G_blocks(N0 * N0, std::vector<Complex>(d * d, 0.0));
        std::vector<std::vector<Complex>> W_blocks;
        std::vector<std::vector<Complex>> V_blocks;
        if (has_forcing) {
            W_blocks.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
            V_blocks.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
        }

        for (std::size_t i = 0; i < N0; ++i) {
            for (std::size_t k = 0; k < N0; ++k) {
                auto& Hb = H_blocks[i * N0 + k];
                auto& Gb = G_blocks[i * N0 + k];
                for (std::size_t s = 0; s < nG; ++s) {
                    const double h_val = H_geom[s][i][k];
                    const double g_val = G_geom[s][i][k];
                    const double w_val = has_forcing ? W_geom[s][i][k] : 0.0;
                    const double v_val = has_forcing ? V_geom[s][i][k] : 0.0;
                    for (std::size_t m = 0; m < d; ++m) {
                        for (std::size_t l = 0; l < d; ++l) {
                            const Complex conj_Dml =
                                std::conj(irrep.at(s, static_cast<int>(m), static_cast<int>(l)));
                            Hb[m * d + l] += conj_Dml * h_val;
                            Gb[m * d + l] += conj_Dml * g_val;
                            if (has_forcing) {
                                W_blocks[i * N0 + k][m * d + l] += conj_Dml * w_val;
                                V_blocks[i * N0 + k][m * d + l] += conj_Dml * v_val;
                            }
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

        // Project onto active stabilizer basis V
        ComplexMatrix H_red(N_act), G_red(N_act);
        ComplexMatrix W_red, V_red;
        if (has_forcing) {
            W_red = ComplexMatrix(N_act);
            V_red = ComplexMatrix(N_act);
        }

        for (std::size_t a = 0; a < N_act; ++a) {
            const std::size_t i = active_dofs[a].node_idx;
            const auto& va = active_dofs[a].basis_vec;
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].node_idx;
                const auto& vb = active_dofs[b].basis_vec;
                const auto& Hb = H_blocks[i * N0 + k];
                const auto& Gb = G_blocks[i * N0 + k];

                Complex h_sum(0.0, 0.0), g_sum(0.0, 0.0), w_sum(0.0, 0.0), v_sum(0.0, 0.0);
                for (std::size_t m = 0; m < d; ++m) {
                    const Complex va_conj = std::conj(va[m]);
                    for (std::size_t l = 0; l < d; ++l) {
                        const Complex weight = va_conj * vb[l];
                        h_sum += weight * Hb[m * d + l];
                        g_sum += weight * Gb[m * d + l];
                        if (has_forcing) {
                            w_sum += weight * W_blocks[i * N0 + k][m * d + l];
                            v_sum += weight * V_blocks[i * N0 + k][m * d + l];
                        }
                    }
                }
                H_red(a, b) = h_sum;
                G_red(a, b) = g_sum;
                if (has_forcing) {
                    W_red(a, b) = w_sum;
                    V_red(a, b) = v_sum;
                }
            }
        }

        // Build system matrix A_red (shared across j = 0..d-1) and LU-factorize ONCE
        ComplexMatrix A_red(N_act);
        for (std::size_t b = 0; b < N_act; ++b) {
            if (bc[active_dofs[b].node_idx] == BCType::Dirichlet) {
                for (std::size_t a = 0; a < N_act; ++a) A_red(a, b) = -G_red(a, b);
            } else {
                for (std::size_t a = 0; a < N_act; ++a) A_red(a, b) = +H_red(a, b);
            }
        }
        const LUFactorization lu = LUFactorization::factorize(A_red);

        // Solve for each nu-symmetric set j = 0..d-1
        std::vector<Complex> tmp_at_gx(nG);
        auto project_to_active = [&](const std::vector<std::vector<Complex>>& field,
                                     std::size_t j_idx) {
            std::vector<Complex> out(N_act, Complex(0.0, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].node_idx;
                const auto& vb = active_dofs[b].basis_vec;
                for (std::size_t s = 0; s < nG; ++s) tmp_at_gx[s] = field[s][k];
                Complex coord(0.0, 0.0);
                for (std::size_t l = 0; l < d; ++l) {
                    const Complex comp = group.project_component(
                        irrep, static_cast<int>(l), static_cast<int>(j_idx), tmp_at_gx);
                    coord += std::conj(vb[l]) * comp;
                }
                out[b] = coord;
            }
            return out;
        };

        for (std::size_t j = 0; j < d; ++j) {
            const std::vector<Complex> bv_red = project_to_active(bv, j);
            std::vector<Complex> B_red(N_act, Complex(0.0, 0.0));

            // Boundary-condition contribution: H*u - G*q = W*f - V*(df/dn)
            for (std::size_t b = 0; b < N_act; ++b) {
                const Complex val = bv_red[b];
                if (bc[active_dofs[b].node_idx] == BCType::Dirichlet) {
                    for (std::size_t a = 0; a < N_act; ++a) B_red[a] += -H_red(a, b) * val;
                } else {
                    for (std::size_t a = 0; a < N_act; ++a) B_red[a] += +G_red(a, b) * val;
                }
            }

            // Harmonic Poisson forcing contribution (Lobry & Broche Eq. 9):
            //   +W_red * f_red - V_red * dfdn_red
            if (has_forcing) {
                const std::vector<Complex> f_red = project_to_active(forcing.f, j);
                const std::vector<Complex> dfdn_red = project_to_active(forcing.dfdn, j);
                for (std::size_t b = 0; b < N_act; ++b) {
                    const Complex fv = f_red[b];
                    const Complex fnv = dfdn_red[b];
                    for (std::size_t a = 0; a < N_act; ++a) {
                        B_red[a] += W_red(a, b) * fv - V_red(a, b) * fnv;
                    }
                }
            }

            const std::vector<Complex> z_red = lu.solve(B_red);

            // Lift reduced coordinates back to partner functions {u^(nu)_{l,j}, q^(nu)_{l,j}}
            std::vector<std::vector<Complex>> u_lj(N0, std::vector<Complex>(d, 0.0));
            std::vector<std::vector<Complex>> q_lj(N0, std::vector<Complex>(d, 0.0));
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

            // Fourier synthesis (Lobry & Broche Eq. 2 + Eq. 4)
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
                                   const HarmonicForcingData& forcing,
                                   int n_gl) {
    std::vector<std::vector<Complex>> bv_c(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        bv_c[g].resize(bv[g].size());
        for (std::size_t j = 0; j < bv[g].size(); ++j) {
            bv_c[g][j] = Complex(bv[g][j], 0.0);
        }
    }
    const ComplexBoundarySolution csol =
        find_BEM_unknowns_complex(mesh, bc, bv_c, group, forcing, n_gl);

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
                                   const HarmonicForcingData& forcing,
                                   int n_gl) {
    return find_BEM_unknowns(mesh, bc, {bv}, SymmetryGroup::None(), forcing, n_gl);
}

Complex find_BEM_domain_complex(const BoundaryMesh& mesh,
                                const ComplexBoundarySolution& sol,
                                const Vec2& pt,
                                const SymmetryGroup& group,
                                const HarmonicForcingData& forcing,
                                int n_gl) {
    const std::size_t Ne = mesh.num_elements();
    const std::size_t nG = group.order();
    const bool has_forcing = !forcing.empty();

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

    // Interior representation formula (Lobry & Broche Eq. 6 with c_i = 1):
    //   u(x) = int_dOmega (u*K_H - q*K_G) dGamma - int_dOmega (f*K_W - (df/dn)*K_V) dGamma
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

                if (has_forcing) {
                    const double W_k =
                        integrate_element_W(mesh.type, c, x0, elem_s, orient, n_gl, sol.r_scale);
                    const double V_k =
                        integrate_element_V(mesh.type, c, x0, elem_s, n_gl, sol.r_scale);
                    u_dom -= W_k * forcing.f[g_data][k] - V_k * forcing.dfdn[g_data][k];
                }
            }
        }
    }

    return u_dom;
}

double find_BEM_domain(const BoundaryMesh& mesh,
                       const BoundarySolution& sol,
                       const Vec2& pt,
                       const SymmetryGroup& group,
                       const HarmonicForcingData& forcing,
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
    return find_BEM_domain_complex(mesh, csol, pt, group, forcing, n_gl).real();
}

// =============================================================================
// 3. General Non-Harmonic Poisson Solver (Method of Particular Solutions / DRM)
// =============================================================================

ComplexPoissonSolution solve_poisson_general_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const std::function<Complex(const Vec2&)>& f_func,
    const SymmetryGroup& group,
    const std::vector<Vec2>& interior_pts,
    int n_gl) {
    const std::size_t N0 = mesh.num_nodes();
    const std::size_t nG = group.order();

    // Step 1 & 2: Fit the meshless RBF particular solution u_p(x) satisfying nabla^2 u_p approx f.
    //   When group.order() > 1 and the collocation cloud is G-symmetric (always true when
    //   interior points are auto-generated!), we apply Lobry & Broche group-theoretic block
    //   diagonalization to the RBF saddle-point system via `ParticularSolution::fit_symmetric`!
    ParticularSolution ps;
    bool use_sym_rbf = false;
    std::vector<Vec2> cell_centers;

    if (group.order() > 1) {
        if (interior_pts.empty()) {
            const std::vector<Vec2> cell_int = generate_cell_interior_points(mesh, group, 4);
            cell_centers = mesh.nodes;
            cell_centers.insert(cell_centers.end(), cell_int.begin(), cell_int.end());
            use_sym_rbf = true;
        } else {
            // Check whether user-provided `interior_pts` is closed under G; if so, extract
            // fundamental-cell representatives and use symmetry-reduced RBF fitting!
            bool g_invariant = true;
            for (const Vec2& p : interior_pts) {
                for (std::size_t g = 1; g < nG; ++g) {
                    const Vec2 gp = group.ops[g].apply(p);
                    bool found = false;
                    for (const Vec2& q : interior_pts) {
                        if ((gp - q).norm2() < 1e-14) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        g_invariant = false;
                        break;
                    }
                }
                if (!g_invariant) break;
            }
            if (g_invariant) {
                cell_centers = mesh.nodes;
                for (const Vec2& p : interior_pts) {
                    cell_centers.push_back(group.map_to_fundamental_cell(p).x0);
                }
                use_sym_rbf = true;
            }
        }
    }

    if (use_sym_rbf) {
        ps = ParticularSolution::fit_symmetric(cell_centers, group, f_func);
    } else {
        std::vector<Vec2> centers;
        centers.reserve(nG * N0 + interior_pts.size());
        for (std::size_t g = 0; g < nG; ++g) {
            for (std::size_t k = 0; k < N0; ++k) {
                centers.push_back(group.ops[g].apply(mesh.nodes[k]));
            }
        }
        const std::vector<Vec2> auto_interior =
            interior_pts.empty() ? generate_interior_points(mesh, group, 4) : interior_pts;
        centers.insert(centers.end(), auto_interior.begin(), auto_interior.end());
        ps = ParticularSolution::fit(centers, f_func);
    }

    // Step 3: Shift the prescribed boundary conditions for the homogeneous residual u_h = u - u_p:
    //   - Dirichlet: u_h = u_bar - u_p
    //   - Neumann:   q_h = q_bar - grad(u_p) . n
    const std::vector<Vec2> normals_cell = compute_nodal_outward_normals(mesh, group);
    std::vector<std::vector<Complex>> bv_h(nG, std::vector<Complex>(N0, 0.0));
    std::vector<std::vector<Complex>> up_bnd(nG, std::vector<Complex>(N0, 0.0));
    std::vector<std::vector<Complex>> qp_bnd(nG, std::vector<Complex>(N0, 0.0));

    for (std::size_t g = 0; g < nG; ++g) {
        for (std::size_t k = 0; k < N0; ++k) {
            const Vec2 pt = group.ops[g].apply(mesh.nodes[k]);
            const Vec2 n_out = group.ops[g].apply(normals_cell[k]);
            up_bnd[g][k] = ps.eval_u(pt);
            qp_bnd[g][k] = ps.eval_q(pt, n_out);
            if (bc[k] == BCType::Dirichlet) {
                bv_h[g][k] = bv[g][k] - up_bnd[g][k];
            } else {
                bv_h[g][k] = bv[g][k] - qp_bnd[g][k];
            }
        }
    }

    // Step 4: Solve the exact homogeneous Laplace problem nabla^2 u_h = 0 with full
    //         Lobry & Broche symmetry reduction!
    const ComplexBoundarySolution sol_h =
        find_BEM_unknowns_complex(mesh, bc, bv_h, group, {}, n_gl);

    // Step 5: Reconstruct total boundary solution u = u_h + u_p, q = q_h + q_p.
    ComplexPoissonSolution out;
    out.homogeneous = sol_h;
    out.particular = ps;
    out.total = sol_h;
    for (std::size_t g = 0; g < nG; ++g) {
        for (std::size_t k = 0; k < N0; ++k) {
            out.total.u[g][k] += up_bnd[g][k];
            out.total.q[g][k] += qp_bnd[g][k];
        }
    }
    return out;
}

PoissonSolution solve_poisson_general(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<double>>& bv,
    const std::function<double(const Vec2&)>& f_func,
    const SymmetryGroup& group,
    const std::vector<Vec2>& interior_pts,
    int n_gl) {
    std::vector<std::vector<Complex>> bv_c(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        bv_c[g].resize(bv[g].size());
        for (std::size_t k = 0; k < bv[g].size(); ++k) {
            bv_c[g][k] = Complex(bv[g][k], 0.0);
        }
    }
    auto f_c = [&](const Vec2& p) { return Complex(f_func(p), 0.0); };

    PoissonSolution out;
    out.complex_rep =
        solve_poisson_general_complex(mesh, bc, bv_c, f_c, group, interior_pts, n_gl);
    out.total.r_scale = out.complex_rep.total.r_scale;
    out.total.u.resize(bv.size());
    out.total.q.resize(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        out.total.u[g].resize(bv[g].size());
        out.total.q[g].resize(bv[g].size());
        for (std::size_t k = 0; k < bv[g].size(); ++k) {
            out.total.u[g][k] = out.complex_rep.total.u[g][k].real();
            out.total.q[g][k] = out.complex_rep.total.q[g][k].real();
        }
    }
    return out;
}

PoissonSolution solve_poisson_general(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<double>& bv,
    const std::function<double(const Vec2&)>& f_func,
    const std::vector<Vec2>& interior_pts,
    int n_gl) {
    return solve_poisson_general(mesh, bc, {bv}, f_func, SymmetryGroup::None(), interior_pts, n_gl);
}

Complex find_poisson_domain_complex(const BoundaryMesh& mesh,
                                    const ComplexPoissonSolution& sol,
                                    const Vec2& pt,
                                    const SymmetryGroup& group,
                                    int n_gl) {
    // u(pt) = u_h(pt) + u_p(pt)
    return find_BEM_domain_complex(mesh, sol.homogeneous, pt, group, {}, n_gl) +
           sol.particular.eval_u(pt);
}

double find_poisson_domain(const BoundaryMesh& mesh,
                           const PoissonSolution& sol,
                           const Vec2& pt,
                           const SymmetryGroup& group,
                           int n_gl) {
    return find_poisson_domain_complex(mesh, sol.complex_rep, pt, group, n_gl).real();
}

}  // namespace bem
