#include "bem/solver.hpp"
#include "bem/bessel.hpp"
#include "bem/kernels.hpp"
#include "bem/linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace bem {

namespace {

bool is_resonant_eigenmode(Complex k, Complex mu) {
    const Complex diff = k * k - mu * mu;
    const double scale = std::max(1.0, std::abs(k * k) + std::abs(mu * mu));
    return std::abs(diff) <= 1e-12 * scale;
}

}  // namespace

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
            throw std::invalid_argument(
                "build_mesh_linear: dihedral/reflection cell needs >= 2 nodes.");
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

BoundaryMesh merge_meshes(const std::vector<BoundaryMesh>& parts) {
    if (parts.empty()) {
        throw std::invalid_argument("merge_meshes: parts must be non-empty.");
    }
    BoundaryMesh merged;
    merged.type = parts[0].type;
    std::size_t node_offset = 0;

    for (const BoundaryMesh& part : parts) {
        if (part.type != merged.type) {
            throw std::invalid_argument("merge_meshes: all parts must share the same ElementType.");
        }
        merged.nodes.insert(merged.nodes.end(), part.nodes.begin(), part.nodes.end());
        merged.element_geoms.insert(merged.element_geoms.end(), part.element_geoms.begin(),
                                    part.element_geoms.end());
        for (ElementConnectivity conn : part.elements) {
            conn.start.node_index += node_offset;
            conn.mid.node_index += node_offset;
            conn.end.node_index += node_offset;
            merged.elements.push_back(conn);
        }
        node_offset += part.num_nodes();
    }
    return merged;
}

BoundaryMesh build_mesh_multi_loop_linear(const std::vector<std::vector<Vec2>>& loops,
                                          const SymmetryGroup& group) {
    std::vector<BoundaryMesh> parts;
    parts.reserve(loops.size());
    for (const auto& loop : loops) {
        parts.push_back(build_mesh_linear(loop, group));
    }
    return merge_meshes(parts);
}

BoundaryMesh build_mesh_multi_loop_quadratic(const std::vector<std::vector<Vec2>>& loops,
                                             const SymmetryGroup& group) {
    std::vector<BoundaryMesh> parts;
    parts.reserve(loops.size());
    for (const auto& loop : loops) {
        parts.push_back(build_mesh_quadratic(loop, group));
    }
    return merge_meshes(parts);
}

// =============================================================================
// 2. Eigenmode Forcing Helpers
// =============================================================================

EigenmodeForcingData make_constant_forcing(const BoundaryMesh& mesh,
                                           const SymmetryGroup& group,
                                           Complex f0) {
    EigenmodeForcingData data;
    data.f.assign(group.order(), std::vector<Complex>(mesh.num_nodes(), f0));
    data.dfdn.assign(group.order(), std::vector<Complex>(mesh.num_nodes(), Complex(0.0, 0.0)));
    data.mu = Complex(0.0, 0.0);
    return data;
}

EigenmodeForcingData make_eigenmode_forcing(
    const BoundaryMesh& mesh,
    const SymmetryGroup& group,
    Complex mu,
    const std::function<Complex(const Vec2&)>& f_func,
    const std::function<std::pair<Complex, Complex>(const Vec2&)>& grad_f_func) {
    const std::vector<Vec2> normals_cell = compute_nodal_outward_normals(mesh, group);
    EigenmodeForcingData data;
    data.mu = mu;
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

// =============================================================================
// 3. Homogeneous & Exact Boundary-Only Eigenmode Forcing Helmholtz BEM
// =============================================================================

ComplexBoundarySolution find_helmholtz_unknowns_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    Complex k_in,
    const SymmetryGroup& group,
    const EigenmodeForcingData& forcing,
    const std::vector<Complex>& robin_sigma,
    int n_gl) {
    const std::size_t N0 = mesh.num_nodes();
    const std::size_t Ne = mesh.num_elements();
    const std::size_t nG = group.order();
    const Complex k = normalize_wavenumber(k_in);
    const bool has_forcing = !forcing.empty();

    if (bc.size() != N0) {
        throw std::invalid_argument(
            "find_helmholtz_unknowns: bc.size() must equal mesh.num_nodes().");
    }
    if (bv.size() != nG) {
        throw std::invalid_argument(
            "find_helmholtz_unknowns: bv.size() must equal group.order().");
    }
    for (std::size_t g = 0; g < nG; ++g) {
        if (bv[g].size() != N0) {
            throw std::invalid_argument("find_helmholtz_unknowns: bv[g].size() mismatch.");
        }
    }
    if (!robin_sigma.empty() && robin_sigma.size() != N0) {
        throw std::invalid_argument(
            "find_helmholtz_unknowns: robin_sigma.size() must be 0 or mesh.num_nodes().");
    }
    for (std::size_t idx = 0; idx < N0; ++idx) {
        if (bc[idx] == BCType::Robin && robin_sigma.empty()) {
            throw std::invalid_argument(
                "find_helmholtz_unknowns: Robin BC requires non-empty robin_sigma.");
        }
    }
    if (has_forcing) {
        if (forcing.f.size() != nG || forcing.dfdn.size() != nG) {
            throw std::invalid_argument(
                "find_helmholtz_unknowns: forcing.f/dfdn group size mismatch.");
        }
        for (std::size_t g = 0; g < nG; ++g) {
            if (forcing.f[g].size() != N0 || forcing.dfdn[g].size() != N0) {
                throw std::invalid_argument("find_helmholtz_unknowns: forcing[g].size() mismatch.");
            }
        }
    }

    // Off-resonant exact boundary-only forcing: (nabla^2 + mu^2) f = 0 with mu^2 != k^2!
    // Exact analytical particular solution u_p = f / (k^2 - mu^2), q_p = (df/dn) / (k^2 - mu^2)
    // requires ZERO extra kernels and ZERO interior points!
    if (has_forcing && !is_resonant_eigenmode(k, forcing.mu)) {
        const Complex inv_denom = 1.0 / (k * k - forcing.mu * forcing.mu);
        std::vector<std::vector<Complex>> bv_h(nG, std::vector<Complex>(N0, 0.0));
        for (std::size_t g = 0; g < nG; ++g) {
            for (std::size_t j = 0; j < N0; ++j) {
                const Complex up = forcing.f[g][j] * inv_denom;
                const Complex qp = forcing.dfdn[g][j] * inv_denom;
                if (bc[j] == BCType::Dirichlet) {
                    bv_h[g][j] = bv[g][j] - up;
                } else if (bc[j] == BCType::Neumann) {
                    bv_h[g][j] = bv[g][j] - qp;
                } else {
                    bv_h[g][j] = bv[g][j] - (qp + robin_sigma[j] * up);
                }
            }
        }
        ComplexBoundarySolution sol = find_helmholtz_unknowns_complex(
            mesh, bc, bv_h, k, group, {}, robin_sigma, n_gl);
        for (std::size_t g = 0; g < nG; ++g) {
            for (std::size_t j = 0; j < N0; ++j) {
                sol.u[g][j] += forcing.f[g][j] * inv_denom;
                sol.q[g][j] += forcing.dfdn[g][j] * inv_denom;
            }
        }
        return sol;
    }

    const bool has_resonant_forcing = has_forcing;  // mu^2 == k^2 (includes k == mu == 0 Poisson!)

    // R_0 scaling (used only in the k == 0 Laplace/Poisson limit)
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
    // SECTION 1: Geometric Helmholtz Influence Tensors (Computed ONCE for all irreps)
    // =========================================================================
    std::vector<std::vector<std::vector<Complex>>> H_geom(
        nG, std::vector<std::vector<Complex>>(N0, std::vector<Complex>(N0, 0.0)));
    std::vector<std::vector<std::vector<Complex>>> G_geom(
        nG, std::vector<std::vector<Complex>>(N0, std::vector<Complex>(N0, 0.0)));
    std::vector<std::vector<std::vector<Complex>>> W_geom;
    std::vector<std::vector<std::vector<Complex>>> V_geom;
    if (has_resonant_forcing) {
        W_geom.assign(nG, std::vector<std::vector<Complex>>(N0, std::vector<Complex>(N0, 0.0)));
        V_geom.assign(nG, std::vector<std::vector<Complex>>(N0, std::vector<Complex>(N0, 0.0)));
    }
    // Exact geometric solid angle c_i = alpha_i / (2*pi) via Laplace double-layer row sum!
    std::vector<double> c_free(N0, 0.0);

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
                    const std::size_t j = ref.node_index;
                    const std::size_t s_eff = group.mul[g][ref.group_shift];

                    H_geom[s_eff][i][j] +=
                        integrate_element_H(mesh.type, c, xi, elem_t, k, orient, n_gl);
                    G_geom[s_eff][i][j] +=
                        integrate_element_G(mesh.type, c, xi, elem_t, k, n_gl, r_scale);
                    c_free[i] += integrate_element_H_laplace(mesh.type, c, xi, elem_t, orient, n_gl);

                    if (has_resonant_forcing) {
                        W_geom[s_eff][i][j] +=
                            integrate_element_W(mesh.type, c, xi, elem_t, k, orient, n_gl, r_scale);
                        V_geom[s_eff][i][j] +=
                            integrate_element_V(mesh.type, c, xi, elem_t, k, n_gl, r_scale);
                    }
                }
            }
        }
    }

    // =========================================================================
    // SECTION 2: Lobry & Broche (1994) Eq. (9) Irrep-by-Irrep Coupled Solve
    // =========================================================================
    ComplexBoundarySolution sol;
    sol.u.assign(nG, std::vector<Complex>(N0, Complex(0.0, 0.0)));
    sol.q.assign(nG, std::vector<Complex>(N0, Complex(0.0, 0.0)));
    sol.wavenumber = k;
    sol.r_scale = r_scale;

    for (const Irrep& irrep : group.irreps) {
        const std::size_t d = static_cast<std::size_t>(irrep.dim);

        struct ActiveDof {
            std::size_t node_idx;
            std::vector<Complex> basis_vec;
        };
        std::vector<ActiveDof> active_dofs;
        active_dofs.reserve(N0 * d);
        for (std::size_t j = 0; j < N0; ++j) {
            auto basis = group.stabilizer_basis(irrep, mesh.nodes[j]);
            for (auto& vec : basis) {
                active_dofs.push_back({j, std::move(vec)});
            }
        }

        const std::size_t N_act = active_dofs.size();
        if (N_act == 0) continue;

        std::vector<std::vector<Complex>> H_blocks(N0 * N0, std::vector<Complex>(d * d, 0.0));
        std::vector<std::vector<Complex>> G_blocks(N0 * N0, std::vector<Complex>(d * d, 0.0));
        std::vector<std::vector<Complex>> W_blocks;
        std::vector<std::vector<Complex>> V_blocks;
        if (has_resonant_forcing) {
            W_blocks.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
            V_blocks.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
        }

        for (std::size_t i = 0; i < N0; ++i) {
            for (std::size_t j = 0; j < N0; ++j) {
                auto& Hb = H_blocks[i * N0 + j];
                auto& Gb = G_blocks[i * N0 + j];
                for (std::size_t s = 0; s < nG; ++s) {
                    const Complex h_val = H_geom[s][i][j];
                    const Complex g_val = G_geom[s][i][j];
                    const Complex w_val = has_resonant_forcing ? W_geom[s][i][j] : Complex(0.0, 0.0);
                    const Complex v_val = has_resonant_forcing ? V_geom[s][i][j] : Complex(0.0, 0.0);
                    for (std::size_t m = 0; m < d; ++m) {
                        for (std::size_t l = 0; l < d; ++l) {
                            const Complex conj_Dml =
                                std::conj(irrep.at(s, static_cast<int>(m), static_cast<int>(l)));
                            Hb[m * d + l] += conj_Dml * h_val;
                            Gb[m * d + l] += conj_Dml * g_val;
                            if (has_resonant_forcing) {
                                W_blocks[i * N0 + j][m * d + l] += conj_Dml * w_val;
                                V_blocks[i * N0 + j][m * d + l] += conj_Dml * v_val;
                            }
                        }
                    }
                }
                if (i == j) {
                    for (std::size_t m = 0; m < d; ++m) {
                        Hb[m * d + m] -= c_free[i];
                    }
                }
            }
        }

        ComplexMatrix H_red(N_act), G_red(N_act);
        ComplexMatrix W_red, V_red;
        if (has_resonant_forcing) {
            W_red = ComplexMatrix(N_act);
            V_red = ComplexMatrix(N_act);
        }

        for (std::size_t a = 0; a < N_act; ++a) {
            const std::size_t i = active_dofs[a].node_idx;
            const auto& va = active_dofs[a].basis_vec;
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t j = active_dofs[b].node_idx;
                const auto& vb = active_dofs[b].basis_vec;
                const auto& Hb = H_blocks[i * N0 + j];
                const auto& Gb = G_blocks[i * N0 + j];

                Complex h_sum(0.0, 0.0), g_sum(0.0, 0.0), w_sum(0.0, 0.0), v_sum(0.0, 0.0);
                for (std::size_t m = 0; m < d; ++m) {
                    const Complex va_conj = std::conj(va[m]);
                    for (std::size_t l = 0; l < d; ++l) {
                        const Complex weight = va_conj * vb[l];
                        h_sum += weight * Hb[m * d + l];
                        g_sum += weight * Gb[m * d + l];
                        if (has_resonant_forcing) {
                            w_sum += weight * W_blocks[i * N0 + j][m * d + l];
                            v_sum += weight * V_blocks[i * N0 + j][m * d + l];
                        }
                    }
                }
                H_red(a, b) = h_sum;
                G_red(a, b) = g_sum;
                if (has_resonant_forcing) {
                    W_red(a, b) = w_sum;
                    V_red(a, b) = v_sum;
                }
            }
        }

        // Build system matrix A_red (shared across all j = 0..d-1) and LU-factorize ONCE!
        //   Dirichlet (u = bv):         column b is -G_red(:, b)
        //   Neumann   (q = bv):         column b is +H_red(:, b)
        //   Robin     (q + sig*u = bv): column b is +H_red(:, b) + sig * G_red(:, b)
        ComplexMatrix A_red(N_act);
        for (std::size_t b = 0; b < N_act; ++b) {
            const std::size_t node_b = active_dofs[b].node_idx;
            if (bc[node_b] == BCType::Dirichlet) {
                for (std::size_t a = 0; a < N_act; ++a) A_red(a, b) = -G_red(a, b);
            } else if (bc[node_b] == BCType::Neumann) {
                for (std::size_t a = 0; a < N_act; ++a) A_red(a, b) = +H_red(a, b);
            } else {
                const Complex sig = robin_sigma[node_b];
                for (std::size_t a = 0; a < N_act; ++a) {
                    A_red(a, b) = H_red(a, b) + sig * G_red(a, b);
                }
            }
        }
        const LUFactorization lu = LUFactorization::factorize(A_red);

        std::vector<Complex> tmp_at_gx(nG);
        auto project_to_active = [&](const std::vector<std::vector<Complex>>& field,
                                     std::size_t j_idx) {
            std::vector<Complex> out(N_act, Complex(0.0, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t node_b = active_dofs[b].node_idx;
                const auto& vb = active_dofs[b].basis_vec;
                for (std::size_t s = 0; s < nG; ++s) tmp_at_gx[s] = field[s][node_b];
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

            for (std::size_t b = 0; b < N_act; ++b) {
                const Complex val = bv_red[b];
                const std::size_t node_b = active_dofs[b].node_idx;
                if (bc[node_b] == BCType::Dirichlet) {
                    for (std::size_t a = 0; a < N_act; ++a) B_red[a] += -H_red(a, b) * val;
                } else {
                    // Both Neumann (q = bv) and Robin (q = bv - sig*u) add +G_red * bv to RHS!
                    for (std::size_t a = 0; a < N_act; ++a) B_red[a] += +G_red(a, b) * val;
                }
            }

            if (has_resonant_forcing) {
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

            std::vector<std::vector<Complex>> u_lj(N0, std::vector<Complex>(d, 0.0));
            std::vector<std::vector<Complex>> q_lj(N0, std::vector<Complex>(d, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t node_b = active_dofs[b].node_idx;
                const auto& vb = active_dofs[b].basis_vec;
                Complex u_coord, q_coord;
                if (bc[node_b] == BCType::Dirichlet) {
                    u_coord = bv_red[b];
                    q_coord = z_red[b];
                } else if (bc[node_b] == BCType::Neumann) {
                    u_coord = z_red[b];
                    q_coord = bv_red[b];
                } else {
                    u_coord = z_red[b];
                    q_coord = bv_red[b] - robin_sigma[node_b] * z_red[b];
                }
                for (std::size_t l = 0; l < d; ++l) {
                    u_lj[node_b][l] += u_coord * vb[l];
                    q_lj[node_b][l] += q_coord * vb[l];
                }
            }

            for (std::size_t h = 0; h < nG; ++h) {
                for (std::size_t node_b = 0; node_b < N0; ++node_b) {
                    for (std::size_t l = 0; l < d; ++l) {
                        const Complex conj_Djl =
                            std::conj(irrep.at(h, static_cast<int>(j), static_cast<int>(l)));
                        sol.u[h][node_b] += conj_Djl * u_lj[node_b][l];
                        sol.q[h][node_b] += conj_Djl * q_lj[node_b][l];
                    }
                }
            }
        }
    }

    return sol;
}

BoundarySolution find_helmholtz_unknowns(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<double>>& bv,
    Complex k,
    const SymmetryGroup& group,
    const EigenmodeForcingData& forcing,
    const std::vector<double>& robin_sigma,
    int n_gl) {
    std::vector<std::vector<Complex>> bv_c(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        bv_c[g].resize(bv[g].size());
        for (std::size_t j = 0; j < bv[g].size(); ++j) {
            bv_c[g][j] = Complex(bv[g][j], 0.0);
        }
    }
    std::vector<Complex> sig_c(robin_sigma.size());
    for (std::size_t j = 0; j < robin_sigma.size(); ++j) {
        sig_c[j] = Complex(robin_sigma[j], 0.0);
    }

    const ComplexBoundarySolution csol =
        find_helmholtz_unknowns_complex(mesh, bc, bv_c, k, group, forcing, sig_c, n_gl);

    BoundarySolution sol;
    sol.wavenumber = csol.wavenumber;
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

// =============================================================================
// 4. Interior Domain Evaluation (Homogeneous & Exact Eigenmode Forcing)
// =============================================================================

Complex find_helmholtz_domain_complex(const BoundaryMesh& mesh,
                                      const ComplexBoundarySolution& sol,
                                      const Vec2& pt,
                                      const SymmetryGroup& group,
                                      const EigenmodeForcingData& forcing,
                                      int n_gl) {
    const std::size_t Ne = mesh.num_elements();
    const std::size_t nG = group.order();
    const Complex k = normalize_wavenumber(sol.wavenumber);
    const bool has_forcing = !forcing.empty();
    const bool off_resonant = has_forcing && !is_resonant_eigenmode(k, forcing.mu);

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

    // For off-resonant forcing (nabla^2 + mu^2) f = 0, mu^2 != k^2:
    //   u(x) = u_h(x) + f(x)/(k^2 - mu^2), where:
    //     u_h(x) = int_Gamma [(u - f/(k^2-mu^2)) K_H^(k) - (q - dfdn/(k^2-mu^2)) K_G^(k)] dGamma
    //   and f(x) is itself reconstructed from its boundary values via the mu-Helmholtz BIE:
    //     f(x)   = int_Gamma [f K_H^(mu) - dfdn K_G^(mu)] dGamma!
    //   Combining gives exact pure boundary-only interior evaluation without needing f(pt)!
    const Complex inv_denom =
        off_resonant ? (1.0 / (k * k - forcing.mu * forcing.mu)) : Complex(0.0, 0.0);
    const Complex mu_norm = normalize_wavenumber(forcing.mu);

    Complex u_dom(0.0, 0.0);
    for (std::size_t s = 0; s < nG; ++s) {
        const SymmetryOp& op_s = group.ops[s];
        const double orient = op_s.det;

        for (std::size_t e = 0; e < Ne; ++e) {
            const ElementGeometry elem_s = op_s.apply_element(mesh.element_geoms[e]);
            const ElementConnectivity& conn = mesh.elements[e];

            for (LocalNode c : active_local_nodes) {
                const ElementNodeRef ref = get_node_ref(conn, c);
                const std::size_t j = ref.node_index;
                const std::size_t s_node = group.mul[s][ref.group_shift];
                const std::size_t g_data = group.mul[g_map][s_node];

                const Complex H_k = integrate_element_H(mesh.type, c, x0, elem_s, k, orient, n_gl);
                const Complex G_k =
                    integrate_element_G(mesh.type, c, x0, elem_s, k, n_gl, sol.r_scale);

                if (off_resonant) {
                    const Complex uh_val = sol.u[g_data][j] - forcing.f[g_data][j] * inv_denom;
                    const Complex qh_val = sol.q[g_data][j] - forcing.dfdn[g_data][j] * inv_denom;
                    const Complex H_mu =
                        integrate_element_H(mesh.type, c, x0, elem_s, mu_norm, orient, n_gl);
                    const Complex G_mu =
                        integrate_element_G(mesh.type, c, x0, elem_s, mu_norm, n_gl, sol.r_scale);
                    u_dom += H_k * uh_val - G_k * qh_val +
                             inv_denom * (H_mu * forcing.f[g_data][j] -
                                          G_mu * forcing.dfdn[g_data][j]);
                } else {
                    u_dom += H_k * sol.u[g_data][j] - G_k * sol.q[g_data][j];
                    if (has_forcing) {
                        const Complex W_k = integrate_element_W(mesh.type, c, x0, elem_s, k, orient,
                                                                n_gl, sol.r_scale);
                        const Complex V_k =
                            integrate_element_V(mesh.type, c, x0, elem_s, k, n_gl, sol.r_scale);
                        u_dom -= W_k * forcing.f[g_data][j] - V_k * forcing.dfdn[g_data][j];
                    }
                }
            }
        }
    }

    return u_dom;
}

double find_helmholtz_domain(const BoundaryMesh& mesh,
                             const BoundarySolution& sol,
                             const Vec2& pt,
                             const SymmetryGroup& group,
                             const EigenmodeForcingData& forcing,
                             int n_gl) {
    ComplexBoundarySolution csol;
    csol.wavenumber = sol.wavenumber;
    csol.r_scale = sol.r_scale;
    csol.u.resize(sol.u.size());
    csol.q.resize(sol.q.size());
    for (std::size_t g = 0; g < sol.u.size(); ++g) {
        csol.u[g].resize(sol.u[g].size());
        csol.q[g].resize(sol.q[g].size());
        for (std::size_t j = 0; j < sol.u[g].size(); ++j) {
            csol.u[g][j] = Complex(sol.u[g][j], 0.0);
            csol.q[g][j] = Complex(sol.q[g][j], 0.0);
        }
    }
    return find_helmholtz_domain_complex(mesh, csol, pt, group, forcing, n_gl).real();
}

// =============================================================================
// 5. General Arbitrary Inhomogeneous Helmholtz Solver (Symmetry RBF + Symmetry BEM)
// =============================================================================

ComplexHelmholtzSolution solve_helmholtz_general_complex(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    Complex k_in,
    const std::function<Complex(const Vec2&)>& f_func,
    const SymmetryGroup& group,
    const std::vector<Vec2>& interior_pts,
    const std::vector<Complex>& robin_sigma,
    int n_gl) {
    const std::size_t N0 = mesh.num_nodes();
    const std::size_t nG = group.order();
    const Complex k = normalize_wavenumber(k_in);

    // Step 1: Fit the exact meshless Helmholtz particular solution u_p(x) satisfying
    //         (nabla^2 + k^2) u_p approx f using Lobry & Broche symmetry-reduced RBF!
    HelmholtzParticularSolution ps;
    bool use_sym_rbf = false;
    std::vector<Vec2> cell_centers;

    if (nG > 1) {
        if (interior_pts.empty()) {
            const std::vector<Vec2> cell_int = generate_cell_interior_points(mesh, group, 4);
            cell_centers = mesh.nodes;
            cell_centers.insert(cell_centers.end(), cell_int.begin(), cell_int.end());
            use_sym_rbf = true;
        } else {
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
        ps = HelmholtzParticularSolution::fit_symmetric(cell_centers, group, k, f_func);
    } else {
        std::vector<Vec2> centers;
        centers.reserve(nG * N0 + interior_pts.size());
        for (std::size_t g = 0; g < nG; ++g) {
            for (std::size_t j = 0; j < N0; ++j) {
                centers.push_back(group.ops[g].apply(mesh.nodes[j]));
            }
        }
        const std::vector<Vec2> auto_interior =
            interior_pts.empty() ? generate_interior_points(mesh, group, 4) : interior_pts;
        centers.insert(centers.end(), auto_interior.begin(), auto_interior.end());
        ps = HelmholtzParticularSolution::fit(centers, k, f_func);
    }

    // Step 2: Shift prescribed boundary conditions for homogeneous residual u_h = u - u_p:
    //   Dirichlet: u_h = bv - u_p
    //   Neumann:   q_h = bv - q_p
    //   Robin:     q_h + sigma * u_h = bv - (q_p + sigma * u_p)
    const std::vector<Vec2> normals_cell = compute_nodal_outward_normals(mesh, group);
    std::vector<std::vector<Complex>> bv_h(nG, std::vector<Complex>(N0, 0.0));
    std::vector<std::vector<Complex>> up_bnd(nG, std::vector<Complex>(N0, 0.0));
    std::vector<std::vector<Complex>> qp_bnd(nG, std::vector<Complex>(N0, 0.0));

    for (std::size_t g = 0; g < nG; ++g) {
        for (std::size_t j = 0; j < N0; ++j) {
            const Vec2 pt = group.ops[g].apply(mesh.nodes[j]);
            const Vec2 n_out = group.ops[g].apply(normals_cell[j]);
            up_bnd[g][j] = ps.eval_u(pt);
            qp_bnd[g][j] = ps.eval_q(pt, n_out);
            if (bc[j] == BCType::Dirichlet) {
                bv_h[g][j] = bv[g][j] - up_bnd[g][j];
            } else if (bc[j] == BCType::Neumann) {
                bv_h[g][j] = bv[g][j] - qp_bnd[g][j];
            } else {
                bv_h[g][j] = bv[g][j] - (qp_bnd[g][j] + robin_sigma[j] * up_bnd[g][j]);
            }
        }
    }

    // Step 3: Solve exact homogeneous Helmholtz problem (nabla^2 + k^2) u_h = 0 with full
    //         Lobry & Broche symmetry reduction!
    const ComplexBoundarySolution sol_h =
        find_helmholtz_unknowns_complex(mesh, bc, bv_h, k, group, {}, robin_sigma, n_gl);

    // Step 4: Reconstruct total boundary solution u = u_h + u_p, q = q_h + q_p.
    ComplexHelmholtzSolution out;
    out.homogeneous = sol_h;
    out.particular = ps;
    out.total = sol_h;
    for (std::size_t g = 0; g < nG; ++g) {
        for (std::size_t j = 0; j < N0; ++j) {
            out.total.u[g][j] += up_bnd[g][j];
            out.total.q[g][j] += qp_bnd[g][j];
        }
    }
    return out;
}

HelmholtzSolution solve_helmholtz_general(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<double>>& bv,
    Complex k,
    const std::function<double(const Vec2&)>& f_func,
    const SymmetryGroup& group,
    const std::vector<Vec2>& interior_pts,
    const std::vector<double>& robin_sigma,
    int n_gl) {
    std::vector<std::vector<Complex>> bv_c(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        bv_c[g].resize(bv[g].size());
        for (std::size_t j = 0; j < bv[g].size(); ++j) {
            bv_c[g][j] = Complex(bv[g][j], 0.0);
        }
    }
    std::vector<Complex> sig_c(robin_sigma.size());
    for (std::size_t j = 0; j < robin_sigma.size(); ++j) {
        sig_c[j] = Complex(robin_sigma[j], 0.0);
    }
    auto f_c = [&](const Vec2& p) { return Complex(f_func(p), 0.0); };

    HelmholtzSolution out;
    out.complex_rep = solve_helmholtz_general_complex(mesh, bc, bv_c, k, f_c, group, interior_pts,
                                                      sig_c, n_gl);
    out.total.wavenumber = out.complex_rep.total.wavenumber;
    out.total.r_scale = out.complex_rep.total.r_scale;
    out.total.u.resize(bv.size());
    out.total.q.resize(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        out.total.u[g].resize(bv[g].size());
        out.total.q[g].resize(bv[g].size());
        for (std::size_t j = 0; j < bv[g].size(); ++j) {
            out.total.u[g][j] = out.complex_rep.total.u[g][j].real();
            out.total.q[g][j] = out.complex_rep.total.q[g][j].real();
        }
    }
    return out;
}

HelmholtzSolution solve_helmholtz_general(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<double>& bv,
    Complex k,
    const std::function<double(const Vec2&)>& f_func,
    const std::vector<Vec2>& interior_pts,
    const std::vector<double>& robin_sigma,
    int n_gl) {
    return solve_helmholtz_general(mesh, bc, {bv}, k, f_func, SymmetryGroup::None(), interior_pts,
                                   robin_sigma, n_gl);
}

Complex find_helmholtz_general_domain_complex(const BoundaryMesh& mesh,
                                              const ComplexHelmholtzSolution& sol,
                                              const Vec2& pt,
                                              const SymmetryGroup& group,
                                              int n_gl) {
    return find_helmholtz_domain_complex(mesh, sol.homogeneous, pt, group, {}, n_gl) +
           sol.particular.eval_u(pt);
}

double find_helmholtz_general_domain(const BoundaryMesh& mesh,
                                     const HelmholtzSolution& sol,
                                     const Vec2& pt,
                                     const SymmetryGroup& group,
                                     int n_gl) {
    return find_helmholtz_general_domain_complex(mesh, sol.complex_rep, pt, group, n_gl).real();
}

}  // namespace bem
