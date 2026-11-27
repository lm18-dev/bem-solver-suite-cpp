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
// 1. Mesh Builders & Harmonic Forcing Helpers
// =============================================================================

BoundaryMesh build_mesh_linear(const std::vector<Vec2>& pts, const SymmetryGroup& group) {
    BoundaryMesh mesh;
    mesh.type = ElementType::Linear;
    mesh.nodes = pts;
    const std::size_t n_pts = pts.size();

    if (group.order() == 1) {
        if (n_pts < 3) throw std::invalid_argument("build_mesh_linear: need >= 3 nodes.");
        for (std::size_t i = 0; i < n_pts; ++i) {
            const std::size_t next = (i + 1) % n_pts;
            mesh.elements.push_back({{i, 0}, {0, 0}, {next, 0}});
            mesh.element_geoms.push_back(ElementGeometry::make_linear(pts[i], pts[next]));
        }
    } else if (group.is_cyclic_only) {
        if (n_pts < 1) throw std::invalid_argument("build_mesh_linear: cyclic cell needs >= 1 node.");
        for (std::size_t i = 0; i < n_pts; ++i) {
            if (i + 1 < n_pts) {
                mesh.elements.push_back({{i, 0}, {0, 0}, {i + 1, 0}});
                mesh.element_geoms.push_back(ElementGeometry::make_linear(pts[i], pts[i + 1]));
            } else {
                mesh.elements.push_back({{i, 0}, {0, 0}, {0, 1}});
                mesh.element_geoms.push_back(
                    ElementGeometry::make_linear(pts[i], group.ops[1].apply(pts[0])));
            }
        }
    } else {
        if (n_pts < 2) throw std::invalid_argument("build_mesh_linear: open cell needs >= 2 nodes.");
        for (std::size_t i = 0; i + 1 < n_pts; ++i) {
            mesh.elements.push_back({{i, 0}, {0, 0}, {i + 1, 0}});
            mesh.element_geoms.push_back(ElementGeometry::make_linear(pts[i], pts[i + 1]));
        }
    }
    return mesh;
}

BoundaryMesh build_mesh_quadratic(const std::vector<Vec2>& pts, const SymmetryGroup& group) {
    BoundaryMesh mesh;
    mesh.type = ElementType::Quadratic;
    mesh.nodes = pts;
    const std::size_t n_pts = pts.size();

    if (group.order() == 1) {
        if (n_pts < 6 || (n_pts % 2) != 0)
            throw std::invalid_argument("build_mesh_quadratic: closed mesh needs even >= 6 nodes.");
        const std::size_t ne = n_pts / 2;
        for (std::size_t e = 0; e < ne; ++e) {
            const std::size_t i0 = 2 * e, i1 = 2 * e + 1, i2 = (2 * e + 2) % n_pts;
            mesh.elements.push_back({{i0, 0}, {i1, 0}, {i2, 0}});
            mesh.element_geoms.push_back(ElementGeometry::make_quadratic(pts[i0], pts[i1], pts[i2]));
        }
    } else if (group.is_cyclic_only) {
        if (n_pts < 2 || (n_pts % 2) != 0)
            throw std::invalid_argument("build_mesh_quadratic: cyclic cell needs even >= 2 nodes.");
        const std::size_t ne = n_pts / 2;
        for (std::size_t e = 0; e < ne; ++e) {
            const std::size_t i0 = 2 * e, i1 = 2 * e + 1;
            if (e + 1 < ne) {
                mesh.elements.push_back({{i0, 0}, {i1, 0}, {2 * e + 2, 0}});
                mesh.element_geoms.push_back(
                    ElementGeometry::make_quadratic(pts[i0], pts[i1], pts[2 * e + 2]));
            } else {
                mesh.elements.push_back({{i0, 0}, {i1, 0}, {0, 1}});
                mesh.element_geoms.push_back(
                    ElementGeometry::make_quadratic(pts[i0], pts[i1], group.ops[1].apply(pts[0])));
            }
        }
    } else {
        if (n_pts < 3 || (n_pts % 2) == 0)
            throw std::invalid_argument("build_mesh_quadratic: open cell needs odd >= 3 nodes.");
        const std::size_t ne = (n_pts - 1) / 2;
        for (std::size_t e = 0; e < ne; ++e) {
            const std::size_t i0 = 2 * e, i1 = 2 * e + 1, i2 = 2 * e + 2;
            mesh.elements.push_back({{i0, 0}, {i1, 0}, {i2, 0}});
            mesh.element_geoms.push_back(ElementGeometry::make_quadratic(pts[i0], pts[i1], pts[i2]));
        }
    }
    return mesh;
}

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

// =============================================================================
// 2. MPI-Parallel Laplace & Exact Harmonic-Forcing Poisson BEM Solver
// =============================================================================

namespace {

/// Helper: solves ONE irrep subproblem from pre-assembled (N0*N0) d x d node-pair blocks
/// and accumulates its Fourier synthesis into flat buffers `u_local`, `q_local`.
void solve_single_irrep_from_blocks(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const SymmetryGroup& group,
    const Irrep& irrep,
    const HarmonicForcingData& forcing,
    const std::vector<double>& c_free,
    std::vector<std::vector<Complex>>& H_blocks,
    const std::vector<std::vector<Complex>>& G_blocks,
    const std::vector<std::vector<Complex>>& W_blocks,
    const std::vector<std::vector<Complex>>& V_blocks,
    std::vector<Complex>& u_local,
    std::vector<Complex>& q_local) {
    const std::size_t N0 = mesh.num_nodes();
    const std::size_t nG = group.order();
    const std::size_t d = static_cast<std::size_t>(irrep.dim);
    const bool has_forcing = !forcing.empty();

    // Subtract geometric free-term c_i * I_d from the diagonal blocks (i == k).
    for (std::size_t i = 0; i < N0; ++i) {
        for (std::size_t m = 0; m < d; ++m) {
            H_blocks[i * N0 + i][m * d + m] -= c_free[i];
        }
    }

    // Build stabilizer-invariant active DOF basis V
    struct ActiveDof {
        std::size_t node_idx;
        std::vector<Complex> basis_vec;
    };
    std::vector<ActiveDof> active_dofs;
    active_dofs.reserve(N0 * d);
    for (std::size_t k = 0; k < N0; ++k) {
        auto basis = group.stabilizer_basis(irrep, mesh.nodes[k]);
        for (auto& vec : basis) active_dofs.push_back({k, std::move(vec)});
    }
    const std::size_t N_act = active_dofs.size();
    if (N_act == 0) return;

    // Project onto active stabilizer subspace: H_red = V^H * H * V, etc.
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

            Complex hs(0.0, 0.0), gs(0.0, 0.0), ws(0.0, 0.0), vs(0.0, 0.0);
            for (std::size_t m = 0; m < d; ++m) {
                const Complex vac = std::conj(va[m]);
                for (std::size_t l = 0; l < d; ++l) {
                    const Complex w = vac * vb[l];
                    hs += w * Hb[m * d + l];
                    gs += w * Gb[m * d + l];
                    if (has_forcing) {
                        ws += w * W_blocks[i * N0 + k][m * d + l];
                        vs += w * V_blocks[i * N0 + k][m * d + l];
                    }
                }
            }
            H_red(a, b) = hs;
            G_red(a, b) = gs;
            if (has_forcing) {
                W_red(a, b) = ws;
                V_red(a, b) = vs;
            }
        }
    }

    // Assemble system matrix A_red (shared across j = 0..d-1) and LU-factorize ONCE!
    ComplexMatrix A_red(N_act);
    for (std::size_t b = 0; b < N_act; ++b) {
        if (bc[active_dofs[b].node_idx] == BCType::Dirichlet) {
            for (std::size_t a = 0; a < N_act; ++a) A_red(a, b) = -G_red(a, b);
        } else {
            for (std::size_t a = 0; a < N_act; ++a) A_red(a, b) = +H_red(a, b);
        }
    }
    const LUFactorization lu = LUFactorization::factorize(A_red);

    std::vector<Complex> tmp_at_gx(nG);
    auto project_to_active = [&](const std::vector<std::vector<Complex>>& field, std::size_t j_idx) {
        std::vector<Complex> out(N_act, Complex(0.0, 0.0));
        for (std::size_t b = 0; b < N_act; ++b) {
            const std::size_t k = active_dofs[b].node_idx;
            const auto& vb = active_dofs[b].basis_vec;
            for (std::size_t s = 0; s < nG; ++s) tmp_at_gx[s] = field[s][k];
            Complex coord(0.0, 0.0);
            for (std::size_t l = 0; l < d; ++l) {
                coord += std::conj(vb[l]) *
                         group.project_component(irrep, static_cast<int>(l),
                                                 static_cast<int>(j_idx), tmp_at_gx);
            }
            out[b] = coord;
        }
        return out;
    };

    for (std::size_t j = 0; j < d; ++j) {
        const std::vector<Complex> bv_red = project_to_active(bv, j);
        std::vector<Complex> B_red(N_act, Complex(0.0, 0.0));

        for (std::size_t b = 0; b < N_act; ++b) {
            if (bc[active_dofs[b].node_idx] == BCType::Dirichlet) {
                for (std::size_t a = 0; a < N_act; ++a) B_red[a] += -H_red(a, b) * bv_red[b];
            } else {
                for (std::size_t a = 0; a < N_act; ++a) B_red[a] += +G_red(a, b) * bv_red[b];
            }
        }
        if (has_forcing) {
            const std::vector<Complex> f_red = project_to_active(forcing.f, j);
            const std::vector<Complex> dfdn_red = project_to_active(forcing.dfdn, j);
            for (std::size_t b = 0; b < N_act; ++b) {
                for (std::size_t a = 0; a < N_act; ++a) {
                    B_red[a] += W_red(a, b) * f_red[b] - V_red(a, b) * dfdn_red[b];
                }
            }
        }

        const std::vector<Complex> z_red = lu.solve(B_red);

        std::vector<std::vector<Complex>> u_lj(N0, std::vector<Complex>(d, 0.0));
        std::vector<std::vector<Complex>> q_lj(N0, std::vector<Complex>(d, 0.0));
        for (std::size_t b = 0; b < N_act; ++b) {
            const std::size_t k = active_dofs[b].node_idx;
            const auto& vb = active_dofs[b].basis_vec;
            const Complex uc = (bc[k] == BCType::Dirichlet) ? bv_red[b] : z_red[b];
            const Complex qc = (bc[k] == BCType::Dirichlet) ? z_red[b] : bv_red[b];
            for (std::size_t l = 0; l < d; ++l) {
                u_lj[k][l] += uc * vb[l];
                q_lj[k][l] += qc * vb[l];
            }
        }

        // Accumulate partial Fourier synthesis into rank-local flat buffers
        for (std::size_t h = 0; h < nG; ++h) {
            for (std::size_t k = 0; k < N0; ++k) {
                for (std::size_t l = 0; l < d; ++l) {
                    const Complex conj_Djl =
                        std::conj(irrep.at(h, static_cast<int>(j), static_cast<int>(l)));
                    u_local[h * N0 + k] += conj_Djl * u_lj[k][l];
                    q_local[h * N0 + k] += conj_Djl * q_lj[k][l];
                }
            }
        }
    }
}

}  // namespace

ComplexBoundarySolution find_BEM_unknowns_complex_mpi(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const SymmetryGroup& group,
    const HarmonicForcingData& forcing,
    MPI_Comm comm,
    MpiAssemblyMode mode,
    int n_gl) {
    int rank = 0, comm_size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &comm_size);

    const std::size_t N0 = mesh.num_nodes();
    const std::size_t Ne = mesh.num_elements();
    const std::size_t nG = group.order();
    const bool has_forcing = !forcing.empty();

    if (bc.size() != N0 || bv.size() != nG) {
        throw std::invalid_argument("find_BEM_unknowns_complex_mpi: invalid bc/bv dimensions.");
    }

    // Automatic logarithmic-capacity scaling R_0 = 2 * diam(Omega)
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
    const double r_scale = std::max(1.0, 2.0 * std::hypot(max_x - min_x, max_y - min_y));

    const std::vector<int> irrep_owner = assign_irreps_to_ranks(group, comm_size);
    const std::size_t flat_sol_len = nG * N0;
    std::vector<Complex> u_local(flat_sol_len, Complex(0.0, 0.0));
    std::vector<Complex> q_local(flat_sol_len, Complex(0.0, 0.0));

    if (mode == MpiAssemblyMode::SharedGeometry) {
        // =====================================================================
        // MODE A: SharedGeometry — All P ranks split (g, e) element packs, then
        //         solve their load-balanced irreps in parallel!
        // =====================================================================
        const std::size_t tensor_len = nG * N0 * N0;
        std::vector<double> H_loc(tensor_len, 0.0), G_loc(tensor_len, 0.0);
        std::vector<double> W_loc, V_loc;
        if (has_forcing) {
            W_loc.assign(tensor_len, 0.0);
            V_loc.assign(tensor_len, 0.0);
        }

        const int active_slots[3] = {0, (mesh.type == ElementType::Quadratic) ? 1 : -1, 2};
        const std::size_t total_tasks = nG * Ne;

        for (std::size_t task = static_cast<std::size_t>(rank);
             task < total_tasks;
             task += static_cast<std::size_t>(comm_size)) {
            const std::size_t g = task / Ne;
            const std::size_t e = task % Ne;
            const SymmetryOp& op = group.ops[g];
            const ElementGeometry elem_t = op.apply_element(mesh.element_geoms[e]);
            const ElementConnectivity& conn = mesh.elements[e];
            const ElementNodeRef refs[3] = {conn.start, conn.mid, conn.end};

            for (std::size_t i = 0; i < N0; ++i) {
                // NEW SINGLE-PASS KERNEL CALL: computes all local nodes & all kernels at once!
                const ElementKernelPack pack = integrate_element_pack(
                    mesh.type, mesh.nodes[i], elem_t, op.det, has_forcing, n_gl, r_scale);

                for (int loc : active_slots) {
                    if (loc < 0) continue;
                    const std::size_t k = refs[loc].node_index;
                    const std::size_t s_eff = group.mul[g][refs[loc].group_shift];
                    const std::size_t idx = (s_eff * N0 + i) * N0 + k;
                    H_loc[idx] += pack.H[loc];
                    G_loc[idx] += pack.G[loc];
                    if (has_forcing) {
                        W_loc[idx] += pack.W[loc];
                        V_loc[idx] += pack.V[loc];
                    }
                }
            }
        }

        // Merge geometric influence tensors across all MPI ranks
        std::vector<double> H_geom(tensor_len, 0.0), G_geom(tensor_len, 0.0);
        std::vector<double> W_geom, V_geom;
        MPI_Allreduce(H_loc.data(), H_geom.data(), static_cast<int>(tensor_len),
                      MPI_DOUBLE, MPI_SUM, comm);
        MPI_Allreduce(G_loc.data(), G_geom.data(), static_cast<int>(tensor_len),
                      MPI_DOUBLE, MPI_SUM, comm);
        if (has_forcing) {
            W_geom.assign(tensor_len, 0.0);
            V_geom.assign(tensor_len, 0.0);
            MPI_Allreduce(W_loc.data(), W_geom.data(), static_cast<int>(tensor_len),
                          MPI_DOUBLE, MPI_SUM, comm);
            MPI_Allreduce(V_loc.data(), V_geom.data(), static_cast<int>(tensor_len),
                          MPI_DOUBLE, MPI_SUM, comm);
        }

        // Exact free-term c_free[i] = sum_{s, k} H_geom[s, i, k]
        std::vector<double> c_free(N0, 0.0);
        for (std::size_t i = 0; i < N0; ++i) {
            double s_h = 0.0;
            for (std::size_t s = 0; s < nG; ++s) {
                for (std::size_t k = 0; k < N0; ++k) s_h += H_geom[(s * N0 + i) * N0 + k];
            }
            c_free[i] = s_h;
        }

        // Each rank builds & solves ONLY its assigned irreps!
        for (std::size_t nu = 0; nu < group.irreps.size(); ++nu) {
            if (irrep_owner[nu] != rank) continue;

            const Irrep& irrep = group.irreps[nu];
            const std::size_t d = static_cast<std::size_t>(irrep.dim);
            std::vector<std::vector<Complex>> H_blk(N0 * N0, std::vector<Complex>(d * d, 0.0));
            std::vector<std::vector<Complex>> G_blk(N0 * N0, std::vector<Complex>(d * d, 0.0));
            std::vector<std::vector<Complex>> W_blk, V_blk;
            if (has_forcing) {
                W_blk.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
                V_blk.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
            }

            for (std::size_t i = 0; i < N0; ++i) {
                for (std::size_t k = 0; k < N0; ++k) {
                    for (std::size_t s = 0; s < nG; ++s) {
                        const std::size_t idx = (s * N0 + i) * N0 + k;
                        const double hv = H_geom[idx], gv = G_geom[idx];
                        const double wv = has_forcing ? W_geom[idx] : 0.0;
                        const double vv = has_forcing ? V_geom[idx] : 0.0;
                        for (std::size_t m = 0; m < d; ++m) {
                            for (std::size_t l = 0; l < d; ++l) {
                                const Complex w =
                                    std::conj(irrep.at(s, static_cast<int>(m), static_cast<int>(l)));
                                H_blk[i * N0 + k][m * d + l] += w * hv;
                                G_blk[i * N0 + k][m * d + l] += w * gv;
                                if (has_forcing) {
                                    W_blk[i * N0 + k][m * d + l] += w * wv;
                                    V_blk[i * N0 + k][m * d + l] += w * vv;
                                }
                            }
                        }
                    }
                }
            }

            solve_single_irrep_from_blocks(mesh, bc, bv, group, irrep, forcing, c_free,
                                           H_blk, G_blk, W_blk, V_blk, u_local, q_local);
        }
    } else {
        // =====================================================================
        // MODE B: IrrepDirect — ZERO O(n_G * N_0^2) matrix communication!
        //         Each rank calls `integrate_irrep_element_pack` directly for
        //         ONLY its assigned irreps; rank owning A1 broadcasts c_free[N0].
        // =====================================================================
        struct LocalIrrepBlocks {
            std::size_t nu;
            std::vector<std::vector<Complex>> H, G, W, V;
        };
        std::vector<LocalIrrepBlocks> owned_blocks;
        std::vector<double> c_free(N0, 0.0);

        const int active_slots[3] = {0, (mesh.type == ElementType::Quadratic) ? 1 : -1, 2};

        for (std::size_t nu = 0; nu < group.irreps.size(); ++nu) {
            if (irrep_owner[nu] != rank) continue;

            const Irrep& irrep = group.irreps[nu];
            const std::size_t d = static_cast<std::size_t>(irrep.dim);
            LocalIrrepBlocks blk;
            blk.nu = nu;
            blk.H.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
            blk.G.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
            if (has_forcing) {
                blk.W.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
                blk.V.assign(N0 * N0, std::vector<Complex>(d * d, 0.0));
            }

            for (std::size_t e = 0; e < Ne; ++e) {
                const ElementConnectivity& conn = mesh.elements[e];
                const std::size_t node_ids[3] = {
                    conn.start.node_index, conn.mid.node_index, conn.end.node_index};

                for (std::size_t i = 0; i < N0; ++i) {
                    // NEW IRREP-DIRECT KERNEL CALL (Lobry & Broche Eq. 9):
                    const IrrepElementKernelPack ipack = integrate_irrep_element_pack(
                        mesh.type, mesh.nodes[i], mesh.element_geoms[e], conn,
                        group, irrep, has_forcing, n_gl, r_scale);

                    for (int loc : active_slots) {
                        if (loc < 0) continue;
                        const std::size_t k = node_ids[loc];
                        for (std::size_t ml = 0; ml < d * d; ++ml) {
                            blk.H[i * N0 + k][ml] += ipack.H[loc][ml];
                            blk.G[i * N0 + k][ml] += ipack.G[loc][ml];
                            if (has_forcing) {
                                blk.W[i * N0 + k][ml] += ipack.W[loc][ml];
                                blk.V[i * N0 + k][ml] += ipack.V[loc][ml];
                            }
                        }
                    }
                }
            }

            // Trivial irrep (nu == 0, D == 1) automatically provides exact c_free[i]!
            if (nu == 0) {
                for (std::size_t i = 0; i < N0; ++i) {
                    double s_h = 0.0;
                    for (std::size_t k = 0; k < N0; ++k) s_h += blk.H[i * N0 + k][0].real();
                    c_free[i] = s_h;
                }
            }

            owned_blocks.push_back(std::move(blk));
        }

        // Broadcast ONLY N0 doubles (c_free) from the rank owning trivial irrep A1!
        MPI_Bcast(c_free.data(), static_cast<int>(N0), MPI_DOUBLE, irrep_owner[0], comm);

        for (auto& blk : owned_blocks) {
            solve_single_irrep_from_blocks(mesh, bc, bv, group, group.irreps[blk.nu], forcing,
                                           c_free, blk.H, blk.G, blk.W, blk.V, u_local, q_local);
        }
    }

    // Final global Fourier synthesis reduction across all MPI ranks (tiny: 2*n_G*N_0 complex values!)
    std::vector<Complex> u_global(flat_sol_len, Complex(0.0, 0.0));
    std::vector<Complex> q_global(flat_sol_len, Complex(0.0, 0.0));
    MPI_Allreduce(u_local.data(), u_global.data(), static_cast<int>(2 * flat_sol_len),
                  MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(q_local.data(), q_global.data(), static_cast<int>(2 * flat_sol_len),
                  MPI_DOUBLE, MPI_SUM, comm);

    ComplexBoundarySolution sol;
    sol.r_scale = r_scale;
    sol.u.assign(nG, std::vector<Complex>(N0));
    sol.q.assign(nG, std::vector<Complex>(N0));
    for (std::size_t h = 0; h < nG; ++h) {
        for (std::size_t k = 0; k < N0; ++k) {
            sol.u[h][k] = u_global[h * N0 + k];
            sol.q[h][k] = q_global[h * N0 + k];
        }
    }
    return sol;
}

BoundarySolution find_BEM_unknowns_mpi(const BoundaryMesh& mesh,
                                       const std::vector<BCType>& bc,
                                       const std::vector<std::vector<double>>& bv,
                                       const SymmetryGroup& group,
                                       const HarmonicForcingData& forcing,
                                       MPI_Comm comm,
                                       MpiAssemblyMode mode,
                                       int n_gl) {
    std::vector<std::vector<Complex>> bv_c(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        bv_c[g].resize(bv[g].size());
        for (std::size_t k = 0; k < bv[g].size(); ++k) bv_c[g][k] = Complex(bv[g][k], 0.0);
    }
    const ComplexBoundarySolution csol =
        find_BEM_unknowns_complex_mpi(mesh, bc, bv_c, group, forcing, comm, mode, n_gl);

    BoundarySolution sol;
    sol.r_scale = csol.r_scale;
    sol.u.resize(csol.u.size());
    sol.q.resize(csol.q.size());
    for (std::size_t g = 0; g < csol.u.size(); ++g) {
        sol.u[g].resize(csol.u[g].size());
        sol.q[g].resize(csol.q[g].size());
        for (std::size_t k = 0; k < csol.u[g].size(); ++k) {
            sol.u[g][k] = csol.u[g][k].real();
            sol.q[g][k] = csol.q[g][k].real();
        }
    }
    return sol;
}

// =============================================================================
// 3. Single-Pass & MPI-Batch Interior Domain Evaluation
// =============================================================================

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
    const int active_slots[3] = {0, (mesh.type == ElementType::Quadratic) ? 1 : -1, 2};

    Complex u_dom(0.0, 0.0);
    for (std::size_t s = 0; s < nG; ++s) {
        const SymmetryOp& op_s = group.ops[s];
        for (std::size_t e = 0; e < Ne; ++e) {
            const ElementGeometry elem_s = op_s.apply_element(mesh.element_geoms[e]);
            const ElementConnectivity& conn = mesh.elements[e];
            const ElementNodeRef refs[3] = {conn.start, conn.mid, conn.end};

            // Single-pass kernel call per element (replaces 4-12 separate scalar calls!)
            const ElementKernelPack pack = integrate_element_pack(
                mesh.type, x0, elem_s, op_s.det, has_forcing, n_gl, sol.r_scale);

            for (int loc : active_slots) {
                if (loc < 0) continue;
                const std::size_t k = refs[loc].node_index;
                const std::size_t g_data = group.mul[g_map][group.mul[s][refs[loc].group_shift]];
                u_dom += pack.H[loc] * sol.u[g_data][k] - pack.G[loc] * sol.q[g_data][k];
                if (has_forcing) {
                    u_dom -= pack.W[loc] * forcing.f[g_data][k] -
                             pack.V[loc] * forcing.dfdn[g_data][k];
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

std::vector<Complex> find_BEM_domain_batch_mpi(const BoundaryMesh& mesh,
                                               const ComplexBoundarySolution& sol,
                                               const std::vector<Vec2>& points,
                                               const SymmetryGroup& group,
                                               const HarmonicForcingData& forcing,
                                               MPI_Comm comm,
                                               int n_gl) {
    int rank = 0, comm_size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &comm_size);

    const std::size_t Q = points.size();
    std::vector<Complex> local_vals(Q, Complex(0.0, 0.0));
    for (std::size_t q = static_cast<std::size_t>(rank);
         q < Q;
         q += static_cast<std::size_t>(comm_size)) {
        local_vals[q] = find_BEM_domain_complex(mesh, sol, points[q], group, forcing, n_gl);
    }

    std::vector<Complex> global_vals(Q, Complex(0.0, 0.0));
    if (Q > 0) {
        MPI_Allreduce(local_vals.data(), global_vals.data(), static_cast<int>(2 * Q),
                      MPI_DOUBLE, MPI_SUM, comm);
    }
    return global_vals;
}

// =============================================================================
// 4. MPI-Parallel General Non-Harmonic Poisson Solver (Symmetric RBF + Symmetric BEM)
// =============================================================================

ComplexPoissonSolution solve_poisson_general_complex_mpi(
    const BoundaryMesh& mesh,
    const std::vector<BCType>& bc,
    const std::vector<std::vector<Complex>>& bv,
    const std::function<Complex(const Vec2&)>& f_func,
    const SymmetryGroup& group,
    const std::vector<Vec2>& interior_pts,
    MPI_Comm comm,
    MpiAssemblyMode mode,
    int n_gl) {
    const std::size_t N0 = mesh.num_nodes();
    const std::size_t nG = group.order();

    // Stage 1: MPI-parallel symmetry-reduced RBF particular solution fit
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
            bool g_invariant = true;
            for (const Vec2& p : interior_pts) {
                for (std::size_t g = 1; g < nG; ++g) {
                    const Vec2 gp = group.ops[g].apply(p);
                    bool found = false;
                    for (const Vec2& q : interior_pts) {
                        if ((gp - q).norm2() < 1e-14) { found = true; break; }
                    }
                    if (!found) { g_invariant = false; break; }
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
        ps = ParticularSolution::fit_symmetric_mpi(cell_centers, group, f_func, comm);
    } else {
        std::vector<Vec2> centers;
        for (std::size_t g = 0; g < nG; ++g) {
            for (std::size_t k = 0; k < N0; ++k) centers.push_back(group.ops[g].apply(mesh.nodes[k]));
        }
        const std::vector<Vec2> auto_int =
            interior_pts.empty() ? generate_interior_points(mesh, group, 4) : interior_pts;
        centers.insert(centers.end(), auto_int.begin(), auto_int.end());
        ps = ParticularSolution::fit(centers, f_func);
    }

    // Shift boundary conditions for homogeneous Laplace problem u_h = u - u_p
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
            bv_h[g][k] = (bc[k] == BCType::Dirichlet) ? (bv[g][k] - up_bnd[g][k])
                                                      : (bv[g][k] - qp_bnd[g][k]);
        }
    }

    // Stage 2: MPI-parallel symmetry-reduced homogeneous Laplace BEM solve
    const ComplexBoundarySolution sol_h =
        find_BEM_unknowns_complex_mpi(mesh, bc, bv_h, group, {}, comm, mode, n_gl);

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

PoissonSolution solve_poisson_general_mpi(const BoundaryMesh& mesh,
                                          const std::vector<BCType>& bc,
                                          const std::vector<std::vector<double>>& bv,
                                          const std::function<double(const Vec2&)>& f_func,
                                          const SymmetryGroup& group,
                                          const std::vector<Vec2>& interior_pts,
                                          MPI_Comm comm,
                                          MpiAssemblyMode mode,
                                          int n_gl) {
    std::vector<std::vector<Complex>> bv_c(bv.size());
    for (std::size_t g = 0; g < bv.size(); ++g) {
        bv_c[g].resize(bv[g].size());
        for (std::size_t k = 0; k < bv[g].size(); ++k) bv_c[g][k] = Complex(bv[g][k], 0.0);
    }
    auto f_c = [&](const Vec2& p) { return Complex(f_func(p), 0.0); };

    PoissonSolution out;
    out.complex_rep = solve_poisson_general_complex_mpi(
        mesh, bc, bv_c, f_c, group, interior_pts, comm, mode, n_gl);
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

Complex find_poisson_domain_complex(const BoundaryMesh& mesh,
                                    const ComplexPoissonSolution& sol,
                                    const Vec2& pt,
                                    const SymmetryGroup& group,
                                    int n_gl) {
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

std::vector<Complex> find_poisson_domain_batch_mpi(const BoundaryMesh& mesh,
                                                   const ComplexPoissonSolution& sol,
                                                   const std::vector<Vec2>& points,
                                                   const SymmetryGroup& group,
                                                   MPI_Comm comm,
                                                   int n_gl) {
    std::vector<Complex> vals =
        find_BEM_domain_batch_mpi(mesh, sol.homogeneous, points, group, {}, comm, n_gl);
    for (std::size_t q = 0; q < points.size(); ++q) {
        vals[q] += sol.particular.eval_u(points[q]);
    }
    return vals;
}

}  // namespace bem
