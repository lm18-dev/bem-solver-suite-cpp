#include "bem/forcing.hpp"
#include "bem/geometry.hpp"
#include "bem/linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace bem {

namespace {

double rbf_psi_quartic(double r2) {
    if (r2 < 1e-28) return 0.0;
    return 0.5 * r2 * r2 * std::log(r2);
}

double rbf_psi_quadratic(double r2) {
    if (r2 < 1e-28) return 0.0;
    return 0.5 * r2 * std::log(r2);
}

double eval_poly_monomial(const Vec2& x, std::size_t k) {
    switch (k) {
        case 0: return 1.0;
        case 1: return x.x;
        case 2: return x.y;
        case 3: return x.x * x.x;
        case 4: return x.x * x.y;
        case 5: return x.y * x.y;
        default: return 0.0;
    }
}

std::vector<Vec2> deduplicate_points(const std::vector<Vec2>& in) {
    std::vector<Vec2> pts;
    pts.reserve(in.size());
    for (const Vec2& p : in) {
        bool dup = false;
        for (const Vec2& q : pts) {
            if ((p - q).norm2() < 1e-18) {
                dup = true;
                break;
            }
        }
        if (!dup) pts.push_back(p);
    }
    return pts;
}

}  // namespace

std::vector<int> assign_irreps_to_ranks(const SymmetryGroup& group, int comm_size) {
    const std::size_t K = group.irreps.size();
    std::vector<int> owner(K, 0);
    if (comm_size <= 1) {
        return owner;
    }

    // Sort irreps in descending order of dense LU cost (~ d_nu^3), so 2D irreps (d=2, cost=8)
    // are placed onto distinct ranks first, followed by 1D irreps (d=1, cost=1).
    std::vector<std::size_t> order(K);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return group.irreps[a].dim > group.irreps[b].dim;
    });

    std::vector<double> rank_load(static_cast<std::size_t>(comm_size), 0.0);
    for (std::size_t nu : order) {
        const auto min_it = std::min_element(rank_load.begin(), rank_load.end());
        const int best_rank = static_cast<int>(std::distance(rank_load.begin(), min_it));
        owner[nu] = best_rank;
        const double d = static_cast<double>(group.irreps[nu].dim);
        rank_load[static_cast<std::size_t>(best_rank)] += d * d * d;
    }
    return owner;
}

ParticularSolution ParticularSolution::fit(const std::vector<Vec2>& centers_in,
                                           const std::function<Complex(const Vec2&)>& f_func) {
    std::vector<Vec2> pts = deduplicate_points(centers_in);
    const std::size_t M = pts.size();
    if (M < 3) {
        throw std::invalid_argument("ParticularSolution::fit: need at least 3 distinct points.");
    }

    ParticularSolution ps;
    ps.centers = std::move(pts);
    ps.quartic_tps = (M >= 10);
    const std::size_t P = ps.quartic_tps ? 6 : 3;
    const std::size_t N = M + P;

    ComplexMatrix A(N);
    std::vector<Complex> rhs(N, Complex(0.0, 0.0));

    for (std::size_t i = 0; i < M; ++i) {
        rhs[i] = f_func(ps.centers[i]);
        for (std::size_t j = 0; j < M; ++j) {
            const double r2 = (ps.centers[i] - ps.centers[j]).norm2();
            A(i, j) = Complex(ps.quartic_tps ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2), 0.0);
        }
        for (std::size_t k = 0; k < P; ++k) {
            const double pk = eval_poly_monomial(ps.centers[i], k);
            A(i, M + k) = Complex(pk, 0.0);
            A(M + k, i) = Complex(pk, 0.0);
        }
    }

    const std::vector<Complex> sol = LUFactorization::factorize(A).solve(rhs);
    ps.weights.assign(sol.begin(), sol.begin() + static_cast<std::ptrdiff_t>(M));
    ps.poly_coeff.assign(sol.begin() + static_cast<std::ptrdiff_t>(M), sol.end());
    return ps;
}

ParticularSolution ParticularSolution::fit_symmetric_mpi(
    const std::vector<Vec2>& cell_centers_in,
    const SymmetryGroup& group,
    const std::function<Complex(const Vec2&)>& f_func,
    MPI_Comm comm) {
    if (group.order() == 1) {
        return fit(cell_centers_in, f_func);
    }

    int rank = 0, comm_size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &comm_size);

    // Step 1: Orbit-deduplicate fundamental-cell centers and compute stabilizer orders |S_k|.
    std::vector<Vec2> cell_pts;
    cell_pts.reserve(cell_centers_in.size());
    for (const Vec2& p : cell_centers_in) {
        bool same_orbit = false;
        for (const Vec2& q : cell_pts) {
            for (const SymmetryOp& op : group.ops) {
                if ((op.apply(p) - q).norm2() < 1e-16) {
                    same_orbit = true;
                    break;
                }
            }
            if (same_orbit) break;
        }
        if (!same_orbit) cell_pts.push_back(p);
    }

    const std::size_t M0 = cell_pts.size();
    const std::size_t nG = group.order();

    std::vector<std::size_t> stab_order(M0, 1);
    std::size_t M_total = 0;
    for (std::size_t k = 0; k < M0; ++k) {
        std::size_t cnt = 0;
        for (std::size_t s = 0; s < nG; ++s) {
            if ((group.ops[s].apply(cell_pts[k]) - cell_pts[k]).norm() <= 1e-10) ++cnt;
        }
        stab_order[k] = std::max<std::size_t>(1, cnt);
        M_total += nG / stab_order[k];
    }

    const bool use_quartic = (M_total >= 10);
    const std::size_t P = use_quartic ? 6 : 3;

    // Step 2: Evaluate forcing & monomials on orbits, plus lightweight geometric RBF distances.
    std::vector<std::vector<Complex>> f_grid(nG, std::vector<Complex>(M0));
    std::vector<std::vector<std::vector<Complex>>> poly_grid(
        P, std::vector<std::vector<Complex>>(nG, std::vector<Complex>(M0)));
    for (std::size_t g = 0; g < nG; ++g) {
        for (std::size_t k = 0; k < M0; ++k) {
            const Vec2 pt = group.ops[g].apply(cell_pts[k]);
            f_grid[g][k] = f_func(pt);
            for (std::size_t r = 0; r < P; ++r) {
                poly_grid[r][g][k] = Complex(eval_poly_monomial(pt, r), 0.0);
            }
        }
    }

    std::vector<std::vector<std::vector<double>>> Psi_geom(
        nG, std::vector<std::vector<double>>(M0, std::vector<double>(M0, 0.0)));
    for (std::size_t s = 0; s < nG; ++s) {
        for (std::size_t i = 0; i < M0; ++i) {
            for (std::size_t k = 0; k < M0; ++k) {
                const double r2 = (cell_pts[i] - group.ops[s].apply(cell_pts[k])).norm2();
                const double val = use_quartic ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2);
                Psi_geom[s][i][k] = val / static_cast<double>(stab_order[i] * stab_order[k]);
            }
        }
    }

    // Step 3: MPI-parallel irrep-by-irrep RBF saddle-point solve!
    //   Each rank solves ONLY its assigned irreps (owner[nu] == rank) and accumulates
    //   into flat contiguous buffers (alpha_local, pval_local) for MPI_Allreduce.
    const std::vector<int> irrep_owner = assign_irreps_to_ranks(group, comm_size);
    const std::size_t flat_len = nG * M0;
    std::vector<Complex> alpha_local(flat_len, Complex(0.0, 0.0));
    std::vector<Complex> pval_local(flat_len, Complex(0.0, 0.0));

    for (std::size_t nu = 0; nu < group.irreps.size(); ++nu) {
        if (irrep_owner[nu] != rank) {
            continue;  // Owned and solved by another MPI rank!
        }

        const Irrep& irrep = group.irreps[nu];
        const std::size_t d = static_cast<std::size_t>(irrep.dim);

        struct ActiveDof {
            std::size_t center_idx;
            std::vector<Complex> basis_vec;
        };
        std::vector<ActiveDof> active_dofs;
        active_dofs.reserve(M0 * d);
        for (std::size_t k = 0; k < M0; ++k) {
            auto basis = group.stabilizer_basis(irrep, cell_pts[k]);
            for (auto& vec : basis) active_dofs.push_back({k, std::move(vec)});
        }
        const std::size_t N_act = active_dofs.size();
        if (N_act == 0) continue;

        std::vector<Complex> tmp_at_gx(nG);
        auto project_field = [&](const std::vector<std::vector<Complex>>& grid, std::size_t j_idx) {
            std::vector<Complex> out(N_act, Complex(0.0, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].center_idx;
                const auto& vb = active_dofs[b].basis_vec;
                for (std::size_t s = 0; s < nG; ++s) tmp_at_gx[s] = grid[s][k];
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

        // Orthonormal polynomial basis Q_poly in irrep nu via Modified Gram-Schmidt
        std::vector<std::vector<Complex>> Q_poly;
        for (std::size_t r = 0; r < P; ++r) {
            for (std::size_t j_scan = 0; j_scan < d; ++j_scan) {
                std::vector<Complex> v = project_field(poly_grid[r], j_scan);
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& q : Q_poly) {
                        Complex dot(0.0, 0.0);
                        for (std::size_t a = 0; a < N_act; ++a) dot += std::conj(q[a]) * v[a];
                        for (std::size_t a = 0; a < N_act; ++a) v[a] -= dot * q[a];
                    }
                }
                double norm2 = 0.0;
                for (std::size_t a = 0; a < N_act; ++a) norm2 += std::norm(v[a]);
                if (norm2 > 1e-18) {
                    const double inv_n = 1.0 / std::sqrt(norm2);
                    for (std::size_t a = 0; a < N_act; ++a) v[a] *= inv_n;
                    Q_poly.push_back(std::move(v));
                }
            }
        }
        const std::size_t R_nu = Q_poly.size();

        // Assemble Hermitian Fourier-transformed RBF saddle-point matrix K_sys
        std::vector<std::vector<Complex>> Psi_blocks(M0 * M0, std::vector<Complex>(d * d, 0.0));
        for (std::size_t i = 0; i < M0; ++i) {
            for (std::size_t k = 0; k < M0; ++k) {
                auto& Pb = Psi_blocks[i * M0 + k];
                for (std::size_t s = 0; s < nG; ++s) {
                    const double val = Psi_geom[s][i][k];
                    for (std::size_t m = 0; m < d; ++m) {
                        for (std::size_t l = 0; l < d; ++l) {
                            Pb[m * d + l] +=
                                std::conj(irrep.at(s, static_cast<int>(m), static_cast<int>(l))) * val;
                        }
                    }
                }
            }
        }

        const std::size_t N_sys = N_act + R_nu;
        ComplexMatrix K_sys(N_sys);
        for (std::size_t a = 0; a < N_act; ++a) {
            const std::size_t i = active_dofs[a].center_idx;
            const auto& va = active_dofs[a].basis_vec;
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].center_idx;
                const auto& vb = active_dofs[b].basis_vec;
                const auto& Pb = Psi_blocks[i * M0 + k];
                Complex sum(0.0, 0.0);
                for (std::size_t m = 0; m < d; ++m) {
                    const Complex va_c = std::conj(va[m]);
                    for (std::size_t l = 0; l < d; ++l) sum += (va_c * vb[l]) * Pb[m * d + l];
                }
                K_sys(a, b) = sum;
            }
        }
        for (std::size_t a = 0; a < N_act; ++a) {
            const double w_stab = 1.0 / static_cast<double>(stab_order[active_dofs[a].center_idx]);
            for (std::size_t r = 0; r < R_nu; ++r) {
                K_sys(a, N_act + r) = w_stab * Q_poly[r][a];
                K_sys(N_act + r, a) = w_stab * std::conj(Q_poly[r][a]);
            }
        }

        const LUFactorization lu = LUFactorization::factorize(K_sys);

        for (std::size_t j = 0; j < d; ++j) {
            const std::vector<Complex> f_red = project_field(f_grid, j);
            std::vector<Complex> rhs(N_sys, Complex(0.0, 0.0));
            for (std::size_t a = 0; a < N_act; ++a) {
                rhs[a] = f_red[a] / static_cast<double>(stab_order[active_dofs[a].center_idx]);
            }
            const std::vector<Complex> sol = lu.solve(rhs);

            std::vector<Complex> p_red(N_act, Complex(0.0, 0.0));
            for (std::size_t r = 0; r < R_nu; ++r) {
                for (std::size_t a = 0; a < N_act; ++a) p_red[a] += Q_poly[r][a] * sol[N_act + r];
            }

            std::vector<std::vector<Complex>> alpha_lj(M0, std::vector<Complex>(d, 0.0));
            std::vector<std::vector<Complex>> pval_lj(M0, std::vector<Complex>(d, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].center_idx;
                const auto& vb = active_dofs[b].basis_vec;
                for (std::size_t l = 0; l < d; ++l) {
                    alpha_lj[k][l] += sol[b] * vb[l];
                    pval_lj[k][l] += p_red[b] * vb[l];
                }
            }

            for (std::size_t h = 0; h < nG; ++h) {
                for (std::size_t k = 0; k < M0; ++k) {
                    for (std::size_t l = 0; l < d; ++l) {
                        const Complex conj_Djl =
                            std::conj(irrep.at(h, static_cast<int>(j), static_cast<int>(l)));
                        alpha_local[h * M0 + k] += conj_Djl * alpha_lj[k][l];
                        pval_local[h * M0 + k] += conj_Djl * pval_lj[k][l];
                    }
                }
            }
        }
    }

    // Step 4: Global MPI_Allreduce summing all ranks' irrep Fourier synthesis contributions!
    std::vector<Complex> alpha_global(flat_len, Complex(0.0, 0.0));
    std::vector<Complex> pval_global(flat_len, Complex(0.0, 0.0));
    MPI_Allreduce(alpha_local.data(), alpha_global.data(), static_cast<int>(2 * flat_len),
                  MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(pval_local.data(), pval_global.data(), static_cast<int>(2 * flat_len),
                  MPI_DOUBLE, MPI_SUM, comm);

    // Step 5: Collect unique physical centers & weights and recover global polynomial coeffs.
    ParticularSolution ps;
    ps.quartic_tps = use_quartic;
    ps.centers.reserve(M_total);
    ps.weights.reserve(M_total);
    std::vector<Complex> p_vals;
    p_vals.reserve(M_total);

    for (std::size_t k = 0; k < M0; ++k) {
        std::vector<Vec2> orbit_seen;
        for (std::size_t h = 0; h < nG; ++h) {
            const Vec2 pt = group.ops[h].apply(cell_pts[k]);
            bool dup = false;
            for (const Vec2& q : orbit_seen) {
                if ((pt - q).norm2() < 1e-16) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                orbit_seen.push_back(pt);
                ps.centers.push_back(pt);
                ps.weights.push_back(alpha_global[h * M0 + k]);
                p_vals.push_back(pval_global[h * M0 + k]);
            }
        }
    }

    ComplexMatrix PtP(P);
    std::vector<Complex> Ptp(P, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < ps.centers.size(); ++i) {
        double m[6];
        for (std::size_t r = 0; r < P; ++r) m[r] = eval_poly_monomial(ps.centers[i], r);
        for (std::size_t r = 0; r < P; ++r) {
            Ptp[r] += m[r] * p_vals[i];
            for (std::size_t c = 0; c < P; ++c) PtP(r, c) += Complex(m[r] * m[c], 0.0);
        }
    }
    ps.poly_coeff = LUFactorization::factorize(PtP).solve(Ptp);
    return ps;
}

Complex ParticularSolution::eval_forcing(const Vec2& x) const {
    Complex val(0.0, 0.0);
    for (std::size_t k = 0; k < centers.size(); ++k) {
        const double r2 = (x - centers[k]).norm2();
        val += weights[k] * (quartic_tps ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2));
    }
    val += poly_coeff[0] + poly_coeff[1] * x.x + poly_coeff[2] * x.y;
    if (quartic_tps) {
        val += poly_coeff[3] * (x.x * x.x) + poly_coeff[4] * (x.x * x.y) +
               poly_coeff[5] * (x.y * x.y);
    }
    return val;
}

Complex ParticularSolution::eval_u(const Vec2& x) const {
    Complex u(0.0, 0.0);
    for (std::size_t k = 0; k < centers.size(); ++k) {
        const double r2 = (x - centers[k]).norm2();
        if (r2 > 1e-28) {
            const double ln_r = 0.5 * std::log(r2);
            if (quartic_tps) {
                u += weights[k] * ((r2 * r2 * r2 / 36.0) * (ln_r - 1.0 / 3.0));
            } else {
                u += weights[k] * ((r2 * r2 / 16.0) * (ln_r - 0.5));
            }
        }
    }
    const double xx = x.x, yy = x.y;
    u += poly_coeff[0] * (0.25 * (xx * xx + yy * yy)) +
         poly_coeff[1] * (xx * xx * xx / 6.0) +
         poly_coeff[2] * (yy * yy * yy / 6.0);
    if (quartic_tps) {
        u += poly_coeff[3] * (xx * xx * xx * xx / 12.0) +
             poly_coeff[4] * ((xx * xx * xx * yy + xx * yy * yy * yy) / 12.0) +
             poly_coeff[5] * (yy * yy * yy * yy / 12.0);
    }
    return u;
}

std::pair<Complex, Complex> ParticularSolution::eval_grad_u(const Vec2& x) const {
    Complex gx(0.0, 0.0), gy(0.0, 0.0);
    for (std::size_t k = 0; k < centers.size(); ++k) {
        const Vec2 d = x - centers[k];
        const double r2 = d.norm2();
        if (r2 > 1e-28) {
            const double ln_r = 0.5 * std::log(r2);
            const double coeff = quartic_tps
                                     ? (r2 * r2 / 36.0) * (6.0 * ln_r - 1.0)
                                     : (r2 / 16.0) * (4.0 * ln_r - 1.0);
            gx += weights[k] * (coeff * d.x);
            gy += weights[k] * (coeff * d.y);
        }
    }
    const double xx = x.x, yy = x.y;
    gx += poly_coeff[0] * (0.5 * xx) + poly_coeff[1] * (0.5 * xx * xx);
    gy += poly_coeff[0] * (0.5 * yy) + poly_coeff[2] * (0.5 * yy * yy);
    if (quartic_tps) {
        gx += poly_coeff[3] * (xx * xx * xx / 3.0) +
              poly_coeff[4] * ((3.0 * xx * xx * yy + yy * yy * yy) / 12.0);
        gy += poly_coeff[4] * ((xx * xx * xx + 3.0 * xx * yy * yy) / 12.0) +
              poly_coeff[5] * (yy * yy * yy / 3.0);
    }
    return {gx, gy};
}

Complex ParticularSolution::eval_q(const Vec2& x, const Vec2& outward_normal) const {
    const auto [gx, gy] = eval_grad_u(x);
    return gx * outward_normal.x + gy * outward_normal.y;
}

std::vector<Vec2> generate_cell_interior_points(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group,
                                                int num_rings) {
    Vec2 center{0.0, 0.0};
    if (group.order() == 1) {
        for (const Vec2& p : mesh.nodes) center = center + p;
        center = center / static_cast<double>(mesh.nodes.size());
    }
    std::vector<Vec2> cell_int;
    cell_int.push_back(center);

    const std::size_t N0 = mesh.num_nodes();
    for (int r = 1; r <= num_rings; ++r) {
        const double frac = static_cast<double>(r) / static_cast<double>(num_rings + 1);
        const std::size_t target_pts =
            std::max<std::size_t>(2, (N0 * static_cast<std::size_t>(r)) /
                                         static_cast<std::size_t>(num_rings));
        const std::size_t stride = std::max<std::size_t>(1, N0 / target_pts);
        for (std::size_t i = 0; i < N0; i += stride) {
            cell_int.push_back(center + frac * (mesh.nodes[i] - center));
        }
        if (group.order() > 1 && !group.is_cyclic_only && (N0 - 1) % stride != 0) {
            cell_int.push_back(center + frac * (mesh.nodes[N0 - 1] - center));
        }
    }
    return cell_int;
}

std::vector<Vec2> generate_interior_points(const BoundaryMesh& mesh,
                                           const SymmetryGroup& group,
                                           int num_rings) {
    const std::vector<Vec2> cell_int = generate_cell_interior_points(mesh, group, num_rings);
    std::vector<Vec2> all_int;
    all_int.reserve(group.order() * cell_int.size());
    for (std::size_t g = 0; g < group.order(); ++g) {
        for (const Vec2& p : cell_int) all_int.push_back(group.ops[g].apply(p));
    }
    return deduplicate_points(all_int);
}

std::vector<Vec2> compute_nodal_outward_normals(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group) {
    const std::size_t N0 = mesh.num_nodes();
    std::vector<Vec2> acc(N0, {0.0, 0.0});
    for (std::size_t g = 0; g < group.order(); ++g) {
        const double orient = group.ops[g].det;
        for (std::size_t e = 0; e < mesh.num_elements(); ++e) {
            const ElementGeometry elem_t = group.ops[g].apply_element(mesh.element_geoms[e]);
            const ElementConnectivity& conn = mesh.elements[e];
            auto add_if_cell_node = [&](const ElementNodeRef& ref, double t) {
                if ((eval_point(mesh.type, elem_t, t) - mesh.nodes[ref.node_index]).norm() < 1e-10) {
                    acc[ref.node_index] = acc[ref.node_index] + find_N(mesh.type, elem_t, t, orient);
                }
            };
            add_if_cell_node(conn.start, -1.0);
            if (mesh.type == ElementType::Quadratic) add_if_cell_node(conn.mid, 0.0);
            add_if_cell_node(conn.end, +1.0);
        }
    }
    for (std::size_t k = 0; k < N0; ++k) {
        const double len = acc[k].norm();
        if (len > 1e-15) acc[k] = acc[k] / len;
    }
    return acc;
}

}  // namespace bem
