#include "bem/forcing.hpp"
#include "bem/geometry.hpp"
#include "bem/linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bem {

namespace {

/// Quartic TPS basis psi(r) = r^4 * ln(r), with psi(0) = 0.
double rbf_psi_quartic(double r2) {
    if (r2 < 1e-28) return 0.0;
    return 0.5 * r2 * r2 * std::log(r2);
}

/// Standard quadratic TPS basis psi(r) = r^2 * ln(r), with psi(0) = 0.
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

/// Deduplicates a list of 2D points within distance tolerance 1e-9.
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
        if (!dup) {
            pts.push_back(p);
        }
    }
    return pts;
}

}  // namespace

// =============================================================================
// 1. Standard Full-Domain RBF Fit (No Symmetry)
// =============================================================================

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
            const double val = ps.quartic_tps ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2);
            A(i, j) = Complex(val, 0.0);
        }
        for (std::size_t k = 0; k < P; ++k) {
            const double pk = eval_poly_monomial(ps.centers[i], k);
            A(i, M + k) = Complex(pk, 0.0);
            A(M + k, i) = Complex(pk, 0.0);
        }
    }

    const LUFactorization lu = LUFactorization::factorize(A);
    const std::vector<Complex> sol = lu.solve(rhs);

    ps.weights.assign(sol.begin(), sol.begin() + static_cast<std::ptrdiff_t>(M));
    ps.poly_coeff.assign(sol.begin() + static_cast<std::ptrdiff_t>(M), sol.end());
    return ps;
}

// =============================================================================
// 2. Group-Theoretically Symmetry-Reduced RBF Fit (Lobry & Broche Reduction!)
// =============================================================================

ParticularSolution ParticularSolution::fit_symmetric(
    const std::vector<Vec2>& cell_centers_in,
    const SymmetryGroup& group,
    const std::function<Complex(const Vec2&)>& f_func) {
    // If trivial group C_1, delegate directly to standard fit().
    if (group.order() == 1) {
        return fit(cell_centers_in, f_func);
    }

    // Step 1: Deduplicate fundamental-cell centers so that NO two cell centers lie in
    //         the same G-orbit (prevents duplicate rows when mapping across g in G!).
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
        if (!same_orbit) {
            cell_pts.push_back(p);
        }
    }

    const std::size_t M0 = cell_pts.size();
    const std::size_t nG = group.order();

    // Compute stabilizer order |S_k| for each cell center c_k and total unique centers M_total.
    //   - Generic interior/cell point: |S_k| = 1  (nG images in full domain)
    //   - Mirror-axis point:           |S_k| = 2  (nG/2 images)
    //   - Origin (0, 0):               |S_k| = nG (1 image)
    std::vector<std::size_t> stab_order(M0, 1);
    std::size_t M_total = 0;
    for (std::size_t k = 0; k < M0; ++k) {
        std::size_t cnt = 0;
        for (std::size_t s = 0; s < nG; ++s) {
            if ((group.ops[s].apply(cell_pts[k]) - cell_pts[k]).norm() <= 1e-10) {
                ++cnt;
            }
        }
        stab_order[k] = std::max<std::size_t>(1, cnt);
        M_total += nG / stab_order[k];
    }

    if (M_total < 3) {
        throw std::invalid_argument("ParticularSolution::fit_symmetric: need >= 3 distinct points.");
    }

    const bool use_quartic = (M_total >= 10);
    const std::size_t P = use_quartic ? 6 : 3;

    // Step 2: Evaluate f(g * c_k) and monomials m_r(g * c_k) on all orbit copies, and
    //         precompute the real geometric RBF tensor Psi_geom[s][i][k] = psi(|c_i - s*c_k|) ONCE!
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

    // Psi_geom[s][i][k] = psi(|c_i - s*c_k|) / (|S_i| * |S_k|)
    // Dividing by |S_i| * |S_k| ensures:
    //   1. Each physical center in orbit k is counted exactly ONCE when summing over g in G.
    //   2. The Fourier-transformed irrep block Psi^(nu) is EXACTLY Hermitian!
    std::vector<std::vector<std::vector<double>>> Psi_geom(
        nG, std::vector<std::vector<double>>(M0, std::vector<double>(M0, 0.0)));
    for (std::size_t s = 0; s < nG; ++s) {
        for (std::size_t i = 0; i < M0; ++i) {
            for (std::size_t k = 0; k < M0; ++k) {
                const double r2 = (cell_pts[i] - group.ops[s].apply(cell_pts[k])).norm2();
                const double val = use_quartic ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2);
                Psi_geom[s][i][k] =
                    val / static_cast<double>(stab_order[i] * stab_order[k]);
            }
        }
    }

    // Accumulators for Fourier synthesis (Lobry & Broche Eq. 2 + Eq. 4) of:
    //   - alpha_recon[h][k]: RBF weight at h(c_k)
    //   - poly_val_recon[h][k]: polynomial part P(h(c_k)) evaluated at h(c_k)
    std::vector<std::vector<Complex>> alpha_recon(nG, std::vector<Complex>(M0, 0.0));
    std::vector<std::vector<Complex>> poly_val_recon(nG, std::vector<Complex>(M0, 0.0));

    // =========================================================================
    // Step 3: Decoupled Irrep-by-Irrep Augmented RBF Saddle-Point Solve
    // =========================================================================
    for (const Irrep& irrep : group.irreps) {
        const std::size_t d = static_cast<std::size_t>(irrep.dim);

        // 3a. Active stabilizer DOFs at each cell center c_k (handles mirror axes & origin!)
        struct ActiveDof {
            std::size_t center_idx;
            std::vector<Complex> basis_vec;
        };
        std::vector<ActiveDof> active_dofs;
        active_dofs.reserve(M0 * d);
        for (std::size_t k = 0; k < M0; ++k) {
            auto basis = group.stabilizer_basis(irrep, cell_pts[k]);
            for (auto& vec : basis) {
                active_dofs.push_back({k, std::move(vec)});
            }
        }
        const std::size_t N_act = active_dofs.size();
        if (N_act == 0) {
            continue;
        }

        // Helper: project a field defined on [g][k] into active stabilizer coords for set j.
        std::vector<Complex> tmp_at_gx(nG);
        auto project_field = [&](const std::vector<std::vector<Complex>>& grid,
                                 std::size_t j_idx) {
            std::vector<Complex> out(N_act, Complex(0.0, 0.0));
            for (std::size_t b = 0; b < N_act; ++b) {
                const std::size_t k = active_dofs[b].center_idx;
                const auto& vb = active_dofs[b].basis_vec;
                for (std::size_t s = 0; s < nG; ++s) tmp_at_gx[s] = grid[s][k];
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

        // 3b. Extract an orthonormal basis Q^(nu) (R_nu columns in C^{N_act}) of the
        //     polynomial subspace P_space projected into irrep nu via Modified Gram-Schmidt.
        //     (Automatically finds: rank 2 in A1, rank 0 in A2, rank 2 in E for D3!)
        std::vector<std::vector<Complex>> Q_poly;
        for (std::size_t r = 0; r < P; ++r) {
            for (std::size_t j_scan = 0; j_scan < d; ++j_scan) {
                std::vector<Complex> v = project_field(poly_grid[r], j_scan);
                // Two passes of Modified Gram-Schmidt for numerical orthogonality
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

        // 3c. Assemble Hermitian Fourier-transformed RBF block Psi_red (N_act x N_act)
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

        // Build (N_act + R_nu) x (N_act + R_nu) symmetric saddle-point system (shared across j=0..d-1):
        //   [ Psi_red           W_stab * Q_poly ] [ alpha_red ] = [ W_stab * f_red ]
        //   [ Q_poly^H * W_stab        0        ] [  c_poly   ]   [       0        ]
        // where W_stab = diag(1 / |S_{k(a)}|).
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
                    for (std::size_t l = 0; l < d; ++l) {
                        sum += (va_c * vb[l]) * Pb[m * d + l];
                    }
                }
                K_sys(a, b) = sum;
            }
        }

        for (std::size_t a = 0; a < N_act; ++a) {
            const double w_stab = 1.0 / static_cast<double>(stab_order[active_dofs[a].center_idx]);
            for (std::size_t r = 0; r < R_nu; ++r) {
                const Complex q_val = Q_poly[r][a];
                K_sys(a, N_act + r) = w_stab * q_val;
                K_sys(N_act + r, a) = w_stab * std::conj(q_val);
            }
        }

        // Factorize K_sys ONCE per irrep nu!
        const LUFactorization lu = LUFactorization::factorize(K_sys);

        // 3d. Solve for each nu-symmetric set j = 0..d-1 and accumulate into Fourier synthesis.
        for (std::size_t j = 0; j < d; ++j) {
            const std::vector<Complex> f_red = project_field(f_grid, j);
            std::vector<Complex> rhs(N_sys, Complex(0.0, 0.0));
            for (std::size_t a = 0; a < N_act; ++a) {
                const double w_stab = 1.0 / static_cast<double>(stab_order[active_dofs[a].center_idx]);
                rhs[a] = w_stab * f_red[a];
            }

            const std::vector<Complex> sol = lu.solve(rhs);

            // Compute polynomial contribution in active coordinates: p_red = Q_poly * c_poly
            std::vector<Complex> p_red(N_act, Complex(0.0, 0.0));
            for (std::size_t r = 0; r < R_nu; ++r) {
                const Complex cr = sol[N_act + r];
                for (std::size_t a = 0; a < N_act; ++a) {
                    p_red[a] += Q_poly[r][a] * cr;
                }
            }

            // Lift back to full irrep partner components {alpha^(nu)_{l,j}, p^(nu)_{l,j}}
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

            // Fourier synthesis (Lobry & Broche Eq. 2 + Eq. 4)
            for (std::size_t h = 0; h < nG; ++h) {
                for (std::size_t k = 0; k < M0; ++k) {
                    for (std::size_t l = 0; l < d; ++l) {
                        const Complex conj_Djl =
                            std::conj(irrep.at(h, static_cast<int>(j), static_cast<int>(l)));
                        alpha_recon[h][k] += conj_Djl * alpha_lj[k][l];
                        poly_val_recon[h][k] += conj_Djl * pval_lj[k][l];
                    }
                }
            }
        }
    }

    // Step 4: Collect unique full-domain centers & weights (each physical center appears once!)
    //         and recover the P (6 or 3) global polynomial coefficients via a tiny P x P solve.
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
                // Because alpha_recon is constant across each stabilizer coset and each
                // unique point was visited |S_k| times with factor 1/|S_k|, its physical
                // weight is directly alpha_recon[h][k]!
                ps.weights.push_back(alpha_recon[h][k]);
                p_vals.push_back(poly_val_recon[h][k]);
            }
        }
    }

    // Recover polynomial coefficients a_0..a_{P-1} from exact nodal values p_vals
    // via tiny P x P normal equations (P^T * P) * a = P^T * p_vals (P <= 6, exact to ~1e-15!).
    ComplexMatrix PtP(P);
    std::vector<Complex> Ptp(P, Complex(0.0, 0.0));
    for (std::size_t i = 0; i < ps.centers.size(); ++i) {
        double m[6];
        for (std::size_t r = 0; r < P; ++r) m[r] = eval_poly_monomial(ps.centers[i], r);
        for (std::size_t r = 0; r < P; ++r) {
            Ptp[r] += m[r] * p_vals[i];
            for (std::size_t c = 0; c < P; ++c) {
                PtP(r, c) += Complex(m[r] * m[c], 0.0);
            }
        }
    }
    ps.poly_coeff = LUFactorization::factorize(PtP).solve(Ptp);

    return ps;
}

// =============================================================================
// 3. Analytical Evaluation of Fitted Particular Solution u_p and grad(u_p)
// =============================================================================

Complex ParticularSolution::eval_forcing(const Vec2& x) const {
    Complex val(0.0, 0.0);
    for (std::size_t k = 0; k < centers.size(); ++k) {
        const double r2 = (x - centers[k]).norm2();
        const double psi = quartic_tps ? rbf_psi_quartic(r2) : rbf_psi_quadratic(r2);
        val += weights[k] * psi;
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
                const double r6 = r2 * r2 * r2;
                u += weights[k] * ((r6 / 36.0) * (ln_r - 1.0 / 3.0));
            } else {
                const double r4 = r2 * r2;
                u += weights[k] * ((r4 / 16.0) * (ln_r - 0.5));
            }
        }
    }

    const double xx = x.x;
    const double yy = x.y;
    u += poly_coeff[0] * (0.25 * (xx * xx + yy * yy));
    u += poly_coeff[1] * (xx * xx * xx / 6.0);
    u += poly_coeff[2] * (yy * yy * yy / 6.0);
    if (quartic_tps) {
        u += poly_coeff[3] * (xx * xx * xx * xx / 12.0);
        u += poly_coeff[4] * ((xx * xx * xx * yy + xx * yy * yy * yy) / 12.0);
        u += poly_coeff[5] * (yy * yy * yy * yy / 12.0);
    }
    return u;
}

std::pair<Complex, Complex> ParticularSolution::eval_grad_u(const Vec2& x) const {
    Complex gx(0.0, 0.0);
    Complex gy(0.0, 0.0);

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

    const double xx = x.x;
    const double yy = x.y;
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

// =============================================================================
// 4. Symmetric Cell Interior Point Generator & Nodal Outward Normals
// =============================================================================

std::vector<Vec2> generate_cell_interior_points(const BoundaryMesh& mesh,
                                                const SymmetryGroup& group,
                                                int num_rings) {
    // For non-trivial point groups, the symmetry center is the origin (0, 0).
    // For C_1, compute the boundary centroid.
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
        // Subsample inner rings so points remain well-spaced while preserving mirror-axis endpoints.
        const std::size_t target_pts =
            std::max<std::size_t>(2, (N0 * static_cast<std::size_t>(r)) /
                                         static_cast<std::size_t>(num_rings));
        const std::size_t stride = std::max<std::size_t>(1, N0 / target_pts);

        for (std::size_t i = 0; i < N0; i += stride) {
            cell_int.push_back(center + frac * (mesh.nodes[i] - center));
        }
        // For reflection/dihedral cells, always include the second mirror-axis endpoint too.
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
        for (const Vec2& p : cell_int) {
            all_int.push_back(group.ops[g].apply(p));
        }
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
                const Vec2 pt_t = eval_point(mesh.type, elem_t, t);
                if ((pt_t - mesh.nodes[ref.node_index]).norm() < 1e-10) {
                    acc[ref.node_index] = acc[ref.node_index] + find_N(mesh.type, elem_t, t, orient);
                }
            };

            add_if_cell_node(conn.start, -1.0);
            if (mesh.type == ElementType::Quadratic) {
                add_if_cell_node(conn.mid, 0.0);
            }
            add_if_cell_node(conn.end, +1.0);
        }
    }

    for (std::size_t k = 0; k < N0; ++k) {
        const double len = acc[k].norm();
        if (len > 1e-15) {
            acc[k] = acc[k] / len;
        }
    }
    return acc;
}

}  // namespace bem
