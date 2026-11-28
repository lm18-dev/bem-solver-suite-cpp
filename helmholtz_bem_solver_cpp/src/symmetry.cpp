#include "bem/symmetry.hpp"

#include <cmath>
#include <stdexcept>

namespace bem {

SymmetryOp SymmetryOp::rotation(double theta) {
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    return {c, -s, s, c, +1.0};
}

SymmetryOp SymmetryOp::reflection(double phi) {
    // Reflection across the line through the origin at angle phi:
    //   [ cos(2*phi)   sin(2*phi) ]
    //   [ sin(2*phi)  -cos(2*phi) ]
    const double c2 = std::cos(2.0 * phi);
    const double s2 = std::sin(2.0 * phi);
    return {c2, s2, s2, -c2, -1.0};
}

void SymmetryGroup::build_group_tables() {
    const std::size_t n = ops.size();
    mul.assign(n, std::vector<std::size_t>(n, 0));
    inv.assign(n, 0);

    auto mat_dist = [](const SymmetryOp& a, const SymmetryOp& b) {
        return std::abs(a.m00 - b.m00) + std::abs(a.m01 - b.m01) +
               std::abs(a.m10 - b.m10) + std::abs(a.m11 - b.m11);
    };

    for (std::size_t a = 0; a < n; ++a) {
        for (std::size_t b = 0; b < n; ++b) {
            const SymmetryOp prod = ops[a].compose(ops[b]);
            bool found = false;
            for (std::size_t c = 0; c < n; ++c) {
                if (mat_dist(prod, ops[c]) < 1e-9) {
                    mul[a][b] = c;
                    if (c == 0) {
                        inv[a] = b;
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::runtime_error("SymmetryGroup: operations do not form a closed group.");
            }
        }
    }
}

SymmetryGroup SymmetryGroup::None() {
    SymmetryGroup g;
    g.name = "C1 (None)";
    g.cell_angle = kTwoPi;
    g.is_cyclic_only = false;
    g.ops = {SymmetryOp::rotation(0.0)};

    Irrep a1;
    a1.name = "A1";
    a1.dim = 1;
    a1.matrices = {{Complex(1.0, 0.0)}};
    g.irreps = {a1};

    g.build_group_tables();
    return g;
}

SymmetryGroup SymmetryGroup::ReflectionX() {
    SymmetryGroup g;
    g.name = "Cs (Reflection X)";
    g.cell_angle = kPi;
    g.is_cyclic_only = false;
    g.ops = {
        SymmetryOp::rotation(0.0),   // e: (x,  y)
        SymmetryOp::reflection(0.0)  // s: (x, -y)
    };

    Irrep sym;
    sym.name = "Symmetric (1)";
    sym.dim = 1;
    sym.matrices = {{Complex(1.0, 0.0)}, {Complex(1.0, 0.0)}};

    Irrep antisym;
    antisym.name = "Antisymmetric (2)";
    antisym.dim = 1;
    antisym.matrices = {{Complex(1.0, 0.0)}, {Complex(-1.0, 0.0)}};

    g.irreps = {sym, antisym};
    g.build_group_tables();
    return g;
}

SymmetryGroup SymmetryGroup::Cyclic(int n) {
    if (n <= 0) {
        throw std::invalid_argument("SymmetryGroup::Cyclic: n must be >= 1.");
    }
    if (n == 1) {
        return None();
    }

    SymmetryGroup g;
    g.name = "C" + std::to_string(n);
    g.cell_angle = kTwoPi / static_cast<double>(n);
    g.is_cyclic_only = true;

    // Group elements: C_n = {e, r, r^2, ..., r^{n-1}}, where r is CCW rotation by 2*pi/n.
    g.ops.reserve(static_cast<std::size_t>(n));
    for (int m = 0; m < n; ++m) {
        g.ops.push_back(SymmetryOp::rotation(kTwoPi * m / n));
    }

    // All n irreps of the Abelian group C_n have degree d_nu = 1:
    //   D^(k)(r^m) = exp(i * 2*pi * k * m / n).
    g.irreps.reserve(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
        Irrep ir;
        ir.name = "k=" + std::to_string(k);
        ir.dim = 1;
        ir.matrices.reserve(static_cast<std::size_t>(n));
        for (int m = 0; m < n; ++m) {
            const double angle = kTwoPi * k * m / n;
            ir.matrices.push_back({Complex(std::cos(angle), std::sin(angle))});
        }
        g.irreps.push_back(std::move(ir));
    }

    g.build_group_tables();
    return g;
}

SymmetryGroup SymmetryGroup::Dihedral(int n) {
    if (n <= 0) {
        throw std::invalid_argument("SymmetryGroup::Dihedral: n must be >= 1.");
    }
    if (n == 1) {
        return ReflectionX();
    }

    SymmetryGroup g;
    g.name = "D" + std::to_string(n);
    g.cell_angle = kPi / static_cast<double>(n);
    g.is_cyclic_only = false;

    // Element ordering matching Lobry & Broche (1994) p. 230 & Table 3:
    //   D_n = { e, r, r^2, ..., r^{n-1},  s, s*r, s*r^2, ..., s*r^{n-1} }
    // where:
    //   - r is the CCW rotation by +2*pi/n
    //   - s is the mirror reflection across the x-axis (y -> -y)
    //   - s * r^m is reflection across the line at angle -pi*m/n:
    //       s * r^m = [ 1  0 ] [ cos(m*th)  -sin(m*th) ] = [  cos(m*th)  -sin(m*th) ]
    //                 [ 0 -1 ] [ sin(m*th)   cos(m*th) ]   [ -sin(m*th)  -cos(m*th) ]
    // Note: for n = 3, this reproduces Lobry & Broche Table 3 ENTRY FOR ENTRY!
    const std::size_t nG = static_cast<std::size_t>(2 * n);
    g.ops.reserve(nG);
    const SymmetryOp s0 = SymmetryOp::reflection(0.0);
    for (int m = 0; m < n; ++m) {
        g.ops.push_back(SymmetryOp::rotation(kTwoPi * m / n));
    }
    for (int m = 0; m < n; ++m) {
        g.ops.push_back(s0.compose(SymmetryOp::rotation(kTwoPi * m / n)));
    }

    // 1. Trivial 1D irrep (Lobry & Broche nu = 1, A1): D(r^m) = +1, D(s*r^m) = +1
    {
        Irrep a1;
        a1.name = "A1 (nu=1)";
        a1.dim = 1;
        a1.matrices.assign(nG, {Complex(1.0, 0.0)});
        g.irreps.push_back(std::move(a1));
    }

    // 2. Alternating 1D irrep (Lobry & Broche nu = 2, A2): D(r^m) = +1, D(s*r^m) = -1
    {
        Irrep a2;
        a2.name = "A2 (nu=2)";
        a2.dim = 1;
        a2.matrices.reserve(nG);
        for (int m = 0; m < n; ++m) a2.matrices.push_back({Complex(1.0, 0.0)});
        for (int m = 0; m < n; ++m) a2.matrices.push_back({Complex(-1.0, 0.0)});
        g.irreps.push_back(std::move(a2));
    }

    // 3. For even n, two additional 1D irreps B1 and B2 exist.
    if (n % 2 == 0) {
        Irrep b1, b2;
        b1.name = "B1";
        b1.dim = 1;
        b2.name = "B2";
        b2.dim = 1;
        for (int m = 0; m < n; ++m) {
            const double sign = (m % 2 == 0) ? 1.0 : -1.0;
            b1.matrices.push_back({Complex(sign, 0.0)});
            b2.matrices.push_back({Complex(sign, 0.0)});
        }
        for (int m = 0; m < n; ++m) {
            const double sign = (m % 2 == 0) ? 1.0 : -1.0;
            b1.matrices.push_back({Complex(sign, 0.0)});
            b2.matrices.push_back({Complex(-sign, 0.0)});
        }
        g.irreps.push_back(std::move(b1));
        g.irreps.push_back(std::move(b2));
    }

    // 4. Real 2D irreps E_k for k = 1, ..., floor((n - 1) / 2):
    //    For D_3 (k=1), this matches Lobry & Broche Table 3 (D'^(3)) EXACTLY:
    //      D(r^m)   = [ cos(k*theta_m)  -sin(k*theta_m) ]
    //                 [ sin(k*theta_m)   cos(k*theta_m) ]
    //      D(s*r^m) = [  cos(k*theta_m)  -sin(k*theta_m) ]
    //                 [ -sin(k*theta_m)  -cos(k*theta_m) ]
    const int num_2d = (n - 1) / 2;
    for (int k = 1; k <= num_2d; ++k) {
        Irrep ek;
        ek.name = "E" + std::to_string(k) + " (real)";
        ek.dim = 2;
        ek.matrices.reserve(nG);
        for (int m = 0; m < n; ++m) {
            const double ang = k * (kTwoPi * m / n);
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            ek.matrices.push_back({Complex(c, 0.0), Complex(-s, 0.0),
                                   Complex(s, 0.0), Complex(c, 0.0)});
        }
        for (int m = 0; m < n; ++m) {
            const double ang = k * (kTwoPi * m / n);
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            ek.matrices.push_back({Complex(c, 0.0), Complex(-s, 0.0),
                                   Complex(-s, 0.0), Complex(-c, 0.0)});
        }
        g.irreps.push_back(std::move(ek));
    }

    g.build_group_tables();
    return g;
}

SymmetryGroup SymmetryGroup::Dihedral3Complex() {
    // Exact complex representation of D_3 from Lobry & Broche (1994), Table 2 (p. 232):
    //   Elements: { e, r, r^2, s, s*r, s*r^2 }
    //   a = exp(i * 2*pi / 3)
    //   D^(3)(e)     = [ 1   0;  0   1 ]
    //   D^(3)(r)     = [ a   0;  0  a^2]
    //   D^(3)(r^2)   = [ a^2 0;  0   a ]
    //   D^(3)(s)     = [ 0   1;  1   0 ]
    //   D^(3)(s*r)   = [ 0  a^2; a   0 ]
    //   D^(3)(s*r^2) = [ 0   a; a^2  0 ]
    // Note: Equivalent to real Table 3 via D'^(3)(g) = T * D^(3)(g) * T^{-1}
    //       with T = (sqrt(2)/2) * [ 1  1; -i  i ] (Lobry & Broche p. 232-233).
    SymmetryGroup g = Dihedral(3);
    g.name = "D3 (Lobry-Broche Table 2 Complex)";

    const Complex a(std::cos(kTwoPi / 3.0), std::sin(kTwoPi / 3.0));
    const Complex a2 = a * a;
    const Complex zero(0.0, 0.0);
    const Complex one(1.0, 0.0);

    Irrep d3_complex;
    d3_complex.name = "E1 (Table 2 complex)";
    d3_complex.dim = 2;
    d3_complex.matrices = {
        {one,  zero, zero, one},   // e
        {a,    zero, zero, a2},    // r
        {a2,   zero, zero, a},     // r^2
        {zero, one,  one,  zero},  // s
        {zero, a2,   a,    zero},  // s*r
        {zero, a,    a2,   zero}   // s*r^2
    };

    // Replace the real E1 irrep (index 2) with the complex Table 2 irrep.
    g.irreps[2] = std::move(d3_complex);
    return g;
}

CellMapping SymmetryGroup::map_to_fundamental_cell(const Vec2& pt) const {
    auto polar_angle = [](const Vec2& v) {
        double theta = std::atan2(v.y, v.x);
        if (theta < -1e-12) {
            theta += kTwoPi;
        }
        if (theta < 0.0) {
            theta = 0.0;
        }
        return theta;
    };

    if (pt.norm2() < 1e-28) {
        return {pt, 0};
    }

    // Find h in G such that x0 = h(pt) lies in [0, cell_angle].
    // Then pt = h^{-1}(x0), so g_index = inv[h].
    constexpr double kTol = 1e-11;
    for (std::size_t h = 0; h < ops.size(); ++h) {
        const Vec2 cand = ops[h].apply(pt);
        const double ang = polar_angle(cand);
        if (ang >= -kTol && ang <= cell_angle + kTol) {
            return {cand, inv[h]};
        }
    }

    return {pt, 0};
}

Complex SymmetryGroup::project_component(const Irrep& irrep,
                                         int i,
                                         int j,
                                         const std::vector<Complex>& phi_at_gx) const {
    if (phi_at_gx.size() != ops.size()) {
        throw std::invalid_argument(
            "project_component: phi_at_gx.size() must equal group.order().");
    }
    // Lobry & Broche (1994) Eq. (1) & Eq. (3):
    //   phi^(nu)_{i,j}(x) = (d_nu / n_G) * sum_{g in G} conj(D^(nu)_{i,j}(g)) * phi(g^{-1}*x)
    // Setting s = g^{-1} and using unitarity conj(D_{ij}(s^{-1})) = D_{ji}(s):
    //   phi^(nu)_{i,j}(x) = (d_nu / n_G) * sum_{s in G} D^(nu)_{j,i}(s) * phi(s*x).
    Complex sum(0.0, 0.0);
    for (std::size_t s = 0; s < ops.size(); ++s) {
        sum += irrep.at(s, j, i) * phi_at_gx[s];
    }
    return (static_cast<double>(irrep.dim) / static_cast<double>(ops.size())) * sum;
}

std::vector<std::vector<Complex>> SymmetryGroup::stabilizer_basis(const Irrep& irrep,
                                                                  const Vec2& pt,
                                                                  double tol) const {
    // Step 1: Find stabilizer subgroup S = {s in G : ||s(pt) - pt|| <= tol}.
    std::vector<std::size_t> stab;
    for (std::size_t s = 0; s < ops.size(); ++s) {
        if ((ops[s].apply(pt) - pt).norm() <= tol) {
            stab.push_back(s);
        }
    }

    const int d = irrep.dim;
    if (stab.size() <= 1) {
        std::vector<std::vector<Complex>> basis(
            static_cast<std::size_t>(d), std::vector<Complex>(static_cast<std::size_t>(d), 0.0));
        for (int i = 0; i < d; ++i) {
            basis[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0;
        }
        return basis;
    }

    // Step 2: Form the Hermitian orthogonal projector in Lobry & Broche's convention:
    //   Since phi^(nu)_{m,j}(s*pt) = sum_l conj(D^(nu)_{m,l}(s)) * phi^(nu)_{l,j}(pt),
    //   invariance under s in S requires conj(D^(nu)(s)) * v = v.
    //   Therefore P = (1 / |S|) * sum_{s in S} conj(D^(nu)(s)).
    std::vector<Complex> P(static_cast<std::size_t>(d * d), Complex(0.0, 0.0));
    const double inv_s = 1.0 / static_cast<double>(stab.size());
    for (std::size_t s : stab) {
        for (int r = 0; r < d; ++r) {
            for (int c = 0; c < d; ++c) {
                P[static_cast<std::size_t>(r * d + c)] += inv_s * std::conj(irrep.at(s, r, c));
            }
        }
    }

    // Step 3: Extract an orthonormal basis of range(P).
    if (d == 1) {
        if (std::abs(P[0]) > 0.5) {
            return {{Complex(1.0, 0.0)}};
        }
        return {};
    }

    if (d == 2) {
        const double trace = P[0].real() + P[3].real();
        if (trace < 0.5) {
            return {};
        }
        if (trace > 1.5) {
            return {
                {Complex(1.0, 0.0), Complex(0.0, 0.0)},
                {Complex(0.0, 0.0), Complex(1.0, 0.0)}
            };
        }
        // Rank-1 Hermitian projector: normalize whichever column has larger norm.
        const double n0 = std::norm(P[0]) + std::norm(P[2]);
        const double n1 = std::norm(P[1]) + std::norm(P[3]);
        std::vector<Complex> v(2);
        if (n0 >= n1) {
            const double norm = std::sqrt(n0);
            v[0] = P[0] / norm;
            v[1] = P[2] / norm;
        } else {
            const double norm = std::sqrt(n1);
            v[0] = P[1] / norm;
            v[1] = P[3] / norm;
        }
        return {v};
    }

    throw std::runtime_error("stabilizer_basis: irreps of dimension > 2 not supported.");
}

}  // namespace bem
