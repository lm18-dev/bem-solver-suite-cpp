# 2D Poisson Boundary Element Method (BEM) Solver: Theory, Forcing Term Formulations & Verification Report

This document explains how the 2D Laplace BEM solver with group-theoretic symmetry reduction (**J. Lobry & C. Broche, 1994**) is extended in `poisson_bem_solver_cpp` to solve the **2D Poisson equation** with an arbitrary forcing term $f(\mathbf{x})$:

$$\nabla^2 u(\mathbf{x}) = f(\mathbf{x}), \qquad \mathbf{x} \in \Omega \subset \mathbb{R}^2$$

without requiring a 2D interior volume mesh.

---

## 1. Two Complementary Boundary-Only Forcing Formulations

Depending on whether the forcing function $f$ is harmonic ($\nabla^2 f = 0$) or arbitrary ($\nabla^2 f \neq 0$), the solver provides two exact/high-order meshless approaches:

| Solver Mode | Condition on $f(\mathbf{x})$ | Interior Points Needed? | Theory & API |
| :--- | :--- | :---: | :--- |
| **1. Exact Harmonic Forcing** | $\nabla^2 f = 0$ (constant, linear, harmonic polynomials, complex harmonic sources) | **None** (100% boundary-only) | Lobry & Broche (1994) Eqs. (6) & (9) using biharmonic kernels $K_V, K_W$; `find_BEM_unknowns(_complex)` + `HarmonicForcingData` |
| **2. General Non-Harmonic Forcing** | Any smooth real or complex $f(x, y)$ ($\nabla^2 f \neq 0$) | Scattered points (auto-generated, no mesh) | Method of Particular Solutions (MPS / Dual Reciprocity) using Augmented Quartic TPS RBFs + symmetry-reduced Laplace BEM; `solve_poisson_general(_complex)` |

Both modes support **Linear** and **Quadratic** elements, **Dirichlet** and **Mixed Dirichlet/Neumann** boundary conditions, **real** and **complex** fields, automatic $\Gamma$-contour scaling $R_0$, and **all symmetry groups** ($C_1, C_s, C_n, D_n$, plus Lobry & Broche Table 2 complex $D_3$) — even when $f(\mathbf{x})$ does **not** share the symmetry of $\Omega$.

---

## 2. Mode 1: Exact Harmonic Forcing via Biharmonic Kernels (Lobry & Broche Eqs. 6 & 9)

### 2.1 Converting the Domain Integral to a Pure Boundary Integral

Applying Green's second identity to $\nabla^2 u = f$ and $\nabla^2 u^* + \delta(\mathbf{x} - \boldsymbol{\xi}) = 0$ (with $u^* = -\frac{1}{2\pi}\ln(r / R_0)$) introduces a domain integral:

$$c(\boldsymbol{\xi})\, u(\boldsymbol{\xi}) + \operatorname{PV}\int_\Gamma u\, q^*\, d\Gamma - \int_\Gamma q\, u^*\, d\Gamma = -\int_\Omega u^*(\mathbf{x}, \boldsymbol{\xi})\, f(\mathbf{x})\, d\Omega(\mathbf{x})$$

Introduce the **biharmonic kernel** $v^*(\mathbf{x}, \boldsymbol{\xi})$ satisfying $\nabla_{\mathbf{x}}^2 v^*(\mathbf{x}, \boldsymbol{\xi}) = u^*(\mathbf{x}, \boldsymbol{\xi})$:

$$K_V(\mathbf{r}) := v^*(\mathbf{r}) = \frac{r^2}{8\pi}\left(1 - \ln\frac{r}{R_0}\right), \qquad K_W(\mathbf{r}, \mathbf{n}) := \frac{\partial v^*}{\partial n} = \frac{\mathbf{r}\cdot\mathbf{n}}{8\pi}\left(1 - 2\ln\frac{r}{R_0}\right)$$

> [!NOTE]
> **Exact $R_0$-scaling invariance:** Even though $\int_\Gamma q\,d\Gamma = \int_\Omega f\,d\Omega \neq 0$ for Poisson's equation, $\nabla^2 K_V = -\frac{1}{2\pi}\ln(r/R_0) = u^*$ holds **identically** for any $R_0 > 0$. Thus choosing $R_0 = 2\operatorname{diam}(\Omega)$ eliminates the 2D $\Gamma$-contour singularity on unit-capacity domains (such as the unit circle $R = 1$) for Poisson's equation as well as Laplace's equation.

When $\nabla^2 f = 0$ in $\Omega$, applying Green's second identity a second time to $(f, v^*)$ eliminates the domain integral completely:

$$\int_\Omega u^* f\, d\Omega = \int_\Omega (f \nabla^2 v^* - v^* \nabla^2 f)\, d\Omega = \int_\Gamma \left(f\,\frac{\partial v^*}{\partial n} - v^*\,\frac{\partial f}{\partial n}\right) d\Gamma$$

In the solver's kernel convention ($K_G = -u^*, K_H = -q^*$), the **exact boundary-only Poisson BIE** (Lobry & Broche Eq. 6) is:

$$-c(\boldsymbol{\xi})\, u(\boldsymbol{\xi}) + \operatorname{PV}\int_\Gamma u\, K_H\, d\Gamma - \int_\Gamma q\, K_G\, d\Gamma = \int_\Gamma \left(f\, K_W - \frac{\partial f}{\partial n}\, K_V\right) d\Gamma$$

and the **interior evaluation formula** ($c(\boldsymbol{\xi}) = 1$) is:

$$u(\boldsymbol{\xi}) = \int_\Gamma \left(u\, K_H - q\, K_G\right) d\Gamma - \int_\Gamma \left(f\, K_W - \frac{\partial f}{\partial n}\, K_V\right) d\Gamma$$

### 2.2 Exact Singular Integration of $K_V$ and $K_W$

Although $K_V = O(r^2 \ln r)$ and $K_W = O(r \ln r)$ vanish at $r = 0$, their derivatives contain $\ln r$. In [kernels.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/poisson_bem_solver_cpp/src/kernels.cpp), singular elements are integrated to near-machine precision:

- **Linear elements** (length $L$, straight segment $\Rightarrow K_W \equiv 0$):
  $$V_{\text{self}} = \frac{L^3}{96\pi}\left(\frac{19}{12} - \ln\frac{L}{R_0}\right), \qquad V_{\text{adj}} = \frac{L^3}{32\pi}\left(\frac{5}{4} - \ln\frac{L}{R_0}\right)$$
- **Curved quadratic elements:** using the exact factorization $\mathbf{r}(t) = (t - t_0)\mathbf{q}(t)$ and $\mathbf{r}(t)\cdot\mathbf{n}(t) = -\frac{1}{2}(t - t_0)^2 (\mathbf{n}(t)\cdot\mathbf{p}'')$, both $K_V$ and $K_W$ split cleanly into a smooth Gauss-Legendre integral plus a pure $\ln|t - t_0|$ integral evaluated via cubic-Duffy quadrature (`integrate_log_01`).

### 2.3 Symmetry Reduction for Harmonic Poisson (Lobry & Broche Eq. 9)

Because both $K_V$ and $K_W$ are invariant under all isometries $g \in G$ (with $\det(g)$ preserving outward normals), the exact same Lobry & Broche irrep projection applies to the source terms $f$ and $\partial f / \partial n$:

$$\mathbf{H}^{(\nu)}\mathbf{u}^{(\nu)}_j - \mathbf{G}^{(\nu)}\mathbf{q}^{(\nu)}_j = \mathbf{W}^{(\nu)}\mathbf{f}^{(\nu)}_j - \mathbf{V}^{(\nu)}\mathbf{f}^{(\nu)}_{n, j}$$

After stabilizer projection $\mathbf{V}_{\text{stab}}$ at mirror-axis nodes, the source term simply adds $\tilde{\mathbf{W}}^{(\nu)}\tilde{\mathbf{f}}^{(\nu)}_j - \tilde{\mathbf{V}}^{(\nu)}\tilde{\mathbf{f}}^{(\nu)}_{n,j}$ to the right-hand side $\tilde{\mathbf{B}}^{(\nu)}_j$, leaving the shared LU factorization of $\tilde{\mathbf{A}}^{(\nu)}$ completely unchanged!

---

## 3. Mode 2: General Non-Harmonic Forcing via Augmented Quartic TPS RBFs (MPS / DRM)

When $\nabla^2 f \neq 0$, Green's identity cannot directly convert $\int_\Omega u^* f\,d\Omega$ to a boundary integral. Implemented in [forcing.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/poisson_bem_solver_cpp/include/bem/forcing.hpp) and [forcing.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/poisson_bem_solver_cpp/src/forcing.cpp), the **Method of Particular Solutions (MPS)** (closely related to the Dual Reciprocity Method) splits the solution as:

$$u(\mathbf{x}) = u_h(\mathbf{x}) + u_p(\mathbf{x}), \qquad \nabla^2 u_p \approx f, \qquad \nabla^2 u_h = 0$$

### 3.1 Augmented Quartic Thin-Plate Spline Interpolation

Given $M$ scattered collocation centers $\{\mathbf{c}_k\}_{k=1}^M$ (all unique boundary nodes plus interior points inside $\Omega$, automatically generated via `generate_interior_points` if omitted), we interpolate $f(\mathbf{x})$ with **Quartic Thin-Plate Splines** $\psi(r) = r^4 \ln r$ augmented by all 6 quadratic monomials:

$$f(\mathbf{x}) \approx \sum_{k=1}^M \alpha_k\, r_k^4 \ln r_k + a_0 + a_1 x + a_2 y + a_3 x^2 + a_4 x y + a_5 y^2$$

subject to the 6 orthogonality constraints $\sum_{k=1}^M \alpha_k p_m(\mathbf{c}_k) = 0$. Each basis function has an **exact closed-form particular solution** $\nabla^2 \hat{u} = \psi$:

| Forcing Basis $\psi$ | Analytical Particular Potential $\hat{u}$ | Analytical Gradient $\nabla \hat{u}$ |
| :--- | :--- | :--- |
| $r^4 \ln r$ | $\dfrac{r^6}{36}\left(\ln r - \dfrac{1}{3}\right)$ | $\dfrac{r^4}{36}(6\ln r - 1)\,\mathbf{r}$ |
| $1$ | $\dfrac{x^2 + y^2}{4}$ | $\left(\dfrac{x}{2},\ \dfrac{y}{2}\right)$ |
| $x,\quad y$ | $\dfrac{x^3}{6},\quad \dfrac{y^3}{6}$ | $\left(\dfrac{x^2}{2},\ 0\right),\quad \left(0,\ \dfrac{y^2}{2}\right)$ |
| $x^2,\quad y^2$ | $\dfrac{x^4}{12},\quad \dfrac{y^4}{12}$ | $\left(\dfrac{x^3}{3},\ 0\right),\quad \left(0,\ \dfrac{y^3}{3}\right)$ |
| $xy$ | $\dfrac{x^3 y + x y^3}{12}$ | $\left(\dfrac{3x^2 y + y^3}{12},\ \dfrac{x^3 + 3x y^2}{12}\right)$ |

Because quadratic polynomials are reproduced **exactly**, any constant, linear, or quadratic forcing function (such as $f = 2(x^2 + y^2)$) has zero RBF interpolation error, while smooth transcendental sources converge rapidly ($O(h^5)$–$O(h^6)$).

### 3.2 Group-Theoretic Block Diagonalization of the RBF Particular-Solution System

Because the TPS kernel $\psi(\|\mathbf{x} - \mathbf{y}\|)$ is $O(2)$-isometry invariant ($\psi(\|g\mathbf{x} - g\mathbf{y}\|) = \psi(\|\mathbf{x} - \mathbf{y}\|)$) and the quadratic polynomial space $\mathcal{P}_2 = \operatorname{span}\{1, x, y, x^2, xy, y^2\}$ is $G$-invariant, **Lobry & Broche's exact orthogonal decomposition also block-diagonalizes the RBF interpolation step** (`ParticularSolution::fit_symmetric` in [forcing.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/poisson_bem_solver_cpp/src/forcing.cpp)):

1. **Fundamental-cell centers:** only $M_0$ orbit-unique centers $\{\mathbf{c}_k\}_{k=0}^{M_0 - 1} \subset \overline{\Omega_0}$ are needed (boundary cell $\Gamma_0$ + interior cell points from `generate_cell_interior_points`). Each center's stabilizer order $|S_k|$ ($1$ generic, $2$ on mirror axes, $n_G$ at the origin $(0,0)$) ensures every physical point is counted once and keeps the Fourier-transformed RBF kernel block Hermitian:
   $$\Psi^{(\nu)}_{(i, m), (k, l)} = \sum_{s \in G} D^{(\nu)*}_{ml}(s)\, \frac{\psi(\|\mathbf{c}_i - s\mathbf{c}_k\|)}{|S_i|\,|S_k|}$$
2. **Stabilizer & polynomial subspace projection:** applying `group.stabilizer_basis` removes symmetry-forbidden DOFs at mirror-axis points and the origin (the origin is active only in $A_1$). Projecting the 6 monomials into irrep $\nu$ via Modified Gram-Schmidt automatically extracts the active polynomial subspace $\mathbf{Q}^{(\nu)} \in \mathbb{C}^{N_{\text{act}} \times R_\nu}$ (for $D_3$: $R_{A_1} = 2$ for $\{1, x^2+y^2\}$, $R_{A_2} = 0$, $R_E = 2$ for dipole + quadrupole pairs — summing to $2 + 0 + 2\times 2 = 6 = \dim(\mathcal{P}_2)$!).
3. **Decoupled Hermitian saddle-point solve:** each irrep $\nu$ factorizes one small $(N_{\text{act}} + R_\nu) \times (N_{\text{act}} + R_\nu)$ matrix (shared across $j = 0, \dots, d_\nu - 1$), reconstructs the RBF weights via Fourier synthesis, and recovers the 6 global polynomial coefficients via a $6 \times 6$ normal system.
4. **Homogeneous BEM solve:** with $u_p$ and $q_p = \nabla u_p \cdot \mathbf{n}$ known analytically, the boundary conditions are shifted ($\bar{u}_h = \bar{u} - u_p$, $\bar{q}_h = \bar{q} - q_p$), $\nabla^2 u_h = 0$ is solved by the symmetry-reduced Laplace BEM solver, and $u = u_h + u_p$ is reconstructed anywhere in $\Omega$.

Both stages of general non-harmonic Poisson BEM — **RBF particular-solution fitting AND homogeneous BEM assembly/solve** — are therefore fully group-theoretically symmetry-reduced.

---

## 4. Verification Results

All **44 verification checks** in [test_poisson_bem.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/poisson_bem_solver_cpp/tests/test_poisson_bem.cpp) pass via CTest (`0.20 s`):

| Benchmark | Mode & Elements | Symmetry Group | $|u_{\text{sym}} - u_{\text{full}}|$ | Error vs. Exact $u$ | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Unit Circle ($R=1$), $f = -4 + 3x - 1.5y$ | Harmonic (Linear) | $C_1$ | — | `1.15e-03` ($N_e=48$) | Order **`2.08`** ($O(h^2)$) |
| Unit Circle ($R=1$), $f = -4 + 3x - 1.5y$ | Harmonic (Quadratic) | $C_1$ | — | `1.39e-07` ($N_e=48$) | Order **`4.01`** ($u$), **`3.85`** ($q$) |
| Curved Star, Complex Harmonic $f$ (Mixed BC) | Harmonic (Quadratic) | $C_s$ | `1.12e-15` | `7.49e-04` | Lobry-Broche Eq. (9) |
| Curved Star, Complex Harmonic $f$ (Dirichlet) | Harmonic (Quadratic) | $C_4$ | `2.06e-15` | `2.39e-05` | Complex 1D irreps |
| Curved 3-Lobed Flower, Complex Harmonic $f$ (Mixed BC) | Harmonic (Quadratic) | $D_3$ (Table 3 Real) | `1.23e-15` | `9.96e-05` | 2D irrep $D'^{(3)}$ |
| Curved 3-Lobed Flower, Complex Harmonic $f$ (Mixed BC) | Harmonic (Quadratic) | $D_3$ (Table 2 Complex) | `1.67e-15` | `9.96e-05` | 2D irrep $D^{(3)}$ |
| Curved 3-Lobed Flower, Non-Harmonic $f = 2(x^2 + y^2)$ | General MPS (Quadratic) | $D_3$ | — | `1.18e-06` | Exact quadratic RBF |
| Curved 3-Lobed Flower, $f = -2.25\sin(1.2x+0.4)\cos(0.9y-0.3)$ (Mixed BC) | General MPS (Quadratic) | $D_3$ | **`1.55e-15`** | `1.51e-05` | **4.35x** end-to-end speedup (Demo 2) |
| Direct `fit_symmetric` vs. `fit` (Complex Non-Symmetric $f$) | RBF Stage Only | $C_s, C_4, D_3(\text{T2/T3}), D_4$ | **`3.1e-16` – `6.0e-16`** | — | Exact machine-epsilon match |
