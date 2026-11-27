# 2D Laplace Boundary Element Method (BEM) Solver: Theory, Group-Theoretic Symmetry Reduction & Verification Report

This report presents the complete mathematical theory, numerical integration techniques, group-theoretic symmetry reduction (following **J. Lobry & C. Broche, 1994**), software architecture, and numerical verification of the C++17 2D Laplace Boundary Element Method (BEM) solver.

---

## 1. Software Architecture

The solver is organized into modular, self-contained C++17 components with zero external dependencies beyond the C++17 standard library:

```mermaid
flowchart LR
    T["types.hpp<br/>(Vec2, Mesh, BC, Solution)"] --> G["geometry.hpp/.cpp<br/>(shape_fun, abs_J, find_R, find_N)"]
    T --> Q["quadrature.hpp/.cpp<br/>(Gauss-Legendre, Log-Singular)"]
    T --> S["symmetry.hpp/.cpp<br/>(C1, Cs, Cn, Dn, Irreps, Stabilizer)"]
    G --> K["kernels.hpp/.cpp<br/>(K_G, K_H, Singular & Adaptive)"]
    Q --> K
    T --> LA["linear_algebra.hpp/.cpp<br/>(Complex LU Factorization)"]
    K --> SOL["solver.hpp/.cpp<br/>(find_BEM_unknowns, find_BEM_domain)"]
    S --> SOL
    LA --> SOL
```

| C++17 Module | Responsibility |
| :--- | :--- |
| [types.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/include/bem/types.hpp) | Core primitives (`Vec2`, `Complex`, `ElementType`, `ElementGeometry`, `BCType`, `BoundaryMesh`, `BoundarySolution`, `ComplexBoundarySolution`). |
| [geometry.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/include/bem/geometry.hpp), [geometry.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/src/geometry.cpp) | Linear & quadratic Lagrange shape functions (`shape_fun`), derivatives, arc-length Jacobian (`abs_J`), radius vector (`find_R`), and exact analytical outward unit normal (`find_N`) with reflection-orientation handling (`det(g)`). |
| [quadrature.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/include/bem/quadrature.hpp), [quadrature.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/src/quadrature.cpp) | Cached arbitrary-order Gauss-Legendre rules on $[-1, 1]$ and high-precision analytic-subtraction cubic-Duffy logarithmic quadrature (`integrate_log_01`, ~`1e-15` accuracy). |
| [symmetry.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/include/bem/symmetry.hpp), [symmetry.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/src/symmetry.cpp) | Finite 2D point symmetry groups ($C_1, C_s, C_n, D_n$, plus Lobry & Broche Table 2 complex $D_3$), group multiplication/inverse tables, unitary 1D & 2D irreps, Fourier projectors, and mirror-axis stabilizer subspace projectors. |
| [kernels.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/include/bem/kernels.hpp), [kernels.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/src/kernels.cpp) | Fundamental-solution kernels (`kernel_G`, `kernel_H`), pointwise symmetrized kernels (`symmetrized_kernel_G`, `symmetrized_kernel_H`), exact linear & curved quadratic singular integrals, adaptive near-singular subdivision, and automatic $\Gamma$-contour scaling $R_0$. |
| [linear_algebra.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/include/bem/linear_algebra.hpp), [linear_algebra.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/src/linear_algebra.cpp) | Dense complex LU factorization with partial pivoting (`LUFactorization`), allowing one factorization per irrep to be reused across multiple right-hand sides. |
| [solver.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/include/bem/solver.hpp), [solver.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/src/solver.cpp) | Mesh builders (`build_mesh_linear`, `build_mesh_quadratic`), real & complex boundary solvers (`find_BEM_unknowns`, `find_BEM_unknowns_complex`), and interior domain evaluators (`find_BEM_domain`, `find_BEM_domain_complex`). |

---

## 2. Mathematical Theory of the 2D Laplace BEM

### 2.1 Governing PDE and Boundary Conditions

We solve the 2D interior Laplace equation on a bounded domain $\Omega \subset \mathbb{R}^2$ with counter-clockwise (CCW) oriented boundary $\Gamma = \partial\Omega$ and outward unit normal $\mathbf{n}(\mathbf{x}) = (n_x, n_y)$:

$$\nabla^2 u(\mathbf{x}) = \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = 0, \qquad \mathbf{x} \in \Omega$$

At every boundary point $\mathbf{x} \in \Gamma$, one of two boundary conditions is prescribed:
- **Dirichlet (`BCType::Dirichlet`):** the potential $u(\mathbf{x}) = \bar{u}(\mathbf{x})$ is known, and the outward normal flux $q(\mathbf{x}) = \frac{\partial u}{\partial n} = \nabla u \cdot \mathbf{n}$ is unknown.
- **Neumann (`BCType::Neumann`):** the normal flux $q(\mathbf{x}) = \bar{q}(\mathbf{x})$ is known, and the potential $u(\mathbf{x})$ is unknown.

> [!NOTE]
> For a pure Neumann problem on the entire boundary, the solution is unique only up to an additive constant and requires the compatibility condition $\int_\Gamma \bar{q}\,d\Gamma = 0$; at least one Dirichlet node is required for a nonsingular system matrix.

### 2.2 Fundamental Solution & Green's Second Identity

The **fundamental solution** (free-space Green's function) $u^*(\mathbf{x}, \boldsymbol{\xi})$ of the 2D Laplace operator satisfies:

$$\nabla_{\mathbf{x}}^2 u^*(\mathbf{x}, \boldsymbol{\xi}) + \delta(\mathbf{x} - \boldsymbol{\xi}) = 0 \quad \Longrightarrow \quad u^*(\mathbf{x}, \boldsymbol{\xi}) = -\frac{1}{2\pi} \ln \left(\frac{|\mathbf{r}|}{R_0}\right)$$

where $\mathbf{r} = \mathbf{x} - \boldsymbol{\xi}$, $r = |\mathbf{r}|$, and $R_0 > 0$ is a reference length scale (see Section 3.4). Its outward normal derivative is:

$$q^*(\mathbf{x}, \boldsymbol{\xi}) = \frac{\partial u^*}{\partial n_{\mathbf{x}}} = \nabla_{\mathbf{x}} u^* \cdot \mathbf{n}(\mathbf{x}) = -\frac{1}{2\pi} \frac{\mathbf{r} \cdot \mathbf{n}(\mathbf{x})}{r^2}$$

Applying Green's second identity on $\Omega_\varepsilon = \Omega \setminus B_\varepsilon(\boldsymbol{\xi})$ and taking $\varepsilon \to 0^+$ yields the **Boundary Integral Equation (BIE)**:

$$c(\boldsymbol{\xi})\, u(\boldsymbol{\xi}) + \operatorname{PV}\int_\Gamma u(\mathbf{x})\, q^*(\mathbf{x}, \boldsymbol{\xi})\, d\Gamma(\mathbf{x}) = \int_\Gamma q(\mathbf{x})\, u^*(\mathbf{x}, \boldsymbol{\xi})\, d\Gamma(\mathbf{x})$$

where $c(\boldsymbol{\xi})$ is the **geometric free-term coefficient**:

$$c(\boldsymbol{\xi}) = \begin{cases} 1 & \boldsymbol{\xi} \in \Omega \text{ (interior point)} \\ \frac{1}{2} & \boldsymbol{\xi} \in \Gamma \text{ (smooth boundary point)} \\ \frac{\alpha(\boldsymbol{\xi})}{2\pi} & \boldsymbol{\xi} \in \Gamma \text{ (corner with interior angle } \alpha\text{)} \\ 0 & \boldsymbol{\xi} \notin \overline{\Omega} \text{ (exterior point)} \end{cases}$$

### 2.3 Kernel Sign Convention

Defining the kernels $K_G = -u^*$ and $K_H = -q^*$:

$$K_G(\mathbf{r}) = +\frac{1}{2\pi}\ln\left(\frac{|\mathbf{r}|}{R_0}\right), \qquad K_H(\mathbf{r}, \mathbf{n}) = +\frac{1}{2\pi}\frac{\mathbf{r}\cdot\mathbf{n}}{|\mathbf{r}|^2}$$

and multiplying the BIE by $-1$ produces the working equation implemented in the solver:

$$-c(\boldsymbol{\xi})\, u(\boldsymbol{\xi}) + \operatorname{PV}\int_\Gamma u(\mathbf{x})\, K_H(\mathbf{x} - \boldsymbol{\xi}, \mathbf{n}(\mathbf{x}))\, d\Gamma(\mathbf{x}) = \int_\Gamma q(\mathbf{x})\, K_G(\mathbf{x} - \boldsymbol{\xi})\, d\Gamma(\mathbf{x})$$

- **Boundary collocation ($\boldsymbol{\xi} = \boldsymbol{\xi}_i \in \Gamma$):** yields the discrete linear system $\mathbf{H}\mathbf{u} = \mathbf{G}\mathbf{q}$, where the diagonal of $\mathbf{H}$ carries $-c(\boldsymbol{\xi}_i)$.
- **Interior evaluation ($\boldsymbol{\xi} \in \Omega$, $c(\boldsymbol{\xi}) = 1$):** yields Green's representation formula used in `find_BEM_domain`:

$$u(\boldsymbol{\xi}) = \int_\Gamma u(\mathbf{x})\, K_H(\mathbf{x} - \boldsymbol{\xi}, \mathbf{n}(\mathbf{x}))\, d\Gamma(\mathbf{x}) - \int_\Gamma q(\mathbf{x})\, K_G(\mathbf{x} - \boldsymbol{\xi})\, d\Gamma(\mathbf{x})$$

- **Rigid-body conservation identity:** substituting the constant harmonic solution $u \equiv 1, q \equiv 0$ into the BIE gives:

$$c(\boldsymbol{\xi}_i) = \operatorname{PV}\int_\Gamma K_H(\mathbf{x} - \boldsymbol{\xi}_i, \mathbf{n}(\mathbf{x}))\, d\Gamma(\mathbf{x})$$

This identity computes $c(\boldsymbol{\xi}_i)$ automatically for arbitrary corners and curved boundaries without manual angle calculation.

### 2.4 Isoparametric Boundary Discretization

The boundary $\Gamma$ is partitioned into $N_e$ elements $\Gamma_e$, each mapped from the reference interval $t \in [-1, 1]$ using Lagrange shape functions $N_c(t)$:

- **Linear elements (`ElementType::Linear`, 2 nodes at $t = -1, +1$):**
  $$N_1(t) = \frac{1 - t}{2}, \qquad N_3(t) = \frac{1 + t}{2}$$
- **Quadratic elements (`ElementType::Quadratic`, 3 nodes at $t = -1, 0, +1$):**
  $$N_1(t) = \frac{t(t - 1)}{2}, \qquad N_2(t) = 1 - t^2, \qquad N_3(t) = \frac{t(t + 1)}{2}$$

In an **isoparametric** discretization, geometry, potential, and normal flux share the same basis:

$$\mathbf{x}(t) = \sum_c N_c(t)\,\mathbf{p}_c, \qquad u(t) = \sum_c N_c(t)\,u_c, \qquad q(t) = \sum_c N_c(t)\,q_c$$

The arc-length Jacobian is $|J(t)| = \|\mathbf{x}'(t)\|$ so $d\Gamma = |J(t)|\,dt$, and for a CCW boundary the exact analytical outward unit normal is:

$$\mathbf{n}(t) = \frac{\det(g)}{|J(t)|}\begin{pmatrix} y'(t) \\ -x'(t) \end{pmatrix}$$

where $\det(g) = +1$ for original or rotated elements and $\det(g) = -1$ for reflected elements (compensating for the CCW $\to$ CW orientation reversal under reflections).

Collocating at every boundary node $\boldsymbol{\xi}_i$ yields $\mathbf{H}\mathbf{u} = \mathbf{G}\mathbf{q}$. Rearranging prescribed boundary values (`bv`) to the right-hand side and unknowns (`z`) to the left-hand side gives $\mathbf{A}\mathbf{z} = \mathbf{B}$:
- **Dirichlet node $k$** ($u_k = \text{bv}_k$, $q_k = z_k$): column $k$ of $\mathbf{A}$ is $-\mathbf{G}_{:,k}$, and $-\mathbf{H}_{:,k}\,\text{bv}_k$ is accumulated into $\mathbf{B}$.
- **Neumann node $k$** ($q_k = \text{bv}_k$, $u_k = z_k$): column $k$ of $\mathbf{A}$ is $+\mathbf{H}_{:,k}$, and $+\mathbf{G}_{:,k}\,\text{bv}_k$ is accumulated into $\mathbf{B}$.

---

## 3. Singular, Near-Singular & $\Gamma$-Contour Integration Theory

### 3.1 Linear Elements: Exact Analytical Singular Integrals

When $\boldsymbol{\xi}_i$ coincides with an endpoint of a straight linear element of length $L$:
- **Double-layer kernel $K_H$:** $\mathbf{r}(t)$ is parallel to the element tangent, so $\mathbf{r}(t) \cdot \mathbf{n} \equiv 0$, yielding $H = 0$ identically.
- **Single-layer kernel $K_G$:** writing $s \in [0, L]$ for the distance from the singular endpoint gives closed-form integrals for **both** shape functions:
  $$\int_0^L \left(1 - \frac{s}{L}\right)\frac{1}{2\pi}\ln\left(\frac{s}{R_0}\right) ds = \frac{L}{4\pi}\left(\ln\frac{L}{R_0} - \frac{3}{2}\right) \qquad (\text{self node})$$
  $$\int_0^L \left(\frac{s}{L}\right)\frac{1}{2\pi}\ln\left(\frac{s}{R_0}\right) ds = \frac{L}{4\pi}\left(\ln\frac{L}{R_0} - \frac{1}{2}\right) \qquad (\text{adjacent node})$$

### 3.2 Quadratic Elements: Exact Factorization for Singular $G$ and Curved $H$

On a quadratic element $\mathbf{p}(t)$, the Taylor expansion around any singular node $t_0 \in \{-1, 0, +1\}$ terminates **exactly** at second order:

$$\mathbf{r}(t) = \mathbf{p}(t) - \mathbf{p}(t_0) = (t - t_0)\,\mathbf{q}(t), \qquad \mathbf{q}(t) := \mathbf{p}'(t_0) + \frac{1}{2}(t - t_0)\mathbf{p}''$$

where $\mathbf{p}'' = \mathbf{p}_1 - 2\mathbf{p}_2 + \mathbf{p}_3$ is constant and $|\mathbf{q}(t)| > 0$ everywhere on $[-1, 1]$. This enables two exact regularizations:

1. **Singular $G$ integral (all $c \in \{1, 2, 3\}$):**
   $$\ln\left(\frac{|\mathbf{r}(t)|}{R_0}\right) = \ln|t - t_0| + \ln\left(\frac{|\mathbf{q}(t)|}{R_0}\right)$$
   The smooth $\ln(|\mathbf{q}(t)| / R_0)$ term is integrated via Gauss-Legendre. The pure $\ln|t - t_0|$ integral is mapped to $\int_0^1 g(u)\ln u\,du$, evaluated to `~1e-15` precision by subtracting $g(0)$ analytically ($\int_0^1 g(0)\ln u\,du = -g(0)$) and applying the cubic Duffy transform $u = s^3$ to the remainder:
   $$\int_0^1 g(u)\ln u\,du = -g(0) + 9\int_0^1 \left[g(s^3) - g(0)\right] s^2 \ln s\,ds$$
   Because $[g(s^3) - g(0)] s^2 \ln s = O(s^5 \ln s)$ is $C^4$ smooth at $s = 0$, 24-point Gauss-Legendre achieves machine precision.

2. **Singular curved $H$ integral (exact $0/0$ cancellation):**
   Since $\mathbf{n}(t) \perp \mathbf{p}'(t) = \mathbf{p}'(t_0) + (t - t_0)\mathbf{p}''$, we have $\mathbf{n}(t)\cdot\mathbf{p}'(t_0) = -(t - t_0)\mathbf{n}(t)\cdot\mathbf{p}''$. Substituting into $\mathbf{r}(t)\cdot\mathbf{n}(t)$ cancels $(t - t_0)^2$ analytically:
   $$K_H(t) = \frac{1}{2\pi}\frac{-\frac{1}{2}(t - t_0)^2(\mathbf{n}(t)\cdot\mathbf{p}'')}{(t - t_0)^2|\mathbf{q}(t)|^2} = -\frac{1}{4\pi}\frac{\mathbf{n}(t)\cdot\mathbf{p}''}{|\mathbf{q}(t)|^2}$$
   This integrand is **completely nonsingular** everywhere on $[-1, 1]$ (approaching $-\kappa / (4\pi)$ at $t = t_0$, where $\kappa$ is the signed curvature) and vanishes identically for straight elements ($\mathbf{p}'' = \mathbf{0}$).

### 3.3 Near-Singular Adaptive Subdivision

When evaluating $u(\mathbf{x})$ at an interior point very close to $\Gamma$ (e.g., $r = 0.98$ on a unit disk), $K_H \sim 1/d$ develops a sharp peak. Whenever the distance $d$ from $\boldsymbol{\xi}$ to a sub-element is smaller than $0.75$ times the sub-element length, [kernels.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/src/kernels.cpp) recursively bisects the parameter interval (up to depth 6) before applying 16-point Gauss-Legendre quadrature.

### 3.4 Eliminating the 2D $\Gamma$-Contour (Unit Logarithmic Capacity) Singularity

With an unscaled logarithmic kernel $\frac{1}{2\pi}\ln|\mathbf{r}|$, a constant flux $q \equiv 1$ on a circle of radius $R$ satisfies:

$$\frac{1}{2\pi}\int_{|\mathbf{x}| = R} \ln|\mathbf{x} - \boldsymbol{\xi}|\,d\Gamma = R \ln R$$

When $R = 1$ (or on any curve whose **logarithmic capacity / transfinite diameter** equals $1$), $R\ln R = 0$, making the single-layer matrix $\mathbf{G}$ singular or severely ill-conditioned for pure Dirichlet problems.

Because every harmonic function satisfies Gauss's flux conservation $\int_\Gamma q\,d\Gamma = \int_\Omega \nabla^2 u\,d\Omega = 0$, rescaling the kernel to $K_G(\mathbf{r}) = \frac{1}{2\pi}\ln(|\mathbf{r}| / R_0)$ adds $-\frac{\ln R_0}{2\pi}\int_\Gamma q\,d\Gamma = 0$ to the exact BIE. Automatically choosing $R_0 = 2\operatorname{diam}(\Omega)$ in `find_BEM_unknowns_complex` guarantees $|\mathbf{r}| / R_0 \le 0.5 < 1$ everywhere on $\Gamma$, making $\mathbf{G}$ **strictly negative-definite and well-conditioned for domains of every scale**.

---

## 4. Group-Theoretic Symmetry Reduction Theory (Lobry & Broche, 1994)

The symmetry reduction follows the exact formulation of **J. Lobry & C. Broche**, *"Geometrical symmetry in the boundary element method"*, *Engineering Analysis with Boundary Elements* **14** (1994) 229–238.

Suppose the domain $\Omega$ (and boundary condition *type* assignment $\partial\Omega_\phi, \partial\Omega_q$, though **not** necessarily the prescribed BC *values*) is invariant under a finite 2D point symmetry group $G = \{e, f, g, \dots\} \subset O(2)$ of order $n_G = |G|$ (such as $C_s$, Abelian cyclic $C_n$, or non-Abelian dihedral $D_n$ like $D_3$). The full boundary is partitioned into $n_G$ congruent copies of a single open symmetry cell $\Gamma_0$ (Eq. 7):

$$\partial\Omega = \bigcup_{g \in G} g\,\Gamma_0$$

### 4.1 Group Action, Orthogonal Decomposition & Projectors (Eqs. 1–4)

Each symmetry isometry $g \in G$ induces a linear operator $O_g$ acting on complex-valued functions $\phi \in V$:

$$(O_g \phi)(\mathbf{x}) = \phi(g^{-1}\mathbf{x}) \quad \Longleftrightarrow \quad (O_g \phi)(g\mathbf{x}) = \phi(\mathbf{x})$$

Let $\{D^{(\nu)}\}_{\nu=1}^k$ be the complete set of inequivalent unitary irreducible representations (irreps) of $G$, of degrees $d_\nu$ satisfying $\sum_{\nu=1}^k d_\nu^2 = n_G$ and the **Great Orthogonality Theorem**:

$$\frac{d_\nu}{n_G} \sum_{g \in G} D^{(\nu)}_{il}(g)\, D^{(\mu)*}_{jm}(g) = \delta_{\nu\mu}\,\delta_{ij}\,\delta_{lm}$$

Lobry & Broche define the $d_\nu^2$ **projection operators** (p. 233):

$$P^{(\nu)}_{ij} = \frac{d_\nu}{n_G}\sum_{g \in G} D^{(\nu)*}_{ij}(g)\, O_g \qquad (i, j = 1, \dots, d_\nu)$$

Applying these projectors to any (even completely non-symmetric, complex-valued) field $\phi$ yields:

1. **Fourier analysis — diagonal components (Eq. 1) and partner functions (Eq. 3):**
   $$\phi^{(\nu)}_{ij}(\mathbf{x}) = \left(P^{(\nu)}_{ij}\phi\right)(\mathbf{x}) = \frac{d_\nu}{n_G}\sum_{g \in G} D^{(\nu)*}_{ij}(g)\,\phi(g^{-1}\mathbf{x}) = \frac{d_\nu}{n_G}\sum_{s \in G} D^{(\nu)}_{ji}(s)\,\phi(s\mathbf{x})$$
   (using $s = g^{-1}$ and unitarity $D^{(\nu)*}_{ij}(s^{-1}) = D^{(\nu)}_{ji}(s)$).
2. **$\nu$-symmetric set transformation law (Eq. 4):** for each fixed $\nu$ and $j$, the set $\{\phi^{(\nu)}_{ij} : i = 1, \dots, d_\nu\}$ transforms into itself under every $g \in G$:
   $$O_g \phi^{(\nu)}_{ij} = \sum_{l=1}^{d_\nu} D^{(\nu)}_{li}(g)\,\phi^{(\nu)}_{lj} \quad \Longleftrightarrow \quad \phi^{(\nu)}_{ij}(h\mathbf{x}) = \sum_{l=1}^{d_\nu} D^{(\nu)*}_{il}(h)\,\phi^{(\nu)}_{lj}(\mathbf{x})$$
   For Abelian groups ($d_\nu = 1$, e.g., $C_3$), each component is symmetric by itself. For non-Abelian groups ($d_\nu > 1$, e.g., $E$ in $D_3$), the $d_\nu$ partner functions are mutually coupled.
3. **Fourier synthesis — exact full-domain reconstruction (Eq. 2 + Eq. 4):**
   $$\phi(h\mathbf{x}) = \sum_{\nu=1}^k \sum_{j=1}^{d_\nu} \phi^{(\nu)}_{jj}(h\mathbf{x}) = \sum_{\nu=1}^k \sum_{j=1}^{d_\nu} \sum_{l=1}^{d_\nu} D^{(\nu)*}_{jl}(h)\,\phi^{(\nu)}_{lj}(\mathbf{x})$$

#### Equivalence of Complex (Table 2) and Real (Table 3) Irreps of $D_3$

For $D_3 = \{e, r, r^2, s, sr, sr^2\}$ ($n_G = 6$, $a = e^{i 2\pi/3}$), the solver provides **both** equivalent 2D irreps from Lobry & Broche (`SymmetryGroup::Dihedral3Complex()` for Table 2 and `SymmetryGroup::Dihedral(3)` for Table 3), related by the unitary similarity transform $D'^{(3)}(g) = T D^{(3)}(g) T^{-1}$ with $T = \frac{\sqrt{2}}{2}\begin{pmatrix} 1 & 1 \\ -i & i \end{pmatrix}$:

- **Table 2 (complex $D^{(3)}$):** $D^{(3)}(r) = \operatorname{diag}(a, a^2)$, $D^{(3)}(s) = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$, yielding the explicit projections $\phi^{(3)}_{11}(\mathbf{x}) = \frac{1}{3}[\phi(\mathbf{x}) + a\phi(r\mathbf{x}) + a^2\phi(r^2\mathbf{x})]$, $\phi^{(3)}_{21}(\mathbf{x}) = \frac{1}{3}[\phi(s\mathbf{x}) + a^2\phi(sr\mathbf{x}) + a\phi(sr^2\mathbf{x})]$, etc.
- **Table 3 (real $D'^{(3)}$):** $D'^{(3)}(r) = \begin{pmatrix} -1/2 & -\sqrt{3}/2 \\ \sqrt{3}/2 & -1/2 \end{pmatrix}$, $D'^{(3)}(s) = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$.

Both representations produce identical reconstructed physical fields to machine precision.

### 4.2 Symmetrized Kernels & Coupled Reduced BIE (Eqs. 8–9)

Using the boundary partition Eq. (7) and isometry invariance of the Laplace kernels (Eq. 8):

$$a_{\partial\Omega}(\phi, w_i) = \sum_{g \in G} a_{g^{-1}\Gamma_0}(\phi, w_i) = \sum_{g \in G} a_{\Gamma_0}(O_g \phi, O_g w_i)$$

Lobry & Broche define the **symmetrized kernels** (p. 235) by applying $P^{(\nu)}_{lm}$ to the fundamental solution $w_i$ (implemented in `symmetrized_kernel_G` and `symmetrized_kernel_H`):

$$w^{(\nu)}_{lm, i}(\mathbf{x}) = \left(P^{(\nu)}_{lm} w_i\right)(\mathbf{x}) = \frac{d_\nu}{n_G}\sum_{g \in G} D^{(\nu)*}_{lm}(g)\, w_i(g^{-1}\mathbf{x})$$

Substituting Eq. (4) for every partner function $\phi^{(\nu)}_{mj}$ ($m = 1, \dots, d_\nu$) into Eq. (8) yields the **coupled boundary integral equation (Eq. 9)** on the reduced open cell $\Gamma_0$:

$$-c_i\,\phi^{(\nu)}_{mj}(\boldsymbol{\xi}_i) + \frac{n_G}{d_\nu}\sum_{l=1}^{d_\nu}\int_{\Gamma_0} \phi^{(\nu)}_{lj}(\mathbf{x})\, K^{(\nu)*}_{H, lm}(\boldsymbol{\xi}_i, \mathbf{x})\,d\Gamma = \frac{n_G}{d_\nu}\sum_{l=1}^{d_\nu}\int_{\Gamma_0} q^{(\nu)}_{lj}(\mathbf{x})\, K^{(\nu)*}_{G, lm}(\boldsymbol{\xi}_i, \mathbf{x})\,d\Gamma$$

where the prefactor $\frac{n_G}{d_\nu}$ cancels the $\frac{d_\nu}{n_G}$ inside the projected kernel:

$$\frac{n_G}{d_\nu}\, K^{(\nu)*}_{lm}(\boldsymbol{\xi}_i, \mathbf{x}) = \sum_{g \in G} D^{(\nu)}_{lm}(g)\, K(g^{-1}\mathbf{x} - \boldsymbol{\xi}_i) = \sum_{s \in G} D^{(\nu)*}_{ml}(s)\, K(s\mathbf{x} - \boldsymbol{\xi}_i)$$

Crucially, the $(d_\nu N_0) \times (d_\nu N_0)$ system matrix in Eq. (9) is **independent of $j$**: for a 2D irrep such as $D^{(3)}$ of $D_3$, the matrix is LU-factorized **only once** and solved for both right-hand sides $j = 1, 2$. Furthermore, the geometric integrals $\mathcal{H}[s][i][k]$ and $\mathcal{G}[s][i][k]$ are evaluated once across all $s \in G$ and reused across every irrep $\nu$, while the free-term coefficient is computed cleanly as $c_i = \sum_{s, k} \mathcal{H}[s][i][k]$ so it remains exact for every non-trivial irrep.

### 4.3 Stabilizer Subspace Projection for Mirror-Axis Nodes

In reflection and dihedral groups ($C_s, D_n$), the endpoints of the open cell $\Gamma_0$ lie directly on mirror axes (e.g., $\theta = 0$ and $\theta = \pi/3$ in $D_3$). Any node $\mathbf{x}_k$ fixed by a stabilizer subgroup $S_k = \{s \in G : s(\mathbf{x}_k) = \mathbf{x}_k\}$ must satisfy Eq. (4) with $s\mathbf{x}_k = \mathbf{x}_k$:

$$\phi^{(\nu)}_{mj}(\mathbf{x}_k) = \sum_{l=1}^{d_\nu} D^{(\nu)*}_{ml}(s)\, \phi^{(\nu)}_{lj}(\mathbf{x}_k) \quad \forall s \in S_k$$

Forming the Hermitian orthogonal projector $P_{\text{stab}}^{(\nu)}(\mathbf{x}_k) = \frac{1}{|S_k|}\sum_{s \in S_k} D^{(\nu)*}(s)$ extracts the active DOFs at $\mathbf{x}_k$ (rank 1 in $A_1$, rank 0 in $A_2$, rank 1 in $E$ of $D_3$). Projecting $\tilde{\mathbf{H}}^{(\nu)} = \mathbf{V}^\dagger \mathbf{H}^{(\nu)} \mathbf{V}$ and $\tilde{\mathbf{G}}^{(\nu)} = \mathbf{V}^\dagger \mathbf{G}^{(\nu)} \mathbf{V}$ guarantees strictly nonsingular reduced systems and an exact DOF partition: $(M+1)_{A_1} + (M-1)_{A_2} + 2 \times (2M)_E = 6M$.

### 4.4 Interior Domain Evaluation with Symmetry

To evaluate $\phi(\mathbf{x})$ at an arbitrary interior point $\mathbf{x} \in \Omega$, `find_BEM_domain_complex` maps $\mathbf{x}$ into the fundamental sector $\Omega_0$ via $\mathbf{x} = g_{\text{map}}(\mathbf{x}_0)$ and integrates Green's representation over the full closed boundary $\partial\Omega = \bigcup_{s \in G} s(\Gamma_0)$ using the group-shifted boundary data $\phi(g_{\text{map}} s\,\mathbf{y}), q(g_{\text{map}} s\,\mathbf{y})$:

$$\phi(g_{\text{map}}\mathbf{x}_0) = \sum_{s \in G}\int_{s(\Gamma_0)} \left[\phi(g_{\text{map}} s\,\mathbf{y})\, K_H(s\mathbf{y} - \mathbf{x}_0, \mathbf{n}(s\mathbf{y})) - q(g_{\text{map}} s\,\mathbf{y})\, K_G(s\mathbf{y} - \mathbf{x}_0)\right] d\Gamma$$

### 4.5 Computational Gain (Lobry & Broche Eqs. 10–11)

For dense BEM with $N$ total nodes, assembly costs $O(\alpha N^2)$ and LU factorization costs $O(\beta N^3)$. Under symmetry group $G$ of order $n_G$, peak matrix memory shrinks by $\sim [n_G / \max(d_\nu)]^2$ and dense factorization flops scale as $\frac{1}{n_G^3}\sum_\nu d_\nu^3$ (e.g., for $D_3$: $(1 + 1 + 8) / 216 \Rightarrow 21.6\times$ fewer factorization flops), yielding $T_{D_n} < T_{C_n} < T_{\text{full}}$ (Lobry & Broche Eqs. 10–11).

---

## 5. Verification & Numerical Benchmark Summary

All **3,776 assertions** in [test_bem.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/tests/test_bem.cpp) pass via CTest (`0.17 s` total runtime):

### 5.1 Convergence Rates (Harmonic Polynomial Benchmark)

| Domain & Element Type | Mesh Refinement ($N_e$) | Interior $u$ Error | Observed $u$ Order | Boundary $q$ Order | Theoretical |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Unit Circle — **Linear** | $24 \to 48$ | — | **2.04** | **1.77** | $O(h^2)$ for $u$, $O(h^2\|\ln h\|)$ for $q$ |
| Unit Circle — **Quadratic** | $24 \to 48$ | `5.61e-07` | **4.02** | **3.85** | $O(h^4)$ superconvergence |
| 3-Lobed Flower — **Linear** | $24 \to 48$ | `7.08e-04` | **2.05** | — | $O(h^2)$ |
| 3-Lobed Flower — **Quadratic** | $12 \to 24 \to 48$ | `8.18e-07` | **4.47 / 4.12** | — | $O(h^4)$ interior |
| Unit Circle $R = 1$ ($\Gamma$-contour), $u \equiv 1$ | $N_e = 24$ (Quadratic) | `0.0` (`< 1e-12`) | — | `max|q| = 1.14e-14` | Exact (no singularity) |
| Near-Boundary Evaluation ($r = 0.98$) | $N_e = 48$ (Quadratic) | `9.38e-06` | — | — | Adaptive subdivision |

> [!TIP]
> **Why does boundary flux $q$ converge slower than interior $u$ on wavy curved meshes?** On a curved domain with varying curvature ($\kappa' \neq 0$), adjacent parabolic elements have a small $O(h^3)$ geometric tangent kink at shared vertices. Because pure Dirichlet BEM inverts the first-kind operator $G$ (condition number $O(1/h)$), this $O(h^3)$ geometric residual is amplified into an $O(h^2)$ alternating vertex/midnode oscillation in $q$ — which cancels out under integration to preserve full $O(h^4)$ interior accuracy. On a constant-curvature circle, both $u$ and $q$ achieve full $O(h^4)$ convergence.

### 5.2 Symmetry-Reduced vs. Full-Mesh BEM Exact Equivalence

Tested on curved domains with **completely non-symmetric** boundary values exciting all irreps simultaneously:

| Symmetry Group & Configuration | $\max |u_{\text{sym}} - u_{\text{full}}|$ | $\max |q_{\text{sym}} - q_{\text{full}}|$ | $\max |u^{\text{dom}}_{\text{sym}} - u^{\text{dom}}_{\text{full}}|$ |
| :--- | :---: | :---: | :---: |
| $C_s$ Reflection (Linear, Dirichlet) | `2.22e-15` | `1.09e-14` | `8.88e-16` |
| $C_s$ Reflection (Quadratic, Mixed BC) | `3.11e-15` | `3.94e-14` | `8.88e-16` |
| $C_4$ Cyclic Complex Irreps (Linear, Dirichlet) | `1.33e-15` | `1.51e-14` | `8.88e-16` |
| $C_4$ Cyclic Complex Irreps (Quadratic, Mixed BC) | `3.11e-15` | `5.06e-14` | `2.22e-15` |
| **$D_3$ Table 3 Real (Linear, Dirichlet)** | `2.66e-15` | `2.14e-14` | `2.22e-15` |
| **$D_3$ Table 3 Real (Linear, Mixed BC)** | `4.00e-15` | `2.13e-14` | `4.44e-15` |
| **$D_3$ Table 3 Real (Quadratic, Dirichlet)** | `3.33e-15` | `5.86e-14` | `2.22e-15` |
| **$D_3$ Table 3 Real (Quadratic, Mixed BC)** | `4.44e-15` | `5.42e-14` | `1.78e-15` |
| **$D_3$ Table 2 Complex (Linear, Dirichlet)** | `2.44e-15` | `2.05e-14` | `2.22e-15` |
| **$D_3$ Table 2 Complex (Quadratic, Mixed BC)** | `4.00e-15` | `3.55e-14` | `8.88e-16` |
| $D_4$ Dihedral (Quadratic, Dirichlet) | `1.78e-15` | `8.83e-14` | `1.33e-15` |

Every symmetry group reproduces the full-mesh BEM solution to **double-precision machine epsilon (`1e-15` – `9e-14`)**.

### 5.3 Reproduction of Lobry & Broche (1994) Example 1 ($N = 120$, Complex 3-Arm $D_3$ Conductor)

Reproducing Example 1 (p. 236, Fig. 6) with sinusoidal complex potentials $\phi = 100$, $50 e^{i\pi/6}$, and $75 e^{-i\pi/3}$ on the three arms and $\partial\phi/\partial n = 0$ on the insulating walls (implemented in [main_demo.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/examples/main_demo.cpp) and verified in Test 6 of [test_bem.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/bem_solver_cpp/tests/test_bem.cpp)):

| Method ($N = 120$ total nodes) | Cell Nodes | Wall Time | Measured CPU Gain $\gamma$ | Max $|\phi - \phi_{\text{full}}|$ |
| :--- | :---: | :---: | :---: | :---: |
| Full Boundary $C_1$ (No Symmetry) | 120 | `29.77 ms` | `1.00x` | — |
| Abelian Cyclic $C_3$ | 40 | `9.77 ms` | **`3.05x`** *(paper: ~3.4x)* | `5.69e-14` |
| Non-Abelian Dihedral $D_3$ (Table 3 Real) | 21 | `4.49 ms` | **`6.63x`** *(paper: ~5.4x)* | `7.11e-14` |
| Non-Abelian Dihedral $D_3$ (Table 2 Complex) | 21 | `4.46 ms` | **`6.68x`** *(paper: ~5.4x)* | `5.69e-14` |

At the origin $(0,0)$, the computed complex potential $\phi(0,0) = 60.2671 - 13.3173i$ matches the exact symmetric average $\frac{1}{3}(100 + 50 e^{i\pi/6} + 75 e^{-i\pi/3})$ to `1.52e-13`, confirming Lobry & Broche's inequality $T_{D_3} < T_{C_3} < T_{\text{full}}$ (Eqs. 10–11).
