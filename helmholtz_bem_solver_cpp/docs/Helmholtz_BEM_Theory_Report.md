# 2D Inhomogeneous Helmholtz BEM Solver with Group-Theoretic Symmetry Reduction

## 1. Governing PDE & Unified Formulation

This project adapts the self-contained C++17 Boundary Element Method (BEM) and **Lobry & Broche (1994)** group-theoretic symmetry reduction framework to the **2D interior Inhomogeneous Helmholtz equation**:

```math
(\nabla^2 + k^2) u(\mathbf{x}) = f(\mathbf{x}) \qquad \text{in } \Omega \subset \mathbb{R}^2
```

subject to arbitrary (even completely non-symmetric and complex-valued) **Dirichlet** ($`u = \bar{u}`$), **Neumann** ($`q = \partial u/\partial n = \bar{q}`$), **Mixed**, or **Robin / Acoustic Impedance** ($`q + \sigma u = \bar{\gamma}`$) boundary conditions on counter-clockwise boundary $`\Gamma = \partial\Omega`$.

The complex wavenumber $`k \in \mathbb{C}`$ is normalized to $`\mathrm{Im}(k) \ge 0`$ (preserving $`k^2`$ identically), uniformly covering four physical regimes:

| Wavenumber Regime | PDE Form | Physical Meaning |
| :--- | :--- | :--- |
| **Real** $`k > 0`$ | $`(\nabla^2 + k^2) u = f`$ | Time-harmonic acoustic / electromagnetic waves |
| **Purely Imaginary** $`k = i\kappa`$ | $`(\nabla^2 - \kappa^2) u = f`$ | Modified / screened Helmholtz (Yukawa, implicit diffusion) |
| **Complex** $`k = k_r + i k_i`$ ($`k_i > 0`$) | $`(\nabla^2 + k^2) u = f`$ | Damped / lossy wave propagation |
| **Zero Limit** $`k = 0`$ | $`\nabla^2 u = f`$ | Exact $`R_0`$-scaled 2D Poisson / Laplace limit |

---

## 2. Fundamental Solutions, BIE, and All-Order Singular Integration

### 2.1 Boundary Integral Equation

Using the outgoing 2D Helmholtz fundamental solution satisfying $`(\nabla^2 + k^2) u_k^{\ast} + \delta = 0`$:

```math
u_k^{\ast}(\mathbf{r}) = \frac{i}{4} H_0^{(1)}(k \lvert \mathbf{r} \rvert), \qquad K_G^{(k)}(\mathbf{r}) = -u_k^{\ast}(\mathbf{r}) = -\frac{i}{4} H_0^{(1)}(k \lvert \mathbf{r} \rvert)
```

```math
K_H^{(k)}(\mathbf{r}, \mathbf{n}) = -\frac{\partial u_k^{\ast}}{\partial n_x} = +\frac{i k}{4} H_1^{(1)}(k \lvert \mathbf{r} \rvert)\frac{\mathbf{r}\cdot\mathbf{n}}{\lvert \mathbf{r} \rvert}
```

Green's second identity cancels the $`k^2 u u_k^{\ast}`$ terms identically and yields the inhomogeneous Helmholtz BIE:

```math
-c(\boldsymbol{\xi}) u(\boldsymbol{\xi}) + \mathrm{PV}\int_{\Gamma} u(\mathbf{x}) K_H^{(k)}(\mathbf{x}-\boldsymbol{\xi}, \mathbf{n})\, d\Gamma - \int_{\Gamma} q(\mathbf{x}) K_G^{(k)}(\mathbf{x}-\boldsymbol{\xi})\, d\Gamma = \int_{\Omega} u_k^{\ast}(\mathbf{x}-\boldsymbol{\xi}) f(\mathbf{x})\, d\Omega
```

Because $`K_H^{(k)}(\mathbf{r}, \mathbf{n}) - K_H^{(0)}(\mathbf{r}, \mathbf{n}) = O(r \ln r) \to 0`$ as $`r \to 0`$, the free-term solid angle $`c(\boldsymbol{\xi}) = \alpha(\boldsymbol{\xi}) / (2\pi)`$ is identical to the geometric Laplace solid angle and is computed exactly via the Laplace double-layer row sum (since $`u \equiv 1`$ is not a homogeneous Helmholtz solution).

### 2.2 Zero-Dependency Complex Bessel & Hankel Evaluator (`bessel.hpp` / `bessel.cpp`)

To guarantee 15-digit precision across all real, purely imaginary ($`K_0, K_1`$), and complex wavenumbers with zero external dependencies:
- **Small / moderate** $`\lvert z \rvert \le 4.5`$: Direct ascending power series for $`J_0, J_1`$ and the entire analytic parts $`\tilde{Y}_0, \tilde{Y}_1`$.
- **Larger** $`\lvert z \rvert > 4.5`$ ($`\mathrm{Im}(z) \ge 0`$): Steepest-descent Gaussian quadrature (DLMF 10.9.10 with $`t = u^2`$):

```math
H_0^{(1)}(z) = \sqrt{\frac{2}{\pi z}}\, e^{i(z - \pi/4)} \frac{2}{\sqrt{\pi}} \int_0^{\infty} \frac{e^{-u^2}}{\sqrt{1 + \frac{i u^2}{2z}}}\, du, \qquad H_1^{(1)}(z) = \sqrt{\frac{2}{\pi z}}\, e^{i(z - 3\pi/4)} \frac{4}{\sqrt{\pi}} \int_0^{\infty} e^{-u^2} u^2 \sqrt{1 + \frac{i u^2}{2z}}\, du
```

Because $`\mathrm{Re}(1 + i u^2 / (2z)) \ge 1`$ everywhere in $`\mathrm{Im}(z) \ge 0`$, the integrand is analytic in a wide strip and 36 uniform trapezoidal nodes achieve full IEEE double precision (`< 1e-14` Wronskian and modified-Bessel error).

### 2.3 All-Order Logarithmic Singularity Subtraction

Using the exact analytic decomposition $`Y_0(z) = \frac{2}{\pi}(\ln\frac{z}{2} + \gamma) J_0(z) + \tilde{Y}_0(z)`$ (and analogously for $`Y_1(z)`$), we split the singular kernels along $`\mathbf{r}(t) = (t - t_0)\mathbf{q}(t)`$:

```math
K_G^{(k)}(r(t)) = \underbrace{\left[S_G(k, r(t)) + \frac{1}{2\pi} J_0(k r(t)) \ln\lvert \mathbf{q}(t) \rvert\right]}_{C^{\infty}\text{ entire analytic}} + \frac{1}{2\pi} J_0(k r(t)) \ln\lvert t - t_0 \rvert
```

This eliminates **all** logarithmic singularities ($`r^{2m}\ln r`$ for every $`m \ge 0`$) simultaneously on both linear and curved quadratic elements, integrating the smooth part with Gauss-Legendre and the $`\ln\lvert t - t_0 \rvert`$ part with 24-point cubic Duffy quadrature to machine precision. For non-singular elements, recursive adaptive bisection refines both near-singular segments ($`d < 0.75 L`$) and high-wavenumber segments ($`\lvert k \rvert L > 2.5`$).

---

## 3. Inhomogeneous Forcing Modes & Symmetry Reduction

Because $`K_G^{(k)}, K_H^{(k)}, K_V^{(k)}, K_W^{(k)}`$ depend only on $`\lvert \mathbf{r} \rvert`$ and $`\mathbf{r}\cdot\mathbf{n}`$, all Helmholtz integral operators commute with every isometry $`g \in G \subset O(2)`$, so **Lobry & Broche (1994) Eq. (9)** block-diagonalizes the boundary integral system across $`C_1, C_s, C_n, D_n`$ (including Table 2 complex and Table 3 real $`D_3`$) with stabilizer projection for mirror-axis nodes.

Three inhomogeneous forcing paths are supported:

### 3.1 Exact Boundary-Only Off-Resonant Eigenmode Forcing ($`(\nabla^2 + \mu^2) f = 0, \mu^2 \neq k^2`$)
Covers constant, linear, harmonic ($`\mu = 0`$), and non-resonant plane-wave / Bessel sources with **zero interior points** via the exact analytical shift $`u_p = f / (k^2 - \mu^2)`$.

### 3.2 Exact Boundary-Only Resonant Forcing ($`(\nabla^2 + k^2) f = 0`$)
Differentiating $`(\nabla^2 + k^2) u_k^{\ast} + \delta = 0`$ with respect to $`k^2`$ yields the resonant meta-Helmholtz kernels satisfying $`(\nabla^2 + k^2) K_V^{(k)} = u_k^{\ast}`$:

```math
K_V^{(k)}(\mathbf{r}) = \frac{i \lvert \mathbf{r} \rvert}{8 k} H_1^{(1)}(k \lvert \mathbf{r} \rvert), \qquad K_W^{(k)}(\mathbf{r}, \mathbf{n}) = \frac{\partial K_V^{(k)}}{\partial n_x} = \frac{i}{8} H_0^{(1)}(k \lvert \mathbf{r} \rvert)\, (\mathbf{r}\cdot\mathbf{n})
```

converting $`\int_{\Omega} u_k^{\ast} f\, d\Omega`$ into a pure boundary integral $`\int_{\Gamma}(f K_W^{(k)} - \frac{\partial f}{\partial n} K_V^{(k)})\, d\Gamma`$ directly inside Lobry & Broche Eq. (9) with **zero interior points**.

### 3.3 General Arbitrary Inhomogeneous Forcing (`HelmholtzParticularSolution::fit_symmetric`)
For **any** smooth, non-symmetric, complex-valued $`f(x, y)`$, we interpolate $`f`$ on scattered boundary + interior centers using Augmented Quartic Thin-Plate Splines ($`\psi(r) = r^4 \ln r`$ + degree-2 polynomials $`\mathcal{P}_2`$).
- **Symmetry-reduced RBF fit:** The $`O(2)`$-invariant RBF saddle-point system is block-diagonalized via Lobry & Broche irreps on fundamental-cell centers $`\Omega_0`$ alone (matching full-domain `fit()` to $`< 10^{-11}`$).
- **Exact analytical Helmholtz particular solution** satisfying $`(\nabla^2 + k^2)\hat{u}_2(r; k) = r^4 \ln r`$:
  - For $`\lvert k r \rvert \le 4.5`$: exact zero-cancellation telescoping power series (smooth all the way to $`k = 0`$):

```math
\hat{u}_2(r; k) = r^6 \sum_{j=0}^{\infty} \frac{(-1)^j}{((j+3)!)^2} \left(\frac{k r}{2}\right)^{2j} \left(\ln r + \frac{3}{2} - H_{j+3}\right)
```

  - For $`\lvert k r \rvert > 4.5`$: exact closed form in $`J_0(kr), Y_0(kr)`$ (or decaying $`H_0^{(1)}(kr)`$ when $`\mathrm{Im}(k)\,\mathrm{diam}(\Omega) > 2.5`$ to prevent exponential overflow in modified/damped Helmholtz), plus exact closed-form particular solutions for every monomial in $`\mathcal{P}_2`$.
- The boundary conditions are shifted ($`u_h = \bar{u} - u_p`$, $`q_h = \bar{q} - q_p`$, or $`q_h + \sigma u_h = \bar{\gamma} - (q_p + \sigma u_p)`$), and $`(\nabla^2 + k^2) u_h = 0`$ is solved via symmetry-reduced Helmholtz BEM.

---

## 4. Verification & Benchmark Summary

All **202 assertions** in `tests/test_helmholtz_bem.cpp` pass 100% via CTest:

| Verification Test | Key Measured Result |
| :--- | :--- |
| **Complex Bessel / Hankel** (Zeros, Wronskian, $`K_0, K_1`$, smooth split) | Exact to **`< 1e-13`** across real, imaginary, and complex $`z`$ |
| **Helmholtz RBF Basis** ($`(\nabla^2 + k^2)\hat{u} = r^{2n}\ln r`$) | Verified across real, modified $`i\kappa`$, complex, small-$`k`$, and $`k = 0`$ |
| **Homogeneous Convergence** ($`k = 2.1`$, 3-lobed flower) | Linear: $`O(h^{2.02})`$; Quadratic: $`O(h^{4.52})`$ interior ($`2.80 \times 10^{-7}`$ at $`N_e = 48`$), $`O(h^{3.61})`$ flux |
| **Symmetry vs. Full-Mesh Equivalence** ($`C_s, C_3, C_4, D_3\,\mathrm{T2/T3}, D_4, D_6`$) | Boundary diff **`9.4e-15` – `2.4e-14`**, interior diff **`5.1e-16` – `1.8e-15`** across Dirichlet, Mixed, and Robin BCs |
| **Demo 1: Resonant Meta-Helmholtz** ($`\mu = k = 2.0`$, $`D_3`$ flower, $`N = 96`$) | Full $`C_1`$: `402.0 ms` → $`D_3`$: `67.3 ms` (**`5.97x`**); exact err `2.97e-6`; $`D_3`$ vs $`C_1`$: **`5.90e-16`** |
| **Demo 2: General Inhomogeneous Helmholtz** ($`k = 2.3`$, $`D_6`$ star, 144 bnd + 397 int pts) | Full $`C_1`$: `1613.5 ms` → $`D_6`$: `326.0 ms` (**`4.95x`**); exact err `1.25e-5`; $`D_6`$ vs $`C_1`$: **`2.83e-14`** |
| **Demo 3: Modified Helmholtz** ($`\nabla^2 u - 9u = f`$, $`D_4`$ star) | Exact err **`7.24e-6`** (`u_num = 0.7872602959` vs `0.7872530555`) |
| **Damped Robin & $`k \to 0`$ Poisson Limit** | $`k = 2 + 0.8i`$ Robin err `1.38e-5` (diff `1.48e-15`); $`k = 10^{-4}`$ & $`k = 0`$ err `9.8e-6` |
