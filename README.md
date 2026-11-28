# 2D Laplace, Poisson & Inhomogeneous Helmholtz BEM Solver Suite (C++17 · Group-Theoretic Symmetry Reduction · MPI)

A modular, self-contained C++17 Boundary Element Method (BEM) suite for solving 2D interior **Laplace** ($`\nabla^2 u = 0`$), **Poisson** ($`\nabla^2 u = f`$), and **Inhomogeneous Helmholtz / Robin Laplacian** ($`(\nabla^2 + k^2) u = f`$) boundary value problems on smooth, polygonal, half-plane, and multiply-connected (annular) domains with **exact group-theoretic symmetry reduction** and **MPI parallelization**.

The symmetry reduction follows the non-Abelian group representation framework of **J. Lobry & C. Broche (1994)**, decomposing a full-domain boundary value problem with *arbitrary* (even completely non-symmetric and complex-valued) boundary conditions and forcing terms into independent, dramatically smaller subproblems defined on a single symmetry cell $`\Gamma_0`$.

---

## Highlights & Key Features

- **Zero External Dependencies (C++17):** Self-contained geometry, Gauss-Legendre & cubic-Duffy logarithmic quadrature, dense complex LU factorization, and finite point-group representation theory.
- **Linear & Quadratic Isoparametric Elements:**
  - Exact analytical shape-function derivatives for outward unit normals (with orientation-sign correction $`\det(g) = \pm 1`$ under reflections).
  - Exact closed-form singular integrals for linear elements (both self and adjacent nodes) and exact $`\mathbf{r}(t) = (t - t_0)\mathbf{q}(t)`$ factorization for curved quadratic elements (both logarithmic $G$ and smooth curvature-factored $H$).
  - Recursive adaptive bisection for near-singular interior evaluation close to $`\Gamma`$.
  - Automatic $`\Gamma`$-contour scaling $`R_0 = 2\,\mathrm{diam}(\Omega)`$ in $`\ln(\lvert \mathbf{r} \rvert / R_0)`$ to eliminate unit logarithmic capacity singularities (e.g., on the unit circle $R = 1$).
- **Exact Group-Theoretic Symmetry Reduction (Lobry & Broche, 1994):**
  - Supports trivial $`C_1`$, reflection $`C_s`$, Abelian cyclic $`C_n`$ (complex 1D irreps), and non-Abelian dihedral $`D_n`$ (including both **Table 2 complex** $`D^{(3)}`$ and **Table 3 real** $`D'^{(3)}`$ representations of $`D_3`$).
  - Handles real and complex-valued fields, Dirichlet and mixed Dirichlet/Neumann boundary conditions, coupled 2D irreps (single shared LU factorization per irrep), and Hermitian stabilizer subspace projection for nodes lying on mirror axes or at the origin.
- **Meshless 2D Poisson Forcing ($`\nabla^2 u = f`$):**
  - **Exact Harmonic Forcing ($`\nabla^2 f = 0`$):** Pure boundary-only formulation (zero interior points!) via Lobry & Broche Eqs. (6) & (9) using biharmonic kernels $`K_V = v^{\ast}`$ and $`K_W = \partial v^{\ast}/\partial n`$.
  - **General Non-Harmonic Forcing ($`\nabla^2 f \neq 0`$):** Method of Particular Solutions (MPS / Dual Reciprocity) using Augmented Quartic Thin-Plate Splines ($`\psi(r) = r^4 \ln r`$ + degree-2 polynomials) with full group-theoretic block diagonalization of the RBF saddle-point system.
- **2D Inhomogeneous Helmholtz & Robin Laplacian (`helmholtz_bem_solver_cpp`):**
  - Zero-dependency 15-digit complex Bessel/Hankel evaluator ($`J_0, J_1, Y_0, Y_1, H_0^{(1)}, H_1^{(1)}`$) covering oscillatory ($`k > 0`$), modified/screened ($`k = i\lambda`$), damped complex ($`k = k_r + i k_i`$), and $`k \to 0`$ Poisson limits.
  - All-order logarithmic singularity subtraction on linear & curved quadratic elements, multi-loop multiply-connected boundary meshes (`build_mesh_multi_loop_quadratic`), and **Dirichlet, Neumann, Mixed/Zaremba, and spatially varying/periodic/$`\mathcal{PT}`$-symmetric Robin** BCs ($`q + \sigma(\mathbf{x}) u = \bar{\gamma}`$).
  - Exact boundary-only off-resonant & resonant meta-Helmholtz forcing ($`K_V^{(k)}, K_W^{(k)}`$) plus symmetry-reduced Quartic TPS RBF with exact closed-form Helmholtz particular solutions.
- **Batched Kernel Architecture & MPI Parallelism:**
  - Single-pass `integrate_element_pack` (evaluates all local nodes and kernels in one quadrature loop) and irrep-direct `integrate_irrep_element_pack`.
  - Two selectable MPI modes: `SharedGeometry` (parallel $(g, e)$ element assembly + $`d_\nu^3`$-weighted irrep solves) and `IrrepDirect` (zero $`O(n_G N_0^2)`$ matrix MPI traffic).
  - Parallel symmetric RBF fitting (`fit_symmetric_mpi`) and parallel interior field grid evaluation (`find_BEM_domain_batch_mpi`, `find_poisson_domain_batch_mpi`).

---

## Repository Structure

```text
bem-solver-suite-cpp/
├── bem_solver_cpp/               # 1. Core 2D Laplace BEM with Lobry & Broche symmetry reduction
│   ├── CMakeLists.txt
│   ├── include/bem/              # types, geometry, quadrature, symmetry, kernels, linear_algebra, solver
│   ├── src/
│   ├── examples/main_demo.cpp    # Curved D3 flower + Lobry & Broche (1994) Example 1 (N=120 complex 3-arm)
│   ├── tests/test_bem.cpp        # 3,776 verification assertions (convergence, group theory, equivalence)
│   └── docs/BEM_Theory_and_Audit_Report.md
│
├── poisson_bem_solver_cpp/       # 2. 2D Laplace + Poisson BEM (Exact Harmonic & General RBF Forcing)
│   ├── CMakeLists.txt
│   ├── include/bem/              # Adds biharmonic kernels (K_V, K_W) & symmetry-reduced RBF forcing.hpp
│   ├── src/
│   ├── examples/main_demo.cpp    # Demo 1: Harmonic Poisson (Eq. 9) | Demo 2: Transcendental Non-Harmonic
│   ├── tests/test_poisson_bem.cpp
│   └── docs/Poisson_BEM_Theory_Report.md
│
├── mpi_bem_solver_cpp/           # 3. MPI-Parallel BEM/Poisson Solver with Refactored Batched Kernels
│   ├── CMakeLists.txt            # Links system MPI::MPI_CXX (OpenMPI/MPICH/MS-MPI) or local thread shim
│   ├── include/bem/              # ElementKernelPack, IrrepElementKernelPack, MpiAssemblyMode
│   ├── src/
│   ├── third_party/mpi_thread_shim/  # Optional multi-threaded MPI-3 shim when no system MPI is installed
│   ├── examples/main_demo.cpp    # D6 strong-scaling benchmark (SharedGeometry vs IrrepDirect)
│   ├── tests/test_mpi_bem.cpp    # Multi-rank verification across P = 1, 2, 3, 4 ranks
│   └── docs/MPI_BEM_Architecture_Report.md
│
└── helmholtz_bem_solver_cpp/     # 4. 2D Inhomogeneous Helmholtz & Robin Laplacian BEM (10 CTest Suites)
    ├── CMakeLists.txt            # Core library, walkthrough demo, half-plane experiment & 9 test suites
    ├── include/bem/              # Adds 15-digit complex bessel.hpp, multi-loop meshes & Robin BCs
    ├── src/
    ├── examples/                 # main_demo.cpp + halfplane_robin_experiment.cpp (Chandler-Wilde / Exner)
    ├── tests/                    # 10 CTest suites (328 assertions): curved, periodic, polygons, ellipse,
    │                             # PT-symmetric EP, Zaremba homogenization, annulus Bareket disproof, WGM
    └── docs/                     # Helmholtz_BEM_Theory_Report.md & Helmholtz_BEM_Validation_Report.md
```

---

## Mathematical Overview

### Boundary Integral Formulation

For $`\nabla^2 u = f`$ in $`\Omega`$ with counter-clockwise boundary $`\Gamma = \partial\Omega`$, outward unit normal $`\mathbf{n}`$, and normal flux $`q = \partial u / \partial n`$:

```math
-c(\boldsymbol{\xi}) u(\boldsymbol{\xi}) + \mathrm{PV} \int_\Gamma u(\mathbf{x}) K_H(\mathbf{x}-\boldsymbol{\xi}, \mathbf{n}) d\Gamma - \int_\Gamma q(\mathbf{x}) K_G(\mathbf{x}-\boldsymbol{\xi}) d\Gamma = \int_\Gamma \left(f K_W - \frac{\partial f}{\partial n} K_V\right) d\Gamma
```

with fundamental and biharmonic kernels:

```math
K_G(\mathbf{r}) = \frac{1}{2\pi}\ln\frac{\lvert \mathbf{r} \rvert}{R_0}, \quad K_H(\mathbf{r},\mathbf{n}) = \frac{1}{2\pi}\frac{\mathbf{r}\cdot\mathbf{n}}{\lvert \mathbf{r} \rvert^2}, \quad K_V(\mathbf{r}) = \frac{\lvert \mathbf{r} \rvert^2}{8\pi}\left(1 - \ln\frac{\lvert \mathbf{r} \rvert}{R_0}\right), \quad K_W(\mathbf{r},\mathbf{n}) = \frac{\mathbf{r}\cdot\mathbf{n}}{8\pi}\left(1 - 2\ln\frac{\lvert \mathbf{r} \rvert}{R_0}\right)
```

### Group-Theoretic Decomposition (Lobry & Broche, 1994)

Partitioning $`\partial\Omega = \bigcup_{g \in G} g \Gamma_0`$ under a finite point group $G$ of order $`n_G`$ with unitary irreducible representations $`\{D^{(\nu)}\}`$ of dimension $`d_\nu`$ ($`\sum_\nu d_\nu^2 = n_G`$), any field $`\phi`$ is decomposed via the projection operators

```math
P^{(\nu)}_{ij} = \frac{d_\nu}{n_G}\sum_{g \in G} D^{(\nu)\ast}_{ij}(g) O_g
```

into decoupled $`d_\nu`$-coupled subproblems on $`\Gamma_0`$, reducing dense LU factorization complexity by:

```math
\mathrm{LU\ Flop\ Reduction} = \frac{n_G^3}{\sum_{\nu} d_\nu^3} \qquad \left(21.6\times \text{ for } D_3,\quad 86.4\times \text{ for } D_6,\quad 314\times \text{ for } D_{12}\right)
```

The same orthogonal decomposition block-diagonalizes the Augmented Quartic TPS RBF interpolation matrix for arbitrary non-harmonic forcing $f(x,y)$, and each independent irrep block is solved concurrently across MPI ranks.

---

## Verification & Performance Benchmarks

All four subprojects pass 100% via `ctest`:

| Verification Benchmark | Key Result |
| :--- | :--- |
| **Linear / Quadratic Convergence** (Unit circle & 3-lobed flower) | Linear: $`O(h^{2.04})`$; Quadratic: $`O(h^{4.02})`$ interior $u$, $`O(h^{3.85})`$ flux $q$ (`u_err = 1.39e-7` at $`N_e = 48`$) |
| **$`\Gamma`$-Contour Singularity Immunity** (Unit circle $R = 1$, $`u \equiv 1`$) | $`\max \lvert q \rvert = 1.14 \times 10^{-14}`$, `u(0,0) = 1.000000000000` |
| **Symmetry-Reduced vs. Full-Mesh Equivalence** ($`C_s, C_4, D_3\ \mathrm{T2/T3}, D_4, D_6`$) | Exact match to **`1e-15` – `9e-14`** across Dirichlet, Mixed BC, real, and complex fields |
| **Lobry & Broche (1994) Example 1** ($N = 120$, 3-arm complex $`D_3`$ conductor) | $`C_3`$ gain: **`3.05x`**; $`D_3`$ gain: **`6.63x` – `6.68x`**; $`\max \lvert \phi - \phi_{\mathrm{full}} \rvert \le 7.1 \times 10^{-14}`$ |
| **General Non-Harmonic Poisson** ($`D_6`$, $N = 288$ bnd + $793$ int RBF pts) | Full $`C_1`$: `1033.0 ms` → $`D_6`$ (1 rank): `33.3 ms` (**`31.1x`**) → $`D_6`$ + MPI (4 ranks): `22.0 ms` (**`46.9x`**) |
| **Laplace $`D_6`$ MPI Scaling** ($N = 576$ quadratic nodes) | Full $`C_1`$: `271.7 ms` → $`D_6`$ `SharedGeometry` (2 ranks): `8.38 ms` (**`32.4x`**); `IrrepDirect` 1 → 4 ranks: **`2.49x`** (ceiling: `2.50x`) |
| **Inhomogeneous Helmholtz & Robin Laplacian** (10 CTest suites, 328 checks) | Half-plane Green err `1.56e-7`; Disk/Annulus Bareket disproof (`2.2e-6`); Ellipse 2-well tunneling (`28.7x` collapse); $`\mathcal{PT}`$-EP (`3.96x` double pole); Periodic Schur homogenization (`2.61e-6`); WGM $Q = 16.88$ (`1405x` rim peak); sym vs. $`C_1`$: **`1.7e-18` – `2.4e-14`** |

---

## Quick Start: Build & Run

### Prerequisites
- C++17 compiler (`g++`, `clang++`, or MSVC) and CMake ≥ 3.16
- *(Optional, for distributed MPI in `mpi_bem_solver_cpp`)* OpenMPI / MPICH on Linux/macOS, or MS-MPI on Windows

### Build & Test Any Subproject

```bash
# Choose any folder: bem_solver_cpp, poisson_bem_solver_cpp, mpi_bem_solver_cpp, or helmholtz_bem_solver_cpp
cd helmholtz_bem_solver_cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure -j 4
```

### Running the MPI Solver (`mpi_bem_solver_cpp`)

- **With system MPI (OpenMPI / MPICH / MS-MPI):** CMake automatically detects `MPI::MPI_CXX`:
  ```bash
  cd mpi_bem_solver_cpp
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j 2
  mpirun -np 4 ./build/mpi_bem_tests        # Windows MS-MPI: mpiexec -n 4 .\build\mpi_bem_tests.exe
  mpirun -np 4 ./build/mpi_bem_demo         # Windows MS-MPI: mpiexec -n 4 .\build\mpi_bem_demo.exe
  ```
- **Without system MPI installed locally:** CMake automatically activates the bundled multi-threaded MPI-3 test shim (`third_party/mpi_thread_shim`) so the exact `<mpi.h>` code compiles and runs across `P = 1, 2, 3, 4` concurrent worker threads out of the box.

---

## Minimal Usage Example (General Poisson with $`D_3`$ Symmetry & MPI)

```cpp
#include "bem/solver.hpp"
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    using namespace bem;

    // 1. Discretize ONLY the 60-degree fundamental cell Gamma_0 of a D3-symmetric curve
    const SymmetryGroup d3 = SymmetryGroup::Dihedral(3);
    const std::size_t n_cell = 13; // 6 quadratic elements -> 72 full-boundary nodes
    std::vector<Vec2> cell_pts(n_cell);
    for (std::size_t i = 0; i < n_cell; ++i) {
        double th = d3.cell_angle * i / (n_cell - 1);
        double r = 1.0 + 0.15 * std::cos(3.0 * th);
        cell_pts[i] = {r * std::cos(th), r * std::sin(th)};
    }
    BoundaryMesh cell_mesh = build_mesh_quadratic(cell_pts, d3);

    // 2. Define arbitrary (non-symmetric!) Dirichlet BCs & non-harmonic forcing f(x, y)
    std::vector<BCType> bc(n_cell, BCType::Dirichlet);
    std::vector<std::vector<double>> bv(d3.order(), std::vector<double>(n_cell));
    for (std::size_t g = 0; g < d3.order(); ++g)
        for (std::size_t k = 0; k < n_cell; ++k) {
            Vec2 p = d3.ops[g].apply(cell_mesh.nodes[k]);
            bv[g][k] = std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3);
        }
    auto f = [](const Vec2& p) {
        return -2.25 * std::sin(1.2 * p.x + 0.4) * std::cos(0.9 * p.y - 0.3);
    };

    // 3. Solve with MPI-parallel symmetry-reduced RBF + BEM
    PoissonSolution sol = solve_poisson_general_mpi(
        cell_mesh, bc, bv, f, d3, {}, MPI_COMM_WORLD, MpiAssemblyMode::SharedGeometry);

    // 4. Evaluate anywhere inside Omega
    double u_val = find_poisson_domain(cell_mesh, sol, {-0.35, 0.45}, d3);

    MPI_Finalize();
    return 0;
}
```

---

## Documentation & Reports

Each folder includes detailed technical reports covering theory, derivations, and numerical validation:
1. [2D Laplace BEM Theory & Symmetry Reduction Report](bem_solver_cpp/docs/BEM_Theory_and_Audit_Report.md)
2. [2D Poisson BEM Forcing Formulations & Verification Report](poisson_bem_solver_cpp/docs/Poisson_BEM_Theory_Report.md)
3. [MPI Parallelization & Kernel Refactoring Architecture Report](mpi_bem_solver_cpp/docs/MPI_BEM_Architecture_Report.md)
4. [2D Inhomogeneous Helmholtz BEM Theory Report](helmholtz_bem_solver_cpp/docs/Helmholtz_BEM_Theory_Report.md)
5. [2D Inhomogeneous Helmholtz & Robin Laplacian 10-Suite Validation Report](helmholtz_bem_solver_cpp/docs/Helmholtz_BEM_Validation_Report.md)

## References

- J. Lobry & C. Broche, *"Geometrical symmetry in the boundary element method"*, *Engineering Analysis with Boundary Elements* **14** (1994) 229–238.
- C. A. Brebbia & J. Dominguez, *Boundary Elements — An Introductory Course*, 2nd ed., Computational Mechanics Publications / McGraw-Hill, 1992.
- P. W. Partridge, C. A. Brebbia & L. C. Wrobel, *The Dual Reciprocity Boundary Element Method*, Computational Mechanics Publications, 1992.
