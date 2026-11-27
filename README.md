# 2D Laplace & Poisson BEM Solver Suite (C++17 + Group-Theoretic Symmetry Reduction + MPI)

A self-contained C++17 suite of 2D Boundary Element Method (BEM) solvers implementing **J. Lobry & C. Broche (1994)** group-theoretic symmetry reduction ($C_1, C_s, C_n, D_n$, including both Table 2 complex and Table 3 real representations of $D_3$), exact harmonic and meshless non-harmonic Poisson forcing, and MPI parallelization.

## Repository Structure

| Folder | Description | Documentation |
| :--- | :--- | :--- |
| **`bem_solver_cpp/`** | 2D Laplace BEM ($\nabla^2 u = 0$) with linear & quadratic isoparametric elements, exact singular/near-singular & $\Gamma$-contour integration, real & complex potentials, and full Lobry & Broche (1994) symmetry reduction (including Example 1 reproduction). | [BEM Theory Report](bem_solver_cpp/docs/BEM_Theory_and_Audit_Report.md) |
| **`poisson_bem_solver_cpp/`** | Extends the solver to the 2D Poisson equation ($\nabla^2 u = f$) via two meshless boundary-only modes: (1) **exact harmonic forcing** ($\nabla^2 f = 0$) using Lobry & Broche Eqs. (6) & (9) biharmonic kernels, and (2) **general non-harmonic forcing** ($\nabla^2 f \neq 0$) using symmetry-reduced Augmented Quartic Thin-Plate Spline RBF particular solutions (MPS / DRM). | [Poisson BEM Theory Report](poisson_bem_solver_cpp/docs/Poisson_BEM_Theory_Report.md) |
| **`mpi_bem_solver_cpp/`** | Refactored single-pass (`integrate_element_pack`) and irrep-direct (`integrate_irrep_element_pack`) kernel architecture with **MPI** parallelization across both geometric assembly (`SharedGeometry` / `IrrepDirect`), $d_\nu^3$-weighted irrep solves (BEM + RBF), and interior field grid evaluation. | [MPI Architecture Report](mpi_bem_solver_cpp/docs/MPI_BEM_Architecture_Report.md) |

## Building & Testing

Each subproject is an independent CMake (C++17) project:

```bash
# Example: build & test any of the three folders
cd bem_solver_cpp            # or poisson_bem_solver_cpp / mpi_bem_solver_cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure
```

For `mpi_bem_solver_cpp`, CMake automatically links against system MPI (`OpenMPI`, `MPICH`, `Intel MPI`, or `MS-MPI`) when installed (`mpirun -np 4 ./build/mpi_bem_demo` or `mpiexec -n 4 .\build\mpi_bem_demo.exe`), and falls back to a bundled multi-threaded MPI-3 test shim when no system MPI SDK is present.

## Reference

- J. Lobry & C. Broche, *"Geometrical symmetry in the boundary element method"*, *Engineering Analysis with Boundary Elements* **14** (1994) 229–238.
