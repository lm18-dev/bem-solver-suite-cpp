# MPI-Parallel 2D Laplace & Poisson BEM Solver: Kernel Refactoring & Symmetry-Based Parallelization Report

This report documents the refactored kernel call architecture and the MPI parallelization strategy implemented in `mpi_bem_solver_cpp`, leveraging **J. Lobry & C. Broche (1994)** group-theoretic symmetry reduction across both the BEM boundary assembly/solve and the Poisson RBF particular-solution stage.

---

## 1. Kernel Call Refactoring: Single-Pass & Irrep-Direct Evaluators

In a scalar kernel architecture, evaluating $H, G, W, V$ separately for every local shape function $c \in \{\text{Start}, \text{Mid}, \text{End}\}$ recomputes the exact same Gauss-point geometry (`eval_point`, `eval_tangent`, `abs_J`, `find_N`, $\|\mathbf{r}\|$, $\ln(|\mathbf{r}|/R_0)$) up to **12 times per element**.

In [kernels.hpp](file:///C:/Users/monti/.gemini/antigravity/scratch/mpi_bem_solver_cpp/include/bem/kernels.hpp) and [kernels.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/mpi_bem_solver_cpp/src/kernels.cpp), kernel invocation is redesigned into two batched, symmetry-aware entry points:

| New Kernel Entry Point | Return Type | What It Computes in One Call | Primary MPI Use Case |
| :--- | :--- | :--- | :--- |
| `integrate_element_pack(...)` | `ElementKernelPack` | All local shape functions (`Start`, `[Mid]`, `End`) and all active kernels (`H`, `G`, plus `W`, `V` for Poisson) in **one shared quadrature pass** (exact singular formulas, adaptive near-singular bisection, or Gauss-Legendre). | `MpiAssemblyMode::SharedGeometry` (all $P$ ranks split $(g, e)$ pairs) & interior domain evaluation. |
| `integrate_irrep_element_pack(...)` | `IrrepElementKernelPack` | Lobry & Broche Eq. (9) $d_\nu \times d_\nu$ symmetrized element integrals over all $g \in G$ for **one specific irrep $\nu$** in one call. | `MpiAssemblyMode::IrrepDirect` (each rank assembles only its assigned irreps with zero matrix MPI traffic). |

---

## 2. Two-Level MPI Parallelization Architecture

Because group-theoretic reduction decomposes a symmetric 2D Laplace/Poisson problem into $K$ completely **independent** irreducible-representation subproblems $\bigoplus_{\nu=1}^K \text{BEM}^{(\nu)}$ (and $K$ independent RBF saddle-point subproblems $\bigoplus_{\nu=1}^K \text{RBF}^{(\nu)}$ for general non-harmonic forcing), MPI parallelism applies cleanly at every stage:

```mermaid
flowchart TD
    IN["Boundary Mesh Gamma_0 + BCs + Forcing f + SymmetryGroup G"] --> MODE{"MpiAssemblyMode"}
    MODE -->|"SharedGeometry (Default)"| SG1["Phase 1: All P ranks split (g, e) pairs<br/>Call integrate_element_pack() once per pair<br/>MPI_Allreduce geometric tensors H,G,[W,V]"]
    MODE -->|"IrrepDirect (Zero Matrix Traffic)"| ID1["Phase 1: Each rank owns load-balanced irreps<br/>Call integrate_irrep_element_pack() for owned irreps<br/>Rank owning A1 broadcasts c_free (N0 doubles)"]
    SG1 --> P2["Phase 2: d_nu^3 Load-Balanced Irrep Solve<br/>Each rank runs stabilizer projection + LU + solve<br/>for ONLY its assigned irreps (A1, A2, ..., E1, E2)"]
    ID1 --> P2
    P2 --> P3["Phase 3: Global Fourier Synthesis<br/>Single MPI_Allreduce of 2*n_G*N0 complex values"]
    P3 --> DOM["Phase 4: Parallel Interior Grid Evaluation<br/>find_BEM_domain_batch_mpi / find_poisson_domain_batch_mpi"]
```

### 2.1 Weighted Irrep Load Balancing (`assign_irreps_to_ranks`)

Dense LU factorization for an irrep of dimension $d_\nu$ costs $O((d_\nu N_0)^3)$, so a 2D irrep ($d_\nu = 2$) takes $\sim 8\times$ more flops than a 1D irrep ($d_\nu = 1$). `assign_irreps_to_ranks` sorts irreps by descending $d_\nu$ and greedily assigns each irrep to the rank with minimum accumulated $d_\nu^3$ load. For example, on $D_6$ (order 12, 6 irreps) across 4 MPI ranks:
- **Rank 0:** $E_1$ ($d = 2$, load $= 8$)
- **Rank 1:** $E_2$ ($d = 2$, load $= 8$)
- **Rank 2:** $A_1, B_1$ ($d = 1 + 1$, load $= 2$)
- **Rank 3:** $A_2, B_2$ ($d = 1 + 1$, load $= 2$)

### 2.2 Comparing `SharedGeometry` vs. `IrrepDirect`

- **`MpiAssemblyMode::SharedGeometry` (default):**
  - Every element integral over $(g, e)$ is computed **only once** across the entire MPI communicator (rather than repeated per irrep), and Phase 1 scales linearly across **all $P$ ranks** even when $P > K$.
  - Exchanges $O(n_G N_0^2)$ geometric doubles via `MPI_Allreduce`.
- **`MpiAssemblyMode::IrrepDirect`:**
  - Each rank calls `integrate_irrep_element_pack` directly for ONLY its assigned irreps — **zero $O(n_G N_0^2)$ tensors are ever allocated or sent over MPI**.
  - The rank owning the trivial irrep $A_1$ ($\nu = 0$, $D \equiv 1$) extracts the exact geometric free-term $c_i = \sum_k H^{(A_1)}_{ik}$ automatically and shares those $N_0$ doubles via one `MPI_Bcast`.
  - Ideal for distributed-memory clusters with large $N_0$ or high network latency.

### 2.3 Parallel Poisson RBF Particular Solution & Parallel Interior Batch Evaluation

- **General Non-Harmonic Poisson (`ParticularSolution::fit_symmetric_mpi`):** distributes the $K$ independent Augmented Quartic TPS RBF irrep saddle-point blocks across MPI ranks using the exact same `assign_irreps_to_ranks` load balancer, combining partial Fourier synthesis via a single `MPI_Allreduce`.
- **Interior Field Grids (`find_BEM_domain_batch_mpi`, `find_poisson_domain_batch_mpi`):** distributes interior evaluation points round-robin across all $P$ MPI ranks using single-pass `integrate_element_pack` calls, merging the evaluated field vector with one `MPI_Allreduce`.

---

## 3. Verification & Parallel Scaling Benchmarks

All **82 multi-rank assertions** in [test_mpi_bem.cpp](file:///C:/Users/monti/.gemini/antigravity/scratch/mpi_bem_solver_cpp/tests/test_mpi_bem.cpp) pass across $P = 1, 2, 3, 4$ concurrent ranks (`0.07 s` via CTest):

### 3.1 Multi-Rank Bit-Level / Machine-Precision Equivalence

| Benchmark | Ranks $P$ | `|Shared - Serial|` | `|Direct - Serial|` | `|Exact Error|` |
| :--- | :---: | :---: | :---: | :---: |
| $D_6$ Complex Harmonic Poisson (Mixed BC, 6 irreps) | 1 | `0.00e+00` | `6.03e-14` | `8.86e-05` |
| $D_6$ Complex Harmonic Poisson (Mixed BC, 6 irreps) | 2 | `9.16e-16` | `6.03e-14` | `8.86e-05` |
| $D_6$ Complex Harmonic Poisson (Mixed BC, 6 irreps) | 3 | `8.90e-16` | `6.03e-14` | `8.86e-05` |
| $D_6$ Complex Harmonic Poisson (Mixed BC, 6 irreps) | 4 | `8.90e-16` | `6.03e-14` | `8.86e-05` |
| $D_3$ Table-2 General Complex Non-Harmonic Poisson | 4 | `3.03e-16` | `1.89e-16` | `7.04e-06` |

### 3.2 Strong Scaling on $D_6$ General Non-Harmonic Poisson ($N = 192$ Quadratic Nodes, Demo)

| MPI Ranks $P$ | `SharedGeometry` Time | Speedup | `IrrepDirect` Time | Speedup | `|Shared - Direct|` | `|Exact Error|` |
| :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `16.77 ms` | `1.00x` | `20.67 ms` | `1.00x` | `1.78e-15` | `2.11e-06` |
| **2** | `11.42 ms` | **`1.47x`** | `12.98 ms` | **`1.59x`** | `1.55e-15` | `2.11e-06` |
| **4** | `10.30 ms` | **`1.63x`** | `11.62 ms` | **`1.78x`** | `2.33e-15` | `2.11e-06` |

*(Note: For $D_6$, the theoretical Amdahl ceiling for pure irrep-level LU factorization is $(4\cdot 1^3 + 2\cdot 2^3) / 2^3 = 2.50\times$ because the largest single irrep $E_1$ or $E_2$ represents 40% of total LU flops; higher-order groups like $D_{12}$ or $D_{48}$ expose proportionally more parallel irreps!)*

---

## 4. Building with System MPI (OpenMPI / MPICH / MS-MPI)

All solver source files use pure standard `<mpi.h>` calls (`MPI_Init`, `MPI_Finalize`, `MPI_Comm_rank`, `MPI_Comm_size`, `MPI_Allreduce`, `MPI_Bcast`, `MPI_Barrier`, `MPI_Wtime`).

- **On Linux / macOS / HPC clusters (OpenMPI or MPICH):**
  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j
  mpirun -np 4 ./build/mpi_bem_tests
  mpirun -np 4 ./build/mpi_bem_demo
  ```
- **On Windows with Microsoft MPI (MS-MPI):**
  Install MS-MPI runtime + SDK (from an elevated terminal: `winget install Microsoft.msmpi Microsoft.msmpisdk`), then rebuild — CMake automatically detects `MPI::MPI_CXX` and switches from the bundled multi-threaded local test shim to native MS-MPI:
  ```powershell
  cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++
  cmake --build build -j 2
  mpiexec -n 4 .\build\mpi_bem_tests.exe
  mpiexec -n 4 .\build\mpi_bem_demo.exe
  ```
