# LinearAlgebra

[![CI](https://github.com/pmontalb/LinearAlgebra/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pmontalb/LinearAlgebra/actions/workflows/ci.yml)

A modern **C++20** templated dense, sparse, and tridiagonal linear algebra library providing a unified **CPU & GPU** API with zero-overhead compile-time dispatch, custom SIMD kernels, vendor BLAS/LAPACK backends, and non-owning strided views.

## Highlights

- **Unified Host & Device API** — Write generic code parameterized on `la::MemoryDomain` (`Host`, `Device`) with compile-time host/device safety (`la::OnHost<DomainT>()`, `la::OnDevice<DomainT>()`). Element-wise host indexing (`v[i]`, `A(i, j)`) is compile-time disabled on device containers to prevent accidental GPU pointer dereferences.
- **Static & Dynamic Containers with SIMD Padding** — Compile-time fixed-size containers (`la::Vector<double, P, N>`, `la::ColumnWiseMatrix<double, P, R, C>`) use 64-byte-aligned inline stack storage (`std::array`); dynamic containers use aligned heap/device storage with automatic SIMD padding.
- **Zero-Copy Strided Views** — Non-owning `VectorView`, `MatrixView`, `TensorView`, `SparseVectorView`, `SparseMatrixView`, and `SparseTensorView` support `SubVector`, `SubMatrix`, `Row`, `Column`, `Slice`, `Fiber*`, and `TransposeView` without allocations.
- **Hybrid SIMD Kernels + Vendor Backends** — Custom AVX2/AVX-512/NEON SIMD kernels (via `Simd`) beat MKL/OpenBLAS/Eigen on small-to-medium workloads while seamlessly dispatching large operations to Intel oneAPI MKL, OpenBLAS, AMD AOCL, or NVIDIA cuBLAS/cuSPARSE/cuSOLVER.
- **Complete Solver Suite** — Direct dense solvers (PLU, QR, Cholesky, SVD, Least Squares, Damped Least Squares), sparse direct solvers (Intel PARDISO LU, cuSOLVER QR, Thomas & Batched Thomas tridiagonal), and sparse iterative solvers (Jacobi-preconditioned CG and BiCGSTAB).
- **Binary Serialization** — Native NumPy `.npy` / `.npz` I/O (`ToBinaryFile` / `FromBinaryFile`) via `NpyCpp`.
- **High Code Quality** — Built with `-Wall -Wextra -Werror` (exhaustive GCC warnings & Clang `-Weverything`), `-fno-rtti`, `_GLIBCXX_DEBUG`, sanitizers, and **100% line coverage** across the library.

---

## Table of Contents

- [Supported Backends](#supported-backends)
- [Containers & Views](#containers--views)
- [Solvers](#solvers)
- [Examples](#examples)
  - [Dense Vectors, Matrices & Views](#1-dense-vectors-matrices--views)
  - [Dense Linear Solvers](#2-dense-linear-solvers)
  - [CPU & GPU Portability](#3-cpu--gpu-portability)
  - [Sparse Matrices & Solvers](#4-sparse-matrices--solvers)
  - [Tridiagonal Systems](#5-tridiagonal-systems)
  - [3D Tensors & Batched Operations](#6-3d-tensors--batched-operations)
  - [NumPy Serialization](#7-numpy-serialization)
- [Building & Testing](#building--testing)
- [CMake Options](#cmake-options)
- [Microbenchmarks (`double`, Release)](#microbenchmarks-double-release)

---

## Supported Backends

| Memory Domain (`la::MemoryDomain`) | Target | Backend Libraries | CMake Option |
| :--- | :---: | :--- | :--- |
| `la::MemoryDomain::Host` | CPU | Intel oneAPI MKL (BLAS, LAPACK, PARDISO) | `-DLA_USE_MKL=ON` (default) |
| `la::MemoryDomain::Host` | CPU | OpenBLAS + LAPACKE | `-DLA_USE_OPENBLAS=ON` |
| `la::MemoryDomain::Host` | CPU | AMD AOCL (BLIS + libFLAME) | `-DLA_USE_AOCL=ON` |
| `la::MemoryDomain::Host` | CPU | Generic CBLAS / LAPACKE + built-in SIMD kernels | — |
| `la::MemoryDomain::Device` | GPU | NVIDIA CUDA (cuBLAS, cuSPARSE, cuSOLVER, cuRAND, CUB, cuDSS) | `-DLA_USE_CUDA=ON` (default) |

> **Tip — Domain-free aliases:** You don't need to spell out `la::MemoryDomain` on every container or view. Use the `la::host::*` (alias `la::cpu::*`) and `la::device::*` (alias `la::gpu::*`) namespaces instead — e.g. `la::host::Vector<double>`, `la::cpu::Matrix<double>`, `la::device::SparseMatrix<double>`, or `la::gpu::Cube<float>`. They automatically select `la::MemoryDomain::Host` or `la::MemoryDomain::Device` (`defaultHostDomain` / `defaultDeviceDomain`, with `la::device` / `la::gpu` falling back to host when CUDA is disabled), and solvers deduce the element type, extents, and domain automatically via CTAD (e.g. `la::CholeskySolver chol(A);`, `la::PluSolver plu(A);`).

---

## Containers & Views

### Dense (`#include "Dense/Dense.h"` or `#include "LinearAlgebra.h"`)

- **1D:** `la::Vector<T, DomainT, Size = Dynamic>`, `la::VectorView<T, DomainT, Size, Stride>`
- **2D:** `la::Matrix<T, DomainT>` (alias for `la::ColumnWiseMatrix`), `la::ColumnWiseMatrix<T, DomainT, Rows, Cols>`, `la::RowWiseMatrix<T, DomainT, Rows, Cols>`, `la::DenseMatrixView<...>`
- **3D:** `la::Cube<T, DomainT>` (alias for `la::Tensor<T, DomainT, TensorLayout::RowColSlice>`), `la::Tensor<T, DomainT, Layout>` supporting all 6 memory layouts (`RowColSlice`, `ColRowSlice`, `RowSliceCol`, `ColSliceRow`, `SliceRowCol`, `SliceColRow`), and `la::TensorView<...>`
- **Operations:** Level 1/2/3 BLAS (`Dot`, `EuclideanNorm`, `AbsoluteSum`, `Scale`, `ScaledMultiplyAdd`, `Multiply`, `BatchedMultiply`, `KroneckerProduct`, `HadamardProduct`), reductions (`Sum`, `Minimum`, `Maximum`, `AbsoluteMinimum`, `AbsoluteMaximum`), initializers (`Eye`, `LinSpace`, `RandomUniform`, `RandomGaussian`, `RandomShuffle`).

### Sparse & Tridiagonal (`#include "Sparse/Sparse.h"` or `#include "LinearAlgebra.h"`)

- **Sparse Vector:** `la::SparseVector<T, DomainT>`, `la::SparseVectorView<T, DomainT>`
- **Sparse Matrix:** `la::SparseMatrix<T, DomainT, SparseFormat::CSR | CSC>`, `la::SparseMatrixView<...>` (automatic triple sorting & duplicate merging, `ToCsc()` / `ToCsr()`, SpMV, SpMM)
- **Sparse Tensor:** `la::SparseTensor<T, DomainT>`, `la::SparseTensorView<T, DomainT>` (batched CSR SpMV / SpMM)
- **Tridiagonal:** `la::TridiagonalMatrix<T, DomainT>`, `la::StridedTridiagonalMatrices<T, DomainT>`, `la::InterleavedTridiagonalMatrices<T, DomainT>`

---

## Solvers

| Category | Class | Description |
| :--- | :--- | :--- |
| **Dense Direct** | `la::PluSolver` | Partial-pivoting LU factorization & solve |
| **Dense Direct** | `la::QrSolver` | Householder QR / LQ factorization & least-squares solve |
| **Dense Direct** | `la::CholeskySolver` | Cholesky ($LL^T$) factorization for SPD matrices |
| **Dense Direct** | `la::SvdSolver` | Jacobi/LAPACK SVD & rank-revealing pseudo-inverse solve |
| **Dense Direct** | `la::LeastSquaresSolver` | Unified least-squares solver (QR / SVD) |
| **Dense Direct** | `la::DampedLeastSquaresSolver` | Tikhonov / Levenberg-Marquardt damped least-squares |
| **Dense Direct** | `la::LinearEquationSolver` | High-level solver facade selectable by `LinearSystemSolverType` |
| **Sparse Iterative** | `la::sparse::CgSolver` | Jacobi-preconditioned Conjugate Gradient (SPD CSR) |
| **Sparse Iterative** | `la::sparse::BiCgStabSolver` | Jacobi-preconditioned BiCGSTAB (general non-symmetric CSR) |
| **Sparse Direct** | `la::PardisoLuSparseSolver` | Intel oneAPI MKL PARDISO direct sparse LU (`MemoryDomain::Host`) |
| **Sparse Direct** | `la::QrSparseSolver` | NVIDIA cuSOLVER sparse QR (`MemoryDomain::Device`) |
| **Tridiagonal** | `la::TridiagonalSolver` | Thomas algorithm / LAPACK `gttrf`+`gttrs` |
| **Tridiagonal** | `la::BatchedTridiagonalSolver` | Batched GPU tridiagonal solver (`MemoryDomain::Device`) |

---

## Examples

Include the umbrella header in your code:

```cpp
#include "LinearAlgebra.h"
```

### 1. Dense Vectors, Matrices & Views

```cpp
constexpr auto D = la::MemoryDomain::Host; // or la::MemoryDomain::Device

// Dynamic-extent containers
la::Vector<double, D> x = la::LinSpace<double, D>(1.0, 4.0, 4);
la::Vector<double, D> y(4, 2.0);
const double dotProd = la::Dot(x, y);
const double norm2 = la::EuclideanNorm(x);

// Compile-time static-extent containers (inline 64B-aligned stack storage)
la::Vector<double, D, 4> sx(4, 1.5);
la::ColumnWiseMatrix<double, D, 4, 4> sA(4, 4, 0.0);
for (std::size_t i = 0; i < 4; ++i)
    sA(i, i) = 1.0;

// Zero-copy views & slicing
la::Matrix<double, D> A = la::LinSpace<double, D>(1.0, 16.0, 4, 4);
auto sub = A.SubMatrix(1, 2, 1, 2);   // 2x2 non-owning view starting at (1, 1)
sub.Scale(2.0);                       // mutates A in-place
auto col0 = A.Column(0);              // contiguous column VectorView
auto row1 = A.Row(1);                 // strided row VectorView
const auto At = A.TransposeView();    // zero-copy transposed view
```

### 2. Dense Linear Solvers

```cpp
constexpr auto D = la::MemoryDomain::Host;

la::Matrix<double, D> A(3, 3);
A(0, 0) = 4.0; A(0, 1) = 1.0; A(0, 2) = 0.0;
A(1, 0) = 1.0; A(1, 1) = 3.0; A(1, 2) = 1.0;
A(2, 0) = 0.0; A(2, 1) = 1.0; A(2, 2) = 2.0;

la::Matrix<double, D> b(3, 1);
b(0, 0) = 5.0; b(1, 0) = 5.0; b(2, 0) = 3.0;

// Cholesky (SPD)
la::CholeskySolver<la::Dynamic, double, D> chol(A);
la::Matrix<double, D> x(3, 1);
if (chol.Solve(x, b))
{
    // x == [1, 1, 1]^T
}

// PLU, QR, and SVD follow the same pattern
la::PluSolver<la::Dynamic, double, D> plu(A);
la::QrSolver<la::Dynamic, double, D> qr(A);
la::SvdSolver<la::Dynamic, la::Dynamic, double, D> svd(A);
```

### 3. CPU & GPU Portability

The same templated algorithm runs unchanged on CPU (`MemoryDomain::Host`) or GPU (`MemoryDomain::Device`):

```cpp
template<la::MemoryDomain DomainT>
double SolveAndCheck()
{
    la::Matrix<double, DomainT> A(4, 4);
    A.Eye();
    A.Scale(2.0);

    la::Vector<double, DomainT> x(4, 3.0);
    const auto y = A * x;             // GEMV on CPU or cuBLAS on GPU
    return la::EuclideanNorm(y);      // downloads scalar result transparently
}

const double cpuNorm = SolveAndCheck<la::MemoryDomain::Host>();
const double gpuNorm = SolveAndCheck<la::MemoryDomain::Device>();
```

### 4. Sparse Matrices & Solvers

```cpp
constexpr auto D = la::MemoryDomain::Host;
using Sm = la::SparseMatrix<double, D, la::SparseFormat::CSR>;

// Construct from (row, col, value) triples (automatically sorted & merged)
std::vector<Sm::SparseKeyValueTriple> triples {
    { 0, 0, 4.0 }, { 0, 1, -1.0 },
    { 1, 0, -1.0 }, { 1, 1, 4.0 }, { 1, 2, -1.0 },
    { 2, 1, -1.0 }, { 2, 2, 4.0 }
};
const Sm A(triples, 3, 3);
const la::Vector<double, D> b(std::vector<double> { 3.0, 2.0, 3.0 });

// Iterative Conjugate Gradient (SPD)
la::sparse::CgSolver<double, D> cg(A, /*maxIterations=*/100, /*tolerance=*/1e-12);
la::Vector<double, D> x(3, 0.0);
cg.Solve(x, b);

// Iterative BiCGSTAB (general non-symmetric)
la::sparse::BiCgStabSolver<double, D> bicg(A, 100, 1e-12);
bicg.Solve(x, b);

// Direct sparse LU via Intel MKL PARDISO
la::PardisoLuSparseSolver<double, D> pardiso;
pardiso.Precompute(A);
const auto sol = pardiso.Solve(b.AsMatrix());
```

### 5. Tridiagonal Systems

```cpp
constexpr auto D = la::MemoryDomain::Host;
using Tdm = la::TridiagonalMatrix<double, D>;

// Rows are { lower, diagonal, upper }
const Tdm T({
    {  0.0, 4.0, -1.0 },
    { -1.0, 4.0, -1.0 },
    { -1.0, 4.0,  0.0 }
});

la::Matrix<double, D> rhs(3, 1);
rhs(0, 0) = 3.0; rhs(1, 0) = 2.0; rhs(2, 0) = 3.0;

la::TridiagonalSolver<double, D> solver;
solver.Precompute(T);
const auto x = solver.Solve(rhs); // x == [1, 1, 1]^T
```

### 6. 3D Tensors & Batched Operations

```cpp
constexpr auto D = la::MemoryDomain::Host; // or la::MemoryDomain::Device

la::Cube<double, D> A(4, 4, 8, 1.0); // 8 slices of 4x4 matrices
la::Cube<double, D> B(4, 4, 8, 2.0);

const auto C = A.BatchedMultiply(B); // C[k] = A[k] * B[k] for k = 0..7
const auto sum = C.SliceWiseSum();   // 4x4 matrix = sum_k C[k]
```

### 7. NumPy Serialization

```cpp
constexpr auto D = la::MemoryDomain::Host;

la::Matrix<double, D> A = la::LinSpace<double, D>(0.0, 11.0, 3, 4);
A.ToBinaryFile("matrix.npy");

la::Matrix<double, D> loaded;
loaded.FromBinaryFile("matrix.npy");
```

---

## Building & Testing

### Prerequisites

- **C++20 compiler:** GCC 13+ / 15+, Clang 18+ / 23+, or Intel oneAPI `icpx`
- **CMake 3.28+** & **Ninja**
- At least one CPU BLAS/LAPACK backend (Intel oneAPI MKL, OpenBLAS, or AMD AOCL)
- *(Optional)* **NVIDIA CUDA Toolkit** (`nvcc`, cuBLAS, cuSPARSE, cuSOLVER, cuRAND)
- **GoogleTest** (system package or built from source automatically under `_GLIBCXX_DEBUG` / MSan)

### Configure, Build & Test via CMake Presets

```bash
# GCC Release (MKL + CUDA by default)
cmake --preset=gcc-release
cmake --build --preset=gcc-release -j
ctest --preset=gcc-release --output-on-failure

# GCC Debug (with _GLIBCXX_DEBUG + _GLIBCXX_DEBUG_PEDANTIC)
cmake --preset=gcc-debug
cmake --build --preset=gcc-debug -j
ctest --preset=gcc-debug --output-on-failure

# Clang Release (-Weverything -Werror)
cmake --preset=clang-release
cmake --build --preset=clang-release -j
ctest --preset=clang-release --output-on-failure

# GCC Coverage (with gcovr HTML report)
cmake --preset=gcc-coverage
cmake --build --preset=gcc-coverage -j
ctest --preset=gcc-coverage --output-on-failure
```

To run multiple presets in batch (including coverage reports), use `build.py`:

```bash
python3 build.py --dir . --filter gcc-release --debug 2
```

### Using in Another CMake Project

```cmake
add_subdirectory(LinearAlgebra)

target_link_libraries(my_target PRIVATE
    LinearAlgebraCore
    LinearAlgebraMkl      # or LinearAlgebraOpenBlas / LinearAlgebraAocl
    LinearAlgebraCuda     # optional GPU backend
)
```

---

## CMake Options

| Option | Default | Description |
| :--- | :---: | :--- |
| `LA_USE_MKL` | `ON` | Enable Intel oneAPI MKL CPU backend |
| `LA_USE_OPENBLAS` | `OFF` | Enable OpenBLAS + LAPACKE CPU backend |
| `LA_USE_AOCL` | `OFF` | Enable AMD AOCL (BLIS + libFLAME) CPU backend |
| `LA_USE_CUDA` | `ON` | Enable NVIDIA CUDA (cuBLAS / cuSPARSE / cuSOLVER) GPU backend |
| `LA_USE_EIGEN` | `OFF` | Enable Eigen comparison target for microbenchmarks |
| `LA_DISPATCH_L1` | `AUTO` | Level 1 BLAS dispatch mode (`AUTO`, `KERNEL`, `BACKEND`) |
| `LA_DISPATCH_L2` | `AUTO` | Level 2 BLAS dispatch mode (`AUTO`, `KERNEL`, `BACKEND`) |
| `LA_DISPATCH_L3` | `AUTO` | Level 3 BLAS dispatch mode (`AUTO`, `KERNEL`, `BACKEND`) |
| `LA_DISPATCH_LAPACK` | `AUTO` | LAPACK dispatch mode (`AUTO`, `KERNEL`, `BACKEND`) |
| `LANGUAGES_CUDA_SERIALIZE_TESTS` | `ON` | Serialize GPU unit tests via `RESOURCE_LOCK gpu` to avoid GPU contention |

---

## Microbenchmarks (`double`, Release)

Measured with `Profiler` (`KernelMicrobenchmarksMkl`, `KernelMicrobenchmarksOpenBlas`, `KernelMicrobenchmarksEigen`, warmed up, batched via `nIterationsPerCycle`):
- **CPU**: **13th Gen Intel(R) Core(TM) i9-13900K** (x86_64, 24 cores / 32 threads; ISA: `SSE4_2, AVX, AVX2, FMA, F16C, AVX_VNNI`; L1d: 896 KiB (24 instances), L2: 32 MiB (12 instances), L3: 36 MiB (1 instance))
- **GPU**: **NVIDIA GeForce RTX 4070 SUPER** (Ada Lovelace, Compute Capability `8.9`, 12282 MiB, Compute Mode: `Default`, Driver `595.99.02`)
- **Static vs Dynamic**: `(Static)` uses compile-time static-extent containers (`la::Vector<double, P, N>`, `la::ColumnWiseMatrix<double, P, N, N>`) backed by 64-byte-aligned inline `std::array` storage (`N <= 64`); `(Dyn)` uses dynamic-extent heap-allocated containers (`N <= 8192`).
- **Level 1 / Level 2 / Tridiagonal / Dense LAPACK / Sparse**: single-threaded CPU (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1`, pinned to P-core 0 via `taskset -c 0`) + GPU (`cuBLAS`/`cuSOLVER`).
- **Level 3 GEMM**: multi-threaded CPU + GPU (`cuBLAS`).
- **Kernel** & **MKL**: GCC 15.2.0 (`-O3 -march=native`), Intel oneAPI MKL 2026.2 (`TridiagSolve` uses `ddtsvb`).
- **OpenBLAS**: GCC 15.2.0 (`gcc-release`).
- **Eigen**: Eigen 5.0.1-dev (`submodules/Eigen`, GCC 15.2.0, `-O3 -march=native`).
- **cuBLAS**: CUDA 12.4 (`cuBLAS` / `cuSOLVER`, device-resident buffers, `cudaDeviceSynchronize()` per call).

Bold indicates the **minimum** value in each row (lowest Mean, lowest Mode, lowest StdDev).

### Level 1 BLAS

#### Dot (`cblas_ddot` / `cublasDdot`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | **0.53 ns** | 0.54 ns | 7.95 ns | 7.36 ns | 3.83 ns | 3.49 ns | 0.55 ns | 0.74 ns | 15.12 us |
|   | Mode | **0.55 ns** | **0.55 ns** | 7.53 ns | 7.22 ns | 3.98 ns | 3.37 ns | **0.55 ns** | 0.74 ns | 15.51 us |
|   | StdDev | 0.02 ns | **0.01 ns** | 1.54 ns | 0.62 ns | 1.70 ns | 0.54 ns | **0.01 ns** | **0.01 ns** | 1.97 us |
| 3 | Mean | 0.56 ns | 0.81 ns | 7.24 ns | 7.36 ns | 3.64 ns | 4.16 ns | **0.55 ns** | 0.91 ns | 15.43 us |
|   | Mode | 0.56 ns | 0.82 ns | 7.31 ns | 7.20 ns | 3.66 ns | 4.51 ns | **0.55 ns** | 0.88 ns | 15.35 us |
|   | StdDev | **0.01 ns** | 0.02 ns | 0.09 ns | 0.67 ns | 0.94 ns | 0.56 ns | **0.01 ns** | 0.23 ns | 0.28 us |
| 4 | Mean | 0.56 ns | 1.03 ns | 6.97 ns | 7.41 ns | 3.93 ns | 4.43 ns | **0.55 ns** | 1.00 ns | 15.37 us |
|   | Mode | 0.58 ns | 1.05 ns | 6.81 ns | 6.90 ns | 3.80 ns | 3.76 ns | **0.57 ns** | 1.06 ns | 15.36 us |
|   | StdDev | **0.03 ns** | 0.22 ns | 0.44 ns | 1.40 ns | 0.81 ns | 1.18 ns | **0.03 ns** | 0.31 ns | 0.09 us |
| 5 | Mean | **0.55 ns** | 1.39 ns | 7.48 ns | 7.68 ns | 3.98 ns | 4.07 ns | 0.56 ns | 1.37 ns | 15.44 us |
|   | Mode | **0.55 ns** | 1.40 ns | 7.33 ns | 7.17 ns | 3.90 ns | 3.94 ns | 0.56 ns | 1.37 ns | 15.37 us |
|   | StdDev | **0.01 ns** | 0.22 ns | 0.37 ns | 1.50 ns | 0.24 ns | 0.52 ns | **0.01 ns** | 0.02 ns | 0.25 us |
| 6 | Mean | 0.75 ns | 1.45 ns | 7.40 ns | 7.35 ns | 4.08 ns | 4.65 ns | **0.66 ns** | 1.35 ns | 15.47 us |
|   | Mode | 0.75 ns | 1.43 ns | 7.29 ns | 7.01 ns | 4.08 ns | 4.12 ns | **0.66 ns** | 1.23 ns | 15.36 us |
|   | StdDev | **0.01 ns** | 0.34 ns | 2.04 ns | 0.80 ns | **0.01 ns** | 0.85 ns | 0.02 ns | 0.32 ns | 0.31 us |
| 7 | Mean | 0.84 ns | 1.63 ns | 7.16 ns | 7.13 ns | 4.36 ns | 4.26 ns | **0.82 ns** | 1.52 ns | 15.36 us |
|   | Mode | 0.84 ns | 1.71 ns | 7.21 ns | 7.21 ns | 4.36 ns | 4.25 ns | **0.82 ns** | 1.53 ns | 15.36 us |
|   | StdDev | **0.01 ns** | 0.35 ns | 0.48 ns | 0.09 ns | 0.79 ns | **0.01 ns** | **0.01 ns** | 0.03 ns | 0.07 us |
| 8 | Mean | **0.56 ns** | 1.12 ns | 7.07 ns | 7.14 ns | 4.37 ns | 4.28 ns | **0.56 ns** | 1.09 ns | 15.36 us |
|   | Mode | 0.56 ns | 1.13 ns | 7.06 ns | 7.17 ns | 4.47 ns | 4.12 ns | **0.55 ns** | 1.00 ns | 15.36 us |
|   | StdDev | 0.02 ns | 0.25 ns | 0.32 ns | 0.47 ns | 0.38 ns | 0.55 ns | **0.01 ns** | 0.24 ns | 0.06 us |
| 9 | Mean | 0.76 ns | 1.50 ns | 7.52 ns | 8.16 ns | 4.65 ns | 4.28 ns | **0.75 ns** | 1.28 ns | 15.33 us |
|   | Mode | **0.74 ns** | 1.51 ns | 7.51 ns | 7.83 ns | 4.76 ns | 4.30 ns | 0.75 ns | 1.27 ns | 15.37 us |
|   | StdDev | 0.02 ns | 0.21 ns | 0.05 ns | 1.42 ns | 0.97 ns | 0.35 ns | **0.01 ns** | 0.36 ns | 0.16 us |
| 10 | Mean | **0.77 ns** | 1.62 ns | 7.53 ns | 7.52 ns | 4.58 ns | 4.68 ns | 0.96 ns | 1.54 ns | 16.14 us |
|   | Mode | **0.76 ns** | 1.63 ns | 7.54 ns | 7.21 ns | 4.55 ns | 4.50 ns | 0.95 ns | 1.39 ns | 15.34 us |
|   | StdDev | **0.01 ns** | 0.18 ns | 0.44 ns | 0.83 ns | 0.94 ns | 0.73 ns | 0.22 ns | 0.37 ns | 2.55 us |
| 16 | Mean | 0.86 ns | 1.90 ns | 7.21 ns | 7.61 ns | 4.76 ns | 4.62 ns | **0.85 ns** | 1.84 ns | 15.70 us |
|   | Mode | 0.85 ns | 1.97 ns | 7.07 ns | 7.39 ns | 4.70 ns | 4.61 ns | **0.84 ns** | 1.86 ns | 15.34 us |
|   | StdDev | **0.01 ns** | 0.75 ns | 0.73 ns | 0.89 ns | 0.76 ns | **0.01 ns** | **0.01 ns** | 0.27 ns | 2.45 us |
| 32 | Mean | **1.52 ns** | 2.56 ns | 7.33 ns | 7.25 ns | 5.10 ns | 5.20 ns | 1.55 ns | 2.45 ns | 15.50 us |
|   | Mode | **1.52 ns** | 2.60 ns | 7.33 ns | 7.08 ns | 5.07 ns | 5.03 ns | 1.55 ns | 2.11 ns | 15.37 us |
|   | StdDev | **0.01 ns** | 0.23 ns | 0.03 ns | 0.99 ns | 0.81 ns | 0.67 ns | **0.01 ns** | 0.45 ns | 0.29 us |
| 64 | Mean | **2.72 ns** | 3.41 ns | 7.78 ns | 7.70 ns | 6.25 ns | 6.14 ns | **2.72 ns** | 3.59 ns | 15.40 us |
|   | Mode | **2.71 ns** | 3.01 ns | 7.79 ns | 7.71 ns | 6.18 ns | 6.14 ns | 2.72 ns | 3.59 ns | 15.36 us |
|   | StdDev | 0.02 ns | 1.02 ns | **0.01 ns** | 0.14 ns | 0.91 ns | 0.53 ns | 0.02 ns | 0.03 ns | 0.16 us |
| 128 | Mean | - | **5.50 ns** | - | 9.01 ns | - | 8.31 ns | - | 5.84 ns | 15.37 us |
|   | Mode | - | **5.13 ns** | - | 8.96 ns | - | 8.32 ns | - | 5.84 ns | 15.36 us |
|   | StdDev | - | 0.92 ns | - | 0.42 ns | - | 0.42 ns | - | **0.02 ns** | 0.12 us |
| 256 | Mean | - | **9.93 ns** | - | 13.23 ns | - | 12.83 ns | - | 10.01 ns | 15.58 us |
|   | Mode | - | **9.55 ns** | - | 13.18 ns | - | 12.76 ns | - | 9.97 ns | 15.34 us |
|   | StdDev | - | 2.49 ns | - | 0.61 ns | - | **0.33 ns** | - | 0.36 ns | 0.49 us |
| 512 | Mean | - | **19.90 ns** | - | 23.22 ns | - | 22.54 ns | - | 20.78 ns | 15.36 us |
|   | Mode | - | **19.47 ns** | - | 23.12 ns | - | 22.48 ns | - | 20.73 ns | 15.36 us |
|   | StdDev | - | 2.25 ns | - | **0.50 ns** | - | 1.17 ns | - | 2.24 ns | 0.09 us |
| 1024 | Mean | - | **42.18 ns** | - | 43.83 ns | - | 44.12 ns | - | 43.97 ns | 15.41 us |
|   | Mode | - | **36.74 ns** | - | 43.86 ns | - | 44.09 ns | - | 43.92 ns | 15.38 us |
|   | StdDev | - | 7.76 ns | - | 0.11 ns | - | 0.22 ns | - | **0.10 ns** | 0.31 us |
| 2048 | Mean | - | **73.54 ns** | - | 90.87 ns | - | 90.68 ns | - | 90.71 ns | 15.38 us |
|   | Mode | - | **70.79 ns** | - | 90.50 ns | - | 90.24 ns | - | 90.52 ns | 15.36 us |
|   | StdDev | - | 9.33 ns | - | 5.61 ns | - | **1.01 ns** | - | 1.96 ns | 0.05 us |
| 4096 | Mean | - | 319.47 ns | - | 309.20 ns | - | 298.11 ns | - | **289.24 ns** | 15.38 us |
|   | Mode | - | 292.13 ns | - | 306.32 ns | - | 293.71 ns | - | **287.85 ns** | 15.36 us |
|   | StdDev | - | 42.37 ns | - | 22.62 ns | - | 29.42 ns | - | **6.89 ns** | 0.13 us |
| 8192 | Mean | - | 607.38 ns | - | 605.95 ns | - | 590.03 ns | - | **580.57 ns** | 15.38 us |
|   | Mode | - | 586.96 ns | - | 603.08 ns | - | 584.41 ns | - | **577.84 ns** | 15.36 us |
|   | StdDev | - | 71.44 ns | - | 23.09 ns | - | 59.95 ns | - | **22.63 ns** | 0.07 us |

#### Euclidean Norm (`cblas_dnrm2` / `cublasDnrm2`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | 1.18 ns | 1.19 ns | 48.17 ns | 57.28 ns | 2.11 ns | 2.22 ns | **1.15 ns** | 1.16 ns | 29.18 us |
|   | Mode | 1.18 ns | 1.19 ns | 55.75 ns | 57.03 ns | 2.14 ns | 2.27 ns | **1.15 ns** | 1.16 ns | 29.10 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 8.26 ns | 0.74 ns | 0.36 ns | 1.05 ns | **0.01 ns** | 0.04 ns | 0.60 us |
| 3 | Mean | 1.19 ns | 1.19 ns | 37.76 ns | 58.16 ns | 2.28 ns | 2.28 ns | **1.15 ns** | **1.15 ns** | 29.11 us |
|   | Mode | 1.19 ns | 1.19 ns | 34.81 ns | 57.91 ns | 2.28 ns | 2.28 ns | 1.16 ns | **1.14 ns** | 29.09 us |
|   | StdDev | 0.01 ns | 0.01 ns | 4.18 ns | 1.93 ns | 0.02 ns | 0.01 ns | **0.00 ns** | 0.26 ns | 0.36 us |
| 4 | Mean | 1.19 ns | 1.22 ns | 55.33 ns | 57.24 ns | 2.46 ns | 2.46 ns | 1.19 ns | **1.16 ns** | 29.47 us |
|   | Mode | 1.21 ns | 1.21 ns | 54.38 ns | 57.01 ns | 2.46 ns | 2.46 ns | 1.21 ns | **1.16 ns** | 29.08 us |
|   | StdDev | 0.02 ns | 0.06 ns | 5.27 ns | 0.75 ns | **0.01 ns** | 0.02 ns | 0.30 ns | 0.04 ns | 0.63 us |
| 5 | Mean | 1.20 ns | 1.26 ns | 44.22 ns | 58.21 ns | 2.66 ns | 2.71 ns | **1.16 ns** | 1.36 ns | 29.26 us |
|   | Mode | 1.20 ns | 1.26 ns | 42.01 ns | 58.06 ns | 2.66 ns | 2.71 ns | **1.16 ns** | 1.35 ns | 28.66 us |
|   | StdDev | **0.01 ns** | 0.02 ns | 7.26 ns | 0.91 ns | **0.01 ns** | **0.01 ns** | **0.01 ns** | 0.02 ns | 0.57 us |
| 6 | Mean | **1.21 ns** | 1.32 ns | 56.39 ns | 58.07 ns | 3.09 ns | 3.06 ns | 1.31 ns | 1.37 ns | 31.43 us |
|   | Mode | **1.21 ns** | 1.33 ns | 56.22 ns | 57.88 ns | 3.06 ns | 3.06 ns | 1.36 ns | 1.37 ns | 31.29 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 1.92 ns | 0.75 ns | 0.70 ns | **0.01 ns** | 0.53 ns | **0.01 ns** | 2.34 us |
| 7 | Mean | 1.20 ns | 1.42 ns | 57.41 ns | 58.94 ns | 3.24 ns | 3.49 ns | **1.17 ns** | 1.46 ns | 30.35 us |
|   | Mode | 1.21 ns | 1.41 ns | 57.50 ns | 58.71 ns | 3.25 ns | 3.52 ns | **1.16 ns** | 1.47 ns | 29.29 us |
|   | StdDev | **0.01 ns** | 0.03 ns | 1.03 ns | 1.56 ns | 0.02 ns | 0.50 ns | **0.01 ns** | **0.01 ns** | 3.57 us |
| 8 | Mean | 1.20 ns | 1.21 ns | 57.25 ns | 55.96 ns | 3.07 ns | 3.14 ns | **1.16 ns** | 1.18 ns | 30.13 us |
|   | Mode | 1.21 ns | 1.24 ns | 57.18 ns | 55.14 ns | 3.06 ns | 3.17 ns | **1.17 ns** | **1.17 ns** | 30.28 us |
|   | StdDev | **0.00 ns** | 0.21 ns | 0.68 ns | 1.70 ns | 0.02 ns | 0.46 ns | **0.00 ns** | 0.06 ns | 0.53 us |
| 9 | Mean | 1.21 ns | 1.41 ns | 60.55 ns | 61.42 ns | 3.29 ns | 3.36 ns | **1.17 ns** | 1.53 ns | 28.36 us |
|   | Mode | 1.21 ns | 1.41 ns | 59.94 ns | 61.13 ns | 3.29 ns | 3.36 ns | **1.17 ns** | 1.52 ns | 28.28 us |
|   | StdDev | 0.01 ns | 0.01 ns | 1.53 ns | 2.72 ns | 0.02 ns | 0.02 ns | **0.00 ns** | 0.04 ns | 0.57 us |
| 10 | Mean | 1.20 ns | 1.56 ns | 60.23 ns | 61.47 ns | 3.89 ns | 4.08 ns | **1.17 ns** | 1.63 ns | 28.37 us |
|   | Mode | 1.21 ns | 1.55 ns | 60.18 ns | 61.12 ns | 3.89 ns | 4.17 ns | **1.17 ns** | 1.63 ns | 28.24 us |
|   | StdDev | 0.02 ns | 0.06 ns | 0.75 ns | 1.81 ns | 0.02 ns | 1.25 ns | **0.01 ns** | **0.01 ns** | 0.68 us |
| 16 | Mean | 1.25 ns | 1.49 ns | 58.67 ns | 60.65 ns | 5.62 ns | 5.26 ns | **1.17 ns** | 1.45 ns | 29.35 us |
|   | Mode | 1.25 ns | 1.48 ns | 58.55 ns | 60.26 ns | 5.62 ns | 5.25 ns | **1.17 ns** | 1.45 ns | 29.00 us |
|   | StdDev | **0.01 ns** | 0.03 ns | 0.70 ns | 4.80 ns | 0.06 ns | 0.45 ns | **0.01 ns** | 0.06 ns | 1.83 us |
| 32 | Mean | 1.54 ns | 1.79 ns | 61.98 ns | 62.51 ns | 9.89 ns | 9.61 ns | **1.40 ns** | 1.90 ns | 28.30 us |
|   | Mode | 1.54 ns | 1.79 ns | 61.44 ns | 62.29 ns | 9.96 ns | 9.56 ns | **1.39 ns** | 1.90 ns | 27.86 us |
|   | StdDev | **0.01 ns** | 0.10 ns | 0.91 ns | 1.02 ns | 0.06 ns | 0.09 ns | **0.01 ns** | 0.03 ns | 1.01 us |
| 64 | Mean | 2.29 ns | 2.39 ns | 66.21 ns | 65.80 ns | 18.97 ns | 19.11 ns | **2.21 ns** | 2.64 ns | 31.44 us |
|   | Mode | 2.29 ns | 2.36 ns | 65.61 ns | 65.47 ns | 18.86 ns | 19.08 ns | **2.20 ns** | 2.64 ns | 31.41 us |
|   | StdDev | **0.01 ns** | 0.35 ns | 4.67 ns | 2.47 ns | 0.93 ns | 0.56 ns | 0.03 ns | 0.04 ns | 0.61 us |
| 128 | Mean | - | **4.11 ns** | - | 72.88 ns | - | 30.70 ns | - | 4.22 ns | 32.86 us |
|   | Mode | - | **4.12 ns** | - | 72.36 ns | - | 30.59 ns | - | 4.22 ns | 32.78 us |
|   | StdDev | - | 0.35 ns | - | 2.28 ns | - | 0.62 ns | - | **0.03 ns** | 0.40 us |
| 256 | Mean | - | **8.10 ns** | - | 85.62 ns | - | 53.98 ns | - | 8.35 ns | 32.86 us |
|   | Mode | - | **8.10 ns** | - | 85.18 ns | - | 53.89 ns | - | 8.35 ns | 32.76 us |
|   | StdDev | - | **0.03 ns** | - | 1.61 ns | - | 0.91 ns | - | 0.35 ns | 0.34 us |
| 512 | Mean | - | **14.70 ns** | - | 109.80 ns | - | 100.92 ns | - | 17.43 ns | 41.20 us |
|   | Mode | - | **14.73 ns** | - | 109.48 ns | - | 100.66 ns | - | 17.35 ns | 40.98 us |
|   | StdDev | - | **0.05 ns** | - | 2.52 ns | - | 2.96 ns | - | 0.55 ns | 0.66 us |
| 1024 | Mean | - | **29.83 ns** | - | 135.77 ns | - | 194.00 ns | - | 40.97 ns | 41.08 us |
|   | Mode | - | **29.81 ns** | - | 135.62 ns | - | 193.84 ns | - | 41.00 ns | 40.96 us |
|   | StdDev | - | 0.29 ns | - | 4.41 ns | - | 2.80 ns | - | **0.10 ns** | 0.28 us |
| 2048 | Mean | - | **58.36 ns** | - | 209.58 ns | - | 383.95 ns | - | 87.35 ns | 41.50 us |
|   | Mode | - | **58.12 ns** | - | 209.99 ns | - | 381.01 ns | - | 87.52 ns | 41.08 us |
|   | StdDev | - | 2.08 ns | - | 3.79 ns | - | 20.75 ns | - | **0.14 ns** | 2.53 us |
| 4096 | Mean | - | **124.67 ns** | - | 362.77 ns | - | 755.55 ns | - | 181.49 ns | 41.23 us |
|   | Mode | - | **128.53 ns** | - | 363.13 ns | - | 754.50 ns | - | 180.99 ns | 40.96 us |
|   | StdDev | - | 7.26 ns | - | 5.67 ns | - | 31.20 ns | - | **1.40 ns** | 0.69 us |
| 8192 | Mean | - | **302.01 ns** | - | 649.94 ns | - | 1.56 us | - | 372.69 ns | 41.02 us |
|   | Mode | - | **296.56 ns** | - | 648.42 ns | - | 1.51 us | - | 371.70 ns | 40.96 us |
|   | StdDev | - | 27.36 ns | - | 8.51 ns | - | 0.12 us | - | **7.41 ns** | 0.37 us |

#### Absolute Sum (`cblas_dasum` / `cublasDasum`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | **0.29 ns** | 0.50 ns | 7.51 ns | 7.24 ns | 2.62 ns | 2.62 ns | 0.59 ns | 0.81 ns | 14.91 us |
|   | Mode | **0.29 ns** | 0.51 ns | 7.61 ns | 7.17 ns | 2.61 ns | 2.62 ns | 0.71 ns | 0.81 ns | 15.00 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 0.69 ns | 0.43 ns | **0.01 ns** | **0.01 ns** | 1.24 ns | 0.06 ns | 0.67 us |
| 3 | Mean | **0.43 ns** | 0.62 ns | 7.12 ns | 7.33 ns | 2.98 ns | 2.98 ns | 0.66 ns | 1.02 ns | 15.35 us |
|   | Mode | **0.43 ns** | 0.62 ns | 7.12 ns | 7.31 ns | 2.98 ns | 2.98 ns | 0.66 ns | 1.02 ns | 15.36 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 0.07 ns | 0.08 ns | **0.01 ns** | **0.01 ns** | **0.01 ns** | 0.04 ns | 0.27 us |
| 4 | Mean | **0.45 ns** | 0.71 ns | 6.65 ns | 6.99 ns | 3.32 ns | 3.16 ns | 0.80 ns | 1.19 ns | 15.42 us |
|   | Mode | **0.45 ns** | 0.71 ns | 6.53 ns | 7.01 ns | 3.18 ns | 3.16 ns | 0.80 ns | 1.23 ns | 15.36 us |
|   | StdDev | **0.01 ns** | 0.03 ns | 0.76 ns | 0.05 ns | 0.59 ns | 0.04 ns | **0.01 ns** | 0.42 ns | 0.20 us |
| 5 | Mean | **0.55 ns** | 0.98 ns | 7.20 ns | 7.35 ns | 3.53 ns | 3.53 ns | 0.93 ns | 1.08 ns | 15.56 us |
|   | Mode | **0.55 ns** | 0.97 ns | 7.16 ns | 7.29 ns | 3.53 ns | 3.53 ns | 0.92 ns | 1.08 ns | 15.26 us |
|   | StdDev | **0.01 ns** | 0.04 ns | 0.41 ns | 0.38 ns | **0.01 ns** | 0.03 ns | **0.01 ns** | 0.02 ns | 0.50 us |
| 6 | Mean | **0.74 ns** | 1.02 ns | 7.32 ns | 7.03 ns | 3.90 ns | 3.89 ns | 1.08 ns | 1.33 ns | 15.40 us |
|   | Mode | **0.74 ns** | 1.02 ns | 7.34 ns | 7.01 ns | 3.90 ns | 3.89 ns | 1.07 ns | 1.44 ns | 15.35 us |
|   | StdDev | **0.01 ns** | 0.02 ns | 0.59 ns | 0.39 ns | 0.05 ns | **0.01 ns** | **0.01 ns** | 1.09 ns | 0.23 us |
| 7 | Mean | **0.83 ns** | 1.15 ns | 7.19 ns | 7.16 ns | 4.08 ns | 4.10 ns | 1.22 ns | 1.52 ns | 15.38 us |
|   | Mode | **0.84 ns** | 1.16 ns | 7.26 ns | 7.11 ns | 4.08 ns | 4.12 ns | 1.22 ns | 1.48 ns | 15.36 us |
|   | StdDev | **0.01 ns** | 0.40 ns | 0.38 ns | 0.37 ns | 0.02 ns | 0.35 ns | **0.01 ns** | 0.27 ns | 0.05 us |
| 8 | Mean | **0.52 ns** | 0.78 ns | 6.67 ns | 7.19 ns | 3.11 ns | 2.97 ns | 1.49 ns | 1.71 ns | 15.40 us |
|   | Mode | **0.52 ns** | 0.78 ns | 6.66 ns | 7.20 ns | 3.07 ns | 2.98 ns | 1.37 ns | 1.71 ns | 15.35 us |
|   | StdDev | **0.01 ns** | 0.03 ns | 0.14 ns | 0.39 ns | 0.74 ns | **0.01 ns** | 0.54 ns | 0.03 ns | 0.25 us |
| 9 | Mean | **0.62 ns** | 1.08 ns | 7.85 ns | 7.85 ns | 3.34 ns | 3.34 ns | 1.52 ns | 1.49 ns | 15.36 us |
|   | Mode | **0.63 ns** | 1.08 ns | 7.89 ns | 7.87 ns | 3.35 ns | 3.35 ns | 1.52 ns | 1.50 ns | 15.35 us |
|   | StdDev | **0.01 ns** | 0.07 ns | 0.18 ns | 0.07 ns | **0.01 ns** | 0.02 ns | 0.03 ns | 0.04 ns | 0.15 us |
| 10 | Mean | **0.81 ns** | 1.17 ns | 7.20 ns | 7.47 ns | 3.70 ns | 3.70 ns | 1.68 ns | 1.72 ns | 15.34 us |
|   | Mode | **0.82 ns** | 1.17 ns | 7.18 ns | 7.23 ns | 3.70 ns | 3.70 ns | 1.68 ns | 1.72 ns | 15.36 us |
|   | StdDev | **0.01 ns** | 0.02 ns | 0.08 ns | 0.76 ns | **0.01 ns** | **0.01 ns** | **0.01 ns** | 0.04 ns | 0.12 us |
| 16 | Mean | **1.06 ns** | 1.20 ns | 6.69 ns | 6.90 ns | 3.34 ns | 3.34 ns | 2.52 ns | 2.58 ns | 15.50 us |
|   | Mode | **1.06 ns** | 1.21 ns | 6.65 ns | 6.87 ns | 3.35 ns | 3.34 ns | 2.52 ns | 2.58 ns | 15.34 us |
|   | StdDev | **0.01 ns** | 0.07 ns | 0.37 ns | 0.72 ns | **0.01 ns** | **0.01 ns** | 0.02 ns | 0.02 ns | 0.40 us |
| 32 | Mean | **1.49 ns** | 1.56 ns | 6.44 ns | 6.61 ns | 4.27 ns | 4.27 ns | 4.67 ns | 5.66 ns | 15.38 us |
|   | Mode | **1.49 ns** | 1.56 ns | 6.38 ns | 6.62 ns | 4.31 ns | 4.30 ns | 4.66 ns | 5.66 ns | 15.35 us |
|   | StdDev | **0.01 ns** | 0.06 ns | 0.45 ns | 0.03 ns | 0.41 ns | 0.36 ns | 0.03 ns | 0.35 ns | 0.10 us |
| 64 | Mean | **2.47 ns** | 2.50 ns | 7.47 ns | 7.24 ns | 6.07 ns | 6.07 ns | 9.08 ns | 15.15 ns | 15.45 us |
|   | Mode | **2.46 ns** | 2.49 ns | 7.45 ns | 7.17 ns | 6.07 ns | 6.06 ns | 9.08 ns | 15.09 ns | 15.36 us |
|   | StdDev | **0.01 ns** | 0.03 ns | 0.53 ns | 0.99 ns | **0.01 ns** | **0.01 ns** | 0.03 ns | 0.57 ns | 0.27 us |
| 128 | Mean | - | **4.38 ns** | - | 8.27 ns | - | 9.80 ns | - | 41.45 ns | 15.63 us |
|   | Mode | - | **4.38 ns** | - | 8.27 ns | - | 9.75 ns | - | 41.40 ns | 15.38 us |
|   | StdDev | - | **0.01 ns** | - | 0.03 ns | - | 0.36 ns | - | 1.62 ns | 1.71 us |
| 256 | Mean | - | **8.26 ns** | - | 10.17 ns | - | 10.10 ns | - | 94.35 ns | 15.61 us |
|   | Mode | - | **8.26 ns** | - | 10.19 ns | - | 9.95 ns | - | 93.81 ns | 15.36 us |
|   | StdDev | - | 0.03 ns | - | **0.02 ns** | - | 0.40 ns | - | 3.59 ns | 0.45 us |
| 512 | Mean | - | **16.61 ns** | - | 18.01 ns | - | 17.79 ns | - | 198.86 ns | 15.37 us |
|   | Mode | - | **16.62 ns** | - | 17.96 ns | - | 17.80 ns | - | 198.56 ns | 15.36 us |
|   | StdDev | - | 0.86 ns | - | **0.64 ns** | - | 0.74 ns | - | 3.23 ns | 0.05 us |
| 1024 | Mean | - | **32.20 ns** | - | 38.99 ns | - | 37.94 ns | - | 408.60 ns | 15.36 us |
|   | Mode | - | **32.16 ns** | - | 38.96 ns | - | 37.97 ns | - | 407.96 ns | 15.36 us |
|   | StdDev | - | 0.27 ns | - | 0.17 ns | - | **0.08 ns** | - | 4.72 ns | 0.03 us |
| 2048 | Mean | - | **63.43 ns** | - | 64.66 ns | - | 67.04 ns | - | 829.22 ns | 15.35 us |
|   | Mode | - | **63.32 ns** | - | 64.63 ns | - | 67.52 ns | - | 829.36 ns | 15.36 us |
|   | StdDev | - | 2.16 ns | - | **0.80 ns** | - | 1.17 ns | - | 22.20 ns | 0.05 us |
| 4096 | Mean | - | **126.65 ns** | - | 132.75 ns | - | 129.97 ns | - | 1.67 us | 15.42 us |
|   | Mode | - | **126.21 ns** | - | 132.71 ns | - | 129.80 ns | - | 1.67 us | 15.37 us |
|   | StdDev | - | 8.57 ns | - | **0.24 ns** | - | 0.60 ns | - | 0.03 us | 0.17 us |
| 8192 | Mean | - | **311.89 ns** | - | 334.28 ns | - | 312.55 ns | - | 3.36 us | 15.39 us |
|   | Mode | - | 312.15 ns | - | 333.98 ns | - | **309.35 ns** | - | 3.35 us | 15.36 us |
|   | StdDev | - | **0.66 ns** | - | 0.76 ns | - | 9.64 ns | - | 0.05 us | 0.09 us |

#### AXPY (`cblas_daxpy` / `cublasDaxpy`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | 1.70 ns | **1.69 ns** | 6.17 ns | 6.58 ns | 3.44 ns | 3.46 ns | **1.69 ns** | 1.79 ns | 3.92 us |
|   | Mode | **1.68 ns** | 1.69 ns | 6.21 ns | 6.78 ns | 3.44 ns | 3.45 ns | 1.69 ns | 1.79 ns | 3.88 us |
|   | StdDev | 0.03 ns | 0.03 ns | 0.09 ns | 0.26 ns | 0.02 ns | 0.03 ns | **0.01 ns** | 0.04 ns | 0.14 us |
| 3 | Mean | 1.69 ns | **1.60 ns** | 6.88 ns | 7.26 ns | 3.86 ns | 4.01 ns | 1.72 ns | 1.62 ns | 3.91 us |
|   | Mode | 1.69 ns | **1.60 ns** | 6.83 ns | 7.31 ns | 3.81 ns | 3.73 ns | 1.71 ns | 1.62 ns | 3.89 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 0.44 ns | 0.48 ns | 0.84 ns | 0.74 ns | 0.02 ns | 0.05 ns | 0.11 us |
| 4 | Mean | 1.87 ns | 1.87 ns | 6.61 ns | 6.60 ns | 3.89 ns | 4.09 ns | **1.77 ns** | 1.87 ns | 3.89 us |
|   | Mode | 1.87 ns | 1.87 ns | 6.61 ns | 6.60 ns | 3.89 ns | 3.97 ns | **1.76 ns** | 1.87 ns | 3.89 us |
|   | StdDev | **0.01 ns** | 0.02 ns | 0.04 ns | 0.03 ns | **0.01 ns** | 0.75 ns | 0.43 ns | **0.01 ns** | 0.04 us |
| 5 | Mean | 1.87 ns | 1.86 ns | 6.68 ns | 7.15 ns | 4.19 ns | 4.20 ns | **1.72 ns** | 1.87 ns | 3.91 us |
|   | Mode | 1.87 ns | 1.86 ns | 6.60 ns | 7.13 ns | 4.17 ns | 4.17 ns | **1.71 ns** | 1.86 ns | 3.89 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 0.18 ns | 0.07 ns | 0.03 ns | 0.03 ns | 0.02 ns | **0.01 ns** | 0.05 us |
| 6 | Mean | 1.87 ns | 1.86 ns | 6.79 ns | 6.80 ns | 4.45 ns | 4.49 ns | **1.73 ns** | 1.86 ns | 3.90 us |
|   | Mode | 1.87 ns | 1.86 ns | 6.78 ns | 6.98 ns | 4.43 ns | 4.46 ns | **1.72 ns** | 1.81 ns | 3.90 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 0.02 ns | 0.25 ns | 0.02 ns | 0.03 ns | 0.03 ns | 0.30 ns | 0.06 us |
| 7 | Mean | 1.87 ns | 1.77 ns | 6.96 ns | 6.96 ns | 4.83 ns | 4.71 ns | **1.75 ns** | 1.78 ns | 3.88 us |
|   | Mode | 1.86 ns | 1.77 ns | 6.95 ns | 6.78 ns | 4.82 ns | 4.65 ns | **1.74 ns** | 1.78 ns | 3.86 us |
|   | StdDev | **0.01 ns** | 0.03 ns | 0.02 ns | 0.18 ns | 1.38 ns | 0.05 ns | 0.02 ns | **0.01 ns** | 0.04 us |
| 8 | Mean | 1.88 ns | **1.78 ns** | 6.44 ns | 6.79 ns | 5.03 ns | 5.09 ns | 1.89 ns | 1.92 ns | 3.87 us |
|   | Mode | 1.88 ns | **1.78 ns** | 6.41 ns | 6.78 ns | 5.02 ns | 5.08 ns | 1.88 ns | 1.94 ns | 3.87 us |
|   | StdDev | 0.02 ns | **0.01 ns** | 0.10 ns | 0.06 ns | 0.04 ns | 0.03 ns | 0.02 ns | 0.49 ns | 0.03 us |
| 9 | Mean | 1.88 ns | **1.87 ns** | 7.45 ns | 7.44 ns | 5.43 ns | 5.45 ns | 2.04 ns | **1.87 ns** | 3.90 us |
|   | Mode | 1.88 ns | **1.87 ns** | 7.51 ns | 7.51 ns | 5.37 ns | 5.43 ns | 2.03 ns | **1.87 ns** | 3.88 us |
|   | StdDev | **0.01 ns** | 0.02 ns | 0.13 ns | 0.69 ns | 1.10 ns | 0.03 ns | 0.02 ns | 0.02 ns | 0.05 us |
| 10 | Mean | 1.88 ns | **1.87 ns** | 7.52 ns | 6.64 ns | 6.36 ns | 5.59 ns | 2.18 ns | **1.87 ns** | 3.90 us |
|   | Mode | 1.87 ns | 1.87 ns | 7.56 ns | 6.63 ns | 6.27 ns | 5.58 ns | 2.17 ns | **1.86 ns** | 3.91 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 0.40 ns | 0.07 ns | 0.25 ns | 0.03 ns | **0.01 ns** | 0.02 ns | 0.04 us |
| 16 | Mean | 1.91 ns | **1.88 ns** | 6.61 ns | 6.80 ns | 4.27 ns | 4.27 ns | 3.02 ns | 1.90 ns | 3.86 us |
|   | Mode | 1.89 ns | **1.88 ns** | 6.61 ns | 6.79 ns | 4.26 ns | 4.27 ns | 3.06 ns | 1.89 ns | 3.85 us |
|   | StdDev | 0.04 ns | **0.01 ns** | 0.09 ns | 0.04 ns | 0.03 ns | **0.01 ns** | 0.57 ns | 0.02 ns | 0.03 us |
| 32 | Mean | 2.25 ns | **2.00 ns** | 6.80 ns | 6.96 ns | 4.93 ns | 4.87 ns | 8.31 ns | 2.45 ns | 3.87 us |
|   | Mode | 2.24 ns | **2.00 ns** | 6.79 ns | 6.91 ns | 4.89 ns | 4.82 ns | 8.34 ns | 2.32 ns | 3.84 us |
|   | StdDev | **0.04 ns** | **0.04 ns** | 0.07 ns | 0.83 ns | 0.05 ns | 0.08 ns | 0.06 ns | 0.12 ns | 0.11 us |
| 64 | Mean | 3.30 ns | **3.00 ns** | 7.93 ns | 8.07 ns | 6.09 ns | 6.11 ns | 3.17 ns | 4.06 ns | 3.96 us |
|   | Mode | 3.30 ns | **2.98 ns** | 7.89 ns | 7.92 ns | 6.09 ns | 6.10 ns | 3.17 ns | 3.97 ns | 3.86 us |
|   | StdDev | 0.02 ns | 0.06 ns | 0.91 ns | 0.94 ns | **0.01 ns** | 0.02 ns | 0.03 ns | 0.77 ns | 0.35 us |
| 128 | Mean | - | **5.10 ns** | - | 9.56 ns | - | 8.70 ns | - | 6.99 ns | 3.89 us |
|   | Mode | - | **5.04 ns** | - | 9.55 ns | - | 8.70 ns | - | 6.98 ns | 3.88 us |
|   | StdDev | - | 0.38 ns | - | 0.10 ns | - | 0.40 ns | - | **0.04 ns** | 0.04 us |
| 256 | Mean | - | **9.46 ns** | - | 13.56 ns | - | 13.44 ns | - | 18.91 ns | 3.95 us |
|   | Mode | - | **9.39 ns** | - | 13.51 ns | - | 13.10 ns | - | 18.87 ns | 3.95 us |
|   | StdDev | - | 0.40 ns | - | 0.43 ns | - | 0.66 ns | - | **0.33 ns** | 0.03 us |
| 512 | Mean | - | **21.15 ns** | - | 26.51 ns | - | 30.00 ns | - | 30.96 ns | 3.98 us |
|   | Mode | - | **21.01 ns** | - | 24.97 ns | - | 30.12 ns | - | 31.02 ns | 3.96 us |
|   | StdDev | - | **1.46 ns** | - | 4.24 ns | - | 2.37 ns | - | 1.85 ns | 0.04 us |
| 1024 | Mean | - | **41.59 ns** | - | 45.11 ns | - | 51.37 ns | - | 55.64 ns | 4.03 us |
|   | Mode | - | **41.31 ns** | - | 44.90 ns | - | 51.30 ns | - | 55.75 ns | 3.99 us |
|   | StdDev | - | 1.89 ns | - | 1.72 ns | - | **0.08 ns** | - | 0.42 ns | 0.18 us |
| 2048 | Mean | - | **83.37 ns** | - | 86.75 ns | - | 94.99 ns | - | 103.56 ns | 4.02 us |
|   | Mode | - | **82.97 ns** | - | 85.92 ns | - | 94.84 ns | - | 103.11 ns | 3.99 us |
|   | StdDev | - | **2.00 ns** | - | 6.35 ns | - | 9.37 ns | - | 2.52 ns | 0.04 us |
| 4096 | Mean | - | **263.49 ns** | - | 414.76 ns | - | 312.42 ns | - | 265.68 ns | 4.07 us |
|   | Mode | - | **260.33 ns** | - | 413.10 ns | - | 309.31 ns | - | 265.11 ns | 4.03 us |
|   | StdDev | - | **3.33 ns** | - | 7.79 ns | - | 13.05 ns | - | 7.99 ns | 0.09 us |
| 8192 | Mean | - | **845.54 ns** | - | 863.67 ns | - | 854.16 ns | - | 846.05 ns | 4.05 us |
|   | Mode | - | **841.91 ns** | - | 858.43 ns | - | 848.83 ns | - | 843.17 ns | 4.04 us |
|   | StdDev | - | 22.87 ns | - | 77.34 ns | - | 20.98 ns | - | **14.44 ns** | 0.05 us |

#### Scale (`cblas_dscal` / `cublasDscal`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | **1.68 ns** | 1.69 ns | 7.03 ns | 7.32 ns | 3.86 ns | 4.59 ns | **1.68 ns** | 1.69 ns | 3.88 us |
|   | Mode | **1.68 ns** | **1.68 ns** | 6.89 ns | 7.20 ns | 3.86 ns | 3.72 ns | **1.68 ns** | **1.68 ns** | 3.81 us |
|   | StdDev | **0.01 ns** | 0.03 ns | 0.71 ns | 0.50 ns | 0.02 ns | 1.35 ns | **0.01 ns** | **0.01 ns** | 0.08 us |
| 3 | Mean | 1.70 ns | **1.68 ns** | 6.96 ns | 6.76 ns | 4.05 ns | 4.50 ns | 1.71 ns | 1.70 ns | 3.84 us |
|   | Mode | **1.68 ns** | **1.68 ns** | 6.97 ns | 6.76 ns | 4.05 ns | 4.27 ns | 1.69 ns | 1.73 ns | 3.84 us |
|   | StdDev | 0.03 ns | **0.01 ns** | 0.09 ns | 0.02 ns | 0.03 ns | 0.98 ns | 0.05 ns | 0.04 ns | 0.04 us |
| 4 | Mean | 1.88 ns | **1.86 ns** | 6.62 ns | 6.22 ns | 3.19 ns | 3.63 ns | **1.86 ns** | 1.88 ns | 3.79 us |
|   | Mode | 1.87 ns | **1.86 ns** | 6.59 ns | 6.22 ns | 3.16 ns | 3.62 ns | 1.87 ns | 1.87 ns | 3.80 us |
|   | StdDev | 0.02 ns | 0.03 ns | 0.38 ns | 0.06 ns | 0.06 ns | 0.07 ns | **0.01 ns** | 0.03 ns | 0.03 us |
| 5 | Mean | 1.89 ns | 1.87 ns | 7.22 ns | 7.20 ns | 3.83 ns | 5.81 ns | 1.89 ns | **1.85 ns** | 3.80 us |
|   | Mode | 1.87 ns | 1.87 ns | 7.11 ns | 7.36 ns | 3.82 ns | 6.20 ns | 1.87 ns | **1.84 ns** | 3.79 us |
|   | StdDev | **0.02 ns** | 0.03 ns | 0.67 ns | 0.43 ns | 0.69 ns | 0.58 ns | **0.02 ns** | 0.51 ns | 0.02 us |
| 6 | Mean | 1.89 ns | **1.77 ns** | 6.54 ns | 6.66 ns | 4.17 ns | 4.17 ns | 1.88 ns | **1.77 ns** | 3.82 us |
|   | Mode | 1.87 ns | **1.77 ns** | 6.50 ns | 6.43 ns | 4.12 ns | 3.58 ns | 1.87 ns | 1.78 ns | 3.80 us |
|   | StdDev | 0.02 ns | 0.02 ns | 0.66 ns | 0.26 ns | 0.90 ns | 0.52 ns | 0.02 ns | **0.01 ns** | 0.03 us |
| 7 | Mean | 1.86 ns | **1.77 ns** | 6.94 ns | 6.96 ns | 4.16 ns | 4.47 ns | 1.87 ns | 1.78 ns | 3.81 us |
|   | Mode | 1.87 ns | **1.76 ns** | 6.95 ns | 7.06 ns | 4.16 ns | 4.42 ns | 1.87 ns | 1.77 ns | 3.79 us |
|   | StdDev | **0.01 ns** | **0.01 ns** | 0.06 ns | 1.27 ns | 0.06 ns | 0.05 ns | **0.01 ns** | 0.03 ns | 0.05 us |
| 8 | Mean | 1.88 ns | **1.78 ns** | 7.44 ns | 6.95 ns | 3.59 ns | 4.80 ns | 1.89 ns | 1.87 ns | 3.80 us |
|   | Mode | 1.88 ns | **1.77 ns** | 7.35 ns | 6.76 ns | 3.52 ns | 4.69 ns | 1.88 ns | 1.88 ns | 3.78 us |
|   | StdDev | **0.01 ns** | 0.03 ns | 0.44 ns | 0.39 ns | 0.13 ns | 0.43 ns | 0.02 ns | 0.04 ns | 0.05 us |
| 9 | Mean | **1.87 ns** | **1.87 ns** | 7.43 ns | 7.67 ns | 4.61 ns | 4.61 ns | 1.89 ns | **1.87 ns** | 3.83 us |
|   | Mode | **1.87 ns** | **1.87 ns** | 7.49 ns | 7.43 ns | 4.61 ns | 4.60 ns | **1.87 ns** | **1.87 ns** | 3.81 us |
|   | StdDev | **0.02 ns** | 0.09 ns | 0.45 ns | 0.79 ns | 0.04 ns | 0.07 ns | 0.03 ns | **0.02 ns** | 0.04 us |
| 10 | Mean | **1.87 ns** | **1.87 ns** | 7.35 ns | 7.04 ns | 4.79 ns | 5.02 ns | 1.89 ns | 1.88 ns | 3.82 us |
|   | Mode | **1.86 ns** | 1.87 ns | 7.35 ns | 6.99 ns | 4.77 ns | 5.03 ns | 1.87 ns | 1.87 ns | 3.82 us |
|   | StdDev | **0.01 ns** | 0.04 ns | 0.10 ns | 0.57 ns | 0.06 ns | 0.39 ns | 0.02 ns | **0.01 ns** | 0.06 us |
| 16 | Mean | 1.90 ns | **1.88 ns** | 7.28 ns | 7.31 ns | 4.79 ns | 4.50 ns | 1.92 ns | 1.91 ns | 3.82 us |
|   | Mode | 1.92 ns | **1.87 ns** | 7.31 ns | 7.34 ns | 4.78 ns | 4.13 ns | 1.92 ns | 1.92 ns | 3.82 us |
|   | StdDev | **0.02 ns** | 0.07 ns | 0.45 ns | 0.10 ns | 0.35 ns | 0.61 ns | **0.02 ns** | 0.30 ns | 0.03 us |
| 32 | Mean | 2.04 ns | **1.92 ns** | 7.15 ns | 6.85 ns | 4.39 ns | 4.40 ns | 5.95 ns | 2.15 ns | 3.77 us |
|   | Mode | 2.05 ns | **1.92 ns** | 7.08 ns | 6.81 ns | 4.17 ns | 4.49 ns | 5.94 ns | 2.14 ns | 3.77 us |
|   | StdDev | 0.04 ns | **0.02 ns** | 0.55 ns | 0.36 ns | 0.84 ns | 0.11 ns | 0.05 ns | 0.05 ns | 0.02 us |
| 64 | Mean | **2.64 ns** | 2.88 ns | 8.05 ns | 7.97 ns | 4.95 ns | 5.58 ns | 11.89 ns | 2.85 ns | 3.81 us |
|   | Mode | **2.61 ns** | 2.89 ns | 8.05 ns | 8.03 ns | 4.90 ns | 5.73 ns | 11.73 ns | 2.82 ns | 3.81 us |
|   | StdDev | **0.04 ns** | 0.11 ns | 0.05 ns | 0.09 ns | 0.91 ns | 0.66 ns | 0.93 ns | 0.15 ns | 0.04 us |
| 128 | Mean | - | **3.49 ns** | - | 9.47 ns | - | 7.01 ns | - | 6.85 ns | 3.86 us |
|   | Mode | - | **3.49 ns** | - | 9.44 ns | - | 7.05 ns | - | 6.83 ns | 3.82 us |
|   | StdDev | - | **0.04 ns** | - | 0.38 ns | - | 0.09 ns | - | 0.35 ns | 0.10 us |
| 256 | Mean | - | **6.74 ns** | - | 10.65 ns | - | 10.17 ns | - | 18.74 ns | 3.84 us |
|   | Mode | - | **6.54 ns** | - | 10.71 ns | - | 9.94 ns | - | 18.72 ns | 3.84 us |
|   | StdDev | - | 0.50 ns | - | 1.52 ns | - | 0.58 ns | - | **0.48 ns** | 0.03 us |
| 512 | Mean | - | **14.02 ns** | - | 17.85 ns | - | 16.40 ns | - | 26.61 ns | 3.93 us |
|   | Mode | - | **14.04 ns** | - | 16.78 ns | - | 16.41 ns | - | 26.42 ns | 3.89 us |
|   | StdDev | - | **1.24 ns** | - | 2.95 ns | - | 2.29 ns | - | 2.24 ns | 0.12 us |
| 1024 | Mean | - | 31.40 ns | - | **30.40 ns** | - | 34.74 ns | - | 42.99 ns | 3.99 us |
|   | Mode | - | 31.08 ns | - | **30.40 ns** | - | 34.64 ns | - | 43.04 ns | 3.92 us |
|   | StdDev | - | 1.93 ns | - | 0.24 ns | - | **0.13 ns** | - | 0.18 ns | 0.35 us |
| 2048 | Mean | - | **56.53 ns** | - | 57.46 ns | - | 61.86 ns | - | 75.32 ns | 3.94 us |
|   | Mode | - | **56.33 ns** | - | 57.49 ns | - | 61.83 ns | - | 75.06 ns | 3.94 us |
|   | StdDev | - | 2.01 ns | - | 0.28 ns | - | **0.22 ns** | - | 10.07 ns | 0.05 us |
| 4096 | Mean | - | **108.56 ns** | - | 112.27 ns | - | 116.25 ns | - | 137.13 ns | 3.97 us |
|   | Mode | - | **108.76 ns** | - | 111.96 ns | - | 115.27 ns | - | 136.95 ns | 3.93 us |
|   | StdDev | - | 0.69 ns | - | **0.53 ns** | - | 12.56 ns | - | 0.70 ns | 0.10 us |
| 8192 | Mean | - | **736.64 ns** | - | 761.79 ns | - | 746.65 ns | - | 740.66 ns | 3.97 us |
|   | Mode | - | **733.96 ns** | - | 747.59 ns | - | 738.60 ns | - | 734.89 ns | 3.94 us |
|   | StdDev | - | **13.88 ns** | - | 61.16 ns | - | 33.84 ns | - | 31.02 ns | 0.07 us |

### Level 2 BLAS

#### GEMV (`cblas_dgemv` / `cublasDgemv`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | **0.73 ns** | 7.58 ns | 23.47 ns | 25.18 ns | 18.72 ns | 23.71 ns | 0.96 ns | 17.85 ns | 9.56 us |
|   | Mode | **0.73 ns** | 7.58 ns | 23.46 ns | 23.55 ns | 18.69 ns | 19.01 ns | 0.95 ns | 15.99 ns | 9.46 us |
|   | StdDev | 0.03 ns | **0.02 ns** | 0.18 ns | 3.72 ns | 1.05 ns | 6.14 ns | **0.02 ns** | 2.26 ns | 0.68 us |
| 3 | Mean | **1.39 ns** | 9.40 ns | 23.51 ns | 25.65 ns | 21.73 ns | 21.31 ns | 1.65 ns | 17.70 ns | 9.79 us |
|   | Mode | **1.39 ns** | 9.39 ns | 23.72 ns | 22.69 ns | 21.06 ns | 20.30 ns | 1.65 ns | 16.59 ns | 9.50 us |
|   | StdDev | **0.02 ns** | **0.02 ns** | 1.24 ns | 3.69 ns | 2.81 ns | 2.68 ns | **0.02 ns** | 2.17 ns | 0.94 us |
| 4 | Mean | **1.09 ns** | 5.08 ns | 24.44 ns | 24.38 ns | 22.89 ns | 22.71 ns | 2.69 ns | 13.66 ns | 9.60 us |
|   | Mode | **1.09 ns** | 5.07 ns | 24.33 ns | 24.07 ns | 21.19 ns | 22.08 ns | 2.69 ns | 12.97 ns | 9.46 us |
|   | StdDev | **0.02 ns** | 0.21 ns | 0.33 ns | 1.52 ns | 4.25 ns | 2.22 ns | **0.02 ns** | 2.08 ns | 0.64 us |
| 5 | Mean | **2.07 ns** | 8.36 ns | 25.83 ns | 25.01 ns | 24.35 ns | 24.85 ns | 2.85 ns | 18.09 ns | 9.60 us |
|   | Mode | **2.07 ns** | 8.59 ns | 24.86 ns | 24.99 ns | 23.19 ns | 24.92 ns | 2.85 ns | 17.14 ns | 9.47 us |
|   | StdDev | **0.02 ns** | 1.03 ns | 1.45 ns | 0.14 ns | 2.46 ns | 0.17 ns | 0.03 ns | 8.14 ns | 0.63 us |
| 6 | Mean | **2.42 ns** | 8.10 ns | 25.47 ns | 24.28 ns | 26.43 ns | 25.85 ns | 3.60 ns | 16.66 ns | 9.62 us |
|   | Mode | **2.42 ns** | 7.16 ns | 25.20 ns | 24.40 ns | 25.47 ns | 25.83 ns | 3.60 ns | 16.60 ns | 9.50 us |
|   | StdDev | 0.03 ns | 1.32 ns | 1.12 ns | 0.17 ns | 1.61 ns | 0.18 ns | **0.02 ns** | 0.13 ns | 0.72 us |
| 7 | Mean | **3.04 ns** | 8.42 ns | 26.03 ns | 25.39 ns | 28.71 ns | 27.01 ns | 5.44 ns | 17.55 ns | 9.72 us |
|   | Mode | **2.98 ns** | 7.40 ns | 25.58 ns | 25.24 ns | 27.73 ns | 26.34 ns | 5.12 ns | 16.96 ns | 9.53 us |
|   | StdDev | **0.08 ns** | 1.32 ns | 1.68 ns | 0.84 ns | 3.06 ns | 2.95 ns | 1.99 ns | 1.71 ns | 0.88 us |
| 8 | Mean | **2.37 ns** | 6.10 ns | 26.11 ns | 25.80 ns | 24.91 ns | 25.76 ns | 13.94 ns | 15.24 ns | 9.62 us |
|   | Mode | **2.37 ns** | 6.41 ns | 25.65 ns | 25.37 ns | 24.24 ns | 24.22 ns | 13.93 ns | 15.25 ns | 9.57 us |
|   | StdDev | **0.03 ns** | 1.08 ns | 5.62 ns | 2.07 ns | 3.42 ns | 4.14 ns | 0.09 ns | 0.09 ns | 0.65 us |
| 9 | Mean | **4.15 ns** | 10.32 ns | 26.29 ns | 27.48 ns | 30.79 ns | 29.76 ns | 16.91 ns | 18.08 ns | 9.62 us |
|   | Mode | **4.14 ns** | 9.33 ns | 26.31 ns | 28.30 ns | 29.67 ns | 29.56 ns | 16.88 ns | 17.93 ns | 9.52 us |
|   | StdDev | **0.05 ns** | 1.49 ns | 0.11 ns | 15.50 ns | 9.96 ns | 0.27 ns | 1.53 ns | 1.28 ns | 0.71 us |
| 10 | Mean | **4.53 ns** | 10.76 ns | 26.96 ns | 27.13 ns | 32.40 ns | 29.18 ns | 17.47 ns | 18.86 ns | 9.74 us |
|   | Mode | **4.52 ns** | 9.79 ns | 26.81 ns | 27.10 ns | 32.39 ns | 29.05 ns | 17.47 ns | 18.94 ns | 9.47 us |
|   | StdDev | **0.03 ns** | 1.56 ns | 1.08 ns | 0.09 ns | 3.09 ns | 2.05 ns | 0.07 ns | 0.21 ns | 0.98 us |
| 16 | Mean | **6.77 ns** | 9.66 ns | 31.84 ns | 31.40 ns | 32.10 ns | 32.07 ns | 21.30 ns | 20.80 ns | 9.53 us |
|   | Mode | **6.76 ns** | 8.68 ns | 31.37 ns | 31.44 ns | 31.08 ns | 31.92 ns | 21.35 ns | 20.72 ns | 9.47 us |
|   | StdDev | **0.03 ns** | 1.84 ns | 1.62 ns | 0.92 ns | 4.73 ns | 3.50 ns | 0.10 ns | 0.25 ns | 0.26 us |
| 32 | Mean | **24.46 ns** | 30.78 ns | 60.89 ns | 62.59 ns | 59.90 ns | 60.60 ns | 41.55 ns | 36.98 ns | 12.84 us |
|   | Mode | **24.47 ns** | 26.85 ns | 56.22 ns | 62.70 ns | 59.79 ns | 59.33 ns | 40.75 ns | 36.78 ns | 12.78 us |
|   | StdDev | **0.13 ns** | 5.48 ns | 4.31 ns | **0.13 ns** | 0.44 ns | 5.96 ns | 2.55 ns | 3.24 ns | 0.47 us |
| 64 | Mean | **99.06 ns** | 99.82 ns | 142.09 ns | 141.64 ns | 179.59 ns | 166.97 ns | 118.23 ns | 112.44 ns | 5.81 us |
|   | Mode | 98.95 ns | **97.86 ns** | 141.36 ns | 141.22 ns | 178.45 ns | 159.75 ns | 116.17 ns | 111.36 ns | 5.78 us |
|   | StdDev | 4.83 ns | 10.81 ns | 3.49 ns | 3.55 ns | 7.90 ns | 12.25 ns | 7.20 ns | **3.08 ns** | 0.09 us |
| 128 | Mean | - | **647.79 ns** | - | 703.88 ns | - | 727.21 ns | - | 728.26 ns | 5.96 us |
|   | Mode | - | **624.82 ns** | - | 702.11 ns | - | 726.26 ns | - | 707.93 ns | 5.89 us |
|   | StdDev | - | 45.87 ns | - | **1.72 ns** | - | 3.39 ns | - | 40.31 ns | 0.30 us |
| 256 | Mean | - | **2.72 us** | - | **2.72 us** | - | 2.73 us | - | 2.80 us | 6.20 us |
|   | Mode | - | **2.68 us** | - | 2.71 us | - | 2.70 us | - | 2.79 us | 6.18 us |
|   | StdDev | - | 0.11 us | - | 0.06 us | - | 0.10 us | - | **0.02 us** | 0.04 us |
| 512 | Mean | - | 14.72 us | - | 15.76 us | - | 18.98 us | - | 14.49 us | **8.20 us** |
|   | Mode | - | 14.51 us | - | 15.70 us | - | 18.49 us | - | 14.07 us | **8.12 us** |
|   | StdDev | - | 0.71 us | - | **0.36 us** | - | 2.02 us | - | 1.76 us | 0.41 us |
| 1024 | Mean | - | 98.11 us | - | 97.53 us | - | 141.25 us | - | 113.24 us | **13.18 us** |
|   | Mode | - | 97.22 us | - | 95.71 us | - | 138.85 us | - | 97.41 us | **12.86 us** |
|   | StdDev | - | 2.06 us | - | 2.85 us | - | 4.82 us | - | 20.46 us | **0.71 us** |
| 2048 | Mean | - | 606.53 us | - | 574.60 us | - | 755.30 us | - | 572.52 us | **30.41 us** |
|   | Mode | - | 570.41 us | - | 548.03 us | - | 733.13 us | - | 553.81 us | **30.24 us** |
|   | StdDev | - | 28.85 us | - | 18.87 us | - | 19.90 us | - | 18.22 us | **0.14 us** |
| 4096 | Mean | - | 3.41 ms | - | 3.36 ms | - | 3.71 ms | - | 3.38 ms | **293.38 us** |
|   | Mode | - | 3.38 ms | - | 3.35 ms | - | 3.65 ms | - | 3.31 ms | **292.23 us** |
|   | StdDev | - | 0.03 ms | - | 0.03 ms | - | 0.05 ms | - | 0.05 ms | **0.83 us** |
| 8192 | Mean | - | 14.52 ms | - | 14.27 ms | - | 15.82 ms | - | 13.97 ms | **1.13 ms** |
|   | Mode | - | 14.47 ms | - | 14.22 ms | - | 15.08 ms | - | 13.80 ms | **1.13 ms** |
|   | StdDev | - | 0.04 ms | - | 0.04 ms | - | 0.72 ms | - | 0.11 ms | **0.01 ms** |

#### Triangular Solve (`cblas_dtrsv` / `cublasDtrsv`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | - | - | 25.25 ns | 25.63 ns | 26.31 ns | 26.93 ns | **1.56 ns** | 11.96 ns | 9.10 us |
|   | Mode | - | - | 24.84 ns | 25.65 ns | 26.31 ns | 26.91 ns | **1.56 ns** | 11.96 ns | 9.02 us |
|   | StdDev | - | - | 2.01 ns | 0.87 ns | 1.31 ns | 0.06 ns | **0.02 ns** | 0.11 ns | 0.14 us |
| 3 | Mean | - | - | 23.96 ns | 25.04 ns | 28.34 ns | 28.66 ns | **2.32 ns** | 19.33 ns | 9.04 us |
|   | Mode | - | - | 23.95 ns | 25.00 ns | 28.19 ns | 28.66 ns | **2.33 ns** | 19.31 ns | 9.02 us |
|   | StdDev | - | - | 0.15 ns | 0.11 ns | 2.19 ns | 0.17 ns | **0.02 ns** | 0.13 ns | 0.06 us |
| 4 | Mean | - | - | 25.57 ns | 25.98 ns | 30.59 ns | 31.20 ns | **3.15 ns** | 26.12 ns | 9.16 us |
|   | Mode | - | - | 25.37 ns | 25.93 ns | 30.34 ns | 30.62 ns | **3.14 ns** | 26.07 ns | 9.05 us |
|   | StdDev | - | - | 1.45 ns | 0.95 ns | 3.39 ns | 3.58 ns | **0.03 ns** | 0.07 ns | 0.61 us |
| 5 | Mean | - | - | 27.54 ns | 27.78 ns | 35.54 ns | 34.51 ns | **4.10 ns** | 37.78 ns | 9.33 us |
|   | Mode | - | - | 27.70 ns | 27.54 ns | 33.78 ns | 34.23 ns | **4.09 ns** | 37.86 ns | 9.31 us |
|   | StdDev | - | - | 8.58 ns | 1.41 ns | 6.14 ns | 2.87 ns | **0.03 ns** | 0.96 ns | 0.07 us |
| 6 | Mean | - | - | 30.07 ns | 31.48 ns | 38.60 ns | 39.21 ns | **5.60 ns** | 45.27 ns | 9.35 us |
|   | Mode | - | - | 30.07 ns | 31.58 ns | 38.19 ns | 38.61 ns | **5.56 ns** | 45.16 ns | 9.29 us |
|   | StdDev | - | - | 1.30 ns | 1.35 ns | 2.81 ns | 3.30 ns | **0.09 ns** | 0.98 ns | 0.05 us |
| 7 | Mean | - | - | 33.04 ns | 34.48 ns | 44.11 ns | 44.87 ns | **7.35 ns** | 52.83 ns | 9.29 us |
|   | Mode | - | - | 32.91 ns | 34.27 ns | 44.13 ns | 44.69 ns | **7.36 ns** | 52.58 ns | 9.25 us |
|   | StdDev | - | - | 0.87 ns | 0.96 ns | 0.13 ns | 3.22 ns | **0.09 ns** | 1.91 ns | 0.09 us |
| 8 | Mean | - | - | 36.83 ns | 38.30 ns | 58.67 ns | 49.65 ns | **9.74 ns** | 56.63 ns | 9.31 us |
|   | Mode | - | - | 36.86 ns | 38.11 ns | 59.10 ns | 49.44 ns | **9.51 ns** | 56.49 ns | 9.31 us |
|   | StdDev | - | - | **0.10 ns** | 1.42 ns | 12.65 ns | 3.13 ns | 1.77 ns | 1.00 ns | 0.07 us |
| 9 | Mean | - | - | **42.85 ns** | 43.78 ns | 57.88 ns | 54.61 ns | 70.34 ns | 79.81 ns | 9.64 us |
|   | Mode | - | - | **42.88 ns** | 43.58 ns | 57.63 ns | 54.24 ns | 70.21 ns | 79.61 ns | 9.57 us |
|   | StdDev | - | - | 1.39 ns | 1.41 ns | 3.33 ns | 3.30 ns | 1.80 ns | **1.06 ns** | 0.16 us |
| 10 | Mean | - | - | **46.24 ns** | 46.96 ns | 61.02 ns | 61.68 ns | 78.00 ns | 87.42 ns | 9.70 us |
|   | Mode | - | - | **45.80 ns** | 46.82 ns | 60.62 ns | 61.42 ns | 77.81 ns | 87.02 ns | 9.75 us |
|   | StdDev | - | - | 5.01 ns | **1.40 ns** | 3.23 ns | 3.06 ns | 3.10 ns | 2.04 ns | 0.07 us |
| 16 | Mean | - | - | **66.79 ns** | 67.48 ns | 102.91 ns | 103.28 ns | 118.63 ns | 120.22 ns | 10.12 us |
|   | Mode | - | - | **66.65 ns** | 67.38 ns | 102.33 ns | 102.92 ns | 117.98 ns | 119.68 ns | 10.05 us |
|   | StdDev | - | - | 0.97 ns | **0.92 ns** | 5.08 ns | 4.76 ns | 3.66 ns | 2.93 ns | 0.17 us |
| 32 | Mean | - | - | **125.32 ns** | 126.59 ns | 209.03 ns | 206.42 ns | 244.36 ns | 245.08 ns | 11.46 us |
|   | Mode | - | - | **125.20 ns** | 125.83 ns | 207.81 ns | 205.25 ns | 243.79 ns | 244.84 ns | 11.42 us |
|   | StdDev | - | - | **2.53 ns** | 3.91 ns | 8.99 ns | 8.40 ns | 3.21 ns | 2.98 ns | 0.05 us |
| 64 | Mean | - | - | **242.13 ns** | 243.15 ns | 404.21 ns | 410.88 ns | 503.35 ns | 501.43 ns | 14.01 us |
|   | Mode | - | - | **241.70 ns** | 242.69 ns | 401.52 ns | 409.96 ns | 501.10 ns | 500.98 ns | 13.97 us |
|   | StdDev | - | - | **3.04 ns** | 3.12 ns | 15.48 ns | 62.77 ns | 8.69 ns | 4.48 ns | 0.16 us |
| 128 | Mean | - | - | - | **547.26 ns** | - | 1.04 us | - | 1.13 us | 19.05 us |
|   | Mode | - | - | - | **543.22 ns** | - | 1.02 us | - | 1.13 us | 19.03 us |
|   | StdDev | - | - | - | 25.77 ns | - | 0.07 us | - | **0.01 us** | 0.06 us |
| 256 | Mean | - | - | - | **1.69 us** | - | 2.77 us | - | 2.92 us | 29.23 us |
|   | Mode | - | - | - | **1.69 us** | - | 2.75 us | - | 2.91 us | 29.05 us |
|   | StdDev | - | - | - | **0.02 us** | - | 0.10 us | - | 0.03 us | 0.84 us |
| 512 | Mean | - | - | - | **6.79 us** | - | 10.34 us | - | 9.33 us | 49.35 us |
|   | Mode | - | - | - | **6.77 us** | - | 10.25 us | - | 9.15 us | 49.11 us |
|   | StdDev | - | - | - | **0.24 us** | - | 0.59 us | - | 1.17 us | 0.81 us |
| 1024 | Mean | - | - | - | **55.35 us** | - | 77.35 us | - | 59.10 us | 89.44 us |
|   | Mode | - | - | - | **53.99 us** | - | 76.99 us | - | 55.65 us | 89.44 us |
|   | StdDev | - | - | - | 1.84 us | - | 1.86 us | - | 6.84 us | **0.14 us** |
| 2048 | Mean | - | - | - | 210.93 us | - | 299.69 us | - | 230.36 us | **171.65 us** |
|   | Mode | - | - | - | 207.83 us | - | 294.59 us | - | 227.91 us | **171.30 us** |
|   | StdDev | - | - | - | 2.87 us | - | 9.48 us | - | 3.47 us | **0.97 us** |
| 4096 | Mean | - | - | - | 1.64 ms | - | 1.98 ms | - | 1.60 ms | **343.92 us** |
|   | Mode | - | - | - | 1.60 ms | - | 1.89 ms | - | 1.56 ms | **343.43 us** |
|   | StdDev | - | - | - | 0.03 ms | - | 0.06 ms | - | 0.04 ms | **0.59 us** |
| 8192 | Mean | - | - | - | 7.27 ms | - | 7.52 ms | - | 7.36 ms | **785.84 us** |
|   | Mode | - | - | - | 7.06 ms | - | 7.46 ms | - | 7.29 ms | **782.32 us** |
|   | StdDev | - | - | - | 0.15 ms | - | 0.10 ms | - | 0.06 ms | **1.90 us** |

### Level 3 BLAS

#### GEMM (`cblas_dgemm` / `cublasDgemm`, multi-threaded CPU)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | **1.87 ns** | 9.04 ns | 101.56 ns | 84.78 ns | 61.25 ns | 64.76 ns | 18.09 ns | 24.10 ns | 10.65 us |
|   | Mode | **1.86 ns** | 8.99 ns | 101.11 ns | 83.35 ns | 52.70 ns | 67.21 ns | 18.05 ns | 23.51 ns | 10.60 us |
|   | StdDev | **0.08 ns** | 0.28 ns | 8.39 ns | 12.92 ns | 7.79 ns | 9.04 ns | 0.11 ns | 2.31 ns | 0.37 us |
| 3 | Mean | **5.19 ns** | 17.66 ns | 101.40 ns | 70.18 ns | 60.52 ns | 71.12 ns | 19.70 ns | 19.44 ns | 10.52 us |
|   | Mode | **5.16 ns** | 17.64 ns | 101.20 ns | 66.85 ns | 59.79 ns | 75.99 ns | 20.88 ns | 19.41 ns | 10.54 us |
|   | StdDev | 0.40 ns | 0.25 ns | **0.13 ns** | 4.07 ns | 7.79 ns | 8.05 ns | 3.18 ns | 0.22 ns | 0.07 us |
| 4 | Mean | **11.53 ns** | 34.92 ns | 104.42 ns | 69.57 ns | 59.37 ns | 64.55 ns | 17.75 ns | 20.96 ns | 9.91 us |
|   | Mode | **11.49 ns** | 32.44 ns | 104.33 ns | 65.41 ns | 59.25 ns | 65.52 ns | 17.76 ns | 20.94 ns | 9.89 us |
|   | StdDev | 0.10 ns | 4.27 ns | 0.19 ns | 5.99 ns | 0.21 ns | 5.75 ns | **0.09 ns** | 0.12 ns | 0.03 us |
| 5 | Mean | **23.82 ns** | 59.84 ns | 112.67 ns | 71.62 ns | 73.34 ns | 76.16 ns | 30.17 ns | 33.29 ns | 9.91 us |
|   | Mode | **23.82 ns** | 58.39 ns | 111.61 ns | 67.57 ns | 73.20 ns | 72.57 ns | 29.19 ns | 32.61 ns | 9.81 us |
|   | StdDev | **0.12 ns** | 4.23 ns | 6.84 ns | 4.70 ns | 0.43 ns | 4.41 ns | 10.28 ns | 3.66 ns | 0.39 us |
| 6 | Mean | 42.28 ns | 88.10 ns | 91.93 ns | 57.58 ns | 83.88 ns | 83.14 ns | **33.39 ns** | 38.55 ns | 9.54 us |
|   | Mode | 41.66 ns | 84.57 ns | 91.56 ns | 54.21 ns | 83.71 ns | 79.80 ns | **33.31 ns** | 38.56 ns | 9.51 us |
|   | StdDev | 3.03 ns | 10.64 ns | 4.59 ns | 5.58 ns | 0.27 ns | 4.79 ns | **0.22 ns** | 0.27 ns | 0.14 us |
| 7 | Mean | **56.77 ns** | 139.85 ns | 140.62 ns | 78.66 ns | 101.77 ns | 102.13 ns | 78.27 ns | 82.57 ns | 9.46 us |
|   | Mode | **56.74 ns** | 135.30 ns | 139.86 ns | 81.08 ns | 100.48 ns | 100.20 ns | 75.37 ns | 84.87 ns | 9.45 us |
|   | StdDev | **0.30 ns** | 9.26 ns | 4.54 ns | 4.57 ns | 9.44 ns | 6.68 ns | 13.00 ns | 6.10 ns | 0.07 us |
| 8 | Mean | 143.05 ns | 183.09 ns | 139.48 ns | 78.05 ns | 81.20 ns | 86.84 ns | **50.63 ns** | 55.96 ns | 9.49 us |
|   | Mode | 143.28 ns | 182.88 ns | 139.59 ns | 74.49 ns | 77.73 ns | 77.62 ns | 51.38 ns | **48.51 ns** | 9.48 us |
|   | StdDev | 0.26 ns | 2.69 ns | **0.18 ns** | 9.88 ns | 4.80 ns | 13.55 ns | 8.37 ns | 10.27 ns | 0.02 us |
| 9 | Mean | 92.64 ns | 273.69 ns | 186.39 ns | 96.11 ns | 105.73 ns | 110.63 ns | **68.05 ns** | 81.46 ns | 9.53 us |
|   | Mode | 92.60 ns | 279.03 ns | 185.73 ns | 90.29 ns | 105.65 ns | 106.40 ns | **68.05 ns** | 69.89 ns | 9.45 us |
|   | StdDev | **0.20 ns** | 7.85 ns | 5.20 ns | 16.59 ns | 0.22 ns | 13.43 ns | 0.27 ns | 13.98 ns | 0.29 us |
| 10 | Mean | 132.65 ns | 331.33 ns | 203.51 ns | 112.78 ns | 119.69 ns | 120.92 ns | **86.76 ns** | 94.60 ns | 9.49 us |
|   | Mode | 132.53 ns | 337.73 ns | 203.09 ns | 97.22 ns | 119.67 ns | 113.18 ns | **86.70 ns** | 87.67 ns | 9.49 us |
|   | StdDev | 2.97 ns | 9.43 ns | 9.26 ns | 23.36 ns | **0.24 ns** | 15.84 ns | 0.32 ns | 13.17 ns | 0.07 us |
| 16 | Mean | 872.22 ns | 1.04 us | 169.78 ns | **163.95 ns** | 211.00 ns | 199.43 ns | 171.15 ns | 171.73 ns | 9.52 us |
|   | Mode | 871.00 ns | 1.02 us | **156.75 ns** | 159.25 ns | 201.12 ns | 190.88 ns | 165.42 ns | 167.16 ns | 9.47 us |
|   | StdDev | **5.23 ns** | 0.03 us | 24.39 ns | 15.94 ns | 24.41 ns | 25.34 ns | 17.19 ns | 15.39 ns | 0.19 us |
| 32 | Mean | 7.14 us | 7.38 us | **867.93 ns** | 908.56 ns | 1.09 us | 1.11 us | 1.07 us | 1022.62 ns | 12.86 us |
|   | Mode | 7.10 us | 7.37 us | **852.96 ns** | 853.57 ns | 1.06 us | 1.06 us | 1.06 us | 996.44 ns | 12.85 us |
|   | StdDev | 0.14 us | **0.04 us** | 53.69 ns | 125.49 ns | 0.08 us | 0.11 us | **0.04 us** | 61.32 ns | 0.13 us |
| 64 | Mean | 60.63 us | 60.19 us | **2.08 us** | 2.12 us | 7.98 us | 7.98 us | 7.55 us | 7.34 us | 19.65 us |
|   | Mode | 61.25 us | 61.30 us | **2.01 us** | 2.07 us | 8.00 us | 7.97 us | 7.51 us | 7.32 us | 19.49 us |
|   | StdDev | 1.37 us | 1.41 us | 0.18 us | 0.11 us | 0.14 us | **0.04 us** | 0.12 us | 0.06 us | 0.48 us |
| 128 | Mean | - | 895.43 us | - | **9.12 us** | - | 24.59 us | - | 54.03 us | 33.13 us |
|   | Mode | - | 893.17 us | - | **9.04 us** | - | 24.32 us | - | 53.95 us | 32.86 us |
|   | StdDev | - | 4.57 us | - | 0.49 us | - | 0.70 us | - | **0.37 us** | 0.54 us |
| 256 | Mean | - | - | - | **75.05 us** | - | 3.00 ms | - | 421.27 us | 116.54 us |
|   | Mode | - | - | - | **74.10 us** | - | 3.00 ms | - | 418.83 us | 114.48 us |
|   | StdDev | - | - | - | 1.54 us | - | **0.00 ms** | - | 5.08 us | 9.47 us |
| 512 | Mean | - | - | - | **455.10 us** | - | 7.98 ms | - | 3.27 ms | 660.56 us |
|   | Mode | - | - | - | **453.58 us** | - | 3.14 ms | - | 3.30 ms | 647.46 us |
|   | StdDev | - | - | - | **3.53 us** | - | 5.79 ms | - | 0.07 ms | 50.98 us |
| 1024 | Mean | - | - | - | **3.43 ms** | - | 6.19 ms | - | 26.15 ms | 4.29 ms |
|   | Mode | - | - | - | **3.42 ms** | - | 6.00 ms | - | 26.02 ms | 4.26 ms |
|   | StdDev | - | - | - | **0.00 ms** | - | 0.60 ms | - | 0.17 ms | 0.12 ms |
| 2048 | Mean | - | - | - | 25.18 ms | - | **21.58 ms** | - | 207.35 ms | 31.54 ms |
|   | Mode | - | - | - | 25.27 ms | - | **19.86 ms** | - | 207.24 ms | 31.43 ms |
|   | StdDev | - | - | - | **0.13 ms** | - | 4.64 ms | - | 0.43 ms | 0.27 ms |
| 4096 | Mean | - | - | - | **160.38 ms** | - | 162.37 ms | - | - | 253.09 ms |
|   | Mode | - | - | - | 160.42 ms | - | **157.94 ms** | - | - | 253.44 ms |
|   | StdDev | - | - | - | **0.06 ms** | - | 3.27 ms | - | - | 1.08 ms |
| 8192 | Mean | - | - | - | 1.34 s | - | **1.26 s** | - | - | 2.01 s |
|   | Mode | - | - | - | 1.33 s | - | **1.26 s** | - | - | 2.01 s |
|   | StdDev | - | - | - | **0.00 s** | - | 0.01 s | - | - | **0.00 s** |

### Tridiagonal

#### Tridiagonal Multiply (`nrhs = 4`)

| N | Metric | Kernel | MKL | OpenBLAS | Eigen | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|
| 2 | Mean | **7.72 ns** | - | - | - | 4.22 us |
|   | Mode | **7.66 ns** | - | - | - | 4.19 us |
|   | StdDev | **1.61 ns** | - | - | - | 0.08 us |
| 3 | Mean | **8.27 ns** | - | - | - | 4.19 us |
|   | Mode | **7.17 ns** | - | - | - | 4.16 us |
|   | StdDev | **1.28 ns** | - | - | - | 0.11 us |
| 4 | Mean | **9.82 ns** | - | - | - | 4.14 us |
|   | Mode | **9.81 ns** | - | - | - | 4.11 us |
|   | StdDev | **0.03 ns** | - | - | - | 0.06 us |
| 5 | Mean | **11.13 ns** | - | - | - | 4.15 us |
|   | Mode | **10.77 ns** | - | - | - | 4.14 us |
|   | StdDev | **1.00 ns** | - | - | - | 0.07 us |
| 6 | Mean | **10.02 ns** | - | - | - | 4.15 us |
|   | Mode | **10.00 ns** | - | - | - | 4.11 us |
|   | StdDev | **0.07 ns** | - | - | - | 0.04 us |
| 7 | Mean | **9.72 ns** | - | - | - | 4.15 us |
|   | Mode | **8.97 ns** | - | - | - | 4.14 us |
|   | StdDev | **1.45 ns** | - | - | - | 0.04 us |
| 8 | Mean | **12.83 ns** | - | - | - | 4.15 us |
|   | Mode | **14.11 ns** | - | - | - | 4.12 us |
|   | StdDev | **1.60 ns** | - | - | - | 0.04 us |
| 9 | Mean | **14.46 ns** | - | - | - | 4.13 us |
|   | Mode | **15.56 ns** | - | - | - | 4.13 us |
|   | StdDev | **1.75 ns** | - | - | - | 0.05 us |
| 10 | Mean | **10.50 ns** | - | - | - | 4.14 us |
|   | Mode | **9.47 ns** | - | - | - | 4.14 us |
|   | StdDev | **1.52 ns** | - | - | - | 0.05 us |
| 16 | Mean | **15.93 ns** | - | - | - | 4.13 us |
|   | Mode | **14.05 ns** | - | - | - | 4.11 us |
|   | StdDev | **2.50 ns** | - | - | - | 0.03 us |
| 32 | Mean | **23.84 ns** | - | - | - | 4.15 us |
|   | Mode | **21.69 ns** | - | - | - | 4.13 us |
|   | StdDev | **3.79 ns** | - | - | - | 0.08 us |
| 64 | Mean | **36.51 ns** | - | - | - | 4.27 us |
|   | Mode | **34.92 ns** | - | - | - | 4.23 us |
|   | StdDev | **5.45 ns** | - | - | - | 0.28 us |
| 128 | Mean | **67.20 ns** | - | - | - | 4.23 us |
|   | Mode | **62.20 ns** | - | - | - | 4.20 us |
|   | StdDev | **10.81 ns** | - | - | - | 0.10 us |
| 256 | Mean | **121.11 ns** | - | - | - | 4.24 us |
|   | Mode | **116.95 ns** | - | - | - | 4.25 us |
|   | StdDev | **15.24 ns** | - | - | - | 0.04 us |
| 512 | Mean | **246.08 ns** | - | - | - | 4.27 us |
|   | Mode | **240.56 ns** | - | - | - | 4.24 us |
|   | StdDev | **23.43 ns** | - | - | - | 0.14 us |
| 1024 | Mean | **1.39 us** | - | - | - | 4.25 us |
|   | Mode | **1.37 us** | - | - | - | 4.19 us |
|   | StdDev | **0.08 us** | - | - | - | **0.08 us** |
| 2048 | Mean | **2.77 us** | - | - | - | 4.44 us |
|   | Mode | **2.74 us** | - | - | - | 4.38 us |
|   | StdDev | 0.14 us | - | - | - | **0.10 us** |
| 4096 | Mean | 5.51 us | - | - | - | **4.65 us** |
|   | Mode | 5.48 us | - | - | - | **4.52 us** |
|   | StdDev | 0.32 us | - | - | - | **0.11 us** |
| 8192 | Mean | 11.19 us | - | - | - | **4.90 us** |
|   | Mode | 11.10 us | - | - | - | **4.80 us** |
|   | StdDev | 0.41 us | - | - | - | **0.11 us** |

#### Tridiagonal Solve (`LAPACKE_dgtsv` / MKL `ddtsvb`, `nrhs = 4`)

| N | Metric | Kernel | MKL | OpenBLAS | Eigen | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|
| 2 | Mean | 21.65 ns | **19.33 ns** | 28.56 ns | - | 4.04 us |
|   | Mode | 21.75 ns | **19.26 ns** | 28.98 ns | - | 4.03 us |
|   | StdDev | **0.12 ns** | 0.23 ns | 2.09 ns | - | 0.06 us |
| 3 | Mean | **22.96 ns** | 23.25 ns | 35.73 ns | - | 9.58 us |
|   | Mode | **22.88 ns** | 23.07 ns | 35.69 ns | - | 9.55 us |
|   | StdDev | 1.37 ns | 1.53 ns | **0.22 ns** | - | 0.08 us |
| 4 | Mean | **19.05 ns** | 25.87 ns | 42.78 ns | - | 9.53 us |
|   | Mode | **19.01 ns** | 25.71 ns | 42.87 ns | - | 9.52 us |
|   | StdDev | **0.05 ns** | 1.07 ns | 1.83 ns | - | 0.05 us |
| 5 | Mean | **22.36 ns** | 28.18 ns | 53.44 ns | - | 12.56 us |
|   | Mode | **21.11 ns** | 28.26 ns | 52.66 ns | - | 12.55 us |
|   | StdDev | 1.93 ns | **0.19 ns** | 4.07 ns | - | 0.04 us |
| 6 | Mean | **28.92 ns** | 32.02 ns | 65.48 ns | - | 12.48 us |
|   | Mode | **28.90 ns** | 32.09 ns | 65.36 ns | - | 12.47 us |
|   | StdDev | **0.07 ns** | 8.14 ns | 1.48 ns | - | 0.06 us |
| 7 | Mean | **31.11 ns** | 35.09 ns | 77.15 ns | - | 12.23 us |
|   | Mode | **31.11 ns** | 34.98 ns | 76.81 ns | - | 12.23 us |
|   | StdDev | **0.05 ns** | 0.80 ns | 1.73 ns | - | 0.05 us |
| 8 | Mean | **28.42 ns** | 41.12 ns | 91.40 ns | - | 12.02 us |
|   | Mode | **28.39 ns** | 41.18 ns | 91.37 ns | - | 12.02 us |
|   | StdDev | **0.08 ns** | 1.51 ns | 7.82 ns | - | 0.06 us |
| 9 | Mean | **34.51 ns** | 43.80 ns | 105.23 ns | - | 15.58 us |
|   | Mode | **34.17 ns** | 43.54 ns | 105.24 ns | - | 15.59 us |
|   | StdDev | 3.16 ns | **1.37 ns** | 1.79 ns | - | 0.05 us |
| 10 | Mean | **43.42 ns** | 49.63 ns | 119.70 ns | - | 15.49 us |
|   | Mode | **43.37 ns** | 49.47 ns | 118.97 ns | - | 15.47 us |
|   | StdDev | 1.27 ns | **1.09 ns** | 2.31 ns | - | 0.07 us |
| 16 | Mean | **69.29 ns** | 78.93 ns | 217.00 ns | - | 14.51 us |
|   | Mode | **69.26 ns** | 78.52 ns | 216.63 ns | - | 14.51 us |
|   | StdDev | 7.45 ns | **1.47 ns** | 3.75 ns | - | 0.05 us |
| 32 | Mean | **141.76 ns** | 180.39 ns | 519.64 ns | - | 17.04 us |
|   | Mode | **141.48 ns** | 180.19 ns | 517.32 ns | - | 17.06 us |
|   | StdDev | **1.50 ns** | 1.64 ns | 6.43 ns | - | 0.06 us |
| 64 | Mean | **332.47 ns** | 385.30 ns | 1.30 us | - | 19.61 us |
|   | Mode | **332.07 ns** | 384.23 ns | 1.30 us | - | 19.56 us |
|   | StdDev | **2.40 ns** | 9.08 ns | 0.01 us | - | 0.17 us |
| 128 | Mean | **698.97 ns** | 823.01 ns | 2.85 us | - | 22.91 us |
|   | Mode | **697.36 ns** | 816.68 ns | 2.84 us | - | 22.95 us |
|   | StdDev | **9.90 ns** | 25.77 ns | 0.02 us | - | 0.08 us |
| 256 | Mean | **1.47 us** | 1.69 us | 5.91 us | - | 29.33 us |
|   | Mode | **1.46 us** | 1.70 us | 5.89 us | - | 29.33 us |
|   | StdDev | **0.01 us** | **0.01 us** | 0.05 us | - | 0.10 us |
| 512 | Mean | **3.34 us** | 3.55 us | 12.05 us | - | 33.97 us |
|   | Mode | **3.33 us** | 3.53 us | 12.02 us | - | 33.57 us |
|   | StdDev | **0.02 us** | 0.06 us | 0.04 us | - | 1.48 us |
| 1024 | Mean | **7.18 us** | 7.58 us | 24.68 us | - | 37.53 us |
|   | Mode | **7.16 us** | 7.54 us | 24.63 us | - | 37.37 us |
|   | StdDev | **0.07 us** | 0.13 us | 0.20 us | - | 0.14 us |
| 2048 | Mean | **14.38 us** | 15.28 us | 49.54 us | - | 42.40 us |
|   | Mode | **14.36 us** | 15.19 us | 49.42 us | - | 42.50 us |
|   | StdDev | **0.14 us** | 0.28 us | 0.22 us | - | **0.14 us** |
| 4096 | Mean | **28.82 us** | 30.68 us | 99.56 us | - | 53.19 us |
|   | Mode | **28.73 us** | 30.38 us | 99.26 us | - | 53.17 us |
|   | StdDev | 0.24 us | 0.44 us | 0.83 us | - | **0.15 us** |
| 8192 | Mean | **57.85 us** | 61.30 us | 200.71 us | - | 62.73 us |
|   | Mode | **57.55 us** | 60.73 us | 199.30 us | - | 62.63 us |
|   | StdDev | 0.71 us | 0.62 us | 2.08 us | - | **0.14 us** |

### Dense LAPACK

#### PLU Factorization (`LAPACKE_dgetrf` / `Eigen::PartialPivLU` / `cusolverDnDgetrf`, `N <= 2048`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | 5.19 ns | 11.95 ns | 58.43 ns | 71.88 ns | 42.90 ns | 55.78 ns | **4.09 ns** | 34.20 ns | 17.49 us |
|   | Mode | 4.95 ns | 13.08 ns | 58.11 ns | 74.87 ns | 42.16 ns | 55.05 ns | **3.94 ns** | 32.83 ns | 17.37 us |
|   | StdDev | 1.15 ns | 1.34 ns | 1.10 ns | 8.60 ns | 1.06 ns | 1.18 ns | **0.47 ns** | 12.84 ns | 0.15 us |
| 3 | Mean | **13.49 ns** | 23.90 ns | 57.88 ns | 64.01 ns | 60.10 ns | 64.24 ns | 13.97 ns | 51.67 ns | 18.16 us |
|   | Mode | **13.35 ns** | 23.58 ns | 57.26 ns | 60.20 ns | 59.85 ns | 61.00 ns | 13.94 ns | 51.53 ns | 18.06 us |
|   | StdDev | 0.59 ns | 0.53 ns | 0.91 ns | 13.04 ns | 0.80 ns | 9.12 ns | **0.19 ns** | 1.56 ns | 0.09 us |
| 4 | Mean | **21.98 ns** | 33.71 ns | 55.24 ns | 61.29 ns | 84.51 ns | 87.96 ns | 22.84 ns | 61.05 ns | 19.13 us |
|   | Mode | **21.70 ns** | 33.61 ns | 54.71 ns | 54.30 ns | 84.46 ns | 85.54 ns | 22.79 ns | 60.77 ns | 19.02 us |
|   | StdDev | 1.64 ns | **0.65 ns** | 1.60 ns | 9.92 ns | 1.05 ns | 9.83 ns | 0.68 ns | 1.24 ns | 0.12 us |
| 5 | Mean | **28.59 ns** | 44.14 ns | 63.41 ns | 81.09 ns | 116.78 ns | 136.49 ns | 31.43 ns | 103.38 ns | 20.28 us |
|   | Mode | **28.64 ns** | 43.91 ns | 63.42 ns | 81.51 ns | 111.77 ns | 143.47 ns | 31.39 ns | 102.59 ns | 20.10 us |
|   | StdDev | **0.23 ns** | 0.62 ns | 2.00 ns | 5.37 ns | 24.13 ns | 13.75 ns | 0.73 ns | 6.95 ns | 0.14 us |
| 6 | Mean | **35.07 ns** | 55.53 ns | 102.11 ns | 105.48 ns | 151.12 ns | 149.53 ns | 48.84 ns | 126.42 ns | 21.00 us |
|   | Mode | **35.04 ns** | 56.23 ns | 101.96 ns | 102.32 ns | 150.34 ns | 149.40 ns | 48.66 ns | 108.84 ns | 21.00 us |
|   | StdDev | **0.26 ns** | 7.54 ns | 1.31 ns | 9.99 ns | 1.64 ns | 1.80 ns | 0.96 ns | 16.86 ns | 0.08 us |
| 7 | Mean | **48.60 ns** | 76.33 ns | 120.85 ns | 140.52 ns | 192.96 ns | 206.74 ns | 67.88 ns | 152.99 ns | 21.97 us |
|   | Mode | **48.47 ns** | 75.55 ns | 120.63 ns | 127.44 ns | 187.86 ns | 191.45 ns | 67.99 ns | 134.97 ns | 22.03 us |
|   | StdDev | **0.38 ns** | 0.91 ns | 1.52 ns | 18.33 ns | 28.41 ns | 26.53 ns | 0.50 ns | 23.84 ns | 0.08 us |
| 8 | Mean | **54.29 ns** | 92.53 ns | 158.63 ns | 167.44 ns | 254.82 ns | 233.83 ns | 61.48 ns | 123.54 ns | 23.01 us |
|   | Mode | **54.16 ns** | 78.97 ns | 155.94 ns | 159.54 ns | 244.08 ns | 231.68 ns | 61.37 ns | 122.94 ns | 22.95 us |
|   | StdDev | 0.84 ns | 12.70 ns | 14.66 ns | 18.93 ns | 30.77 ns | 14.06 ns | **0.83 ns** | 2.99 ns | 0.12 us |
| 9 | Mean | **76.53 ns** | 121.02 ns | 179.39 ns | 237.15 ns | 296.80 ns | 339.47 ns | 98.20 ns | 318.98 ns | 24.03 us |
|   | Mode | **74.71 ns** | 119.97 ns | 177.61 ns | 239.73 ns | 296.10 ns | 290.26 ns | 97.75 ns | 302.94 ns | 23.98 us |
|   | StdDev | **1.87 ns** | 2.49 ns | 3.37 ns | 26.88 ns | 3.75 ns | 48.70 ns | 4.91 ns | 84.12 ns | 0.10 us |
| 10 | Mean | **93.45 ns** | 140.72 ns | 209.95 ns | 257.44 ns | 355.06 ns | 426.43 ns | 137.25 ns | 308.92 ns | 24.97 us |
|   | Mode | **91.79 ns** | 139.01 ns | 207.99 ns | 271.82 ns | 353.81 ns | 445.08 ns | 136.34 ns | 289.23 ns | 24.85 us |
|   | StdDev | **3.01 ns** | 4.70 ns | 7.24 ns | 37.27 ns | 6.15 ns | 47.04 ns | 4.65 ns | 19.06 ns | 0.11 us |
| 16 | Mean | **233.34 ns** | 313.52 ns | 475.86 ns | 479.66 ns | 853.42 ns | 906.58 ns | 271.53 ns | 374.76 ns | 30.94 us |
|   | Mode | **232.03 ns** | 269.25 ns | 473.08 ns | 477.61 ns | 852.91 ns | 911.43 ns | 269.02 ns | 370.61 ns | 30.82 us |
|   | StdDev | 3.79 ns | 55.79 ns | 28.21 ns | **3.14 ns** | 8.23 ns | 19.24 ns | 12.47 ns | 12.25 ns | 0.11 us |
| 32 | Mean | **1.15 us** | 1.24 us | 3.47 us | 3.54 us | 3.92 us | 3.73 us | 1.58 us | 1.85 us | 45.84 us |
|   | Mode | **1.15 us** | 1.20 us | 3.47 us | 3.49 us | 3.86 us | 3.65 us | 1.57 us | 1.84 us | 45.78 us |
|   | StdDev | 0.04 us | 0.13 us | 0.04 us | 0.23 us | 0.29 us | 0.11 us | **0.03 us** | **0.03 us** | 0.21 us |
| 64 | Mean | 8.25 us | 8.15 us | 10.59 us | 10.47 us | 13.24 us | 12.59 us | **6.86 us** | 7.67 us | 80.51 us |
|   | Mode | 8.26 us | 8.14 us | 10.54 us | 10.37 us | 13.09 us | 12.48 us | **6.83 us** | 7.61 us | 79.82 us |
|   | StdDev | **0.02 us** | **0.02 us** | 0.27 us | 0.11 us | 1.27 us | 0.12 us | 0.05 us | 0.09 us | 0.61 us |
| 128 | Mean | - | 56.98 us | - | 41.02 us | - | 51.05 us | - | **38.59 us** | 162.77 us |
|   | Mode | - | 56.77 us | - | 40.86 us | - | 50.61 us | - | **38.40 us** | 162.63 us |
|   | StdDev | - | **0.29 us** | - | 0.39 us | - | 1.01 us | - | 1.23 us | 0.83 us |
| 256 | Mean | - | 313.63 us | - | 213.61 us | - | 249.04 us | - | **212.12 us** | 453.24 us |
|   | Mode | - | 306.80 us | - | 213.04 us | - | 246.86 us | - | **206.91 us** | 453.19 us |
|   | StdDev | - | 8.15 us | - | 0.97 us | - | 4.25 us | - | 8.38 us | **0.88 us** |
| 512 | Mean | - | 2.04 ms | - | **1.44 ms** | - | 1.65 ms | - | 1.54 ms | 1.59 ms |
|   | Mode | - | 2.03 ms | - | **1.43 ms** | - | 1.65 ms | - | 1.53 ms | 1.59 ms |
|   | StdDev | - | **0.00 ms** | - | 0.01 ms | - | **0.00 ms** | - | 0.01 ms | **0.00 ms** |
| 1024 | Mean | - | 13.45 ms | - | 9.84 ms | - | 10.87 ms | - | 10.35 ms | **4.87 ms** |
|   | Mode | - | 13.39 ms | - | 9.86 ms | - | 10.82 ms | - | 10.10 ms | **4.87 ms** |
|   | StdDev | - | 0.04 ms | - | 0.07 ms | - | 0.05 ms | - | 0.21 ms | **0.00 ms** |
| 2048 | Mean | - | 98.50 ms | - | 77.72 ms | - | 78.80 ms | - | 80.35 ms | **20.34 ms** |
|   | Mode | - | 97.53 ms | - | 76.75 ms | - | 78.55 ms | - | 80.13 ms | **18.81 ms** |
|   | StdDev | - | 0.76 ms | - | 0.72 ms | - | **0.21 ms** | - | 0.25 ms | 1.31 ms |

#### Cholesky Factorization (`LAPACKE_dpotrf` / `Eigen::LLT` / `cusolverDnDpotrf`, `N <= 2048`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | 3.97 ns | 8.93 ns | 38.81 ns | 36.48 ns | 45.12 ns | 51.73 ns | **3.23 ns** | 13.49 ns | 82.08 us |
|   | Mode | 3.98 ns | 8.74 ns | 37.83 ns | 35.61 ns | 44.66 ns | 43.77 ns | **3.10 ns** | 13.21 ns | 82.00 us |
|   | StdDev | 0.50 ns | **0.32 ns** | 16.99 ns | 9.55 ns | 0.74 ns | 8.74 ns | 0.47 ns | 1.76 ns | 0.16 us |
| 3 | Mean | 20.50 ns | 30.07 ns | 35.80 ns | 36.86 ns | 56.15 ns | 56.19 ns | **16.02 ns** | 30.11 ns | 82.02 us |
|   | Mode | 20.46 ns | 30.06 ns | 35.57 ns | 35.79 ns | 55.93 ns | 55.93 ns | **15.84 ns** | 30.06 ns | 82.08 us |
|   | StdDev | 0.14 ns | **0.13 ns** | 0.85 ns | 1.09 ns | 0.57 ns | 0.86 ns | 0.39 ns | 0.77 ns | 0.11 us |
| 4 | Mean | **40.08 ns** | 45.85 ns | 41.53 ns | 42.37 ns | 70.37 ns | 70.13 ns | 47.72 ns | 59.02 ns | 82.43 us |
|   | Mode | **40.01 ns** | 45.85 ns | 41.33 ns | 42.20 ns | 68.93 ns | 69.91 ns | 47.50 ns | 59.00 ns | 82.40 us |
|   | StdDev | 0.16 ns | **0.11 ns** | 0.84 ns | 0.61 ns | 6.91 ns | 0.81 ns | 0.92 ns | 0.62 ns | 0.07 us |
| 5 | Mean | 42.51 ns | 49.75 ns | 56.39 ns | 55.28 ns | 85.42 ns | 88.14 ns | **14.45 ns** | 26.62 ns | 82.26 us |
|   | Mode | 42.46 ns | 49.60 ns | 55.07 ns | 54.55 ns | 84.54 ns | 88.14 ns | **14.28 ns** | 26.48 ns | 82.17 us |
|   | StdDev | 0.67 ns | **0.28 ns** | 22.91 ns | 9.41 ns | 1.06 ns | 1.01 ns | 0.35 ns | 0.67 ns | 0.11 us |
| 6 | Mean | 53.02 ns | 60.45 ns | 75.39 ns | 75.74 ns | 105.63 ns | 106.33 ns | **16.25 ns** | 28.02 ns | 82.38 us |
|   | Mode | 52.80 ns | 60.40 ns | 75.26 ns | 75.66 ns | 104.67 ns | 105.89 ns | **16.26 ns** | 27.81 ns | 82.37 us |
|   | StdDev | 1.63 ns | **0.20 ns** | 0.88 ns | 0.88 ns | 2.08 ns | 0.90 ns | 0.36 ns | 0.63 ns | 0.09 us |
| 7 | Mean | 72.87 ns | 74.89 ns | 92.76 ns | 92.59 ns | 125.64 ns | 129.23 ns | **27.54 ns** | 45.87 ns | 81.85 us |
|   | Mode | 72.57 ns | 74.75 ns | 92.66 ns | 92.59 ns | 125.50 ns | 128.67 ns | **27.55 ns** | 45.66 ns | 81.74 us |
|   | StdDev | 0.80 ns | 0.18 ns | 0.88 ns | 0.77 ns | 0.93 ns | 8.44 ns | **0.15 ns** | 1.29 ns | 0.12 us |
| 8 | Mean | **82.28 ns** | 88.20 ns | 111.30 ns | 111.37 ns | 149.49 ns | 152.17 ns | 112.42 ns | 141.11 ns | 83.20 us |
|   | Mode | **82.30 ns** | 88.31 ns | 110.52 ns | 110.96 ns | 148.46 ns | 151.25 ns | 112.67 ns | 140.98 ns | 83.22 us |
|   | StdDev | 1.38 ns | 0.34 ns | 1.26 ns | 1.33 ns | 1.53 ns | 1.03 ns | **0.26 ns** | 1.09 ns | 0.41 us |
| 9 | Mean | 93.49 ns | 99.69 ns | 133.62 ns | 136.79 ns | 171.92 ns | 176.28 ns | **28.65 ns** | 38.82 ns | 82.22 us |
|   | Mode | 93.40 ns | 99.15 ns | 132.78 ns | 135.47 ns | 169.76 ns | 176.14 ns | **27.66 ns** | 38.62 ns | 82.12 us |
|   | StdDev | 7.29 ns | **1.42 ns** | 3.01 ns | 3.70 ns | 4.08 ns | 3.24 ns | 5.06 ns | 2.98 ns | 0.14 us |
| 10 | Mean | 104.92 ns | 110.62 ns | 155.50 ns | 157.45 ns | 196.32 ns | 199.42 ns | **31.63 ns** | 41.48 ns | 82.29 us |
|   | Mode | 104.84 ns | 110.44 ns | 154.50 ns | 156.51 ns | 195.38 ns | 198.32 ns | **31.36 ns** | 40.68 ns | 82.22 us |
|   | StdDev | 0.69 ns | 0.98 ns | 4.75 ns | 3.81 ns | 4.24 ns | 3.37 ns | **0.53 ns** | 5.28 ns | 0.15 us |
| 16 | Mean | **182.90 ns** | 191.28 ns | 343.20 ns | 330.60 ns | 370.53 ns | 367.94 ns | 271.62 ns | 306.29 ns | 84.18 us |
|   | Mode | **182.63 ns** | 191.39 ns | 334.68 ns | 328.96 ns | 369.47 ns | 361.67 ns | 271.23 ns | 305.53 ns | 84.07 us |
|   | StdDev | 1.22 ns | **0.81 ns** | 62.13 ns | 4.73 ns | 5.98 ns | 29.71 ns | 0.88 ns | 4.81 ns | 0.10 us |
| 32 | Mean | **547.17 ns** | 572.66 ns | 851.56 ns | 854.34 ns | 1.19 us | 1.15 us | 866.82 ns | 870.46 ns | 86.51 us |
|   | Mode | **545.47 ns** | 571.54 ns | 850.28 ns | 835.61 ns | 1.19 us | 1.15 us | 856.84 ns | 874.58 ns | 86.41 us |
|   | StdDev | 2.94 ns | **1.82 ns** | 2.65 ns | 96.46 ns | 0.01 us | 0.04 us | 58.25 ns | 6.61 ns | 0.12 us |
| 64 | Mean | 3.04 us | **3.02 us** | 3.31 us | 3.35 us | 4.36 us | 4.38 us | 4.50 us | 4.38 us | 90.88 us |
|   | Mode | 3.03 us | **3.02 us** | 3.29 us | 3.27 us | 4.38 us | 4.31 us | 4.45 us | 4.39 us | 90.84 us |
|   | StdDev | **0.01 us** | **0.01 us** | 0.02 us | 0.34 us | 0.04 us | 0.33 us | 0.05 us | 0.12 us | 0.12 us |
| 128 | Mean | - | **16.75 us** | - | 23.95 us | - | 21.31 us | - | 21.45 us | 257.27 us |
|   | Mode | - | **16.70 us** | - | 23.82 us | - | 21.29 us | - | 21.45 us | 257.13 us |
|   | StdDev | - | **0.05 us** | - | 0.46 us | - | 0.32 us | - | 0.38 us | 0.18 us |
| 256 | Mean | - | 100.58 us | - | **100.19 us** | - | 111.30 us | - | 105.87 us | 643.15 us |
|   | Mode | - | **99.88 us** | - | 99.98 us | - | 110.93 us | - | 104.64 us | 642.56 us |
|   | StdDev | - | 1.51 us | - | **0.48 us** | - | 0.91 us | - | 2.36 us | 2.75 us |
| 512 | Mean | - | **741.57 us** | - | 798.47 us | - | 817.26 us | - | 759.27 us | 1.42 ms |
|   | Mode | - | **737.51 us** | - | 792.02 us | - | 806.18 us | - | 756.75 us | 1.42 ms |
|   | StdDev | - | 2.21 us | - | 7.10 us | - | 9.92 us | - | 2.98 us | **0.00 ms** |
| 1024 | Mean | - | 5.19 ms | - | 5.16 ms | - | 5.62 ms | - | 5.22 ms | **2.96 ms** |
|   | Mode | - | 5.07 ms | - | 4.96 ms | - | 5.62 ms | - | 5.28 ms | **2.96 ms** |
|   | StdDev | - | 0.08 ms | - | 0.12 ms | - | **0.00 ms** | - | 0.10 ms | **0.00 ms** |
| 2048 | Mean | - | 41.15 ms | - | 39.86 ms | - | 41.16 ms | - | 39.53 ms | **7.67 ms** |
|   | Mode | - | 40.04 ms | - | 39.55 ms | - | 41.07 ms | - | 39.51 ms | **7.52 ms** |
|   | StdDev | - | 0.80 ms | - | 0.23 ms | - | 0.07 ms | - | **0.03 ms** | 0.31 ms |

#### QR Factorization (`LAPACKE_dgeqrf` / `Eigen::HouseholderQR` / `cusolverDnDgeqrf`, `N <= 2048`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | **8.59 ns** | 56.12 ns | 115.89 ns | 116.02 ns | 114.32 ns | 116.30 ns | 98.47 ns | 102.41 ns | 16.75 us |
|   | Mode | **8.56 ns** | 54.57 ns | 115.81 ns | 115.77 ns | 114.27 ns | 116.10 ns | 93.67 ns | 102.23 ns | 16.82 us |
|   | StdDev | **0.34 ns** | 1.84 ns | 1.30 ns | 1.37 ns | 1.25 ns | 1.31 ns | 7.49 ns | 1.35 ns | 0.11 us |
| 3 | Mean | **58.78 ns** | 95.47 ns | 154.62 ns | 154.24 ns | 199.89 ns | 199.57 ns | 162.71 ns | 189.27 ns | 22.48 us |
|   | Mode | **58.63 ns** | 95.18 ns | 154.48 ns | 155.19 ns | 199.08 ns | 198.96 ns | 162.02 ns | 189.31 ns | 22.40 us |
|   | StdDev | **0.36 ns** | 0.48 ns | 1.51 ns | 1.42 ns | 1.10 ns | 1.37 ns | 7.94 ns | 1.03 ns | 0.13 us |
| 4 | Mean | **87.98 ns** | 127.00 ns | 182.71 ns | 180.22 ns | 298.02 ns | 294.70 ns | 246.57 ns | 279.54 ns | 28.17 us |
|   | Mode | **87.90 ns** | 127.43 ns | 177.95 ns | 179.45 ns | 290.94 ns | 294.86 ns | 246.17 ns | 279.07 ns | 28.17 us |
|   | StdDev | **0.61 ns** | 0.62 ns | 24.96 ns | 10.89 ns | 37.85 ns | 1.03 ns | 1.03 ns | 1.09 ns | 0.12 us |
| 5 | Mean | **121.94 ns** | 160.01 ns | 221.57 ns | 218.66 ns | 422.75 ns | 406.78 ns | 319.77 ns | 386.94 ns | 33.96 us |
|   | Mode | **121.75 ns** | 160.47 ns | 221.60 ns | 217.62 ns | 425.10 ns | 406.61 ns | 318.31 ns | 383.63 ns | 34.09 us |
|   | StdDev | 1.28 ns | **0.71 ns** | 1.43 ns | 1.41 ns | 50.32 ns | 1.38 ns | 8.93 ns | 15.38 ns | 0.13 us |
| 6 | Mean | **157.58 ns** | 195.29 ns | 269.12 ns | 271.86 ns | 528.28 ns | 519.99 ns | 430.66 ns | 480.75 ns | 39.77 us |
|   | Mode | **157.26 ns** | 195.43 ns | 267.78 ns | 269.44 ns | 523.35 ns | 518.69 ns | 429.35 ns | 480.00 ns | 39.75 us |
|   | StdDev | 1.15 ns | **0.53 ns** | 10.83 ns | 8.44 ns | 49.66 ns | 2.94 ns | 9.35 ns | 0.86 ns | 0.21 us |
| 7 | Mean | **194.58 ns** | 231.62 ns | 313.01 ns | 317.45 ns | 628.65 ns | 639.72 ns | 485.30 ns | 583.66 ns | 45.63 us |
|   | Mode | **194.76 ns** | 231.48 ns | 312.01 ns | 316.32 ns | 616.86 ns | 636.97 ns | 483.89 ns | 581.19 ns | 45.42 us |
|   | StdDev | **0.35 ns** | 0.76 ns | 1.33 ns | 8.53 ns | 44.34 ns | 7.56 ns | 8.75 ns | 9.23 ns | 0.40 us |
| 8 | Mean | **230.41 ns** | 268.18 ns | 363.87 ns | 368.48 ns | 767.71 ns | 754.41 ns | 466.99 ns | 693.78 ns | 51.24 us |
|   | Mode | **229.27 ns** | 266.70 ns | 363.12 ns | 368.57 ns | 764.36 ns | 752.08 ns | 466.28 ns | 690.56 ns | 51.13 us |
|   | StdDev | 9.01 ns | 8.16 ns | 6.97 ns | **1.35 ns** | 43.16 ns | 12.16 ns | 4.81 ns | 17.25 ns | 0.24 us |
| 9 | Mean | **268.57 ns** | 309.39 ns | 425.20 ns | 425.81 ns | 910.43 ns | 897.03 ns | 575.70 ns | 816.30 ns | 57.09 us |
|   | Mode | **268.41 ns** | 308.91 ns | 419.81 ns | 426.95 ns | 876.92 ns | 892.61 ns | 565.94 ns | 815.66 ns | 57.05 us |
|   | StdDev | **0.95 ns** | 2.15 ns | 35.56 ns | 4.39 ns | 138.95 ns | 6.19 ns | 57.23 ns | 4.12 ns | 0.11 us |
| 10 | Mean | **307.75 ns** | 348.79 ns | 495.07 ns | 484.61 ns | 1.08 us | 1.03 us | 637.51 ns | 918.60 ns | 63.04 us |
|   | Mode | **307.58 ns** | 348.38 ns | 485.78 ns | 486.57 ns | 1.05 us | 1.02 us | 633.82 ns | 918.64 ns | 62.97 us |
|   | StdDev | **0.89 ns** | 1.73 ns | 53.96 ns | 4.10 ns | 0.12 us | 0.04 us | 24.34 ns | 2.90 ns | 0.11 us |
| 16 | Mean | **607.24 ns** | 642.80 ns | 936.69 ns | 935.98 ns | 2.08 us | 2.13 us | 1.25 us | 1.64 us | 98.34 us |
|   | Mode | **607.21 ns** | 641.40 ns | 935.02 ns | 935.57 ns | 2.05 us | 2.15 us | 1.23 us | 1.64 us | 98.26 us |
|   | StdDev | 2.43 ns | 3.09 ns | 37.37 ns | 4.29 ns | 0.16 us | 0.06 us | 0.05 us | **0.00 us** | 0.19 us |
| 32 | Mean | **2.24 us** | 2.42 us | 4.43 us | 4.62 us | 6.27 us | 6.14 us | 5.65 us | 5.71 us | 195.10 us |
|   | Mode | **2.23 us** | 2.38 us | 4.41 us | 4.59 us | 6.20 us | 6.24 us | 5.59 us | 5.68 us | 194.86 us |
|   | StdDev | **0.05 us** | 0.08 us | 0.09 us | 0.18 us | 0.25 us | 0.17 us | 0.16 us | 0.09 us | 0.25 us |
| 64 | Mean | **13.06 us** | 13.12 us | 15.56 us | 16.84 us | 24.14 us | 24.16 us | 21.54 us | 21.92 us | 478.14 us |
|   | Mode | **13.06 us** | 13.11 us | 15.43 us | 16.73 us | 24.12 us | 24.28 us | 21.51 us | 21.89 us | 466.56 us |
|   | StdDev | **0.02 us** | **0.02 us** | 0.33 us | 0.38 us | 0.05 us | 0.49 us | 0.12 us | 0.12 us | 37.44 us |
| 128 | Mean | - | 124.07 us | - | **92.42 us** | - | 155.48 us | - | 98.76 us | 1.23 ms |
|   | Mode | - | 124.00 us | - | **92.35 us** | - | 153.75 us | - | 98.08 us | 1.22 ms |
|   | StdDev | - | 2.44 us | - | **0.39 us** | - | 2.92 us | - | 1.44 us | 0.06 ms |
| 256 | Mean | - | 753.07 us | - | **466.57 us** | - | 662.87 us | - | 489.68 us | 1.73 ms |
|   | Mode | - | 752.22 us | - | **463.43 us** | - | 660.97 us | - | 485.88 us | 1.73 ms |
|   | StdDev | - | 6.92 us | - | 14.06 us | - | 10.70 us | - | 2.92 us | **0.00 ms** |
| 512 | Mean | - | 5.41 ms | - | **3.19 ms** | - | 3.84 ms | - | 3.49 ms | 4.01 ms |
|   | Mode | - | 5.38 ms | - | **3.18 ms** | - | 3.69 ms | - | 3.48 ms | 4.00 ms |
|   | StdDev | - | 0.03 ms | - | **0.01 ms** | - | 0.08 ms | - | **0.01 ms** | **0.01 ms** |
| 1024 | Mean | - | 38.74 ms | - | 22.82 ms | - | 26.80 ms | - | 23.30 ms | **11.79 ms** |
|   | Mode | - | 38.64 ms | - | 22.70 ms | - | 26.42 ms | - | 22.73 ms | **11.75 ms** |
|   | StdDev | - | **0.07 ms** | - | 0.12 ms | - | 0.25 ms | - | 0.45 ms | 0.09 ms |
| 2048 | Mean | - | 320.51 ms | - | 172.75 ms | - | 192.35 ms | - | 174.48 ms | **44.16 ms** |
|   | Mode | - | 314.71 ms | - | 168.99 ms | - | 188.19 ms | - | 174.33 ms | **44.03 ms** |
|   | StdDev | - | 4.24 ms | - | 4.31 ms | - | 2.99 ms | - | **0.13 ms** | 0.29 ms |

#### SVD Factorization (`LAPACKE_dgesdd` / `Eigen::BDCSVD` / `cusolverDnDgesvd`, `N <= 512`)

| N | Metric | Kernel (Static) | Kernel (Dyn) | MKL (Static) | MKL (Dyn) | OpenBLAS (Static) | OpenBLAS (Dyn) | Eigen (Static) | Eigen (Dyn) | cuBLAS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | Mean | **53.38 ns** | 79.96 ns | 760.52 ns | 766.46 ns | 871.76 ns | 894.33 ns | 165.76 ns | 204.82 ns | 76.93 us |
|   | Mode | **53.60 ns** | 78.95 ns | 756.16 ns | 764.79 ns | 868.33 ns | 873.18 ns | 164.81 ns | 226.87 ns | 76.72 us |
|   | StdDev | **0.37 ns** | 1.12 ns | 23.63 ns | 3.45 ns | 7.16 ns | 73.05 ns | 1.63 ns | 28.15 ns | 0.59 us |
| 3 | Mean | **100.10 ns** | 136.10 ns | 1.12 us | 1.12 us | 1.24 us | 1.21 us | 219.14 ns | 251.36 ns | 109.70 us |
|   | Mode | **100.25 ns** | 121.46 ns | 1.12 us | 1.12 us | 1.22 us | 1.20 us | 217.47 ns | 232.79 ns | 109.01 us |
|   | StdDev | **0.37 ns** | 19.18 ns | 0.01 us | 0.01 us | 0.07 us | 0.02 us | 3.29 ns | 30.66 ns | 0.69 us |
| 4 | Mean | **131.07 ns** | 171.43 ns | 1.42 us | 1.45 us | 1.61 us | 1.58 us | 259.30 ns | 274.89 ns | 133.08 us |
|   | Mode | **131.00 ns** | 155.44 ns | 1.41 us | 1.44 us | 1.57 us | 1.58 us | 258.97 ns | 274.26 ns | 132.12 us |
|   | StdDev | **0.84 ns** | 28.97 ns | 0.02 us | 0.02 us | 0.16 us | 0.01 us | 3.96 ns | 2.71 ns | 1.32 us |
| 5 | Mean | **193.82 ns** | 261.65 ns | 1.79 us | 1.83 us | 1.90 us | 1.83 us | 337.33 ns | 352.65 ns | 171.57 us |
|   | Mode | **193.03 ns** | 239.52 ns | 1.78 us | 1.82 us | 1.86 us | 1.82 us | 337.27 ns | 349.52 ns | 170.67 us |
|   | StdDev | **0.64 ns** | 30.79 ns | 0.02 us | 0.01 us | 0.13 us | 0.02 us | 4.36 ns | 12.08 ns | 1.63 us |
| 6 | Mean | **274.63 ns** | 374.72 ns | 2.13 us | 2.17 us | 2.41 us | 2.37 us | 429.02 ns | 447.86 ns | 201.06 us |
|   | Mode | **274.21 ns** | 347.82 ns | 2.11 us | 2.16 us | 2.37 us | 2.35 us | 426.73 ns | 445.92 ns | 202.18 us |
|   | StdDev | **1.14 ns** | 42.91 ns | 0.07 us | 0.02 us | 0.08 us | 0.03 us | 13.60 ns | 14.15 ns | 2.03 us |
| 7 | Mean | **354.08 ns** | 447.33 ns | 2.55 us | 2.60 us | 2.88 us | 2.85 us | 523.89 ns | 551.61 ns | 251.20 us |
|   | Mode | **351.62 ns** | 436.31 ns | 2.55 us | 2.59 us | 2.84 us | 2.83 us | 522.69 ns | 550.36 ns | 250.28 us |
|   | StdDev | 12.02 ns | 35.79 ns | 0.02 us | 0.03 us | 0.11 us | 0.06 us | 3.63 ns | **2.95 ns** | 1.27 us |
| 8 | Mean | **383.03 ns** | 456.78 ns | 2.91 us | 2.97 us | 2.93 us | 2.90 us | 549.57 ns | 579.39 ns | 232.99 us |
|   | Mode | **383.31 ns** | 434.63 ns | 2.90 us | 2.97 us | 2.91 us | 2.88 us | 545.55 ns | 578.44 ns | 231.38 us |
|   | StdDev | **1.21 ns** | 45.64 ns | 0.02 us | 0.06 us | 0.11 us | 0.04 us | 9.55 ns | 10.39 ns | 0.93 us |
| 9 | Mean | **498.86 ns** | 840.29 ns | 3.29 us | 3.39 us | 3.86 us | 3.79 us | 685.04 ns | 734.66 ns | 331.76 us |
|   | Mode | **498.27 ns** | 824.55 ns | 3.28 us | 3.36 us | 3.80 us | 3.80 us | 685.66 ns | 701.74 ns | 330.62 us |
|   | StdDev | **5.88 ns** | 13.58 ns | 0.03 us | 0.13 us | 0.05 us | 0.03 us | 34.39 ns | 104.95 ns | 2.71 us |
| 10 | Mean | **610.04 ns** | 1033.73 ns | 3.54 us | 3.69 us | 4.63 us | 4.66 us | 768.51 ns | 791.82 ns | 380.55 us |
|   | Mode | **609.50 ns** | 947.60 ns | 3.57 us | 3.68 us | 4.61 us | 4.63 us | 758.67 ns | 783.95 ns | 376.46 us |
|   | StdDev | **2.67 ns** | 146.18 ns | 0.04 us | 0.02 us | 0.08 us | 0.12 us | 42.30 ns | 18.91 ns | 2.92 us |
| 16 | Mean | **1.39 us** | 1.91 us | 6.44 us | 6.64 us | 9.24 us | 9.12 us | 12.78 us | 13.12 us | 460.93 us |
|   | Mode | **1.38 us** | 1.91 us | 6.37 us | 6.61 us | 9.12 us | 9.10 us | 12.72 us | 13.11 us | 459.81 us |
|   | StdDev | **0.00 us** | 0.02 us | 0.13 us | 0.14 us | 0.52 us | 0.15 us | 0.15 us | 0.16 us | 1.92 us |
| 32 | Mean | **7.91 us** | 9.77 us | 19.62 us | 19.78 us | 29.85 us | 29.66 us | 43.30 us | 43.63 us | 972.62 us |
|   | Mode | **7.89 us** | 9.74 us | 19.51 us | 19.69 us | 29.65 us | 29.35 us | 42.95 us | 43.50 us | 972.87 us |
|   | StdDev | **0.02 us** | 0.11 us | 0.23 us | 0.20 us | 0.98 us | 0.54 us | 0.64 us | 0.92 us | 5.08 us |
| 64 | Mean | **42.49 us** | 47.56 us | 94.54 us | 95.10 us | 141.75 us | 129.92 us | 174.95 us | 173.40 us | 2.45 ms |
|   | Mode | **42.41 us** | 47.55 us | 92.68 us | 92.40 us | 136.63 us | 129.71 us | 167.63 us | 169.72 us | 2.45 ms |
|   | StdDev | 0.04 us | 0.05 us | 1.06 us | 1.69 us | 5.60 us | 0.61 us | 6.93 us | 5.53 us | **0.00 ms** |
| 128 | Mean | - | **345.92 us** | - | 510.51 us | - | 727.80 us | - | 838.65 us | 5.05 ms |
|   | Mode | - | **345.37 us** | - | 509.91 us | - | 721.74 us | - | 831.12 us | 5.03 ms |
|   | StdDev | - | **1.50 us** | - | 1.96 us | - | 6.08 us | - | 12.19 us | 0.05 ms |
| 256 | Mean | - | **2.68 ms** | - | 2.97 ms | - | 3.81 ms | - | 4.37 ms | 10.09 ms |
|   | Mode | - | **2.67 ms** | - | 2.95 ms | - | 3.81 ms | - | 4.37 ms | 10.00 ms |
|   | StdDev | - | 0.01 ms | - | 0.03 ms | - | **0.00 ms** | - | 0.01 ms | 0.22 ms |
| 512 | Mean | - | 22.75 ms | - | **20.54 ms** | - | 24.90 ms | - | 32.83 ms | 25.65 ms |
|   | Mode | - | 22.74 ms | - | **20.36 ms** | - | 24.84 ms | - | 32.63 ms | 25.82 ms |
|   | StdDev | - | **0.01 ms** | - | 0.16 ms | - | 0.05 ms | - | 0.17 ms | 0.14 ms |

### Sparse

#### Sparse AXPY (`double`, `cblas_daxpyi`)

| N | Metric | Kernel | MKL |
|---:|---|---:|---:|
| 8 | Mean | **3.01 ns** | 3.46 ns |
|   | Mode | **3.02 ns** | 3.30 ns |
|   | StdDev | **0.26 ns** | 0.47 ns |
| 32 | Mean | **8.16 ns** | 8.33 ns |
|   | Mode | **8.07 ns** | 8.33 ns |
|   | StdDev | 0.34 ns | **0.13 ns** |
| 128 | Mean | **26.66 ns** | 27.26 ns |
|   | Mode | **26.18 ns** | 27.02 ns |
|   | StdDev | 1.33 ns | **1.20 ns** |
| 512 | Mean | **112.18 ns** | 113.66 ns |
|   | Mode | **114.39 ns** | 119.62 ns |
|   | StdDev | **4.24 ns** | 5.49 ns |
| 2048 | Mean | 1.52 us | **1.51 us** |
|   | Mode | 1.51 us | **1.50 us** |
|   | StdDev | 0.03 us | **0.02 us** |
| 8192 | Mean | **6.01 us** | 6.08 us |
|   | Mode | 6.03 us | **6.02 us** |
|   | StdDev | 0.13 us | **0.11 us** |
| 32768 | Mean | **39.90 us** | 42.70 us |
|   | Mode | **38.46 us** | 42.22 us |
|   | StdDev | 1.72 us | **0.55 us** |

#### Sparse AXPY (`float`, `cblas_saxpyi`)

| N | Metric | Kernel | MKL |
|---:|---|---:|---:|
| 8 | Mean | **3.00 ns** | 4.85 ns |
|   | Mode | **2.99 ns** | 4.84 ns |
|   | StdDev | **0.04 ns** | 0.08 ns |
| 32 | Mean | **8.10 ns** | 8.28 ns |
|   | Mode | **8.08 ns** | 8.30 ns |
|   | StdDev | 0.50 ns | **0.10 ns** |
| 128 | Mean | **26.16 ns** | 27.82 ns |
|   | Mode | **26.14 ns** | 26.93 ns |
|   | StdDev | **0.32 ns** | 2.37 ns |
| 512 | Mean | **100.59 ns** | 101.89 ns |
|   | Mode | **98.34 ns** | 101.10 ns |
|   | StdDev | 3.19 ns | **1.86 ns** |
| 2048 | Mean | 922.92 ns | **921.27 ns** |
|   | Mode | 919.29 ns | **918.59 ns** |
|   | StdDev | 16.24 ns | **9.71 ns** |
| 8192 | Mean | 3.68 us | **3.67 us** |
|   | Mode | **3.67 us** | **3.67 us** |
|   | StdDev | 0.04 us | **0.02 us** |
| 32768 | Mean | **15.33 us** | 15.95 us |
|   | Mode | **15.18 us** | 15.80 us |
|   | StdDev | 0.31 us | **0.25 us** |

#### CSR SpMV (`double`, `nnz/row = 16`, `mkl_sparse_d_mv`)

| N | Metric | Kernel | MKL |
|---:|---|---:|---:|
| 64 | Mean | **192.73 ns** | 319.97 ns |
|   | Mode | **191.93 ns** | 315.28 ns |
|   | StdDev | **4.18 ns** | 8.90 ns |
| 256 | Mean | **809.87 ns** | 936.89 ns |
|   | Mode | **803.58 ns** | 935.11 ns |
|   | StdDev | 7.47 ns | **7.40 ns** |
| 1024 | Mean | 3.46 us | **3.44 us** |
|   | Mode | 3.45 us | **3.40 us** |
|   | StdDev | **0.03 us** | 0.06 us |
| 4096 | Mean | **15.50 us** | 15.59 us |
|   | Mode | **15.26 us** | 15.36 us |
|   | StdDev | 0.30 us | **0.23 us** |
| 16384 | Mean | **63.23 us** | 69.65 us |
|   | Mode | **62.39 us** | 68.81 us |
|   | StdDev | **1.10 us** | 1.11 us |

#### Sparse Solvers (2D 5-point Laplacian, CG / BiCGSTAB vs MKL PARDISO)

| N | Metric | CG Factor | CG Solve | BiCGSTAB Solve | PARDISO Factor | PARDISO Solve | PARDISO Full |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | Mean | **100.77 ns** | 2.72 us | 4.07 us | 38.47 us | 1.28 us | 39.11 us |
|   | Mode | **100.00 ns** | 2.71 us | 4.05 us | 36.73 us | 1.27 us | 38.52 us |
|   | StdDev | **2.01 ns** | 0.03 us | 0.13 us | 4.39 us | 0.01 us | 1.41 us |
| 256 | Mean | **455.03 ns** | 23.87 us | 37.09 us | 191.32 us | 4.05 us | 199.35 us |
|   | Mode | **455.15 ns** | 23.67 us | 36.67 us | 192.80 us | 3.99 us | 203.71 us |
|   | StdDev | **2.08 ns** | 0.74 us | 0.88 us | 4.31 us | 0.17 us | 5.78 us |
| 1024 | Mean | **1.52 us** | 196.52 us | 306.61 us | 681.55 us | 14.49 us | 701.89 us |
|   | Mode | **1.51 us** | 194.47 us | 303.31 us | 672.71 us | 14.42 us | 695.39 us |
|   | StdDev | **0.02 us** | 2.50 us | 11.08 us | 4.86 us | 0.16 us | 5.59 us |
| 4096 | Mean | **5.80 us** | 1.62 ms | 2.59 ms | 2.62 ms | 61.01 us | 2.70 ms |
|   | Mode | **5.83 us** | 1.61 ms | 2.60 ms | 2.59 ms | 59.96 us | 2.69 ms |
|   | StdDev | **0.06 us** | 0.01 ms | 0.01 ms | 0.02 ms | 1.76 us | 0.02 ms |
