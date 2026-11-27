#!/usr/bin/env python3
"""Run KernelMicrobenchmarks across all backends and generate README.md tables."""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
from typing import Dict, List, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

BUILD_CONFIGS = [
    ("OpenBLAS", "cmake-build-gcc-release", "gcc-release", []),
    ("MKL", "cmake-build-gcc-release-mkl", "gcc-release", ["-DLA_USE_MKL=ON", "-DLA_USE_CUDA=OFF"]),
    ("AOCL", "cmake-build-aocc-release", "aocc-release", ["-DLA_USE_MKL=OFF", "-DLA_USE_AOCL=ON", "-DLA_USE_CUDA=OFF"]),
    ("Eigen", "cmake-build-gcc-release-eigen", "gcc-release", ["-DLA_USE_MKL=OFF", "-DLA_USE_EIGEN=ON", "-DLA_USE_CUDA=OFF"]),
]

BACKENDS = ["Kernel", "OpenBLAS", "MKL", "AOCL", "Eigen", "cuBLAS"]

SINGLE_THREAD_ROUTINES = [
    "Dot",
    "EuclideanNorm",
    "AbsoluteSum",
    "Axpy",
    "Scale",
    "Gemv",
    "TriangularSolve",
    "TridiagMultiply",
    "TridiagSolve",
    "PluFactor",
    "CholeskyFactor",
    "QrFactor",
    "SvdFactor",
]

SECTIONS = [
    (
        "Level 1 BLAS",
        [
            ("Dot", "Dot (`cblas_ddot` / `cublasDdot`)"),
            ("EuclideanNorm", "Euclidean Norm (`cblas_dnrm2` / `cublasDnrm2`)"),
            ("AbsoluteSum", "Absolute Sum (`cblas_dasum` / `cublasDasum`)"),
            ("Axpy", "AXPY (`cblas_daxpy` / `cublasDaxpy`)"),
            ("Scale", "Scale (`cblas_dscal` / `cublasDscal`)"),
        ],
    ),
    (
        "Level 2 BLAS",
        [
            ("Gemv", "GEMV (`cblas_dgemv` / `cublasDgemv`)"),
            ("TriangularSolve", "Triangular Solve (`cblas_dtrsv` / `cublasDtrsv`)"),
        ],
    ),
    (
        "Level 3 BLAS",
        [
            ("Gemm", "GEMM (`cblas_dgemm` / `cublasDgemm`, multi-threaded CPU)"),
        ],
    ),
    (
        "Tridiagonal",
        [
            ("TridiagMultiply", "Tridiagonal Multiply (`nrhs = 4`)"),
            ("TridiagSolve", "Tridiagonal Solve (`LAPACKE_dgtsv` / MKL `ddtsvb`, `nrhs = 4`)"),
        ],
    ),
    (
        "Dense LAPACK",
        [
            ("PluFactor", "PLU Factorization (`LAPACKE_dgetrf` / `Eigen::PartialPivLU` / `cusolverDnDgetrf`, `N <= 2048`)"),
            ("CholeskyFactor", "Cholesky Factorization (`LAPACKE_dpotrf` / `Eigen::LLT` / `cusolverDnDpotrf`, `N <= 2048`)"),
            ("QrFactor", "QR Factorization (`LAPACKE_dgeqrf` / `Eigen::HouseholderQR` / `cusolverDnDgeqrf`, `N <= 2048`)"),
            ("SvdFactor", "SVD Factorization (`LAPACKE_dgesdd` / `Eigen::BDCSVD` / `cusolverDnDgesvd`, `N <= 512`)"),
        ],
    ),
]


def to_ns(val_str: str) -> float:
    parts = val_str.strip().split()
    val = float(parts[0])
    unit = parts[1] if len(parts) > 1 else "ns"
    if unit == "ns":
        return val
    if unit == "us":
        return val * 1e3
    if unit == "ms":
        return val * 1e6
    if unit == "s":
        return val * 1e9
    return val


def run_binary(
    exe: pathlib.Path,
    routine: str | None,
    layer: str | None,
    single_thread: bool,
    pin_pcore: bool,
) -> List[Tuple[str, str, str, int, str, str, str]]:
    cmd: List[str] = []
    if pin_pcore:
        cmd.extend(["taskset", "-c", "0"])
    cmd.append(str(exe))
    if routine is not None:
        cmd.append(routine)
        if layer is not None:
            cmd.extend(["0", layer])

    env = os.environ.copy()
    aocl_lib_dirs = [
        str(REPO_ROOT / "aocl" / "amd-utils" / "lib"),
        str(REPO_ROOT / "aocl" / "amd-blis" / "lib" / "LP64"),
        str(REPO_ROOT / "aocl" / "amd-libflame" / "lib" / "LP64"),
        "/opt/AMD/aocc-compiler-6.0.0/lib",
    ]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(aocl_lib_dirs + ([existing_ld] if existing_ld else []))
    if single_thread:
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["BLIS_NUM_THREADS"] = "1"
    else:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            env.pop(k, None)

    print(f"Running: {' '.join(cmd)} (single_thread={single_thread})", file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    rows: List[Tuple[str, str, str, int, str, str, str]] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("|") or line.startswith("| Backend") or line.startswith("|---"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) == 7:
            backend, rout, lyr, n_str, mean_s, mode_s, std_s = cols
            rows.append((backend, rout, lyr, int(n_str), mean_s, mode_s, std_s))
    return rows


def ensure_builds() -> None:
    for name, build_dir_name, preset, extra_args in BUILD_CONFIGS:
        build_dir = REPO_ROOT / build_dir_name
        cache_file = build_dir / "CMakeCache.txt"
        if not cache_file.exists():
            cfg_cmd = ["cmake", "-S", str(REPO_ROOT), "-B", str(build_dir), f"--preset={preset}", *extra_args]
            print(f"Configuring {name}: {' '.join(cfg_cmd)}", file=sys.stderr, flush=True)
            subprocess.run(cfg_cmd, check=True)
        build_cmd = ["cmake", "--build", str(build_dir), "--target", "KernelMicrobenchmarks", "-j"]
        print(f"Building {name}: {' '.join(build_cmd)}", file=sys.stderr, flush=True)
        subprocess.run(build_cmd, check=True)


def query_hardware_info() -> Tuple[str, str]:
    cpu_line = "**13th Gen Intel Core i9-13900K** (x86_64, AVX2/FMA)"
    try:
        lscpu_out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        kv: Dict[str, str] = {}
        for line in lscpu_out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()
        model = kv.get("Model name", "Unknown CPU")
        arch = kv.get("Architecture", "x86_64")
        cpus = kv.get("CPU(s)", "?")
        cores = kv.get("Core(s) per socket", "?")
        l1d = kv.get("L1d cache", "?")
        l2 = kv.get("L2 cache", "?")
        l3 = kv.get("L3 cache", "?")
        flags = set(kv.get("Flags", "").split())
        isa = [f.upper() for f in ("sse4_2", "avx", "avx2", "fma", "f16c", "avx_vnni", "avx512f") if f in flags]
        isa_str = ", ".join(isa) if isa else "unknown"
        cpu_line = (
            f"**{model}** ({arch}, {cores} cores / {cpus} threads; "
            f"ISA: `{isa_str}`; L1d: {l1d}, L2: {l2}, L3: {l3})"
        )
    except Exception:
        pass

    gpu_line = "**NVIDIA GeForce RTX 4070 SUPER** (Ada Lovelace, Compute Capability 8.9)"
    try:
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version,compute_mode",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if q:
            parts = [p.strip() for p in q.splitlines()[0].split(",")]
            if len(parts) >= 5:
                name, cc, mem, drv, mode = parts[:5]
                gen = "Ada Lovelace" if cc.startswith("8.9") else (f"CC {cc}")
                gpu_line = (
                    f"**{name}** ({gen}, Compute Capability `{cc}`, {mem}, "
                    f"Compute Mode: `{mode}`, Driver `{drv}`)"
                )
    except Exception:
        pass

    return cpu_line, gpu_line


def main() -> int:
    parser = argparse.ArgumentParser(description="Build, benchmark, and generate README.md tables.")
    parser.add_argument("--skip-build", action="store_true", help="Skip CMake configure/build steps.")
    args = parser.parse_args()

    if not args.skip_build:
        ensure_builds()

    bins = {
        "OpenBLAS": REPO_ROOT / "cmake-build-gcc-release" / "bin" / "KernelMicrobenchmarks",
        "MKL": REPO_ROOT / "cmake-build-gcc-release-mkl" / "bin" / "KernelMicrobenchmarks",
        "AOCL": REPO_ROOT / "cmake-build-aocc-release" / "bin" / "KernelMicrobenchmarks",
        "Eigen": REPO_ROOT / "cmake-build-gcc-release-eigen" / "bin" / "KernelMicrobenchmarks",
    }
    for name, path in bins.items():
        if not path.exists():
            print(f"Missing binary for {name}: {path}", file=sys.stderr)
            return 1

    # data[(routine, n)][col_name] = (mean_s, mode_s, std_s)
    data: Dict[Tuple[str, int], Dict[str, Tuple[str, str, str]]] = {}

    def record(rows: List[Tuple[str, str, str, int, str, str, str]], source: str) -> None:
        for _backend, rout, lyr, n, mean_s, mode_s, std_s in rows:
            if lyr == "Kernel" and source == "OpenBLAS":
                col = "Kernel"
            elif lyr == "cuBLAS" and source == "OpenBLAS":
                col = "cuBLAS"
            elif lyr == "Backend":
                col = source
            else:
                continue
            data.setdefault((rout, n), {})[col] = (mean_s, mode_s, std_s)

    # Single-threaded non-GEMM routines (pinned to P-core 0)
    for r in SINGLE_THREAD_ROUTINES:
        record(run_binary(bins["OpenBLAS"], r, None, single_thread=True, pin_pcore=True), "OpenBLAS")
        record(run_binary(bins["MKL"], r, "Backend", single_thread=True, pin_pcore=True), "MKL")
        record(run_binary(bins["AOCL"], r, "Backend", single_thread=True, pin_pcore=True), "AOCL")
        record(run_binary(bins["Eigen"], r, "Backend", single_thread=True, pin_pcore=True), "Eigen")

    # Multi-threaded GEMM (no core pinning)
    record(run_binary(bins["OpenBLAS"], "Gemm", None, single_thread=False, pin_pcore=False), "OpenBLAS")
    record(run_binary(bins["MKL"], "Gemm", "Backend", single_thread=False, pin_pcore=False), "MKL")
    record(run_binary(bins["AOCL"], "Gemm", "Backend", single_thread=False, pin_pcore=False), "AOCL")
    record(run_binary(bins["Eigen"], "Gemm", "Backend", single_thread=False, pin_pcore=False), "Eigen")

    cpu_info, gpu_info = query_hardware_info()
    out: List[str] = [
        "# LinearAlgebra",
        "",
        "## Microbenchmarks (`double`, Release)",
        "",
        "Measured with `Profiler` (`KernelMicrobenchmarks`, warmed up, batched via `nIterationsPerCycle`):",
        f"- **CPU**: {cpu_info}",
        f"- **GPU**: {gpu_info}",
        "- **Level 1 / Level 2 / Tridiagonal / Dense LAPACK**: single-threaded CPU (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1`, pinned to P-core 0) + GPU (`cuBLAS`/`cuSOLVER`).",
        "- **Level 3 GEMM**: multi-threaded CPU + GPU (`cuBLAS`).",
        "- **Kernel** & **MKL**: GCC 15.2.0 (`-O3 -march=native`), Intel oneAPI MKL 2026.2 (`TridiagSolve` uses `ddtsvb`).",
        "- **OpenBLAS**: GCC 15.2.0 (`gcc-release`).",
        "- **AOCL**: AMD AOCL 6.0.0 (`AOCC 6.0.0`, `aocc-release`).",
        "- **Eigen**: Eigen 5.0.1-dev (`GCC 15.2.0`, `-O3 -march=native`).",
        "- **cuBLAS**: CUDA 12.4 (`cuBLAS` / `cuSOLVER`, device-resident buffers, `cudaDeviceSynchronize()` per call).",
        "",
        "Bold indicates the **minimum** value in each row (lowest Mean, lowest Mode, lowest StdDev).",
        "",
    ]

    for sec_title, routines in SECTIONS:
        out.append(f"### {sec_title}")
        out.append("")
        for r_key, r_title in routines:
            sizes = sorted(n for (rk, n) in data if rk == r_key)
            if not sizes:
                continue
            out.append(f"#### {r_title}")
            out.append("")
            out.append("| N | Metric | " + " | ".join(BACKENDS) + " |")
            out.append("|---:|---|" + "|".join(["---:"] * len(BACKENDS)) + "|")
            for n in sizes:
                entry = data[(r_key, n)]
                for idx, metric_name in enumerate(["Mean", "Mode", "StdDev"]):
                    vals = {b: entry[b][idx] for b in BACKENDS if b in entry}
                    min_ns = min(to_ns(v) for v in vals.values()) if vals else 0.0
                    cells: List[str] = []
                    for b in BACKENDS:
                        if b not in vals:
                            cells.append("-")
                        else:
                            v_str = vals[b]
                            if to_ns(v_str) <= min_ns * (1.0 + 1e-9):
                                cells.append(f"**{v_str}**")
                            else:
                                cells.append(v_str)
                    n_col = str(n) if idx == 0 else ""
                    out.append(f"| {n_col} | {metric_name} | " + " | ".join(cells) + " |")
            out.append("")

    readme_path = REPO_ROOT / "README.md"
    readme_path.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {readme_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
