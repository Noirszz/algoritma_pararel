"""
Benchmark desain algoritma paralel untuk perkalian matriks menggunakan row-wise decomposition.

Cara menjalankan:
    python matrix_parallel_benchmark.py --sizes 100 500 1000 2000 --workers 1 2 4 8

Catatan:
- BLAS/OpenMP dibatasi 1 thread agar jumlah process menjadi variabel utama.
- Implementasi paralel memakai ProcessPoolExecutor dan numpy.memmap agar data besar tidak perlu dikirim sebagai pickle.
- Hasil paralel diverifikasi dengan np.allclose terhadap hasil sequential.
"""

import argparse
import csv
import os
import platform
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Batasi thread native sebelum NumPy digunakan.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

try:
    from threadpoolctl import threadpool_limits
except Exception:  # pragma: no cover
    threadpool_limits = None


def split_rows(n_rows: int, n_workers: int) -> list[tuple[int, int]]:
    """Membagi jumlah baris secara seimbang ke n_workers."""
    base_rows = n_rows // n_workers
    remainder = n_rows % n_workers
    ranges: list[tuple[int, int]] = []
    start = 0
    for worker_id in range(n_workers):
        extra = 1 if worker_id < remainder else 0
        end = start + base_rows + extra
        ranges.append((start, end))
        start = end
    return ranges


def _multiply_rows(a_path: str, b_path: str, c_path: str, n: int,
                   start: int, end: int, dtype_str: str) -> int:
    """Worker menghitung blok baris C[start:end, :] = A[start:end, :] @ B."""
    dtype = np.dtype(dtype_str)
    A = np.memmap(a_path, mode="r", dtype=dtype, shape=(n, n))
    B = np.memmap(b_path, mode="r", dtype=dtype, shape=(n, n))
    C = np.memmap(c_path, mode="r+", dtype=dtype, shape=(n, n))

    if threadpool_limits is not None:
        with threadpool_limits(limits=1, user_api="blas"):
            C[start:end, :] = A[start:end, :] @ B
    else:
        C[start:end, :] = A[start:end, :] @ B
    C.flush()
    return end - start


def parallel_matmul_memmap(A: np.ndarray, B: np.ndarray, n_workers: int) -> tuple[np.ndarray, float, list[int]]:
    """Perkalian paralel row-wise dengan memmap sementara."""
    n = A.shape[0]
    tempdir = tempfile.mkdtemp(prefix=f"matmul_{n}_")
    try:
        a_path = str(Path(tempdir) / "A.dat")
        b_path = str(Path(tempdir) / "B.dat")
        c_path = str(Path(tempdir) / "C.dat")

        Am = np.memmap(a_path, mode="w+", dtype=A.dtype, shape=A.shape)
        Bm = np.memmap(b_path, mode="w+", dtype=B.dtype, shape=B.shape)
        Cm = np.memmap(c_path, mode="w+", dtype=A.dtype, shape=A.shape)
        Am[:] = A
        Bm[:] = B
        Cm[:] = 0.0
        Am.flush(); Bm.flush(); Cm.flush()
        del Am, Bm, Cm

        ranges = split_rows(n, n_workers)
        start_time = time.perf_counter()
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(_multiply_rows, a_path, b_path, c_path,
                                       n, start, end, A.dtype.str)
                       for start, end in ranges]
            rows_done = [future.result() for future in futures]
        elapsed = time.perf_counter() - start_time

        C = np.array(np.memmap(c_path, mode="r", dtype=A.dtype, shape=A.shape))
        return C, elapsed, rows_done
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)


def sequential_matmul(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float]:
    """Perkalian sequential memakai satu thread BLAS."""
    start_time = time.perf_counter()
    if threadpool_limits is not None:
        with threadpool_limits(limits=1, user_api="blas"):
            C = A @ B
    else:
        C = A @ B
    elapsed = time.perf_counter() - start_time
    return C, elapsed


def run_benchmark(sizes: list[int], workers: list[int], output_csv: str, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    print(f"Platform: {platform.platform()}")
    print(f"Python  : {platform.python_version()}")
    print(f"NumPy   : {np.__version__}")
    print(f"CPU count: {os.cpu_count()}")

    for n in sizes:
        A = rng.random((n, n), dtype=np.float64)
        B = rng.random((n, n), dtype=np.float64)
        C_seq, t_seq = sequential_matmul(A, B)
        for p in workers:
            C_par, t_par, rows_done = parallel_matmul_memmap(A, B, p)
            valid = bool(np.allclose(C_seq, C_par, rtol=1e-9, atol=1e-9))
            speedup = t_seq / t_par if t_par > 0 else float("inf")
            efficiency = speedup / p
            rows.append({
                "ukuran_matriks": n,
                "jumlah_worker": p,
                "waktu_sequential_detik": t_seq,
                "waktu_paralel_detik": t_par,
                "speedup": speedup,
                "efficiency": efficiency,
                "valid": valid,
                "pembagian_baris": rows_done,
            })
            print(f"n={n:4d} p={p:2d} Tseq={t_seq:.6f}s Tpar={t_par:.6f}s "
                  f"S={speedup:.4f} E={efficiency:.4f} valid={valid} rows={rows_done}")

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nHasil disimpan ke: {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark row-wise parallel matrix multiplication")
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 500, 1000, 2000])
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--output", default="hasil_benchmark_matrix.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(args.sizes, args.workers, args.output, args.seed)


if __name__ == "__main__":
    main()
