"""Chạy bộ kiểm thử và so sánh hiệu năng tính định thức từ file dữ liệu (.txt / .csv)."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# Đảm bảo import được `mlmath` dù chạy từ bất kỳ thư mục nào
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch1


def load_matrix_txt(path: Path) -> np.ndarray:
    """Đọc ma trận định dạng .txt: dòng 1 là n, n dòng tiếp theo mỗi dòng n số nguyên cách nhau bởi dấu cách."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = int(lines[0])
    if len(lines) - 1 != n:
        raise ValueError(f"File {path} khai báo n={n} nhưng có {len(lines) - 1} dòng ma trận.")
    rows = [[float(tok) for tok in lines[i + 1].split()] for i in range(n)]
    mat = np.array(rows, dtype=np.float64)
    if mat.shape != (n, n):
        raise ValueError(f"Kích thước ma trận trong {path} là {mat.shape}, kỳ vọng ({n}, {n}).")
    return mat


def load_matrix_csv(path: Path) -> np.ndarray:
    """Đọc ma trận định dạng .csv: n dòng số phân cách bởi dấu phẩy, không có header."""
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                rows.append([float(val.strip()) for val in row])
    mat = np.array(rows, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Ma trận trong {path} không vuông: shape={mat.shape}.")
    return mat


def run_suite(src_dir: Path, fmt: str = "txt") -> None:
    """Đọc data/test_cases.csv, nạp ma trận và chạy đối chiếu det_laplace vs det_gauss."""
    cases_path = src_dir / "data" / "test_cases.csv"
    with cases_path.open("r", encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))

    print(f"=== Chạy bộ kiểm thử định thức (định dạng: .{fmt}) ===")
    for row in cases:
        test_id = row["test_id"]
        n_expected = int(row["n"])
        expected_det = float(row["expected_det"])
        run_lap = row["run_laplace"].strip().lower() == "true" and n_expected <= 11
        run_gau = row["run_gauss"].strip().lower() == "true"

        rel_file = row["file_txt"] if fmt == "txt" else row["file_csv"]
        data_path = src_dir / rel_file
        if not data_path.exists():
            print(f"\n[{test_id}] CHƯA CÓ FILE DỮ LIỆU: {data_path}")
            continue

        A = load_matrix_txt(data_path) if fmt == "txt" else load_matrix_csv(data_path)
        if A.shape[0] != n_expected:
            raise ValueError(f"[{test_id}] Kích thước đọc được {A.shape[0]} != {n_expected}.")

        print(f"\n[{test_id}] n = {n_expected} | expected_det = {expected_det:.0f} | {row['description']}")

        det_lap = None
        t_lap = None
        if run_lap:
            t0 = time.perf_counter()
            det_lap = ch1.det_laplace(A)
            t_lap = time.perf_counter() - t0
            print(f"  - Laplace O(n!): det = {det_lap:.6f} | time = {t_lap * 1000:.3f} ms")
        else:
            print("  - Laplace O(n!): SKIPPED (n qua lon cho O(n!))")

        det_gau = None
        t_gau = None
        if run_gau:
            t0 = time.perf_counter()
            det_gau = ch1.det_gauss(A)
            t_gau = time.perf_counter() - t0
            print(f"  - Gauss   O(n^3): det = {det_gau:.6f} | time = {t_gau * 1000:.3f} ms")

        if det_gau is not None:
            err_exp = abs(det_gau - expected_det)
            print(f"  - Sai lệch Gauss vs expected_det: {err_exp:.3e} ({'PASS' if err_exp < 1e-6 else 'FAIL'})")

        if det_lap is not None and det_gau is not None and t_lap is not None and t_gau is not None:
            diff_methods = abs(det_lap - det_gau)
            speedup = t_lap / t_gau if t_gau > 0 else float("inf")
            print(f"  - |det_laplace - det_gauss| = {diff_methods:.3e} ({'PASS' if diff_methods < 1e-6 else 'FAIL'})")
            print(f"  - Speedup (Laplace / Gauss): {speedup:.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy test định thức từ data/test_cases.csv")
    parser.add_argument("--format", choices=["txt", "csv"], default="txt", help="Định dạng file ma trận cần đọc")
    args = parser.parse_args()
    run_suite(Path(__file__).resolve().parent, fmt=args.format)


if __name__ == "__main__":
    main()
