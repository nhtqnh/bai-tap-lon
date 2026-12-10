"""Ví dụ minh họa và benchmark Chương 1 (sử dụng thư viện tự cài đặt `mlmath.ch1`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Đảm bảo import được `mlmath` dù chạy trực tiếp từ bất kỳ thư mục nào
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch1


def run_examples() -> None:
    """Chạy các ví dụ minh họa cho định thức, hạng ma trận và ma trận nghịch đảo."""
    print("=== 1. Ví dụ Định thức (Laplace vs Gauss) ===")
    A_det = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]])
    d_lap = ch1.det_laplace(A_det)
    d_gau = ch1.det_gauss(A_det)
    print(f"Ma trận A:\n{A_det}")
    print(f"det_laplace(A) = {d_lap:.6f}, det_gauss(A) = {d_gau:.6f} (kỳ vọng: 1.0)")

    print("\n=== 2. Ví dụ Hạng ma trận (Biến đổi bậc thang) ===")
    A_rank = np.array([[1.0, 0.0, 2.0, 1.0], [0.0, 1.0, -1.0, 2.0], [2.0, 1.0, 3.0, 4.0]])
    print(f"Ma trận A (3x4):\n{A_rank}")
    print(f"matrix_rank(A) = {ch1.matrix_rank(A_rank)} (kỳ vọng: 2)")

    print("\n=== 3. Ví dụ Ma trận nghịch đảo (Gauss-Jordan vs Adjugate) ===")
    A_inv = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [4.0, -3.0, 8.0]])
    inv_gj = ch1.inverse_gj(A_inv)
    inv_adj = ch1.inverse_adjugate(A_inv)
    prod = ch1.matrix_mul(A_inv, inv_gj)
    print(f"A:\n{A_inv}")
    print(f"inverse_gj(A):\n{inv_gj}")
    print(f"Sai khác |inv_gj - inv_adj|_max = {np.max(np.abs(inv_gj - inv_adj)):.3e}")
    print(f"Kiểm tra A * A^-1:\n{np.round(prod, 12)}")

    print("\n=== 4. Kiểm tra báo lỗi khi det(A) = 0 ===")
    A_sing = np.array([[1.0, 2.0], [2.0, 4.0]])
    for name, fn in [("inverse_gj", ch1.inverse_gj), ("inverse_adjugate", ch1.inverse_adjugate)]:
        try:
            fn(A_sing)
        except ValueError as exc:
            print(f"{name}(A_sing) ném ValueError đúng kỳ vọng: {exc}")


def benchmark_determinants(
    sizes: list[int] | None = None,
    seed: int = 42,
    repeats: int = 3,
) -> list[dict[str, float]]:
    """Đo và so sánh thời gian chạy `det_laplace` O(n!) với `det_gauss` O(n^3)."""
    if sizes is None:
        sizes = [2, 3, 4, 5, 6, 7, 8, 9]

    rng = np.random.default_rng(seed)
    results: list[dict[str, float]] = []

    print("\n=== Benchmark: det_laplace O(n!) vs det_gauss O(n^3) ===")
    print(f"{'n':>3} | {'Laplace (s)':>12} | {'Gauss (s)':>12} | {'Speedup':>10} | {'|diff|':>12}")
    print("-" * 60)

    for n in sizes:
        A = rng.uniform(-5.0, 5.0, size=(n, n))
        # Đảm bảo ma trận không suy biến để có phép đo ổn định
        for i in range(n):
            A[i, i] += 10.0

        lap_times = []
        gauss_times = []
        val_lap = 0.0
        val_gauss = 0.0

        # Với n >= 9, chỉ chạy 1 lần cho Laplace để tránh chờ quá lâu
        lap_reps = 1 if n >= 9 else repeats
        for _ in range(lap_reps):
            t0 = time.perf_counter()
            val_lap = ch1.det_laplace(A)
            lap_times.append(time.perf_counter() - t0)

        for _ in range(repeats):
            t0 = time.perf_counter()
            val_gauss = ch1.det_gauss(A)
            gauss_times.append(time.perf_counter() - t0)

        t_lap = float(np.median(lap_times))
        t_gauss = float(np.median(gauss_times))
        speedup = t_lap / t_gauss if t_gauss > 0 else float("inf")
        diff = abs(val_lap - val_gauss)

        print(f"{n:>3} | {t_lap:>12.6f} | {t_gauss:>12.6f} | {speedup:>9.1f}x | {diff:>12.3e}")
        results.append(
            {
                "n": float(n),
                "time_laplace": t_lap,
                "time_gauss": t_gauss,
                "speedup": speedup,
                "abs_diff": diff,
            }
        )

    return results


def save_benchmark_plot(results: list[dict[str, float]], out_path: Path) -> None:
    """Vẽ biểu đồ so sánh thời gian chạy thang log giữa det_laplace và det_gauss."""
    import matplotlib.pyplot as plt

    ns = [int(r["n"]) for r in results]
    t_lap = [r["time_laplace"] for r in results]
    t_gau = [r["time_gauss"] for r in results]

    plt.figure(figsize=(8, 5))
    plt.semilogy(ns, t_lap, marker="o", label="det_laplace O(n!)")
    plt.semilogy(ns, t_gau, marker="s", label="det_gauss O(n^3)")
    plt.xlabel("Kích thước ma trận n")
    plt.ylabel("Thời gian chạy (giây, thang log)")
    plt.title("So sánh thời gian tính định thức: Laplace O(n!) vs Gauss O(n^3)")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nĐã lưu biểu đồ benchmark tại: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo & benchmark Chương 1 (mlmath.ch1)")
    parser.add_argument("--max-n", type=int, default=8, help="Kích thước n tối đa cho benchmark Laplace (mặc định: 8)")
    parser.add_argument("--plot", action="store_true", help="Lưu biểu đồ so sánh thời gian chạy ra file PNG")
    args = parser.parse_args()

    run_examples()
    sizes = list(range(2, max(2, args.max_n) + 1))
    results = benchmark_determinants(sizes=sizes)
    if args.plot:
        out_png = Path(__file__).resolve().parent / "det_benchmark.png"
        save_benchmark_plot(results, out_png)


if __name__ == "__main__":
    main()
