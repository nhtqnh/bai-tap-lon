"""Minh họa và mô phỏng Chương 6: Đặc trưng mẫu, tính chệch S^2 vs S'^2, KTC và độ phủ."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Đảm bảo import được `mlmath` dù chạy trực tiếp từ bất kỳ thư mục nào
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch6


def demo_sample_stats_and_ci() -> None:
    """Chạy ví dụ đặc trưng mẫu thô/phân nhóm, ma trận hiệp phương sai và các KTC."""
    print("=== 1. Đặc trưng mẫu từ dữ liệu thô & bảng tần số/khoảng ===")
    x_raw = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 10.0])
    print(f"Dữ liệu thô: {x_raw}")
    print(
        f"X_bar = {ch6.sample_mean(x_raw):.4f}, "
        f"S^2 = {ch6.sample_variance(x_raw, unbiased=False):.4f}, "
        f"S'^2 = {ch6.sample_variance(x_raw, unbiased=True):.4f}"
    )

    midpoints = np.array([15.0, 25.0, 35.0, 45.0])
    freqs = np.array([5, 12, 18, 5])
    grouped = ch6.sample_stats_grouped(midpoints, freqs)
    print(f"Bảng tần số/khoảng -> mean={grouped['mean']:.4f}, S^2={grouped['var_biased']:.4f}, S'^2={grouped['var_unbiased']:.4f}")

    print("\n=== 2. Vector trung bình & ma trận hiệp phương sai mẫu (n x k) ===")
    X = np.array([[1.0, 2.0, 0.0], [2.0, 4.0, 1.0], [3.0, 5.0, 3.0], [4.0, 8.0, 4.0]])
    mu_vec, cov_mat = ch6.sample_mean_and_cov_matrix(X)
    print(f"mu_hat = {mu_vec}")
    print(f"Sigma_sample:\n{cov_mat}")

    print("\n=== 3. Khoảng tin cậy (Chuẩn, Student, Tỷ lệ, Chi-square) ===")
    print(f"KTC trung bình (biết sigma=2.0, 95%): {ch6.ci_mean_known_var(x_raw, sigma=2.0)}")
    print(f"KTC trung bình (chưa biết sigma, 95%): {ch6.ci_mean_unknown_var(x_raw)}")
    print(f"KTC tỷ lệ (k=42, n=100, 95%):        {ch6.ci_proportion(42, 100)}")
    print(f"KTC phương sai (Chi-square, 95%):     {ch6.ci_variance(x_raw)}")


def simulate_variance_bias(
    true_mu: float = 10.0,
    true_sigma2: float = 4.0,
    sample_sizes: list[int] | None = None,
    n_sim: int = 20000,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Mô phỏng chứng minh E[S^2] = ((n-1)/n)*sigma^2 (chệch) và E[S'^2] = sigma^2 (không chệch)."""
    if sample_sizes is None:
        sample_sizes = [5, 10, 20, 50]

    rng = np.random.default_rng(seed)
    true_sigma = float(np.sqrt(true_sigma2))
    results: list[dict[str, float]] = []

    print(f"\n=== 4. Mô phỏng chứng minh S^2 chệch vs S'^2 không chệch (sigma^2 = {true_sigma2}, n_sim = {n_sim}) ===")
    print(
        f"{'n':>4} | {'E[S^2] mô phỏng':>16} | {'(n-1)/n * s2':>14} | {'E[S\'^2] mô phỏng':>17} | {'Bias(S^2)':>11} | {'Bias(S\'^2)':>12}"
    )
    print("-" * 86)

    for n in sample_sizes:
        s2_list = np.empty(n_sim, dtype=np.float64)
        sp2_list = np.empty(n_sim, dtype=np.float64)
        for i in range(n_sim):
            sample = rng.normal(loc=true_mu, scale=true_sigma, size=n)
            s2_list[i] = ch6.sample_variance(sample, unbiased=False)
            sp2_list[i] = ch6.sample_variance(sample, unbiased=True)

        mean_s2 = ch6.sample_mean(s2_list)
        mean_sp2 = ch6.sample_mean(sp2_list)
        theo_s2 = ((n - 1.0) / n) * true_sigma2
        bias_s2 = mean_s2 - true_sigma2
        bias_sp2 = mean_sp2 - true_sigma2

        print(
            f"{n:>4} | {mean_s2:>16.4f} | {theo_s2:>14.4f} | {mean_sp2:>17.4f} | {bias_s2:>11.4f} | {bias_sp2:>12.4f}"
        )
        results.append(
            {
                "n": float(n),
                "mean_s2": mean_s2,
                "theo_s2": theo_s2,
                "mean_sp2": mean_sp2,
                "bias_s2": bias_s2,
                "bias_sp2": bias_sp2,
            }
        )

    return results


def demo_ci_coverage(n: int = 25, n_sim: int = 10000) -> None:
    """Mô phỏng độ phủ KTC qua tối thiểu 10.000 mẫu lặp với các mức tin cậy khác nhau."""
    print(f"\n=== 5. Mô phỏng độ phủ KTC (n = {n}, n_sim = {n_sim}) ===")
    for conf in (0.90, 0.95, 0.99):
        cov = ch6.simulate_ci_coverage(true_mu=5.0, true_sigma=2.0, n=n, confidence=conf, n_sim=n_sim)
        print(f"Độ tin cậy danh nghĩa = {conf:.2f} -> Độ phủ thực nghiệm = {cov:.4f}")


def save_bias_plot(results: list[dict[str, float]], true_sigma2: float, out_path: Path) -> None:
    """Vẽ biểu đồ so sánh kỳ vọng của S^2 và S'^2 theo cỡ mẫu n."""
    import matplotlib.pyplot as plt

    ns = [int(r["n"]) for r in results]
    mean_s2 = [r["mean_s2"] for r in results]
    theo_s2 = [r["theo_s2"] for r in results]
    mean_sp2 = [r["mean_sp2"] for r in results]

    plt.figure(figsize=(8, 5))
    plt.plot(ns, mean_s2, marker="o", label="E[S^2] mô phỏng (chia n)")
    plt.plot(ns, theo_s2, linestyle="--", marker="x", label="Lý thuyết ((n-1)/n) * sigma^2")
    plt.plot(ns, mean_sp2, marker="s", label="E[S'^2] mô phỏng (chia n-1)")
    plt.axhline(true_sigma2, color="gray", linestyle=":", label=f"sigma^2 thực = {true_sigma2}")
    plt.xlabel("Kích thước mẫu n")
    plt.ylabel("Giá trị kỳ vọng ước lượng phương sai")
    plt.title("Chứng minh thực nghiệm: S^2 chệch và S'^2 không chệch")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nĐã lưu biểu đồ mô phỏng tính chệch tại: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo & mô phỏng đặc trưng mẫu / KTC Chương 6")
    parser.add_argument("--n-sim", type=int, default=20000, help="Số lần lặp mô phỏng phương sai (mặc định: 20000)")
    parser.add_argument("--plot", action="store_true", help="Lưu biểu đồ S^2 vs S'^2 ra PNG")
    args = parser.parse_args()

    demo_sample_stats_and_ci()
    results = simulate_variance_bias(n_sim=args.n_sim)
    demo_ci_coverage(n=25, n_sim=10000)

    if args.plot:
        out_png = Path(__file__).resolve().parent / "bias_variance_simulation.png"
        save_bias_plot(results, true_sigma2=4.0, out_path=out_png)


if __name__ == "__main__":
    main()
