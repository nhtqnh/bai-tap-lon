"""Bài 1 (Cơ bản): Khoảng tin cậy & Mô phỏng độ phủ Monte Carlo (dùng `mlmath.ch6`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Đảm bảo import được `mlmath` dù chạy từ bất kỳ thư mục nào
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch5, ch6


def main() -> None:
    latencies = np.array(
        [
            51.52, 44.80, 53.75, 54.70, 40.24,
            43.49, 50.64, 48.42, 49.92, 45.73,
            54.40, 53.89, 50.33, 55.64, 52.34,
            45.70, 51.84, 45.21, 54.39, 49.75,
            49.08, 46.60, 56.11, 49.23, 47.86,
        ],
        dtype=np.float64,
    )
    latencies_orig = latencies.copy()

    # (a) Đặc trưng mẫu
    mean_x = ch6.sample_mean(latencies)
    var_biased = ch6.sample_variance(latencies, unbiased=False)
    var_unbiased = ch6.sample_variance(latencies, unbiased=True)

    # (b) KTC 95% cho trung bình (biết sigma & chưa biết sigma)
    ci_known = ch6.ci_mean_known_var(latencies, sigma=5.0, confidence=0.95, side="two")
    ci_unk = ch6.ci_mean_unknown_var(latencies, confidence=0.95, side="two")

    # (c) KTC 95% cho phương sai
    ci_var = ch6.ci_variance(latencies, confidence=0.95, side="two")

    # (d) KTC 95% cho tỷ lệ (k = 168, n = 200)
    ci_prop = ch6.ci_proportion(k=168, n=200, confidence=0.95, side="two")

    # (e) Mô phỏng độ phủ Monte Carlo (n_sim = 10000)
    sim_cov = ch6.simulate_ci_coverage(
        true_mu=50.0, true_sigma=5.0, n=25, confidence=0.95, n_sim=10000
    )

    assert np.array_equal(latencies, latencies_orig), "Mảng đầu vào bị thay đổi!"

    print("=== KẾT QUẢ BÀI 1 (CƠ BẢN) ===")
    print(f"mean_x       = {mean_x:.6f}  (kỳ vọng: 49.823200)")
    print(f"var_biased   = {var_biased:.6f}  (kỳ vọng: 16.578238)")
    print(f"var_unbiased = {var_unbiased:.6f}  (kỳ vọng: 17.268998)")
    print(f"ci_known_95  = ({ci_known[0]:.6f}, {ci_known[1]:.6f})  (kỳ vọng: (47.863236, 51.783164))")
    print(f"ci_unk_95    = ({ci_unk[0]:.6f}, {ci_unk[1]:.6f})  (kỳ vọng: (48.107853, 51.538547))")
    print(f"ci_var_95    = ({ci_var[0]:.6f}, {ci_var[1]:.6f})  (kỳ vọng: (10.528786, 33.420766))")
    print(f"ci_prop_95   = ({ci_prop[0]:.6f}, {ci_prop[1]:.6f})  (kỳ vọng: (0.789192, 0.890808))")
    print(f"sim_coverage = {sim_cov:.6f}  (kỳ vọng trong [0.935, 0.965])")

    # Kiểm chứng tự động sai số < 1e-5 so với kỳ vọng
    assert np.isclose(mean_x, 49.823200, atol=1e-5)
    assert np.isclose(var_biased, 16.578238, atol=1e-5)
    assert np.isclose(var_unbiased, 17.268998, atol=1e-5)
    assert np.allclose(ci_known, (47.863236, 51.783164), atol=1e-5)
    assert np.allclose(ci_unk, (48.107853, 51.538547), atol=1e-5)
    assert np.allclose(ci_var, (10.528786, 33.420766), atol=1e-5)
    assert np.allclose(ci_prop, (0.789192, 0.890808), atol=1e-5)
    assert 0.935 <= sim_cov <= 0.965

    # (f) Liên kết Chương 5: cực tiểu hóa f(mu, eta) = -l(mu, exp(eta))
    n = float(len(latencies))

    def neg_log_lik(theta: np.ndarray) -> float:
        mu, eta = float(theta[0]), float(theta[1])
        sigma2 = float(np.exp(eta))
        sse = float(np.sum((latencies - mu) ** 2))
        return 0.5 * n * float(np.log(2.0 * np.pi)) + 0.5 * n * eta + 0.5 * sse / sigma2

    def grad_nll(theta: np.ndarray) -> np.ndarray:
        mu, eta = float(theta[0]), float(theta[1])
        sigma2 = float(np.exp(eta))
        diff = latencies - mu
        d_mu = -float(np.sum(diff)) / sigma2
        d_eta = 0.5 * n - 0.5 * float(np.sum(diff * diff)) / sigma2
        return np.array([d_mu, d_eta], dtype=np.float64)

    def hess_nll(theta: np.ndarray) -> np.ndarray:
        mu, eta = float(theta[0]), float(theta[1])
        sigma2 = float(np.exp(eta))
        diff = latencies - mu
        h_mm = n / sigma2
        h_me = float(np.sum(diff)) / sigma2
        h_ee = 0.5 * float(np.sum(diff * diff)) / sigma2
        return np.array([[h_mm, h_me], [h_me, h_ee]], dtype=np.float64)

    x0 = np.array([45.0, 2.0], dtype=np.float64)
    theta_gd, hist_gd = ch5.gradient_descent(
        neg_log_lik, grad_nll, x0, lr=1.0, max_iter=2000, tol=1e-9, strategy="backtracking"
    )
    theta_nt, hist_nt = ch5.newton_method(neg_log_lik, grad_nll, hess_nll, x0, max_iter=100, tol=1e-10)

    print("\n=== (f) LIÊN KẾT CHƯƠNG 5: TỐI ƯU SỐ NEGATIVE LOG-LIKELIHOOD ===")
    print(f"GD (backtracking, {len(hist_gd) - 1} bước): mu* = {theta_gd[0]:.6f}, exp(eta*) = {np.exp(theta_gd[1]):.6f}")
    print(f"Newton ({len(hist_nt) - 1} bước):           mu* = {theta_nt[0]:.6f}, exp(eta*) = {np.exp(theta_nt[1]):.6f}")
    assert abs(theta_gd[0] - mean_x) < 1e-6 and abs(np.exp(theta_gd[1]) - var_biased) < 1e-6
    assert abs(theta_nt[0] - mean_x) < 1e-6 and abs(np.exp(theta_nt[1]) - var_biased) < 1e-6

    print("\n=== KIỂM TRA TRƯỜNG HỢP BIÊN (ValueError) ===")
    edge_cases = [
        ("sample_mean(rỗng)", lambda: ch6.sample_mean(np.array([]))),
        ("sample_mean(NaN)", lambda: ch6.sample_mean(np.array([1.0, np.nan]))),
        ("ci_mean_unknown_var(inf)", lambda: ch6.ci_mean_unknown_var(np.array([1.0, np.inf]))),
        ("ci_mean_known_var(confidence=1.0)", lambda: ch6.ci_mean_known_var(latencies, 5.0, confidence=1.0)),
        ("ci_mean_unknown_var(side='invalid')", lambda: ch6.ci_mean_unknown_var(latencies, side="invalid")),
        ("simulate_ci_coverage(n_sim=500)", lambda: ch6.simulate_ci_coverage(50.0, 5.0, 25, 0.95, 500)),
        ("ci_variance(hằng số)", lambda: ch6.ci_variance(np.array([5.0, 5.0, 5.0, 5.0]))),
    ]
    for label, fn in edge_cases:
        try:
            fn()
            raise AssertionError(f"{label} không ném ValueError!")
        except ValueError as exc:
            print(f"  [PASS] {label} -> ValueError: {exc}")

    print("\nTẤT CẢ KIỂM TRA BÀI 1 ĐỀU ĐẠT!")


if __name__ == "__main__":
    main()
