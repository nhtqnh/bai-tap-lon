"""Vẽ đồ thị sai số đạo hàm số theo delta (log-log) và sai số khai triển Taylor hàm 2 biến."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch3


def plot_grad_error_vs_delta(output_path: Path | None = None) -> tuple[Path, dict[str, float]]:
    """Khảo sát sai số sai phân tiến o(delta) vs trung tâm o(delta^2) theo delta."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "grad_error_vs_delta.png"

    def f(x: np.ndarray) -> float:
        return float(np.exp(0.6 * x[0]) * np.sin(x[1]) + 0.5 * (x[0] ** 2) * (x[1] ** 3))

    def grad_exact(x: np.ndarray) -> np.ndarray:
        df0 = 0.6 * np.exp(0.6 * x[0]) * np.sin(x[1]) + x[0] * (x[1] ** 3)
        df1 = np.exp(0.6 * x[0]) * np.cos(x[1]) + 1.5 * (x[0] ** 2) * (x[1] ** 2)
        return np.array([df0, df1], dtype=np.float64)

    x0 = np.array([1.2, -0.7], dtype=np.float64)
    g_true = grad_exact(x0)

    deltas = np.logspace(-12, -1, 45)
    err_fwd = []
    err_cnt = []
    for d in deltas:
        gf = ch3.numerical_gradient_forward(f, x0, delta=float(d))
        gc = ch3.numerical_gradient_central(f, x0, delta=float(d))
        err_fwd.append(float(np.linalg.norm(gf - g_true) / np.linalg.norm(g_true)))
        err_cnt.append(float(np.linalg.norm(gc - g_true) / np.linalg.norm(g_true)))

    err_fwd_arr = np.array(err_fwd)
    err_cnt_arr = np.array(err_cnt)

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.loglog(deltas, err_fwd_arr, "o-", markersize=4, label="Sai phan tien: o(delta)", color="#d62728")
    ax.loglog(deltas, err_cnt_arr, "s-", markersize=4, label="Sai phan trung tam: o(delta^2)", color="#1f77b4")

    # Đường tham chiếu độ dốc 1 và 2
    ref_d = np.logspace(-5, -1, 10)
    ax.loglog(ref_d, 0.5 * ref_d, "--", color="#ff7f0e", alpha=0.8, label="Do doc tham chieu O(delta)")
    ax.loglog(ref_d, 0.3 * (ref_d ** 2), "--", color="#2ca02c", alpha=0.8, label="Do doc tham chieu O(delta^2)")

    best_idx_fwd = int(np.argmin(err_fwd_arr))
    best_idx_cnt = int(np.argmin(err_cnt_arr))
    ax.scatter([deltas[best_idx_cnt]], [err_cnt_arr[best_idx_cnt]], color="black", zorder=5, s=55)

    ax.set_xlabel("Buoc sai phan delta (thang log)")
    ax.set_ylabel("Sai so tuong doi (thang log)")
    ax.set_title("Sai so gradient so theo delta: Sai phan tien o(delta) vs Trung tam o(delta^2)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    stats = {
        "best_delta_forward": float(deltas[best_idx_fwd]),
        "min_err_forward": float(err_fwd_arr[best_idx_fwd]),
        "best_delta_central": float(deltas[best_idx_cnt]),
        "min_err_central": float(err_cnt_arr[best_idx_cnt]),
        "err_central_at_1e_5": float(err_cnt_arr[int(np.argmin(np.abs(deltas - 1e-5)))]),
        "err_central_at_1e_12": float(err_cnt_arr[0]),
    }
    return output_path, stats


def plot_taylor_error_2d(output_path: Path | None = None) -> tuple[Path, dict[str, float]]:
    """Vẽ sai số xấp xỉ Taylor bậc 1 và bậc 2 cho hàm 2 biến khi tiến gần tâm khai triển."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "taylor_error_2d.png"

    def f(x: np.ndarray) -> float:
        return float(np.exp(0.5 * x[0]) * np.cos(x[1]) + (x[0] ** 2) * x[1])

    x0 = np.array([0.5, 0.3], dtype=np.float64)
    f0 = f(x0)
    g0 = np.array(
        [
            0.5 * np.exp(0.5 * x0[0]) * np.cos(x0[1]) + 2.0 * x0[0] * x0[1],
            -np.exp(0.5 * x0[0]) * np.sin(x0[1]) + x0[0] ** 2,
        ],
        dtype=np.float64,
    )
    H0 = np.array(
        [
            [0.25 * np.exp(0.5 * x0[0]) * np.cos(x0[1]) + 2.0 * x0[1], -0.5 * np.exp(0.5 * x0[0]) * np.sin(x0[1]) + 2.0 * x0[0]],
            [-0.5 * np.exp(0.5 * x0[0]) * np.sin(x0[1]) + 2.0 * x0[0], -np.exp(0.5 * x0[0]) * np.cos(x0[1])],
        ],
        dtype=np.float64,
    )

    direction = np.array([1.0, -0.8], dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    radii = np.logspace(-4, 0, 30)
    err1 = []
    err2 = []
    for r in radii:
        dx = r * direction
        f_true = f(x0 + dx)
        t1 = ch3.taylor_approx_2d(f0, g0, H0, dx, order=1)
        t2 = ch3.taylor_approx_2d(f0, g0, H0, dx, order=2)
        err1.append(abs(f_true - t1))
        err2.append(abs(f_true - t2))

    err1_arr = np.array(err1)
    err2_arr = np.array(err2)

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.loglog(radii, err1_arr, "o-", markersize=4, label="Taylor bac 1: sai so O(||dx||^2)", color="#ff7f0e")
    ax.loglog(radii, err2_arr, "s-", markersize=4, label="Taylor bac 2: sai so O(||dx||^3)", color="#2ca02c")
    ax.loglog(radii, 0.5 * (radii ** 2), "--", alpha=0.6, color="#ff7f0e", label="Tham chieu ||dx||^2")
    ax.loglog(radii, 0.2 * (radii ** 3), "--", alpha=0.6, color="#2ca02c", label="Tham chieu ||dx||^3")
    ax.set_xlabel("Khoang cach den tam ||delta_x||_2")
    ax.set_ylabel("Sai so xap xi |f(x+dx) - T_k|")
    ax.set_title("Sai so khai trien Taylor bac 1 va bac 2 cua ham 2 bien")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    # Ước lượng độ dốc trên miền [1e-3, 1e-1]
    mask = (radii >= 1e-3) & (radii <= 1e-1)
    slope1 = float(np.polyfit(np.log10(radii[mask]), np.log10(err1_arr[mask]), 1)[0])
    slope2 = float(np.polyfit(np.log10(radii[mask]), np.log10(err2_arr[mask]), 1)[0])
    return output_path, {"slope_order1": slope1, "slope_order2": slope2}


if __name__ == "__main__":
    p1, s1 = plot_grad_error_vs_delta()
    p2, s2 = plot_taylor_error_2d()
    print(f"Da luu {p1}: {s1}")
    print(f"Da luu {p2}: {s2}")
