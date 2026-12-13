"""Vẽ hình cầu đơn vị B(0, 1) và mặt cầu S(0, 1) trong R^2 cho nhiều chuẩn l_p."""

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

from mlmath import ch2


def plot_unit_balls(output_path: Path | None = None) -> Path:
    """Tính giá trị chuẩn trên lưới R^2 bằng `mlmath.ch2` và vẽ hình cầu đơn vị."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "unit_balls_r2.png"

    grid_vals = np.linspace(-1.3, 1.3, 220)
    X, Y = np.meshgrid(grid_vals, grid_vals)

    norms_config = [
        ("l_1 (p = 1)", lambda v: ch2.norm_lp(v, 1.0), "#1f77b4"),
        ("Euclid l_2 (p = 2)", ch2.norm_l2, "#2ca02c"),
        ("l_4 (p = 4)", lambda v: ch2.norm_lp(v, 4.0), "#ff7f0e"),
        ("Max l_inf", ch2.norm_linf, "#d62728"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharex=True, sharey=True)
    for ax, (title, norm_fn, color) in zip(axes, norms_config):
        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = norm_fn(np.array([X[i, j], Y[i, j]], dtype=np.float64))

        ax.contourf(X, Y, Z, levels=[0.0, 1.0], colors=[color], alpha=0.25)
        ax.contour(X, Y, Z, levels=[1.0], colors=[color], linewidths=2.2)
        ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        ax.axvline(0.0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_aspect("equal")
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("x_1")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("x_2")
    fig.suptitle("Hinh cau don vi B(0, 1) = {x in R^2 : ||x|| <= 1} theo cac chuan", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    out = plot_unit_balls()
    print(f"Da luu bieu do hinh cau don vi tai: {out}")
