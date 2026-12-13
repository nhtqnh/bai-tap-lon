"""Minh họa Chương 5: Kiểm tra tính lồi trên 6 hàm & Giải 2 bài Quy hoạch tuyến tính thực tế."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Đảm bảo import được `mlmath` dù chạy từ bất kỳ thư mục nào
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch2, ch3, ch5


def demo_convexity_6_functions() -> None:
    """Kiểm tra tính lồi bằng định nghĩa Jensen và Hessian (ch2 + ch3) trên 6 hàm."""
    functions = [
        ("f1(x,y) = 2x - 3y + 5", "Lồi (không chặt)", lambda v: 2.0 * v[0] - 3.0 * v[1] + 5.0),
        ("f2(x,y) = (x + 2y)^2", "Lồi (không chặt)", lambda v: (v[0] + 2.0 * v[1]) ** 2),
        ("f3(x,y) = x^2 + 3y^2 + xy", "Lồi chặt", lambda v: v[0] ** 2 + 3.0 * v[1] ** 2 + v[0] * v[1]),
        ("f4(x,y) = exp(x) + exp(y) + x^2 + y^2", "Lồi chặt", lambda v: float(np.exp(v[0]) + np.exp(v[1]) + v[0] ** 2 + v[1] ** 2)),
        ("f5(x,y) = x^2 - y^2", "Không lồi", lambda v: v[0] ** 2 - v[1] ** 2),
        ("f6(x,y) = sin(x) + cos(y)", "Không lồi", lambda v: float(np.sin(v[0]) + np.cos(v[1]))),
    ]

    bounds = (np.array([-3.0, -3.0]), np.array([3.0, 3.0]))
    rng = np.random.default_rng(42)
    points = rng.uniform(-2.5, 2.5, size=(15, 2))

    print("=== 1. KIỂM TRA TÍNH LỒI TRÊN 6 HÀM (JENSEN & HESSIAN CH2+CH3) ===")
    print(f"{'Hàm mục tiêu':<38} | {'Loại lý thuyết':<17} | {'Jensen':<7} | {'Hessian':<7} | {'H > 0 (Chặt)':<12}")
    print("-" * 92)
    for name, kind, fn in functions:
        by_def = ch5.is_convex_by_definition(fn, bounds=bounds, n_trials=500, rng=np.random.default_rng(7))
        by_hess = ch5.is_convex_by_hessian(fn, points=points)
        strict_pd = all(
            ch2.is_positive_definite_sylvester(0.5 * (H + H.T), tol=1e-6)
            for H in (ch3.numerical_hessian(fn, p) for p in points)
        )
        print(f"{name:<38} | {kind:<17} | {str(by_def):<7} | {str(by_hess):<7} | {str(strict_pd):<12}")


def demo_lp_publisher() -> None:
    """Bài LP 1: Nhà xuất bản tối đa hóa lợi nhuận 40*x1 + 30*x2.

    Ràng buộc:
        2*x1 + x2 <= 100  (giấy in, kg)
        x1 + x2   <= 80   (giờ máy in)
        x1        <= 40   (nhu cầu tối đa sách giáo khoa)
        x1, x2 >= 0
    """
    print("\n=== 2. BÀI TOÁN LP 1: NHÀ XUẤT BẢN (TỐI ĐA HÓA LỢI NHUẬN) ===")
    c = np.array([-40.0, -30.0])  # max 40x1 + 30x2 <=> min -40x1 - 30x2
    A_ub = np.array([[2.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    b_ub = np.array([100.0, 80.0, 40.0])

    res = ch5.solve_lp_standard(c, A_ub, b_ub)
    x_opt = res["x"]
    max_profit = -float(res["fun"])
    print(f"Trạng thái: {res['success']} ({res['message']})")
    print(f"Nghiệm tối ưu: x1 (SGK) = {x_opt[0]:.2f}, x2 (STK) = {x_opt[1]:.2f}")
    print(f"Lợi nhuận tối đa = {max_profit:.2f} nghìn đồng (kỳ vọng: 2600.00 tại x=(20, 60))")


def demo_lp_closed_transportation() -> None:
    """Bài LP 2: Bài toán Vận tải đóng (2 kho -> 3 cửa hàng, tổng cung = tổng cầu = 80).

    Cung: S = [30, 50]; Cầu: D = [20, 35, 25]
    Ma trận chi phí: C = [[4, 6, 8], [5, 3, 6]] (nghìn/tấn)
    Biến x = [x11, x12, x13, x21, x22, x23] >= 0
    """
    print("\n=== 3. BÀI TOÁN LP 2: VẬN TẢI ĐÓNG (TỐI THIỂU HÓA CHI PHÍ) ===")
    c = np.array([4.0, 6.0, 8.0, 5.0, 3.0, 6.0])
    A_eq = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],  # Kho 1 = 30
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],  # Kho 2 = 50
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # Cửa hàng 1 = 20
            [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],  # Cửa hàng 2 = 35
            [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],  # Cửa hàng 3 = 25
        ]
    )
    b_eq = np.array([30.0, 50.0, 20.0, 35.0, 25.0])

    res = ch5.solve_lp_standard(c, A_ub=None, b_ub=None, A_eq=A_eq, b_eq=b_eq)
    x_mat = res["x"].reshape(2, 3)
    print(f"Trạng thái: {res['success']} ({res['message']})")
    print(f"Phương án vận chuyển tối ưu (2 kho x 3 cửa hàng):\n{np.round(x_mat, 2)}")
    print(f"Tổng chi phí tối thiểu = {res['fun']:.2f} nghìn đồng (kỳ vọng: 355.00)")


if __name__ == "__main__":
    demo_convexity_6_functions()
    demo_lp_publisher()
    demo_lp_closed_transportation()
