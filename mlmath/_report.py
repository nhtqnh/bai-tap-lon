"""Tiện ích in báo cáo / lưu hình cho các script bài tập (không chứa toán)."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

np.set_printoptions(precision=6, suppress=True, linewidth=110)


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def sub(title: str) -> None:
    print(f"\n--- {title}")


def check(label: str, ok: object) -> None:
    """In [OK]/[SAI]; `ok` có thể là bool hoặc numpy.bool_."""
    ok = bool(ok)
    print(f"  [{'OK ' if ok else 'SAI'}] {label}")
    if not ok and os.environ.get("STRICT"):
        raise AssertionError(label)


def fig_dir(script_file: str) -> Path:
    d = Path(script_file).resolve().parent.parent / "figures"
    d.mkdir(exist_ok=True)
    return d


def save(fig, script_file: str, name: str) -> None:
    p = fig_dir(script_file) / name
    fig.tight_layout()
    fig.savefig(p, dpi=110)
    plt.close(fig)
    print(f"  (đã lưu hình figures/{name})")
