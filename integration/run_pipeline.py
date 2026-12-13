"""Chạy thực nghiệm pipeline ML tích hợp từ thư mục gốc bằng python -m."""

from __future__ import annotations

import numpy as np

from integration.pipeline import (
    accuracy_with_confidence_interval,
    check_gradient,
    fit_logistic_regression,
    fit_preprocessor,
    generate_gaussian_classification,
    predict,
    solve_ols_normal_eq,
    train_test_split,
    transform_preprocessor,
)


def main() -> None:
    """Sinh dữ liệu, chia 75/25, fit train-only và báo cáo MLE/MAP trên test."""
    X, y = generate_gaussian_classification(n_samples=1000, n_features=4, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_fraction=0.75, seed=123
    )

    # Chỉ X_train được dùng để ước lượng mean/std và PCA components.
    preprocessor = fit_preprocessor(X_train, n_components=2)
    X_train_pca = transform_preprocessor(X_train, preprocessor)
    X_test_pca = transform_preprocessor(X_test, preprocessor)

    mle = fit_logistic_regression(X_train_pca, y_train, l2=0.0)
    map_model = fit_logistic_regression(X_train_pca, y_train, l2=0.5)
    gradient_error = check_gradient(
        X_train_pca, y_train, l2=0.0, weights=mle.weights, delta=1e-5
    )

    mle_predictions = predict(X_test_pca, mle)
    map_predictions = predict(X_test_pca, map_model)
    mle_accuracy, mle_interval = accuracy_with_confidence_interval(y_test, mle_predictions)
    map_accuracy, map_interval = accuracy_with_confidence_interval(y_test, map_predictions)

    ols_weights = solve_ols_normal_eq(X_train_pca, y_train)
    ols_predictions = (np.column_stack((np.ones(X_test_pca.shape[0]), X_test_pca)) @ ols_weights >= 0.5).astype(
        np.float64
    )
    ols_accuracy, ols_interval = accuracy_with_confidence_interval(y_test, ols_predictions)

    print("=== END-TO-END ML PIPELINE (75% train / 25% test) ===")
    print(f"Số mẫu: train={X_train.shape[0]}, test={X_test.shape[0]}")
    print(f"PCA k=2 - tỷ lệ phương sai giữ lại: {preprocessor.pca.explained_variance_ratio:.4f}")
    print(f"Gradient check (MLE, max abs error): {gradient_error:.3e} "
          f"({'PASS' if gradient_error < 1e-6 else 'FAIL'})")
    print(f"Hessian tại w=0 xác định dương: MLE={mle.hessian_positive_definite}, "
          f"MAP={map_model.hessian_positive_definite}")
    print()
    print("Logistic Regression:")
    print(f"  MLE: loss={mle.loss:.6f}, ||w||_2={np.sqrt(np.sum(mle.weights ** 2)):.6f}")
    print(f"  MAP: loss={map_model.loss:.6f}, ||w||_2={np.sqrt(np.sum(map_model.weights ** 2)):.6f}")
    print(f"  MAP regularization: l2={map_model.l2:g}")
    print()
    print("Đánh giá trên tập test (accuracy; KTC 95%):")
    print(f"  MLE: {mle_accuracy:.4f}; [{mle_interval[0]:.4f}, {mle_interval[1]:.4f}]")
    print(f"  MAP: {map_accuracy:.4f}; [{map_interval[0]:.4f}, {map_interval[1]:.4f}]")
    print(f"  OLS: {ols_accuracy:.4f}; [{ols_interval[0]:.4f}, {ols_interval[1]:.4f}]")


if __name__ == "__main__":
    main()
