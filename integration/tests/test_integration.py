"""Kiểm thử tích hợp và đối chiếu oracle độc lập cho integration.pipeline."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from integration import pipeline
from mlmath import ch3, ch6

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_PATH = PROJECT_ROOT / "integration" / "pipeline.py"


def _small_dataset(seed: int = 17) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tạo dữ liệu cố định và biểu diễn bằng hai thành phần PCA."""
    X, y = pipeline.generate_gaussian_classification(
        n_samples=360, n_features=4, seed=seed, separation=0.9
    )
    X_train, X_test, y_train, y_test = pipeline.train_test_split(
        X, y, train_fraction=0.75, seed=seed + 1
    )
    processor = pipeline.fit_preprocessor(X_train, n_components=2)
    return (
        pipeline.transform_preprocessor(X_train, processor),
        pipeline.transform_preprocessor(X_test, processor),
        y_train,
        y_test,
    )

def _forbidden_uses_integration(source: str) -> list[str]:
    forbidden_roots = {"scipy", "sklearn", "torch", "jax"}
    banned_attrs = {
        "linalg", "dot", "vdot", "matmul", "einsum", "tensordot",
        "inv", "solve", "det", "matrix_rank", "qr", "eig", "eigh",
        "eigvals", "cholesky", "svd", "lstsq", "pinv", "norm",
    }
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbidden_roots or "linalg" in alias.name:
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [a.name for a in node.names]
            if any(x.split(".")[0] in forbidden_roots or "linalg" in x or x in banned_attrs for x in names):
                found.append(f"from {node.module}")
        elif isinstance(node, ast.Attribute) and node.attr in banned_attrs:
            found.append(node.attr)
    return found


def test_ast_guard_forbidden_dependencies_and_numpy_linalg() -> None:
    """Pipeline không được import/call thư viện bị cấm hoặc hàm linalg/dot/matmul."""
    assert _forbidden_uses_integration(PIPELINE_PATH.read_text(encoding="utf-8")) == []


def test_pca_matches_numpy_eigh_oracle() -> None:
    """Hai trị riêng lớn nhất và không gian con PCA khớp oracle np.linalg.eigh."""
    rng = np.random.default_rng(2026)
    source = rng.normal(size=(500, 5)).astype(np.float64)
    mixing = np.array(
        [[2.4, 0.2, 0.1, 0.0, 0.0],
         [0.1, 1.5, 0.3, 0.0, 0.0],
         [0.0, 0.2, 0.9, 0.1, 0.0],
         [0.0, 0.0, 0.1, 0.5, 0.1],
         [0.0, 0.0, 0.0, 0.1, 0.2]],
        dtype=np.float64,
    )
    data = source @ mixing
    actual = pipeline.fit_pca(data, n_components=2)
    _, covariance = ch6.sample_mean_and_cov_matrix(data)
    oracle_values, oracle_vectors = np.linalg.eigh(covariance)
    expected_values = oracle_values[::-1][:2]
    expected_basis = oracle_vectors[:, ::-1][:, :2]

    np.testing.assert_allclose(actual.eigenvalues, expected_values, rtol=1e-7, atol=1e-9)
    actual_projector = actual.components.T @ actual.components
    expected_projector = expected_basis @ expected_basis.T
    np.testing.assert_allclose(actual_projector, expected_projector, rtol=1e-6, atol=1e-7)
    centered = data - np.mean(data, axis=0)
    _, _, vt_oracle = np.linalg.svd(centered, full_matrices=False)
    svd_projector = vt_oracle[:2].T @ vt_oracle[:2]
    np.testing.assert_allclose(actual_projector, svd_projector, rtol=1e-6, atol=1e-7)


def test_analytic_gradient_matches_ch3_central_difference() -> None:
    """Gradient logistic giải tích khớp numerical_gradient_central với sai số < 1e-7."""
    X_train, _, y_train, _ = _small_dataset()
    weights = np.array([0.13, -0.22, 0.31], dtype=np.float64)
    objective = lambda candidate: pipeline.logistic_loss(candidate, X_train, y_train, l2=0.2)
    numerical = ch3.numerical_gradient_central(objective, weights, delta=1e-5)
    analytic = pipeline.logistic_gradient(weights, X_train, y_train, l2=0.2)
    assert float(np.max(np.abs(analytic - numerical))) < 1e-7
    assert pipeline.check_gradient(X_train, y_train, l2=0.2, weights=weights) < 1e-7


def test_gradient_descent_matches_scipy_bfgs_oracle() -> None:
    """Nghiệm GD MAP gần nghiệm tối ưu BFGS độc lập."""
    X_train, _, y_train, _ = _small_dataset(seed=31)
    l2 = 0.35
    result = pipeline.fit_logistic_regression(
        X_train, y_train, l2=l2, learning_rate=1.0, max_iter=500, tol=1e-8
    )
    initial = np.zeros(X_train.shape[1] + 1, dtype=np.float64)
    oracle = minimize(
        fun=lambda w: pipeline.logistic_loss(w, X_train, y_train, l2=l2),
        x0=initial,
        jac=lambda w: pipeline.logistic_gradient(w, X_train, y_train, l2=l2),
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 5000},
    )
    assert oracle.success or np.linalg.norm(oracle.jac) < 1e-6
    np.testing.assert_allclose(result.weights, oracle.x, rtol=2e-3, atol=2e-3)
    assert abs(result.loss - float(oracle.fun)) < 1e-7


def test_map_norm_not_larger_than_mle_norm() -> None:
    """Regularization MAP làm giảm hoặc giữ nguyên chuẩn hệ số so với MLE trên fixture."""
    X_train, _, y_train, _ = _small_dataset(seed=44)
    mle = pipeline.fit_logistic_regression(X_train, y_train, l2=0.0)
    map_model = pipeline.fit_logistic_regression(X_train, y_train, l2=0.5)
    mle_norm = float(np.sqrt(np.sum(mle.weights * mle.weights)))
    map_norm = float(np.sqrt(np.sum(map_model.weights * map_model.weights)))
    assert map_norm <= mle_norm + 1e-7


def test_accuracy_confidence_interval_is_bounded() -> None:
    """KTC 95% cho accuracy nằm trong [0, 1] và bao phủ tỷ lệ quan sát."""
    X_train, X_test, y_train, y_test = _small_dataset(seed=52)
    model = pipeline.fit_logistic_regression(X_train, y_train, l2=0.2)
    accuracy, interval = pipeline.accuracy_with_confidence_interval(y_test, pipeline.predict(X_test, model))
    assert 0.0 <= accuracy <= 1.0
    assert 0.0 <= interval[0] <= interval[1] <= 1.0
    assert interval[0] <= accuracy <= interval[1]


def test_test_data_changes_do_not_leak_into_train_preprocessing() -> None:
    """Thay X_test chỉ đổi transformed test, không đổi mean/std/components đã fit."""
    # Fit trực tiếp trên tập train thô để giữ nguyên giao diện tiền xử lý.
    raw, raw_labels = pipeline.generate_gaussian_classification(n_samples=240, n_features=4, seed=63)
    raw_train, raw_test, _, _ = pipeline.train_test_split(raw, raw_labels, seed=64)
    fitted = pipeline.fit_preprocessor(raw_train, n_components=2)
    changed_test = raw_test + np.full(raw_test.shape, 100.0, dtype=np.float64)
    _ = pipeline.transform_preprocessor(raw_test, fitted)
    _ = pipeline.transform_preprocessor(changed_test, fitted)

    fitted_again = pipeline.fit_preprocessor(raw_train, n_components=2)
    np.testing.assert_array_equal(fitted.standardizer.mean, fitted_again.standardizer.mean)
    np.testing.assert_array_equal(fitted.standardizer.scale, fitted_again.standardizer.scale)
    np.testing.assert_allclose(fitted.pca.components, fitted_again.pca.components, atol=0.0, rtol=0.0)
    np.testing.assert_array_equal(fitted.pca.mean, fitted_again.pca.mean)


def test_ch1_ols_baseline_matches_normal_equation_oracle() -> None:
    """OLS baseline sử dụng inverse_gj khớp nghiệm normal equation của NumPy oracle."""
    X_train, _, y_train, _ = _small_dataset(seed=75)
    design = np.column_stack((np.ones(X_train.shape[0], dtype=np.float64), X_train))
    actual = pipeline.solve_ols_normal_eq(X_train, y_train)
    expected = np.linalg.solve(design.T @ design, design.T @ y_train)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)


def test_data_generation_is_reproducible_and_uses_binary_labels() -> None:
    """Biên cơ bản: seed lặp lại cho cùng dữ liệu và nhãn chỉ thuộc {0,1}."""
    X1, y1 = pipeline.generate_gaussian_classification(n_samples=120, n_features=3, seed=9)
    X2, y2 = pipeline.generate_gaussian_classification(n_samples=120, n_features=3, seed=9)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)
    assert X1.dtype == np.float64
    assert set(np.unique(y1)) == {0.0, 1.0}


def test_standardizer_handles_constant_feature_without_mutating_input() -> None:
    """Biên: đặc trưng hằng có scale=1 và fit/transform không sửa dữ liệu gốc."""
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]], dtype=np.float64)
    original = X.copy()
    scaler = pipeline.fit_standardizer(X)
    transformed = pipeline.transform_standardizer(X, scaler)
    assert scaler.scale[1] == 1.0
    np.testing.assert_array_equal(X, original)
    np.testing.assert_allclose(transformed[:, 1], np.zeros(3), atol=0.0)
