"""Bài 2 (Ứng dụng ML): Bộ phân loại sinh Gaussian (MLE + Quy tắc Bayes, dùng mlmath.ch1 & ch6)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal

# Đảm bảo import được `mlmath` dù chạy từ bất kỳ thư mục nào
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch1, ch5, ch6


def load_train_txt(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Đọc tập huấn luyện: dòng 1 `N_train k C`, các dòng sau `x1 ... xk label`."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_train, k, n_classes = (int(tok) for tok in lines[0].split())
    if len(lines) - 1 != n_train:
        raise ValueError(f"Kỳ vọng {n_train} dòng dữ liệu, đọc được {len(lines) - 1}.")
    X = np.zeros((n_train, k), dtype=np.float64)
    y = np.zeros(n_train, dtype=np.int64)
    for i in range(n_train):
        parts = lines[i + 1].split()
        X[i, :] = [float(v) for v in parts[:k]]
        y[i] = int(parts[k])
    return X, y, n_classes


def load_test_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Đọc tập kiểm thử: dòng 1 `N_test k`, các dòng sau `x1 ... xk true_label`."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_test, k = (int(tok) for tok in lines[0].split())
    if len(lines) - 1 != n_test:
        raise ValueError(f"Kỳ vọng {n_test} dòng dữ liệu, đọc được {len(lines) - 1}.")
    X = np.zeros((n_test, k), dtype=np.float64)
    y = np.zeros(n_test, dtype=np.int64)
    for i in range(n_test):
        parts = lines[i + 1].split()
        X[i, :] = [float(v) for v in parts[:k]]
        y[i] = int(parts[k])
    return X, y


class GaussianGenerativeClassifier:
    """Bộ phân loại sinh Gaussian (QDA) dùng `mlmath.ch1` và `mlmath.ch6`."""

    def __init__(self, reg: float = 1e-6) -> None:
        self.reg = float(reg)
        self.priors_: np.ndarray | None = None
        self.means_: list[np.ndarray] = []
        self.covs_: list[np.ndarray] = []
        self.inv_covs_: list[np.ndarray] = []
        self.log_dets_: list[float] = []
        self.n_classes_: int = 0
        self.n_features_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int | None = None) -> "GaussianGenerativeClassifier":
        X_arr = np.array(X, dtype=np.float64, copy=True)
        y_arr = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(n_classes if n_classes is not None else (np.max(y_arr) + 1))
        self.n_features_ = X_arr.shape[1]

        counts = np.array([int(np.sum(y_arr == c)) for c in range(self.n_classes_)], dtype=np.float64)
        self.priors_ = ch6.mle_categorical(counts)

        self.means_.clear()
        self.covs_.clear()
        self.inv_covs_.clear()
        self.log_dets_.clear()

        for c in range(self.n_classes_):
            X_c = X_arr[y_arr == c]
            mu_c, cov_c = ch6.mle_normal_multivariate(X_c)
            det_c = ch1.det_gauss(cov_c)
            if abs(det_c) <= 1e-12:
                cov_c = ch1.matrix_add(cov_c, self.reg * np.eye(self.n_features_, dtype=np.float64))
                det_c = ch1.det_gauss(cov_c)
            inv_cov_c = ch1.inverse_gj(cov_c)
            self.means_.append(mu_c)
            self.covs_.append(cov_c)
            self.inv_covs_.append(inv_cov_c)
            self.log_dets_.append(float(np.log(det_c)))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính xác suất hậu nghiệm P(Y=c | x) bằng log-posterior và chuẩn hóa log-sum-exp."""
        if self.priors_ is None:
            raise ValueError("Mô hình chưa được huấn luyện (gọi fit trước).")
        X_arr = np.array(X, dtype=np.float64, copy=True)
        n_samples = X_arr.shape[0]
        k = self.n_features_
        log_2pi_k = k * float(np.log(2.0 * np.pi))

        probs = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
        for i in range(n_samples):
            log_posts = np.zeros(self.n_classes_, dtype=np.float64)
            for c in range(self.n_classes_):
                diff = (X_arr[i] - self.means_[c]).reshape(k, 1)
                # (x - mu_c)^T * Lambda_c^{-1} * (x - mu_c) dùng hoàn toàn mlmath.ch1
                quad_mat = ch1.matrix_mul(
                    ch1.transpose(diff),
                    ch1.matrix_mul(self.inv_covs_[c], diff),
                )
                mahal_sq = float(quad_mat[0, 0])
                log_lik = -0.5 * (log_2pi_k + self.log_dets_[c] + mahal_sq)
                log_posts[c] = float(np.log(self.priors_[c])) + log_lik

            # Log-sum-exp để tránh tràn/hụt số học
            m_max = float(np.max(log_posts))
            exp_shifted = np.exp(log_posts - m_max)
            probs[i, :] = exp_shifted / float(np.sum(exp_shifted))
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    train_path = data_dir / "bai2_train.txt"
    test_path = data_dir / "bai2_test.txt"

    if not train_path.exists():
        print(f"Chưa tìm thấy tập huấn luyện: {train_path}")
        return

    X_train, y_train, n_classes = load_train_txt(train_path)
    clf = GaussianGenerativeClassifier().fit(X_train, y_train, n_classes=n_classes)

    print("=== THAM SỐ MLE ƯỚC LƯỢNG TRÊN TẬP TRAIN ===")
    for c in range(n_classes):
        print(f"Lớp {c}: prior = {clf.priors_[c]:.4f}, mu_{c} = {np.round(clf.means_[c], 4).tolist()}")
        print(f"        Lambda_{c} = {np.round(clf.covs_[c], 4).tolist()}")

    print("\n=== KIỂM CHỨNG TÍNH LỒI (CHƯƠNG 5: is_convex_by_hessian) ===")
    rng = np.random.default_rng(42)
    sample_pts = rng.uniform(-2.0, 6.0, size=(8, clf.n_features_))
    for c in range(n_classes):
        mu_c = clf.means_[c]
        inv_c = clf.inv_covs_[c]
        k = clf.n_features_

        def q_c(x_vec: np.ndarray, _mu=mu_c, _inv=inv_c, _k=k) -> float:
            diff = (x_vec - _mu).reshape(_k, 1)
            return 0.5 * float(ch1.matrix_mul(ch1.transpose(diff), ch1.matrix_mul(_inv, diff))[0, 0])

        is_conv = ch5.is_convex_by_hessian(q_c, sample_pts)
        print(f"Lớp {c}: q_{c}(x) = 0.5*(x-mu_{c})^T Lambda_{c}^-1 (x-mu_{c}) lồi (Hessian) -> {is_conv}")
        assert is_conv is True

    if not test_path.exists():
        print(f"\nChưa có file tập kiểm thử {test_path} (sẽ chạy đánh giá 15 mẫu ngay khi nạp file).")
        return

    X_test, y_test = load_test_txt(test_path)
    probs = clf.predict_proba(X_test)
    y_pred = np.argmax(probs, axis=1)
    acc = float(np.mean(y_pred == y_test)) * 100.0

    print("\n=== DỰ ĐOÁN TRÊN TẬP TEST ===")
    print(f"Nhãn thật : {y_test.tolist()}")
    print(f"Dự đoán   : {y_pred.tolist()}")
    print(f"Accuracy  : {acc:.2f}% ({int(np.sum(y_pred == y_test))}/{len(y_test)})")

    # Đối chiếu oracle với scipy.stats.multivariate_normal
    oracle_posts = np.zeros_like(probs)
    for c in range(n_classes):
        oracle_posts[:, c] = clf.priors_[c] * multivariate_normal.pdf(
            X_test, mean=clf.means_[c], cov=clf.covs_[c]
        )
    oracle_posts /= np.sum(oracle_posts, axis=1, keepdims=True)
    max_prob_diff = float(np.max(np.abs(probs - oracle_posts)))
    print(f"\n[Oracle scipy.stats.multivariate_normal] Sai lệch xác suất hậu nghiệm max = {max_prob_diff:.3e}")


if __name__ == "__main__":
    main()
