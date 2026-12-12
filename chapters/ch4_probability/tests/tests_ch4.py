""" Test chương 4.
Các bài kiểm tra cho mlmath.ch4, các mục 2–13 trong spec.md.
Các quy ước đã chốt được kiểm tra trực tiếp.
"""

from __future__ import annotations

import ast
import inspect
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats
from sklearn.naive_bayes import CategoricalNB  # cần scikit-learn >= 1.2 (force_alpha)

from mlmath import ch4

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")  # numpy < 2.0 chỉ có trapz

# Trợ giúp
def as_scalar(v) -> float:
    'Kết quả một giá trị (float, np.float64, mảng 0 chiều, list một phần tử) -> float.'
    return float(np.asarray(v, dtype=np.float64).item())

def as_sorted_list(v) -> list[float]:
    'Kết quả một hoặc nhiều giá trị -> list float tăng dần (không phụ thuộc kiểu trả về).'
    return sorted(float(t) for t in np.atleast_1d(np.asarray(v, dtype=np.float64)))

def assert_real_scalar(v) -> None:
    '§2.1: đầu vào scalar thì kết quả là số thực (float/np.floating), không phải mảng.'
    assert isinstance(v, (float, np.floating)), f"kiểu trả về {type(v).__name__}, cần số thực"

def tie_set(pmf_values, support, rel=1e-9) -> tuple[int, ...]:
    'Tập mọi k có pmf ≥ max·(1 − rel). ``argmax`` chỉ trả một chỉ số nên bỏ sót mode thứ hai.'
    pmf_values = np.asarray(pmf_values)
    return tuple(int(k) for k in np.asarray(support)[pmf_values >= pmf_values.max() * (1 - rel)])

class ZeroRNG(np.random.Generator):
    'Generator mà ``random()`` luôn trả 0, để ép nhánh U = 0 (§7.2, §7.3).'

    def random(self, size=None, dtype=np.float64, out=None):  # pyright: ignore[reportIncompatibleMethodOverride]
        return 0.0 if size is None else np.zeros(size, dtype=dtype)

class FirstZeroRNG(np.random.Generator):
    """Inject one zero; subsequent draws use a real generator."""
    def random(self, size=None, dtype=np.float64, out=None):
        result = super().random(size=size, dtype=dtype, out=out)
        if not getattr(self, "injected", False):
            self.injected = True
            if size is None:
                return 0.0
            if result.size:
                result.flat[0] = 0.0
        return result

_FORBIDDEN_RNG_METHODS = (
    "normal", "standard_normal", "exponential", "standard_exponential", "uniform",
    "multivariate_normal", "choice", "integers", "binomial", "poisson", "gamma",
    "standard_gamma", "multinomial", "permutation", "shuffle", "permuted", "beta",
    "hypergeometric",
)

def _forbid(name):
    def method(self, *args, **kwargs):
        raise AssertionError(f"mã gọi rng.{name}() — §2.3 chỉ cho dùng rng.random()")
    return method

StrictRNG = type("StrictRNG", (np.random.Generator,), {n: _forbid(n) for n in _FORBIDDEN_RNG_METHODS})

def rng_of(seed) -> np.random.Generator:
    return np.random.default_rng(seed)

def marginal_probs(m, support):
    '``marginals()`` có thể trả mảng xác suất hoặc ``DiscreteRV`` (spec không nói kiểu).'
    if isinstance(m, ch4.DiscreteRV):
        s = np.sort(np.asarray(support, dtype=float))
        F = np.array([as_scalar(m.cdf(v)) for v in s])
        p_sorted = np.diff(np.concatenate([[0.0], F]))
        return p_sorted[np.searchsorted(s, support)]
    return np.asarray(m, dtype=float)

# Dữ liệu ví dụ
VD2_PRIORS = np.array([4, 5, 4]) / 13
VD2_LIK = np.array([[0.6, 0.4], [0.7, 0.3], [0.75, 0.25]])

SPAM_PRIORS = np.array([0.2, 0.8])
SPAM_LIK = np.array([[0.9, 0.1], [0.05, 0.95]])

VD5_X = np.array([-15, -10, 0, 10, 20, 30], dtype=float)
VD5_P = np.array([0.05, 0.05, 0.1, 0.25, 0.45, 0.1])

VD16_X = np.array([-10, 0, 10, 20], dtype=float)
VD16_Y = np.array([6, 8, 10], dtype=float)
VD16_P = np.array([[0, 0, 0.1], [0, 0.1, 0.1], [0.1, 0.3, 0], [0.1, 0.2, 0]])

MVN_MU = np.array([1.0, -2.0, 0.5])
MVN_COV = np.array([[4.0, 1.2, 0.5], [1.2, 2.0, 0.3], [0.5, 0.3, 1.0]])

# §1, §2 — Giao diện và ràng buộc chung
SIGNATURES = [
    ("permutations", ["n"]),
    ("arrangements", ["n", "k"]),
    ("comb", ["n", "k"]),
    ("log_comb", ["n", "k"]),
    ("total_probability", ["priors", "likelihoods"]),
    ("bayes_posterior", ["priors", "likelihoods", "evidence"]),
    ("simulate_bayes", ["priors", "likelihoods", "evidence", "n_samples", "rng"]),
    ("most_likely_successes", ["n", "p"]),
    ("binom_pmf", ["n", "p", "k"]),
    ("binom_cdf", ["n", "p", "x"]),
    ("hypergeom_pmf", ["n", "M", "N", "k"]),
    ("poisson_pmf", ["lam", "k"]),
    ("poisson_cdf", ["lam", "x"]),
    ("poisson_mode", ["lam"]),
    ("normal_pdf", ["x", "mu", "sigma"]),
    ("normal_cdf", ["x", "mu", "sigma"]),
    ("sample_uniform", ["a", "b", "size", "rng"]),
    ("sample_exponential", ["lam", "size", "rng"]),
    ("sample_normal", ["mu", "sigma", "size", "rng"]),
    ("sample_mvn", ["mu", "cov", "size", "rng"]),
    ("mvn_logpdf", ["x", "mu", "cov"]),
    ("markov_bound", ["mu", "u"]),
    ("chebyshev_bound", ["mu", "var", "u"]),
    ("chernoff_bound_normal", ["mu", "sigma", "u"]),
    ("uniform_pdf", ["x", "a", "b"]),
    ("uniform_cdf", ["x", "a", "b"]),
    ("expon_pdf", ["x", "lam"]),
    ("expon_cdf", ["x", "lam"]),
]

@pytest.mark.parametrize("name,params", SIGNATURES)
def test_signature(name, params):
    '§3–§11: tên và thứ tự tham số đúng tiêu đề từng mục spec.'
    got = list(inspect.signature(getattr(ch4, name)).parameters)
    assert got == params, f"{name}{tuple(got)} khác spec {tuple(params)}"

@pytest.mark.parametrize(
    "cls,methods",
    [
        ("DiscreteRV", ["mean", "var", "std", "mode", "quantiles", "median", "cdf", "cv"]),
        ("JointDiscrete", ["marginals", "E_XY", "cov", "corr", "cond_expectation",
                           "portfolio_variance", "min_variance_share"]),
        ("CategoricalNaiveBayes", ["fit", "predict", "predict_log_proba", "predict_proba"]),
    ],
)
def test_class_interface(cls, methods):
    '§9, §10, §12.3: đủ các phương thức spec liệt kê (giá trị được kiểm ở các mục sau).'
    klass = getattr(ch4, cls)
    missing = [m for m in methods if not callable(getattr(klass, m, None))]
    assert not missing, f"{cls} thiếu {missing}"

def _ch4_tree():
    return ast.parse(inspect.getsource(ch4))

_FORBIDDEN_MODULES = ("scipy.stats", "sklearn", "torch", "jax")
_FORBIDDEN_FUNCTIONS = {"math.comb", "numpy.roots", "numpy.poly", "numpy.polyfit"} | {
    "numpy.linalg." + name for name in (
        "inv", "solve", "det", "matrix_rank", "qr", "eig", "eigh", "eigvals",
        "cholesky", "svd", "lstsq", "pinv",
    )
}


def _import_aliases(tree):
    """Ánh xạ tên import thông dụng về tên đầy đủ."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.split(".")[0]
                aliases[item.asname or root] = item.name if item.asname else root
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for item in node.names:
                aliases[item.asname or item.name] = f"{node.module}.{item.name}"
    return aliases


def _qualified_name(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        parent = _qualified_name(node.value, aliases)
        if parent:
            return f"{parent}.{node.attr}"
    return None


def _forbidden_references(tree):
    """Kiểm tra tĩnh import và tham chiếu trực tiếp, kể cả alias import."""
    aliases = _import_aliases(tree)
    bad = set()
    def check(name):
        if name and (name in _FORBIDDEN_FUNCTIONS or any(
            name == m or name.startswith(m + ".") for m in _FORBIDDEN_MODULES
        )):
            bad.add(name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                check(item.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            check(node.module)
            for item in node.names:
                check(f"{node.module}.{item.name}")
        elif isinstance(node, (ast.Attribute, ast.Name)):
            check(_qualified_name(node, aliases))
    return bad


def test_no_forbidden_library_in_implementation():
    """§2.3: không thay thế thuật toán bằng hàm thư viện bị cấm."""
    bad = _forbidden_references(_ch4_tree())
    assert not bad, f"Dùng thư viện/hàm bị cấm: {sorted(bad)}"


@pytest.mark.parametrize("source,expected", [
    ("import numpy as np; np.linalg.cholesky(A)", {"numpy.linalg.cholesky"}),
    ("from numpy.linalg import solve as s; s(A,b)", {"numpy.linalg.solve"}),
    ("import scipy as sp; sp.stats.norm.pdf(x)", {"scipy.stats", "scipy.stats.norm", "scipy.stats.norm.pdf"}),
    ("from math import comb as c; c(5,2)", {"math.comb"}),
    ("import torch", {"torch"}),
    ("import numpy as np; np.sum(A)", set()),
    ("import numpy as np; np.linalg.LinAlgError", set()),
])
def test_forbidden_checker_examples(source, expected):
    assert _forbidden_references(ast.parse(source)) == expected


def test_no_builtin_variance_covariance_in_estimators():
    """RULES §2: cấm var/cov có sẵn trong các hàm tự tính cùng mục đích."""
    tree = _ch4_tree()
    aliases = _import_aliases(tree)
    names = {"var", "std", "cv", "cov", "corr", "_variances", "portfolio_variance", "min_variance_share"}
    bad = []
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in names:
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    name = _qualified_name(node.func, aliases)
                    if name in {"numpy.var", "numpy.cov", "numpy.std", "numpy.corrcoef"}:
                        bad.append((fn.name, name))
                    elif isinstance(node.func, ast.Attribute) and node.func.attr in {"var", "std"}:
                        # Cho phép gọi phương thức tự cài đặt trên self.
                        if not isinstance(node.func.value, ast.Name) or node.func.value.id != "self":
                            bad.append((fn.name, ast.unparse(node.func)))
    assert not bad, bad


def test_no_global_rng():
    """§2.4: không tạo RNG riêng hoặc gọi RNG toàn cục trong mlmath.ch4."""
    tree = _ch4_tree()
    aliases = _import_aliases(tree)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _qualified_name(node.func, aliases)
            if name and (name.startswith("numpy.random.") or name.startswith("random.")):
                bad.append(name)
    assert not bad, f"vi phạm §2.4: {bad}"


def test_implementation_type_hints():
    """RULES §3: mọi hàm và phương thức có annotation (trừ self/cls)."""
    bad = []
    for fn in ast.walk(_ch4_tree()):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = fn.args
            params = args.posonlyargs + args.args + args.kwonlyargs
            params += [a for a in (args.vararg, args.kwarg) if a is not None]
            missing = [a.arg for a in params if a.arg not in {"self", "cls"} and a.annotation is None]
            if fn.returns is None:
                missing.append("return")
            if missing:
                bad.append(f"{fn.name} (dòng {fn.lineno}): {', '.join(missing)}")
    assert not bad, "Thiếu type hints:\n" + "\n".join(bad)


def test_implementation_docstrings():
    """RULES §3: kiểm tra sự hiện diện; nội dung docstring cần review thủ công."""
    bad = [f"{fn.name} (dòng {fn.lineno})" for fn in ast.walk(_ch4_tree())
           if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and not ast.get_docstring(fn)]
    assert not bad, "Thiếu docstring: " + ", ".join(bad)


def test_randomness_only_from_rng_random():
    '§2.3: nguồn ngẫu nhiên duy nhất là ``Generator.random()``. ``StrictRNG`` chặn mọi'
    r = StrictRNG(np.random.PCG64(0))
    ch4.sample_uniform(a=0.0, b=1.0, size=10, rng=r)
    ch4.sample_exponential(lam=2.0, size=10, rng=r)
    ch4.sample_normal(mu=0.0, sigma=1.0, size=11, rng=r)
    ch4.sample_mvn(mu=np.zeros(2), cov=np.eye(2), size=5, rng=r)
    ch4.simulate_bayes(VD2_PRIORS, VD2_LIK, evidence=1, n_samples=1000, rng=r)

# §3 — Tổ hợp
@pytest.mark.parametrize("n,expected", [(0, 1), (1, 1), (5, 120), (10, 3_628_800), (20, 2_432_902_008_176_640_000)])
def test_permutations_hand(n, expected):
    '§3.1: giá trị tính tay, gồm biên 0! = 1! = 1; kết quả là ``int`` chính xác.'
    v = ch4.permutations(n)
    assert type(v) is int and v == expected

@pytest.mark.parametrize("n", [0, 1, 2, 10, 100, 1000])
def test_permutations_vs_math(n):
    '§3.1: đối chiếu ``math.factorial``, kể cả n = 1000 (số 2568 chữ số).'
    result = ch4.permutations(n)
    assert type(result) is int
    assert result == math.factorial(n)

@pytest.mark.parametrize("n,k,expected", [(5, 2, 20), (10, 3, 720), (7, 0, 1), (7, 7, 5040), (0, 0, 1), (5, 1, 5)])
def test_arrangements_hand(n, k, expected):
    '§3.2: tính tay, gồm biên A_n^0 = 1 và A_n^n = n!.'
    result = ch4.arrangements(n, k)
    assert type(result) is int
    assert result == expected

@pytest.mark.parametrize("n,k", [(30, 12), (100, 37), (500, 250)])
def test_arrangements_vs_math(n, k):
    '§3.2: đối chiếu ``math.perm``.'
    result = ch4.arrangements(n, k)
    assert type(result) is int
    assert result == math.perm(n, k)

@pytest.mark.parametrize("n,k,expected", [(10, 3, 120), (52, 5, 2_598_960), (0, 0, 1), (1, 0, 1), (1, 1, 1), (100, 0, 1), (100, 100, 1)])
def test_comb_hand(n, k, expected):
    '§3.3: tính tay, gồm biên C_n^0 = C_n^n = 1; kết quả là ``int``.'
    v = ch4.comb(n, k)
    assert type(v) is int and v == expected

@pytest.mark.parametrize("n,k", [(10, 3), (77, 30), (100, 37), (10_000, 3), (10_000, 123), (10_000, 4_999)])
def test_comb_symmetry_and_pascal(n, k):
    '§3.3, oracle không thư viện: C(n,k) = C(n,n−k) và C(n,k) = C(n−1,k−1) + C(n−1,k).'
    assert ch4.comb(n, k) == ch4.comb(n, n - k)
    assert ch4.comb(n, k) == ch4.comb(n - 1, k - 1) + ch4.comb(n - 1, k)

@pytest.mark.parametrize("n,k", [(0, 0), (10, 3), (100, 37), (1000, 400), (10_000, 0), (10_000, 1), (10_000, 123), (10_000, 5_000), (10_000, 10_000)])
def test_comb_exact_vs_math(n, k):
    '§3.3: oracle chính xác, gồm n=10^4; không áp đặt thời gian chạy ngoài spec.'
    result = ch4.comb(n, k)
    assert type(result) is int
    assert result == math.comb(n, k)

@pytest.mark.parametrize("n,k", [(10, 3), (52, 5), (1000, 400), (10_000, 5_000), (10_000, 1), (10_000, 1234)])
def test_log_comb(n, k):
    '§3.4: kiểu float; khớp ln C(n,k) và đối xứng. Ngưỡng tuyệt đối tỷ lệ với lgamma(n+1):'
    v = ch4.log_comb(n, k)
    assert isinstance(v, float)
    tol = 8 * math.ulp(math.lgamma(n + 1))
    assert math.isclose(v, math.log(math.comb(n, k)), rel_tol=0, abs_tol=tol)
    assert math.isclose(v, ch4.log_comb(n, n - k), rel_tol=0, abs_tol=tol)

@pytest.mark.parametrize("n,k", [(0, 0), (5, 0), (5, 5), (10_000, 0), (10_000, 10_000)])
def test_log_comb_boundary_is_zero(n, k):
    '§3.4: log C(n,0) = log C(n,n) = 0 đúng tuyệt đối (gồm n = 0).'
    result = ch4.log_comb(n, k)
    assert isinstance(result, float)
    assert result == 0.0

@pytest.mark.parametrize("fn", ["arrangements", "comb", "log_comb"])
@pytest.mark.parametrize("n,k", [(-1, 0), (5, -1), (5, 6), (0, 1)])
def test_counting_out_of_domain(fn, n, k):
    '§3.2–§3.4: n < 0, k < 0, k > n -> ValueError.'
    with pytest.raises(ValueError):
        getattr(ch4, fn)(n, k)

@pytest.mark.parametrize("n", [-1, -10])
def test_permutations_negative(n):
    '§3.1: n < 0 -> ValueError.'
    with pytest.raises(ValueError):
        ch4.permutations(n)

@pytest.mark.parametrize("bad", [True, False, np.bool_(True), np.bool_(False), 3.0, 2.5, "5", None])
@pytest.mark.parametrize("fn,position", [("permutations", 0), ("arrangements", 0), ("arrangements", 1), ("comb", 0), ("comb", 1), ("log_comb", 0), ("log_comb", 1)])
def test_counting_wrong_type(fn, position, bad):
    '§2.1–2.2, §3: từng API và từng vị trí tham số được kiểm riêng.'
    args = [5] if fn == "permutations" else [5, 1]
    args[position] = bad
    with pytest.raises(TypeError):
        getattr(ch4, fn)(*args)

# §4 — Xác suất toàn phần và Bayes
def test_total_probability_vd2():
    '§4.1, VD2 tính tay: P(không đạt) = (4·0,4 + 5·0,3 + 4·0,25)/13 = 4,1/13; shape (n,).'
    pb = ch4.total_probability(VD2_PRIORS, VD2_LIK)
    assert isinstance(pb, np.ndarray) and pb.shape == (2,)
    np.testing.assert_allclose(pb, [8.9 / 13, 4.1 / 13], rtol=1e-12)
    assert math.isclose(float(np.sum(pb)), 1.0, rel_tol=1e-12)

def test_total_probability_many_hypotheses():
    '§4.1, 4 giả thuyết × 3 kết quả, tính tay:'
    priors = np.array([0.1, 0.2, 0.3, 0.4])
    lik = np.array([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4], [0.5, 0.2, 0.3], [0.8, 0.1, 0.1]])
    np.testing.assert_allclose(ch4.total_probability(priors, lik), [0.54, 0.18, 0.28], rtol=1e-12)

_OK_LIK = [[0.5, 0.5], [0.2, 0.8]]

@pytest.mark.parametrize(
    "priors,lik",
    [
        ([0.5, 0.4], _OK_LIK),                              # tổng priors 0,9
        ([1.2, -0.2], _OK_LIK),                             # ngoài [0, 1]
        ([np.nan, 1.0], _OK_LIK),
        ([np.inf, 0.0], _OK_LIK),
        ([0.5, 0.5], [[0.5, 0.4], [0.5, 0.5]]),             # hàng likelihood tổng 0,9
        ([0.5, 0.5], [[1.5, -0.5], [0.5, 0.5]]),
        ([0.5, 0.5], [[np.nan, 0.5], [0.5, 0.5]]),
        ([0.5, 0.5], [[np.inf, 0.0], [0.5, 0.5]]),
        ([0.5, 0.5], [[0.5, 0.5]]),                         # thiếu hàng
        ([0.5, 0.5], [[0.5, 0.5], [0.2, 0.8], [1.0, 0.0]]), # thừa hàng
        ([0.5, 0.5], [0.5, 0.5]),                           # likelihood một chiều
        ([], np.empty((0, 2))),                             # rỗng
    ],
)
def test_total_probability_invalid(priors, lik):
    '§4.1, §2.2: không âm thầm chuẩn hóa; sai miền hoặc shape -> ValueError (cả ở Bayes).'
    with pytest.raises(ValueError):
        ch4.total_probability(priors, lik)
    with pytest.raises(ValueError):
        ch4.bayes_posterior(priors, lik, 0)

def test_bayes_posterior_vd2():
    '§4.2, VD2: sản phẩm không đạt loại 1 có khả năng nhất thuộc phân xưởng 1:'
    post = ch4.bayes_posterior(VD2_PRIORS, VD2_LIK, evidence=1)
    np.testing.assert_allclose(post, np.array([1.6, 1.5, 1.0]) / 4.1, rtol=1e-12)
    assert math.isclose(float(np.sum(post)), 1.0, rel_tol=1e-12)
    assert int(np.argmax(post)) == 0

def test_bayes_posterior_spam_hand():
    '§4.2, tính tay: P(spam | gắn cờ) = 0,18/0,22 = 9/11; P(spam | không cờ) = 0,02/0,78 = 1/39.'
    np.testing.assert_allclose(ch4.bayes_posterior(SPAM_PRIORS, SPAM_LIK, evidence=0), [9 / 11, 2 / 11], rtol=1e-12)
    np.testing.assert_allclose(ch4.bayes_posterior(SPAM_PRIORS, SPAM_LIK, evidence=1), [1 / 39, 38 / 39], rtol=1e-12)

def test_bayes_not_confusing_conditionals():
    'Câu hỏi phản biện của đề: AI có nhầm P(A|B) với P(B|A)?'
    post = ch4.bayes_posterior([0.01, 0.99], [[0.99, 0.01], [0.05, 0.95]], evidence=0)
    assert math.isclose(post[0], 1 / 6, rel_tol=1e-12)
    vd2 = ch4.bayes_posterior(VD2_PRIORS, VD2_LIK, evidence=1)
    col = VD2_LIK[:, 1]
    assert not np.allclose(vd2, col, rtol=1e-6) and not np.allclose(vd2, col / col.sum(), rtol=1e-6)

def test_bayes_evidence_probability_zero():
    '§4.2: P(evidence) = 0 -> ValueError (không chia 0 ra NaN).'
    with pytest.raises(ValueError):
        ch4.bayes_posterior([0.4, 0.6], [[1.0, 0.0], [1.0, 0.0]], evidence=1)

@pytest.mark.parametrize("e", [-1, 2, 10])
def test_bayes_evidence_out_of_range(e):
    '§4.2: evidence ngoài phạm vi cột -> ValueError (không để lọt IndexError).'
    with pytest.raises(ValueError):
        ch4.bayes_posterior(VD2_PRIORS, VD2_LIK, evidence=e)

@pytest.mark.parametrize("e", [1.5, True, "0"])
def test_bayes_evidence_wrong_type(e):
    '§2.1, §2.2: evidence là chỉ số nguyên; float, bool, chuỗi -> TypeError.'
    with pytest.raises(TypeError):
        ch4.bayes_posterior(VD2_PRIORS, VD2_LIK, evidence=e)

def test_simulate_bayes_vs_exact():
    '§4.3: trả (hậu nghiệm ước lượng, số mẫu khớp). SE tính theo số mẫu được GIỮ LẠI'
    n = 200_000
    post_hat, n_acc = ch4.simulate_bayes(VD2_PRIORS, VD2_LIK, evidence=1, n_samples=n, rng=rng_of(1))
    exact = np.array([1.6, 1.5, 1.0]) / 4.1
    p_e = 4.1 / 13
    assert isinstance(n_acc, (int, np.integer))
    assert np.shape(post_hat) == (3,)
    assert 0 < n_acc <= n
    assert np.all(np.isfinite(post_hat)) and np.all(np.asarray(post_hat) >= 0)
    assert abs(n_acc - n * p_e) <= 5 * math.sqrt(n * p_e * (1 - p_e))
    se = np.sqrt(exact * (1 - exact) / n_acc)
    assert np.all(np.abs(np.asarray(post_hat) - exact) <= 5 * se)
    assert math.isclose(float(np.sum(post_hat)), 1.0, rel_tol=1e-12)

def test_simulate_bayes_reproducible():
    '§2.4: cùng seed -> cùng kết quả (mã dùng đúng ``rng`` được truyền vào).'
    a = ch4.simulate_bayes(VD2_PRIORS, VD2_LIK, evidence=0, n_samples=5000, rng=rng_of(7))
    b = ch4.simulate_bayes(VD2_PRIORS, VD2_LIK, evidence=0, n_samples=5000, rng=rng_of(7))
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]

def test_simulate_bayes_error_shrinks_like_inverse_sqrt_n():
    '§4.3: sai số giảm theo O(1/√N). Đo RMS trên 30 lần chạy cho mỗi N, lấy hệ số góc'
    exact = np.array([1.6, 1.5, 1.0]) / 4.1
    r = rng_of(2026)
    ns = [1_000, 10_000, 100_000]
    rms = []
    for n in ns:
        errs = [np.asarray(ch4.simulate_bayes(VD2_PRIORS, VD2_LIK, 1, n, r)[0]) - exact for _ in range(30)]
        rms.append(math.sqrt(float(np.mean(np.square(errs)))))
    slope = np.polyfit(np.log(ns), np.log(rms), 1)[0]
    assert -0.7 <= slope <= -0.3, f"hệ số góc {slope:.3f}"

@pytest.mark.parametrize("n", [0, -1, -5])
def test_simulate_bayes_bad_n(n):
    '§4.3: n_samples phải dương -> ValueError.'
    with pytest.raises(ValueError):
        ch4.simulate_bayes(VD2_PRIORS, VD2_LIK, 1, n, rng_of(0))

@pytest.mark.parametrize("n", [True, 1000.0, 1.5])
def test_simulate_bayes_n_type(n):
    '§2.1: n_samples là số nguyên; bool, float -> TypeError.'
    with pytest.raises(TypeError):
        ch4.simulate_bayes(VD2_PRIORS, VD2_LIK, 1, n, rng_of(0))

@pytest.mark.parametrize("bad_rng", [0, 123, None, np.random.RandomState(0)])
def test_simulate_bayes_requires_generator(bad_rng):
    '§2.4: ``rng`` không phải ``np.random.Generator`` -> TypeError.'
    with pytest.raises(TypeError):
        ch4.simulate_bayes(VD2_PRIORS, VD2_LIK, 1, 100, bad_rng)

def test_simulate_bayes_no_matching_sample():
    """§4.3: không có mẫu phù hợp phải ném ValueError."""
    lik = [[1 - 1e-12, 1e-12], [1 - 1e-12, 1e-12]]
    with pytest.raises(ValueError):
        ch4.simulate_bayes([0.5, 0.5], lik, 1, 1000, ZeroRNG(np.random.PCG64(0)))

# §5 — Phân phối rời rạc
@pytest.mark.parametrize(
    "n,p,expected",
    [
        (10, 0.2, (2,)),       # VD3: a = 2,2
        (25, 0.2, (5,)),       # VD9b: a = 5,2
        (5, 0.25, (1,)),       # a = 1,5
        (9, 0.5, (4, 5)),      # a = 5 nguyên -> hai mode
        (0, 0.3, (0,)),
        (7, 0.0, (0,)),
        (10, 0.0, (0,)),
        (7, 1.0, (7,)),        # mode không được vượt n
        (10, 1.0, (10,)),
        (99, 0.29, (28, 29)),  # float: 0.29·100 = 28.999999999999996
    ],
)
def test_most_likely_successes(n, p, expected):
    '§5.1: kiểu ``tuple[int, ...]`` tăng dần. Ca (99; 0,29): spec cấm "so sánh số thực thiếu'
    got = ch4.most_likely_successes(n, p)
    assert isinstance(got, tuple) and all(isinstance(v, (int, np.integer)) for v in got)
    assert tuple(int(v) for v in got) == expected

@pytest.mark.parametrize("n,p", [(1, 0.2), (4, 0.5), (10, 0.2), (20, 0.75), (50, 0.37), (100, 0.37), (100, 0.5), (3, 0.25), (99, 0.29)])
def test_most_likely_successes_vs_scipy_tie_set(n, p):
    '§5.1, oracle thư viện: TẬP các k có pmf lớn nhất (sai khác tương đối ≤ 1e-9).'
    k = np.arange(n + 1)
    assert tuple(int(v) for v in ch4.most_likely_successes(n, p)) == tie_set(stats.binom.pmf(k, n, p), k)

def test_vd3_most_likely_score():
    'VD3: 10 câu, 5 phương án, đúng +10, sai −2. Điểm = 12k − 20 tăng theo k, nên điểm có'
    k = int(ch4.most_likely_successes(10, 0.2)[0])
    assert 10 * k - 2 * (10 - k) == 4

@pytest.mark.parametrize("n,p", [(-1, 0.5), (5, -0.1), (5, 1.1), (5, math.nan), (5, math.inf)])
def test_most_likely_successes_out_of_domain(n, p):
    '§5.1: n < 0 hoặc p ngoài [0, 1] (kể cả NaN, inf) -> ValueError.'
    with pytest.raises(ValueError):
        ch4.most_likely_successes(n, p)

@pytest.mark.parametrize("n,p", [(2.5, 0.5), (10.0, 0.5), (True, 0.5), (5, True), (5, "0.5")])
def test_most_likely_successes_wrong_type(n, p):
    '§5.1, §2.1: n không nguyên hoặc là bool, p là bool hoặc chuỗi -> TypeError.'
    with pytest.raises(TypeError):
        ch4.most_likely_successes(n, p)

def test_binom_pmf_hand():
    '§5.2, tính tay: P(X=2) của B(4; 0,5) = 6/16; B(10; 0,2) tại 2 = 45·0,2²·0,8⁸;'
    assert math.isclose(ch4.binom_pmf(n=4, p=0.5, k=2), 6 / 16, rel_tol=1e-12)
    assert math.isclose(ch4.binom_pmf(n=10, p=0.2, k=2), 45 * 0.04 * 0.8**8, rel_tol=1e-12)
    v = ch4.binom_pmf(n=5, p=0.6, k=4) + ch4.binom_pmf(n=5, p=0.6, k=5)
    assert math.isclose(v, 0.33696, rel_tol=1e-12)
    assert_real_scalar(ch4.binom_pmf(n=4, p=0.5, k=2))

@pytest.mark.parametrize("n,p", [(0, 0.0), (5, 0.0), (5, 1.0), (5, 0.3), (20, 0.3), (100, 0.37), (1000, 0.2), (1000, 0.5), (1000, 0.01)])
def test_binom_pmf_vs_scipy(n, p):
    '§5.2: đối chiếu scipy trên toàn miền k = −1..n+1. So TƯƠNG ĐỐI (rtol 1e-9) cho mọi xác'
    k = np.arange(-1, n + 2)
    ref = stats.binom.pmf(k, n, p)
    mine = np.array([ch4.binom_pmf(n=n, p=p, k=int(i)) for i in k])
    big = ref > 1e-300
    np.testing.assert_allclose(mine[big], ref[big], rtol=1e-9, atol=0)
    assert np.all(np.isfinite(mine))
    assert np.all((mine >= 0) & (mine <= 1))
    assert np.all(mine[(k < 0) | (k > n)] == 0)
    assert np.all(mine[ref == 0] < 1e-300)

def test_binom_pmf_large_n_exact():
    '§5.2 "tính toán ổn định khi n lớn" — chỗ bản trước bỏ trống.'
    exact = float(Fraction(math.comb(1100, 550), 2**1100))
    assert math.isclose(ch4.binom_pmf(n=1100, p=0.5, k=550), exact, rel_tol=1e-9)
    exact_tail = float(Fraction(math.comb(1100, 400), 2**1100))  # ≈ 2,5·10⁻²⁰, đuôi xa
    assert math.isclose(ch4.binom_pmf(n=1100, p=0.5, k=400), exact_tail, rel_tol=1e-9)

@pytest.mark.parametrize("n,p", [(10_000, 0.5), (10_000, 0.01), (50_000, 0.3)])
def test_binom_pmf_very_large_n_vs_scipy(n, p):
    '§5.2, n = 10⁴–5·10⁴ quanh mode (±6σ): tính trong miền log thì sai số tương đối ~10⁻¹¹.'
    s = math.sqrt(n * p * (1 - p))
    ks = np.arange(max(0, int(n * p - 6 * s)), min(n, int(n * p + 6 * s)) + 1)
    mine = np.array([ch4.binom_pmf(n=n, p=p, k=int(k)) for k in ks])
    np.testing.assert_allclose(mine, stats.binom.pmf(ks, n, p), rtol=1e-9, atol=0)

@pytest.mark.parametrize("n,p", [(0, 0.2), (5, 0.0), (5, 1.0), (20, 0.3), (1000, 0.37), (1100, 0.5)])
def test_binom_pmf_sums_to_one(n, p):
    '§5.2: tổng PMF bằng 1 (cộng bằng math.fsum, ngưỡng 1e-12).'
    values = [ch4.binom_pmf(n=n, p=p, k=k) for k in range(n + 1)]
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in values)
    assert math.isclose(math.fsum(values), 1.0, rel_tol=0, abs_tol=1e-10)

def test_binom_pmf_edges():
    '§5.2: p = 0 và p = 1 xử lý riêng; k ngoài [0, n] trả 0.'
    assert ch4.binom_pmf(n=5, p=0.0, k=0) == 1.0 and ch4.binom_pmf(n=5, p=0.0, k=1) == 0.0
    assert ch4.binom_pmf(n=5, p=1.0, k=5) == 1.0 and ch4.binom_pmf(n=5, p=1.0, k=4) == 0.0
    assert ch4.binom_pmf(n=5, p=0.3, k=-1) == 0.0 and ch4.binom_pmf(n=5, p=0.3, k=6) == 0.0
    assert ch4.binom_pmf(n=0, p=0.3, k=0) == 1.0

@pytest.mark.parametrize("n,p", [(-1, 0.5), (5, -0.1), (5, 1.1), (5, math.nan), (5, math.inf)])
def test_binom_out_of_domain(n, p):
    '§5.2, §5.3: n < 0, p ngoài [0, 1] -> ValueError ở cả pmf và cdf.'
    with pytest.raises(ValueError):
        ch4.binom_pmf(n=n, p=p, k=1)
    with pytest.raises(ValueError):
        ch4.binom_cdf(n=n, p=p, x=1)

@pytest.mark.parametrize("n,p,k", [(5.0, 0.5, 2), (True, 0.5, 1), (5, True, 1), (5, 0.5, False), (5, "0.5", 1)])
def test_binom_wrong_type(n, p, k):
    '§2.1: n float/bool, p bool/chuỗi, k bool -> TypeError.'
    with pytest.raises(TypeError):
        ch4.binom_pmf(n=n, p=p, k=k)

def test_binom_cdf_hand():
    '§5.3, tính tay: F(2) của B(4; 0,5) = 11/16; x không nguyên dùng ⌊x⌋; x < 0 -> 0; x ≥ n -> 1.'
    assert math.isclose(ch4.binom_cdf(n=4, p=0.5, x=2), 11 / 16, rel_tol=1e-12)
    assert math.isclose(ch4.binom_cdf(n=4, p=0.5, x=2.9), 11 / 16, rel_tol=1e-12)
    assert ch4.binom_cdf(n=4, p=0.5, x=-0.5) == 0.0
    assert ch4.binom_cdf(n=4, p=0.5, x=4) == 1.0 and ch4.binom_cdf(n=4, p=0.5, x=12) == 1.0
    assert ch4.binom_cdf(n=4, p=0.5, x=math.inf) == 1.0
    assert ch4.binom_cdf(n=4, p=0.5, x=-math.inf) == 0.0

@pytest.mark.parametrize("n,p", [(0, 0.4), (10, 0.3), (50, 0.3), (1000, 0.5), (1000, 0.01), (7, 0.9)])
def test_binom_cdf_vs_scipy_and_properties(n, p):
    '§5.3: khớp scipy (rtol 1e-9, cả x không nguyên); đơn điệu, trong [0, 1];'
    xs = np.concatenate([np.arange(-1, n + 2), np.linspace(-2, n + 2, 37)])
    mine = np.array([ch4.binom_cdf(n=n, p=p, x=float(x)) for x in xs])
    ref = stats.binom.cdf(xs, n, p)
    m = ref > 1e-300
    np.testing.assert_allclose(mine[m], ref[m], rtol=1e-9, atol=0)
    order = np.argsort(xs, kind="stable")
    assert np.all(np.diff(mine[order]) >= -1e-15) and mine.min() >= 0 and mine.max() <= 1
    for k in range(0, n + 1, max(1, n // 10)):
        diff = ch4.binom_cdf(n=n, p=p, x=k) - ch4.binom_cdf(n=n, p=p, x=k - 1)
        assert abs(diff - ch4.binom_pmf(n=n, p=p, k=k)) < 1e-12

def test_hypergeom_hand():
    '§5.4, tính tay: H(3, 4, 10) tại 1 = C(4,1)·C(6,2)/C(10,3) = 60/120.'
    assert math.isclose(ch4.hypergeom_pmf(n=3, M=4, N=10, k=1), 0.5, rel_tol=1e-12)
    v = ch4.hypergeom_pmf(n=4, M=7, N=10, k=3) + ch4.hypergeom_pmf(n=4, M=7, N=10, k=4)
    assert math.isclose(v, 2 / 3, rel_tol=1e-12)

@pytest.mark.parametrize("n,M,N", [(3, 4, 10), (5, 2, 10), (4, 7, 10), (3, 20, 20), (0, 5, 10), (10, 0, 10), (5, 7, 20), (8, 15, 20), (30, 40, 100)])
def test_hypergeom_vs_scipy(n, M, N):
    '§5.4: ánh xạ tham số spec ``hypergeom_pmf(n, M, N, k)`` <-> scipy ``hypergeom.pmf(k, N, M, n)``;'
    ks = np.arange(max(0, n + M - N) - 1, min(n, M) + 2)
    mine = np.array([ch4.hypergeom_pmf(n=n, M=M, N=N, k=int(k)) for k in ks])
    ref = stats.hypergeom.pmf(ks, N, M, n)
    np.testing.assert_allclose(mine, ref, rtol=1e-12, atol=0)
    assert np.all(np.isfinite(mine)) and np.all((mine >= 0) & (mine <= 1))
    assert abs(math.fsum(mine) - 1) < 1e-12

def test_hypergeom_edges():
    '§5.4: biên miền giá trị; k không nguyên hoặc ngoài [k_min, k_max] -> 0.'
    assert ch4.hypergeom_pmf(n=0, M=0, N=1, k=0) == 1.0
    assert ch4.hypergeom_pmf(n=0, M=3, N=10, k=0) == 1.0
    assert ch4.hypergeom_pmf(n=5, M=0, N=10, k=0) == 1.0
    assert ch4.hypergeom_pmf(n=5, M=10, N=10, k=5) == 1.0
    assert ch4.hypergeom_pmf(n=3, M=4, N=10, k=4) == 0.0     # > min(n, M)
    assert ch4.hypergeom_pmf(n=8, M=7, N=10, k=4) == 0.0     # < n + M − N = 5
    assert ch4.hypergeom_pmf(n=5, M=6, N=20, k=1.5) == 0.0   # k không nguyên

@pytest.mark.parametrize("n,M,N", [(3, 11, 10), (11, 4, 10), (2, 2, 0), (3, -1, 10), (-1, 4, 10)])
def test_hypergeom_out_of_domain(n, M, N):
    '§5.4: N ≥ 1, 0 ≤ M ≤ N, 0 ≤ n ≤ N; vi phạm -> ValueError.'
    with pytest.raises(ValueError):
        ch4.hypergeom_pmf(n=n, M=M, N=N, k=0)

@pytest.mark.parametrize("n,M,N", [(2.0, 2, 10), (2, 2.0, 10), (2, 2, 10.0), (True, 2, 10)])
def test_hypergeom_wrong_type(n, M, N):
    '§5.4, §2.1: n, M, N phải là số nguyên (không float, không bool) -> TypeError.'
    with pytest.raises(TypeError):
        ch4.hypergeom_pmf(n=n, M=M, N=N, k=1)

def test_poisson_hand():
    '§5.5–§5.6, tính tay: e⁻², 2e⁻², F(1) = 3e⁻². VD9a: λ = 30, P(28 ≤ X ≤ 32), oracle là'
    assert math.isclose(ch4.poisson_pmf(lam=2, k=0), math.exp(-2), rel_tol=1e-13)
    assert math.isclose(ch4.poisson_pmf(lam=2, k=2), 2 * math.exp(-2), rel_tol=1e-13)
    assert math.isclose(ch4.poisson_cdf(lam=2, x=1), 3 * math.exp(-2), rel_tol=1e-13)
    direct = math.fsum(math.exp(-30) * 30**k / math.factorial(k) for k in range(28, 33))
    mine = ch4.poisson_cdf(lam=30, x=32) - ch4.poisson_cdf(lam=30, x=27)
    assert math.isclose(mine, direct, rel_tol=1e-10)

@pytest.mark.parametrize("lam", [0.5, 3.0, 4.0, 30.0, 200.0, 1000.0])
def test_poisson_pmf_vs_scipy(lam):
    '§5.5: λ = 200 (spec) và λ = 1000.'
    ks = np.arange(0, int(lam + 12 * math.sqrt(lam) + 20))
    mine = np.array([ch4.poisson_pmf(lam=lam, k=int(k)) for k in ks])
    ref = stats.poisson.pmf(ks, lam)
    m = ref > 1e-300
    np.testing.assert_allclose(mine[m], ref[m], rtol=1e-9, atol=0)
    assert np.all(np.isfinite(mine)) and np.all((mine >= 0) & (mine <= 1))
    assert abs(math.fsum(mine) - 1) < 1e-10

@pytest.mark.parametrize("lam,x", [(0.0, -1), (0.0, 0), (2.5, 0), (2.5, 2.8), (3.0, 5), (10.0, 10), (200.0, 190), (200.0, 220), (3.5, 2.7)])
def test_poisson_cdf_vs_scipy(lam, x):
    '§5.6: khớp scipy (rtol 1e-9), gồm x không nguyên và λ = 0.'
    assert math.isclose(ch4.poisson_cdf(lam=lam, x=x), stats.poisson.cdf(x, lam), rel_tol=1e-9, abs_tol=0)

def test_poisson_lambda_zero():
    '§5.5–§5.7: λ = 0 là phân phối tập trung tại 0.'
    assert ch4.poisson_pmf(lam=0, k=0) == 1.0 and ch4.poisson_pmf(lam=0, k=3) == 0.0
    assert ch4.poisson_cdf(lam=0, x=0) == 1.0 and ch4.poisson_cdf(lam=0, x=5.5) == 1.0
    assert tuple(ch4.poisson_mode(0)) == (0,)

def test_poisson_cdf_properties():
    '§5.6: x < 0 -> 0; dùng ⌊x⌋; đơn điệu; trong [0, 1]; F(k) − F(k−1) = pmf(k).'
    assert ch4.poisson_cdf(lam=3, x=-0.1) == 0.0
    assert ch4.poisson_cdf(lam=3, x=2.9) == ch4.poisson_cdf(lam=3, x=2)
    vals = [ch4.poisson_cdf(lam=3, x=x) for x in range(30)]
    assert all(b >= a - 1e-15 for a, b in zip(vals, vals[1:])) and 0 <= vals[0] and vals[-1] <= 1
    for k in range(1, 15):
        diff = ch4.poisson_cdf(lam=3, x=k) - ch4.poisson_cdf(lam=3, x=k - 1)
        assert abs(diff - ch4.poisson_pmf(lam=3, k=k)) < 1e-15

@pytest.mark.parametrize("lam", [-1.0, math.inf, -math.inf, math.nan])
def test_poisson_invalid_lambda(lam):
    '§5.5–§5.7: λ phải hữu hạn và ≥ 0 -> ValueError ở cả pmf, cdf, mode.'
    for call in (lambda: ch4.poisson_pmf(lam=lam, k=1), lambda: ch4.poisson_cdf(lam=lam, x=1),
                 lambda: ch4.poisson_mode(lam)):
        with pytest.raises(ValueError):
            call()

@pytest.mark.parametrize("lam,expected", [(3, (2, 3)), (4.0, (3, 4)), (200.0, (199, 200)), (1, (0, 1)), (2.5, (2,)), (0.5, (0,)), (7.2, (7,))])
def test_poisson_mode(lam, expected):
    '§5.7: kiểu tuple; λ nguyên dương -> (λ−1, λ); không nguyên -> (⌊λ⌋,). Oracle thư viện:'
    got = ch4.poisson_mode(lam)
    assert isinstance(got, tuple)
    assert tuple(int(v) for v in got) == expected
    ks = np.arange(0, int(lam + 10 * math.sqrt(lam) + 11))
    assert tuple(int(v) for v in got) == tie_set(stats.poisson.pmf(ks, lam), ks)

# §6 — Phân phối liên tục
def test_normal_hand():
    '§6.1–§6.2, tính tay: φ(0) = 1/√(2π); đỉnh 1/(σ√(2π)); F(μ) = 0,5; Φ(1,96).'
    v = ch4.normal_pdf(0.0, mu=0.0, sigma=1.0)
    assert_real_scalar(v)
    assert math.isclose(v, 1 / math.sqrt(2 * math.pi), rel_tol=1e-14)
    assert math.isclose(ch4.normal_pdf(1.0, mu=1.0, sigma=2.0), 0.19947114020071635, rel_tol=1e-14)
    assert math.isclose(ch4.normal_pdf(2.0, mu=2.0, sigma=3.0), 1 / (3 * math.sqrt(2 * math.pi)), rel_tol=1e-14)
    assert ch4.normal_cdf(3.0, mu=3.0, sigma=2.0) == 0.5
    assert_real_scalar(ch4.normal_cdf(1.96, mu=0.0, sigma=1.0))
    assert math.isclose(ch4.normal_cdf(1.96, mu=0.0, sigma=1.0), 0.9750021048517795, rel_tol=1e-12)

def test_normal_vs_scipy():
    '§6.1–§6.2: khớp scipy trên z ∈ [−8, 8] (rtol 1e-12). atol 1e-15 chỉ cho cdf, vì ở z = −8,'
    x = np.linspace(-15, 17, 321)  # mu = 1, sigma = 2
    np.testing.assert_allclose(ch4.normal_pdf(x, mu=1.0, sigma=2.0), stats.norm.pdf(x, 1, 2), rtol=1e-12, atol=0)
    np.testing.assert_allclose(ch4.normal_cdf(x, mu=1.0, sigma=2.0), stats.norm.cdf(x, 1, 2), rtol=1e-12, atol=1e-15)

def test_normal_properties():
    '§13.2: pdf đối xứng quanh μ và ≥ 0; F(μ+t) + F(μ−t) = 1; F đơn điệu; ∫pdf ≈ F(b) − F(a).'
    mu, sigma = 1.0, 2.0
    t = np.linspace(0, 10, 41)
    np.testing.assert_allclose(ch4.normal_pdf(mu - t, mu, sigma), ch4.normal_pdf(mu + t, mu, sigma), rtol=1e-15)
    np.testing.assert_allclose(ch4.normal_cdf(mu - t, mu, sigma) + ch4.normal_cdf(mu + t, mu, sigma), 1.0, rtol=0, atol=1e-15)
    grid = np.linspace(-9, 11, 2001)
    f = np.asarray(ch4.normal_pdf(grid, mu, sigma))
    F = np.asarray(ch4.normal_cdf(grid, mu, sigma))
    assert np.all(f >= 0) and np.all(np.diff(F) >= 0)
    assert math.isclose(_trapz(f, grid), F[-1] - F[0], rel_tol=1e-5)

def test_normal_infinity_and_shapes():
    '§6.1–§6.2 "xử lý vô cực", "hỗ trợ scalar và mảng": F(±∞) = 1/0; f(±∞) = 0; mảng vào'
    assert ch4.normal_cdf(math.inf, 0.0, 1.0) == 1.0 and ch4.normal_cdf(-math.inf, 0.0, 1.0) == 0.0
    assert ch4.normal_pdf(math.inf, 0.0, 1.0) == 0.0 and ch4.normal_pdf(-math.inf, 0.0, 1.0) == 0.0
    for shape in [(3,), (2, 3)]:
        x = np.zeros(shape)
        assert np.shape(ch4.normal_pdf(x, 0.0, 1.0)) == shape
        assert np.shape(ch4.normal_cdf(x, 0.0, 1.0)) == shape
    assert np.shape(ch4.normal_cdf([0.0, 1.0], 0.0, 1.0)) == (2,)

@pytest.mark.parametrize("mu,sigma", [(0.0, 0.0), (0.0, -1.0), (0.0, math.nan), (math.inf, 1.0), (math.nan, 1.0)])
def test_normal_invalid(mu, sigma):
    '§6.1: μ hữu hạn, σ > 0; vi phạm -> ValueError ở cả pdf và cdf.'
    with pytest.raises(ValueError):
        ch4.normal_pdf(0.0, mu, sigma)
    with pytest.raises(ValueError):
        ch4.normal_cdf(0.0, mu, sigma)

def test_uniform_hand():
    '§6.3, tính tay trên [1, 3]: f = 0,5 trên [a, b] (gồm hai đầu mút), 0 ngoài;'
    a, b = 1.0, 3.0
    assert_real_scalar(ch4.uniform_pdf(1.5, a=a, b=b))
    assert ch4.uniform_pdf(1.5, a=a, b=b) == 0.5
    assert ch4.uniform_pdf(a, a=a, b=b) == 0.5 and ch4.uniform_pdf(b, a=a, b=b) == 0.5
    assert ch4.uniform_pdf(0.999, a=a, b=b) == 0.0 and ch4.uniform_pdf(3.001, a=a, b=b) == 0.0
    assert ch4.uniform_cdf(2.0, a=a, b=b) == 0.5
    assert ch4.uniform_cdf(0.0, a=a, b=b) == 0.0 and ch4.uniform_cdf(a, a=a, b=b) == 0.0
    assert ch4.uniform_cdf(b, a=a, b=b) == 1.0 and ch4.uniform_cdf(10.0, a=a, b=b) == 1.0

@pytest.mark.parametrize("a,b", [(0.0, 1.0), (-2.0, 5.0), (1.0, 3.0), (1.5, 1.5001)])
def test_uniform_vs_scipy(a, b):
    '§6.3: khớp ``scipy.stats.uniform(loc=a, scale=b−a)`` (rtol 1e-12), gồm khoảng rất hẹp;'
    x = np.concatenate([[a - 1, a, (a + b) / 2, b, b + 1], np.linspace(a - 1, b + 1, 41)])
    np.testing.assert_allclose([ch4.uniform_pdf(float(t), a=a, b=b) for t in x], stats.uniform.pdf(x, loc=a, scale=b - a), rtol=1e-12, atol=0)
    np.testing.assert_allclose([ch4.uniform_cdf(float(t), a=a, b=b) for t in x], stats.uniform.cdf(x, loc=a, scale=b - a), rtol=1e-12, atol=0)

@pytest.mark.parametrize("a,b", [(1.0, 1.0), (3.0, 1.0), (math.nan, 2.0), (0.0, math.inf)])
def test_uniform_invalid(a, b):
    '§6.3: cần a < b hữu hạn -> ValueError ở cả pdf và cdf.'
    with pytest.raises(ValueError):
        ch4.uniform_pdf(0.0, a=a, b=b)
    with pytest.raises(ValueError):
        ch4.uniform_cdf(0.0, a=a, b=b)

def test_expon_hand():
    '§6.4, tính tay: f(0) = λ (miền x ≥ 0 gồm 0); x < 0 -> 0; F(1) với λ = 1 là 1 − 1/e; F(0) = 0.'
    assert_real_scalar(ch4.expon_pdf(0.0, lam=2.0))
    assert ch4.expon_pdf(0.0, lam=2.0) == 2.0
    assert ch4.expon_pdf(-1.0, lam=2.0) == 0.0 and ch4.expon_cdf(-1.0, lam=2.0) == 0.0
    assert ch4.expon_cdf(0.0, lam=2.0) == 0.0
    assert math.isclose(ch4.expon_cdf(1.0, lam=1.0), 1 - 1 / math.e, rel_tol=1e-14)

def test_expon_vd12_warranty():
    'VD12: tuổi thọ trung bình 4 năm -> λ = 1/4 (tham số tốc độ, §2.5).'
    p_fail = ch4.expon_cdf(1.0, lam=0.25)
    assert math.isclose(180 - 300 * p_fail, 113.64023492142147, rel_tol=1e-12)
    assert math.isclose(ch4.expon_cdf(-4 * math.log(0.8), lam=0.25), 0.2, rel_tol=1e-12)

@pytest.mark.parametrize("lam", [0.1, 0.5, 2.0, 10.0])
def test_expon_vs_scipy(lam):
    '§6.4: khớp ``scipy.stats.expon(scale=1/λ)`` (rtol 1e-12, không atol).'
    x = np.concatenate([[-1.0, 0.0, 0.1, 1.0, 5.0, 20.0], np.linspace(0, 30 / lam, 101)])
    ref = stats.expon(scale=1 / lam)
    np.testing.assert_allclose([ch4.expon_pdf(float(t), lam=lam) for t in x], ref.pdf(x), rtol=1e-12, atol=0)  # pyright: ignore[reportAttributeAccessIssue]
    np.testing.assert_allclose([ch4.expon_cdf(float(t), lam=lam) for t in x], ref.cdf(x), rtol=1e-12, atol=0)

def test_expon_mean_by_integration():
    '§6.4 "kiểm tra kỳ vọng": E[X] = ∫ x·f(x) dx = 1/λ (tích phân hình thang, λ = 0,5).'
    lam = 0.5
    grid = np.linspace(0, 80, 200_001)
    assert math.isclose(_trapz(grid * np.array([ch4.expon_pdf(float(t), lam=lam) for t in grid]), grid), 1 / lam, rel_tol=1e-6)

@pytest.mark.parametrize("lam", [0.0, -1.0, math.nan, math.inf])
def test_expon_invalid(lam):
    '§6.4: λ > 0 hữu hạn -> ValueError ở cả pdf và cdf.'
    with pytest.raises(ValueError):
        ch4.expon_pdf(1.0, lam=lam)
    with pytest.raises(ValueError):
        ch4.expon_cdf(1.0, lam=lam)

def test_tail_accuracy():
    'Spec ghi công thức ½[1+erf] và 1 − e^(−λx); ở đuôi hai dạng này mất hết chữ số:'
    for z in (-10.0, -20.0, -30.0):
        assert math.isclose(ch4.normal_cdf(z, 0.0, 1.0), stats.norm.cdf(z), rel_tol=1e-10)
    assert math.isclose(ch4.expon_cdf(1e-20, lam=1.0), 1e-20, rel_tol=1e-12)

# §7 — Sinh mẫu
@pytest.mark.parametrize(
    "call,shape",
    [
        (lambda r: ch4.sample_uniform(a=0.0, b=1.0, size=5, rng=r), (5,)),
        (lambda r: ch4.sample_uniform(a=0.0, b=1.0, size=(2, 3), rng=r), (2, 3)),
        (lambda r: ch4.sample_uniform(a=0.0, b=1.0, size=0, rng=r), (0,)),
        (lambda r: ch4.sample_exponential(lam=1.0, size=4, rng=r), (4,)),
        (lambda r: ch4.sample_exponential(lam=1.0, size=0, rng=r), (0,)),
        (lambda r: ch4.sample_normal(mu=0.0, sigma=1.0, size=0, rng=r), (0,)),
        (lambda r: ch4.sample_normal(mu=0.0, sigma=1.0, size=1, rng=r), (1,)),
        (lambda r: ch4.sample_normal(mu=0.0, sigma=1.0, size=7, rng=r), (7,)),       # số lẻ
        (lambda r: ch4.sample_normal(mu=0.0, sigma=1.0, size=(2, 3), rng=r), (2, 3)),
        (lambda r: ch4.sample_normal(mu=0.0, sigma=1.0, size=(2, 3, 4), rng=r), (2, 3, 4)),
        (lambda r: ch4.sample_mvn(mu=np.zeros(3), cov=np.eye(3), size=5, rng=r), (5, 3)),
    ],
)
def test_sampler_shapes(call, shape):
    '§7.1–§7.4: shape theo ``size`` (số nguyên hoặc tuple, kể cả 0 và số lẻ với Box–Muller).'
    assert np.shape(call(rng_of(0))) == shape

@pytest.mark.parametrize(
    "call",
    [
        lambda r: ch4.sample_uniform(a=-1.0, b=2.0, size=50, rng=r),
        lambda r: ch4.sample_exponential(lam=3.0, size=50, rng=r),
        lambda r: ch4.sample_normal(mu=1.0, sigma=2.0, size=51, rng=r),
        lambda r: ch4.sample_mvn(mu=np.array([1.0, 2.0]), cov=np.array([[2.0, 0.5], [0.5, 1.0]]), size=20, rng=r),
    ],
    ids=["uniform", "exponential", "normal", "mvn"],
)
def test_sampler_reproducible_and_requires_generator(call):
    '§2.4: cùng seed -> cùng mẫu; ``rng`` không phải Generator (số, None, RandomState) -> TypeError.'
    np.testing.assert_array_equal(call(rng_of(3)), call(rng_of(3)))
    for bad in (0, 123, None, np.random.RandomState(0)):
        with pytest.raises(TypeError):
            call(bad)

def test_sampler_invalid_parameters():
    '§7.1–§7.3: a ≥ b, λ ≤ 0, σ ≤ 0 -> ValueError.'
    r = rng_of(0)
    with pytest.raises(ValueError):
        ch4.sample_uniform(a=1.0, b=1.0, size=5, rng=r)
    with pytest.raises(ValueError):
        ch4.sample_exponential(lam=0.0, size=5, rng=r)
    with pytest.raises(ValueError):
        ch4.sample_normal(mu=0.0, sigma=0.0, size=5, rng=r)
    with pytest.raises(ValueError):
        ch4.sample_normal(mu=0.0, sigma=-1.0, size=5, rng=r)

@pytest.mark.parametrize(
    "sampler",
    [
        lambda size: ch4.sample_uniform(a=0.0, b=1.0, size=size, rng=rng_of(0)),
        lambda size: ch4.sample_exponential(lam=1.0, size=size, rng=rng_of(0)),
        lambda size: ch4.sample_normal(mu=0.0, sigma=1.0, size=size, rng=rng_of(0)),
    ],
    ids=["uniform", "exponential", "normal"],
)
def test_sampler_invalid_size(sampler):
    '§7.1 "size hợp lệ", §2.1: size âm -> ValueError; size float hoặc bool -> TypeError.'
    with pytest.raises(ValueError):
        sampler(-1)
    for bad in (1.5, True):
        with pytest.raises(TypeError):
            sampler(bad)

def test_uniform_sampler_range_and_moments():
    '§7.1: mẫu nằm trong [a, b]; trung bình (a+b)/2 và phương sai (b−a)²/12 trong 5·SE'
    a, b, n = -1.0, 2.0, 200_000
    x = np.asarray(ch4.sample_uniform(a=a, b=b, size=n, rng=rng_of(10)))
    assert x.min() >= a and x.max() <= b
    var, mu4 = (b - a) ** 2 / 12, (b - a) ** 4 / 80
    assert abs(x.mean() - (a + b) / 2) <= 5 * math.sqrt(var / n)
    assert abs(x.var() - var) <= 5 * math.sqrt((mu4 - var**2) / n)

def test_exponential_sampler_moments_and_tail():
    '§7.2: X ≥ 0, hữu hạn; E = 1/λ, Var = 1/λ² (μ₄ = 9/λ⁴); P(X > t) = e^(−λt); tất cả trong 5·SE.'
    lam, n = 2.0, 200_000
    x = np.asarray(ch4.sample_exponential(lam=lam, size=n, rng=rng_of(11)))
    assert np.all(np.isfinite(x)) and x.min() >= 0
    var, mu4 = 1 / lam**2, 9 / lam**4
    assert abs(x.mean() - 1 / lam) <= 5 * math.sqrt(var / n)
    assert abs(x.var() - var) <= 5 * math.sqrt((mu4 - var**2) / n)
    p = math.exp(-lam * 1.0)
    assert abs((x > 1.0).mean() - p) <= 5 * math.sqrt(p * (1 - p) / n)

def test_normal_sampler_moments():
    '§7.3: σ = 2 (để phân biệt σ với σ²), N lẻ; trung bình và phương sai trong 5·SE'
    mu, sigma, n = 1.0, 2.0, 200_001
    x = np.asarray(ch4.sample_normal(mu=mu, sigma=sigma, size=n, rng=rng_of(12)))
    assert x.shape == (n,)
    assert abs(x.mean() - mu) <= 5 * sigma / math.sqrt(n)
    assert abs(x.var() - sigma**2) <= 5 * sigma**2 * math.sqrt(2 / n)

def test_exponential_u_zero_gives_zero():
    '§7.2 "U = 0 là hợp lệ và cho X = 0".'
    x = ch4.sample_exponential(lam=2.0, size=6, rng=ZeroRNG(np.random.PCG64(0)))
    np.testing.assert_array_equal(x, np.zeros(6))

def test_normal_sampler_u1_zero_is_finite():
    '§7.3 "xử lý trường hợp U₁ = 0 để tránh ln 0".'
    x = ch4.sample_normal(mu=1.0, sigma=2.0, size=6, rng=FirstZeroRNG(np.random.PCG64(0)))
    assert np.shape(x) == (6,) and np.all(np.isfinite(x))

KS_TRIALS, KS_N = 200, 2000
KS_R_LO = int(stats.binom.ppf(0.0005, KS_TRIALS, 0.05))   # = 2
KS_R_HI = int(stats.binom.ppf(0.9995, KS_TRIALS, 0.05))   # = 21

def _ks_rejections(draw, ref_cdf, seed):
    r = rng_of(seed)  # MỘT generator cho cả 200 lần; tạo lại cùng seed trong vòng lặp sẽ cho 200 mẫu giống nhau
    return sum(stats.kstest(draw(r), ref_cdf).pvalue < 0.05 for _ in range(KS_TRIALS))

@pytest.mark.parametrize(
    "draw,ref",
    [
        (lambda r: ch4.sample_uniform(a=-1.0, b=3.0, size=KS_N, rng=r), stats.uniform(loc=-1, scale=4).cdf),
        (lambda r: ch4.sample_exponential(lam=0.25, size=KS_N, rng=r), stats.expon(scale=4).cdf),
        (lambda r: ch4.sample_normal(mu=1.0, sigma=2.0, size=KS_N, rng=r), stats.norm(loc=1, scale=2).cdf),
    ],
    ids=["uniform", "exponential", "normal"],
)
def test_samplers_ks(draw, ref):
    '§7.5: 200 kiểm định KS mức 5%, số lần bác bỏ R ∈ [2, 21]. Oracle là CDF của scipy'
    R = _ks_rejections(draw, ref, seed=99)
    assert KS_R_LO <= R <= KS_R_HI, f"R = {R} lần bác bỏ / {KS_TRIALS}"

def test_mvn_sample_and_reestimate():
    '§7.4 và đề ("sinh mẫu rồi ước lượng lại μ, Σ"): 10⁵ mẫu; ngưỡng 5·SE, với'
    n = 100_000
    X = np.asarray(ch4.sample_mvn(mu=MVN_MU, cov=MVN_COV, size=n, rng=rng_of(13)))
    assert X.shape == (n, 3)
    mu_hat, cov_hat = X.mean(axis=0), np.cov(X.T, ddof=0)
    assert np.all(np.abs(mu_hat - MVN_MU) <= 5 * np.sqrt(np.diag(MVN_COV) / n))
    d = np.diag(MVN_COV)
    assert np.all(np.abs(cov_hat - MVN_COV) <= 5 * np.sqrt((np.outer(d, d) + MVN_COV**2) / n))

@pytest.mark.parametrize(
    "mu,cov",
    [
        (np.zeros(2), np.array([[1.0, 2.0], [0.0, 1.0]])),      # không đối xứng (cholesky numpy chỉ đọc tam giác dưới)
        (np.zeros(2), np.array([[4.0, 100.0], [2.0, 3.0]])),    # không đối xứng, tam giác dưới vẫn xác định dương
        (np.zeros(2), np.array([[1.0, 2.0], [2.0, 1.0]])),      # trị riêng âm
        (np.zeros(2), np.array([[1.0, 1.0], [1.0, 1.0]])),      # suy biến
        (np.zeros((2, 1)), np.eye(2)),                          # mu sai shape
        (np.zeros(3), np.eye(2)),                               # cov không khớp d
        (np.zeros(2), np.ones((2, 3))),                         # cov không vuông
    ],
    ids=["asym", "asym-lower-PD", "indefinite", "singular", "mu-shape", "dim-mismatch", "non-square"],
)
def test_mvn_invalid(mu, cov):
    '§7.4, §8.1: cov đối xứng, xác định dương, shape (d, d); mu shape (d,) -> ValueError ở cả'
    with pytest.raises(ValueError):
        ch4.sample_mvn(mu=mu, cov=cov, size=5, rng=rng_of(0))
    with pytest.raises(ValueError):
        ch4.mvn_logpdf(np.zeros(2), mu=mu, cov=cov)

def test_mvn_single_sample_shape():
    """§7.4: phân biệt vector mẫu và batch, kể cả batch rỗng."""
    for size, expected in [(None, (3,)), (0, (0, 3)), (1, (1, 3)), (5, (5, 3))]:
        result = ch4.sample_mvn(mu=np.zeros(3), cov=np.eye(3), size=size, rng=rng_of(0))
        assert isinstance(result, np.ndarray)
        assert result.shape == expected
        assert result.dtype == np.float64
        assert np.all(np.isfinite(result))

# §8 — mvn_logpdf
def test_mvn_logpdf_hand():
    '§8.1, tính tay: d = 1 -> −½·log(2π); Σ = I₂ tại 0 -> −log(2π);'
    v = ch4.mvn_logpdf(np.array([0.0]), mu=np.array([0.0]), cov=np.array([[1.0]]))
    assert_real_scalar(v)
    assert math.isclose(v, -0.5 * math.log(2 * math.pi), rel_tol=1e-14)
    assert math.isclose(ch4.mvn_logpdf(np.zeros(2), mu=np.zeros(2), cov=np.eye(2)), -math.log(2 * math.pi), rel_tol=1e-14)
    v = ch4.mvn_logpdf(np.array([2.0, 0.0]), mu=np.zeros(2), cov=np.diag([4.0, 1.0]))
    assert math.isclose(v, -math.log(2 * math.pi) - 0.5 * math.log(4) - 0.5, rel_tol=1e-14)

@pytest.mark.parametrize(
    "mu,cov",
    [(MVN_MU, MVN_COV), (np.array([0.5, -1.0]), np.array([[1.5, 0.4], [0.4, 0.8]]))],
    ids=["d3", "d2"],
)
def test_mvn_logpdf_vs_scipy_point_and_batch(mu, cov):
    '§8.1: một điểm -> số thực; lô (m, d) -> (m,); lô (2, 4, d) -> (2, 4); khớp scipy rtol 1e-10.'
    d = mu.size
    ref = stats.multivariate_normal(mean=mu, cov=cov)  # pyright: ignore[reportArgumentType]
    x1 = rng_of(4).normal(size=d)
    v = ch4.mvn_logpdf(x1, mu=mu, cov=cov)
    assert_real_scalar(v)
    assert math.isclose(float(v), float(ref.logpdf(x1)), rel_tol=1e-10)
    for shape in [(5, d), (2, 4, d)]:
        xb = rng_of(5).normal(size=shape)
        out = ch4.mvn_logpdf(xb, mu=mu, cov=cov)
        assert np.shape(out) == shape[:-1]
        np.testing.assert_allclose(out, ref.logpdf(xb), rtol=1e-10, atol=0)

def test_mvn_logpdf_d1_matches_normal_pdf():
    '§8.1, đối chiếu chéo trong chương: với d = 1, log f = log normal_pdf (σ = √Σ).'
    v = ch4.mvn_logpdf(np.array([1.3]), mu=np.array([0.2]), cov=np.array([[4.0]]))
    assert math.isclose(float(v), math.log(ch4.normal_pdf(1.3, 0.2, 2.0)), rel_tol=1e-12)

@pytest.mark.parametrize("x", [np.zeros(3), np.zeros((4, 3))])
def test_mvn_logpdf_dimension_mismatch(x):
    '§8.1: chiều cuối của x phải bằng d -> ValueError.'
    with pytest.raises(ValueError):
        ch4.mvn_logpdf(x, mu=np.zeros(2), cov=np.eye(2))

# §9 — DiscreteRV
def test_discrete_vd5():
    '§9, VD5 tính tay: E = 13,25; E[X²] = 311,25; D = 135,6875; mốt = trung vị = 20;'
    X = ch4.DiscreteRV(VD5_X, VD5_P)
    assert math.isclose(X.mean(), 13.25, rel_tol=1e-14)
    assert math.isclose(X.var(), 135.6875, rel_tol=1e-13)
    assert math.isclose(X.std(), math.sqrt(135.6875), rel_tol=1e-13)
    assert as_sorted_list(X.mode()) == [20.0]
    assert as_scalar(X.median()) == 20.0
    assert math.isclose(1 - as_scalar(X.cdf(10)), 0.55, rel_tol=1e-12)
    assert math.isclose(X.cv(), math.sqrt(135.6875) / 13.25, rel_tol=1e-13)

def test_discrete_hand_small():
    '§9.1–§9.3, §9.7–§9.8 tính tay (thay cho kiểu "tính lại bằng chính công thức của mã"):'
    X = ch4.DiscreteRV([-2, 0, 1, 3], [0.1, 0.2, 0.3, 0.4])
    assert math.isclose(X.mean(), 1.3, rel_tol=1e-13)
    assert math.isclose(X.var(), 2.61, rel_tol=1e-13)
    assert math.isclose(X.std(), math.sqrt(2.61), rel_tol=1e-13)
    Y = ch4.DiscreteRV([1, 2, 3], [0.2, 0.5, 0.3])
    assert math.isclose(Y.cv(), 1 / 3, rel_tol=1e-12)
    assert as_scalar(Y.cdf(0)) == 0.0
    assert math.isclose(as_scalar(Y.cdf(1)), 0.2, rel_tol=1e-12)
    assert math.isclose(as_scalar(Y.cdf(2.5)), 0.7, rel_tol=1e-12)
    assert math.isclose(as_scalar(Y.cdf(3)), 1.0, rel_tol=1e-12)

def test_discrete_vs_scipy():
    '§9.8: đối chiếu ``scipy.stats.rv_discrete`` cho mean, var, std, cdf và ppf. Chỉ so ppf ở'
    X = ch4.DiscreteRV(VD5_X, VD5_P)
    ref = stats.rv_discrete(values=(VD5_X, VD5_P))
    assert math.isclose(X.mean(), float(ref.mean()), rel_tol=1e-12)  # pyright: ignore[reportArgumentType]
    assert math.isclose(X.var(), float(ref.var()), rel_tol=1e-12)  # pyright: ignore[reportArgumentType]
    assert math.isclose(X.std(), float(ref.std()), rel_tol=1e-12)  # pyright: ignore[reportArgumentType]
    for x in (-20, -15, -12, 0, 5, 20, 29.9, 30, 100):
        assert math.isclose(as_scalar(X.cdf(x)), float(ref.cdf(x)), rel_tol=1e-12, abs_tol=1e-15)
    for a in (0.03, 0.07, 0.15, 0.3, 0.5, 0.7, 0.95, 1.0):
        assert as_scalar(X.quantiles(a)) == float(ref.ppf(a))

def test_quantile_definition_inf():
    '§9.5–§9.6: Q(α) = inf{x : F(x) ≥ α} là MỘT giá trị; Med = Q(0,5); Q(1) = giá trị lớn nhất.'
    X = ch4.DiscreteRV([1.0, 2.0], [0.5, 0.5])
    assert as_scalar(X.quantiles(0.5)) == 1.0 and as_scalar(X.median()) == 1.0
    V = ch4.DiscreteRV(VD5_X, VD5_P)
    assert as_scalar(V.quantiles(0.03)) == -15.0
    assert as_scalar(V.quantiles(0.5)) == 20.0
    assert as_scalar(V.quantiles(0.95)) == 30.0
    assert as_scalar(V.quantiles(1.0)) == 30.0
    W = ch4.DiscreteRV([1, 2, 3, 4], [0.1, 0.2, 0.3, 0.4])  # ví dụ của nhóm
    assert [as_scalar(W.quantiles(a)) for a in (0.1, 0.3, 0.5, 1.0)] == [1.0, 2.0, 3.0, 4.0]
    assert as_scalar(W.median()) == as_scalar(W.quantiles(0.5))

@pytest.mark.parametrize("alpha", [-0.1, 1.1, math.nan])
def test_quantile_alpha_out_of_range(alpha):
    '§9.5: α ngoài [0, 1] hoặc NaN -> ValueError.'
    with pytest.raises(ValueError):
        ch4.DiscreteRV(VD5_X, VD5_P).quantiles(alpha)

def test_discrete_multiple_modes_and_unsorted_input():
    '§9.4, §9.5, §9.7 với đầu vào chưa sắp xếp: mọi mốt được trả về; cdf và quantiles vẫn đúng.'
    X = ch4.DiscreteRV([3.0, 1.0, 2.0], [0.4, 0.4, 0.2])
    assert as_sorted_list(X.mode()) == [1.0, 3.0]
    assert math.isclose(as_scalar(X.cdf(1.5)), 0.4, rel_tol=1e-12)
    assert math.isclose(as_scalar(X.cdf(2.0)), 0.6, rel_tol=1e-12)
    assert as_scalar(X.quantiles(0.5)) == 2.0
    assert as_scalar(X.cdf(0.0)) == 0.0 and as_scalar(X.cdf(3.0)) == 1.0

def test_discrete_variance_large_values():
    '§1 "hạn chế sai số khi tính với giá trị lớn": X ∈ {10⁸, 10⁸+1}: E[X²] − (E[X])² trong float'
    X = ch4.DiscreteRV([1e8, 1e8 + 1], [0.5, 0.5])
    assert math.isclose(X.var(), 0.25, rel_tol=1e-9)

def test_discrete_sum_tolerance_accepted():
    '§9 "tổng xác suất bằng 1 trong sai số cho phép": [0,7; 0,1; 0,1; 0,1] cộng float ra'
    X = ch4.DiscreteRV([0.0, 1.0, 2.0, 3.0], [0.7, 0.1, 0.1, 0.1])
    assert math.isclose(X.mean(), 0.6, rel_tol=1e-12)

@pytest.mark.parametrize(
    "values,probs",
    [
        ([1.0, 2.0], [0.5, 0.3, 0.2]),   # độ dài khác nhau
        ([1.0, 2.0], [1.0]),
        ([1.0, 1.0], [0.5, 0.5]),        # giá trị trùng
        ([1.0, 2.0], [1.2, -0.2]),       # xác suất âm
        ([1.0, 2.0], [0.5, 0.4]),        # tổng 0,9: không âm thầm chuẩn hóa
        ([], []),                        # rỗng
        ([1.0, 2.0], [np.nan, 0.5]),     # NaN
        ([1.0, np.inf], [0.5, 0.5]),     # giá trị vô hạn
    ],
)
def test_discrete_invalid(values, probs):
    '§9: bảng phân phối không hợp lệ -> ValueError.'
    with pytest.raises(ValueError):
        ch4.DiscreteRV(values, probs)

def test_risk_comparison_same_mean():
    'Đề: so rủi ro hai phương án cùng kỳ vọng. X ∈ {0, 10} (mỗi 0,5), Y ∈ {4, 5, 6}'
    X = ch4.DiscreteRV([0.0, 10.0], [0.5, 0.5])
    Y = ch4.DiscreteRV([4.0, 5.0, 6.0], [0.25, 0.5, 0.25])
    assert math.isclose(X.mean(), Y.mean(), rel_tol=1e-14)
    assert math.isclose(X.std(), 5.0, rel_tol=1e-14) and math.isclose(Y.std(), math.sqrt(0.5), rel_tol=1e-14)
    assert Y.std() < X.std() and Y.cv() < X.cv()

def test_quantile_float_tie():
    'Phân vị khi F(x) bằng α "trên giấy" nhưng tổng float lệch:'
    X = ch4.DiscreteRV([1.0, 2.0, 3.0, 4.0], [0.09, 0.36, 0.05, 0.5])
    assert as_scalar(X.quantiles(0.5)) == 3.0
    V = ch4.DiscreteRV(VD5_X, VD5_P)
    assert as_scalar(V.quantiles(0.05)) == -15.0
    assert as_scalar(V.quantiles(0.9)) == 20.0

def test_quantile_alpha_zero():
    '§9.5 cho 0 ≤ α ≤ 1, nhưng Q(0) = inf{x : F(x) ≥ 0} = −∞.'
    assert as_scalar(ch4.DiscreteRV(VD5_X, VD5_P).quantiles(0.0)) == -math.inf

def test_cv_zero_mean():
    """§9.8: E[X]=0, trả inf nếu σ>0 và nan nếu σ=0."""
    assert ch4.DiscreteRV([-1.0, 1.0], [0.5, 0.5]).cv() == math.inf
    assert math.isnan(ch4.DiscreteRV([0.0], [1.0]).cv())

# §10 — JointDiscrete
def test_joint_vd16():
    '§10.1–§10.7, VD16 tính tay trong slide: phân phối biên X (0,1; 0,2; 0,4; 0,3) và'
    J = ch4.JointDiscrete(VD16_X, VD16_Y, VD16_P)
    mx, my = J.marginals()
    np.testing.assert_allclose(marginal_probs(mx, VD16_X), [0.1, 0.2, 0.4, 0.3], rtol=0, atol=1e-15)
    np.testing.assert_allclose(marginal_probs(my, VD16_Y), [0.2, 0.6, 0.2], rtol=0, atol=1e-15)
    assert math.isclose(J.E_XY(), 64.0, rel_tol=1e-13)
    assert math.isclose(J.cov(), -8.0, rel_tol=1e-12)
    assert math.isclose(J.corr(), -8 / math.sqrt(89 * 1.6), rel_tol=1e-12)
    for s in (0.0, 0.3, 0.5, 1.0):
        assert math.isclose(J.portfolio_variance(s), 106.6 * s**2 - 19.2 * s + 1.6, rel_tol=1e-12)
    assert math.isclose(J.min_variance_share(), 48 / 533, rel_tol=1e-12)

def test_joint_marginals_sum_and_order():
    '§10.1: mỗi phân phối biên tổng bằng 1 và đi theo đúng thứ tự ``x_values``/``y_values``'
    J = ch4.JointDiscrete([2.0, 0.0, 1.0], [5.0, 4.0], [[0.1, 0.2], [0.3, 0.0], [0.1, 0.3]])
    mx, my = J.marginals()
    np.testing.assert_allclose(marginal_probs(mx, [2.0, 0.0, 1.0]), [0.3, 0.3, 0.4], rtol=0, atol=1e-15)
    np.testing.assert_allclose(marginal_probs(my, [5.0, 4.0]), [0.5, 0.5], rtol=0, atol=1e-15)

def test_joint_cov_vs_numpy_weighted():
    '§10.3, oracle thư viện: hiệp phương sai CỦA PHÂN PHỐI = np.cov có trọng số, ddof = 0'
    J = ch4.JointDiscrete(VD16_X, VD16_Y, VD16_P)
    xs, ys = np.meshgrid(VD16_X, VD16_Y, indexing="ij")
    ref = np.cov(xs.ravel(), ys.ravel(), aweights=VD16_P.ravel(), ddof=0)[0, 1]
    assert math.isclose(J.cov(), ref, rel_tol=1e-12)
    assert math.isclose(J.cov(), J.E_XY() - 9.0 * 8.0, rel_tol=1e-12)

def test_joint_conditional_expectation():
    '§10.5, tính tay. VD16: E[Y|X] = 10; 9; 7,5; 22/3 và E[E[Y|X]] = E[Y] = 8.'
    J = ch4.JointDiscrete(VD16_X, VD16_Y, VD16_P)
    for x, e in zip(VD16_X, [10.0, 9.0, 7.5, 22 / 3]):
        assert math.isclose(J.cond_expectation(x), e, rel_tol=1e-12)
    px = VD16_P.sum(axis=1)
    assert math.isclose(sum(p * J.cond_expectation(x) for p, x in zip(px, VD16_X)), 8.0, rel_tol=1e-12)
    K = ch4.JointDiscrete([0, 1, 2], [0, 1], [[0.1, 0.2], [0.3, 0.1], [0.0, 0.3]])
    for x, e in [(0, 2 / 3), (1, 1 / 4), (2, 1.0)]:
        assert math.isclose(K.cond_expectation(x), e, rel_tol=1e-12)

def test_joint_portfolio_variance_hand():
    '§10.6, tính tay (ví dụ của nhóm): X ∈ {−1, 1}, Y ∈ {−2, 2}, P = [[0,4; 0,1]; [0,1; 0,4]]:'
    J = ch4.JointDiscrete([-1, 1], [-2, 2], [[0.4, 0.1], [0.1, 0.4]])
    assert math.isclose(J.cov(), 1.2, rel_tol=1e-12)
    assert math.isclose(J.portfolio_variance(0.3), 2.554, rel_tol=1e-12)

def test_joint_portfolio_variance_by_simulation():
    '§10.7 "mô phỏng 4·10⁵ mẫu để đối chiếu phương sai danh mục". Ngưỡng 5·SE với'
    J = ch4.JointDiscrete(VD16_X, VD16_Y, VD16_P)
    s, n = 0.3, 400_000
    flat = VD16_P.ravel()
    idx = rng_of(21).choice(flat.size, size=n, p=flat)
    xi, yj = np.divmod(idx, VD16_Y.size)
    r = s * VD16_X[xi] + (1 - s) * VD16_Y[yj]
    rv = (s * VD16_X[:, None] + (1 - s) * VD16_Y[None, :]).ravel()
    mean = float(flat @ rv)
    var = float(flat @ (rv - mean) ** 2)
    mu4 = float(flat @ (rv - mean) ** 4)
    assert math.isclose(J.portfolio_variance(s), var, rel_tol=1e-12)
    assert abs(r.var() - J.portfolio_variance(s)) <= 5 * math.sqrt((mu4 - var**2) / n)

def test_joint_rows_are_x():
    '§10: ma trận shape (len(x_values), len(y_values)). VD16 là 4×3 nên truyền ma trận chuyển'
    with pytest.raises(ValueError):
        ch4.JointDiscrete(VD16_X, VD16_Y, VD16_P.T)

@pytest.mark.parametrize(
    "x,y,P",
    [
        ([0.0, 1.0], [0.0, 1.0], [[0.2, 0.3]]),                      # thiếu hàng
        ([0.0, 1.0], [0.0, 1.0], [[0.3, 0.3], [0.3, 0.0]]),          # tổng 0,9
        ([0.0, 1.0], [0.0, 1.0], [[0.5, -0.1], [0.3, 0.3]]),         # xác suất âm
        ([0.0, 0.0], [1.0, 2.0], [[0.25, 0.25], [0.25, 0.25]]),      # x trùng
        ([0.0, 1.0], [1.0, 1.0], [[0.25, 0.25], [0.25, 0.25]]),      # y trùng
        ([0.0, 1.0], [0.0, 1.0], [[np.nan, 0.5], [0.25, 0.25]]),     # NaN
    ],
)
def test_joint_invalid(x, y, P):
    '§10: shape sai, tổng ≠ 1, xác suất âm, giá trị trùng, NaN -> ValueError.'
    with pytest.raises(ValueError):
        ch4.JointDiscrete(x, y, P)

def test_zero_covariance_does_not_imply_independence():
    'Câu hỏi phản biện của đề. X ∈ {−1, 0, 1} đều, Y = X²: Cov = 0 nhưng'
    P = np.array([[0, 1 / 3], [1 / 3, 0], [0, 1 / 3]])
    J = ch4.JointDiscrete([-1.0, 0.0, 1.0], [0.0, 1.0], P)
    assert abs(J.cov()) < 1e-15 and abs(J.corr()) < 1e-12
    mx, my = J.marginals()
    px, py = marginal_probs(mx, [-1.0, 0.0, 1.0]), marginal_probs(my, [0.0, 1.0])
    assert not np.allclose(P, np.outer(px, py), rtol=0, atol=1e-6)

def test_joint_zero_marginal_row():
    '§10.7 "xác suất biên bằng 0": hàng toàn 0 vẫn hợp lệ; E[Y|X=x] tại đó -> ValueError (§10.5).'
    J = ch4.JointDiscrete([0.0, 1.0, 2.0], [0.0, 1.0], [[0.5, 0.0], [0.0, 0.0], [0.0, 0.5]])
    mx, _ = J.marginals()
    np.testing.assert_allclose(marginal_probs(mx, [0.0, 1.0, 2.0]), [0.5, 0.0, 0.5], rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        J.cond_expectation(1.0)
    with pytest.raises(ValueError):
        J.cond_expectation(5.0)
    assert math.isclose(J.cond_expectation(2.0), 1.0, rel_tol=1e-14)

def test_corr_zero_variance_is_undefined():
    """§10.4: phương sai của X, Y hoặc cả hai bằng 0 thì trả NaN."""
    for J in [ch4.JointDiscrete([5.0], [0.0, 1.0], [[0.5, 0.5]]),
              ch4.JointDiscrete([0.0, 1.0], [5.0], [[0.5], [0.5]]),
              ch4.JointDiscrete([5.0], [5.0], [[1.0]])]:
        result = J.corr()
        assert_real_scalar(result)
        assert math.isnan(result)

def test_min_variance_share_degenerate():
    """§10.7: Var(X-Y)=0, nghiệm không duy nhất, phải ném ValueError."""
    J = ch4.JointDiscrete([0.0, 1.0], [0.0, 1.0], [[0.5, 0.0], [0.0, 0.5]])
    with pytest.raises(ValueError):
        J.min_variance_share()

def test_min_variance_share_is_clipped():
    """§10.7: tỷ trọng trả về phải được giới hạn trong [0,1]."""
    J = ch4.JointDiscrete([-1.0, 1.0], [-2.0, 2.0], [[0.5, 0.0], [0.0, 0.5]])
    assert as_scalar(J.min_variance_share()) == 1.0
    K = ch4.JointDiscrete([-3, 3], [-1, 1], [[0.45, 0.05], [0.05, 0.45]])
    assert math.isclose(K.cov(), 2.4, rel_tol=1e-12)
    assert as_scalar(K.min_variance_share()) == 0.0

# §11 — Bất đẳng thức
@pytest.mark.parametrize("mu,u,expected", [(400.0, 600.0, 2 / 3), (0.0, 1.0, 0.0), (2.0, 4.0, 0.5), (10.0, 2.0, 1.0), (5.0, 1.0, 1.0)])
def test_markov_bound(mu, u, expected):
    '§11.1: min(1, μ/u). VD13: trung bình 400 từ/trang -> tỷ lệ trang ≥ 600 từ không quá 2/3.'
    assert math.isclose(ch4.markov_bound(mu=mu, u=u), expected, rel_tol=1e-14, abs_tol=0)

@pytest.mark.parametrize("mu,u", [(-1.0, 1.0), (1.0, 0.0), (1.0, -2.0), (math.nan, 1.0), (1.0, math.nan)])
def test_markov_bound_invalid(mu, u):
    '§11.1: μ ≥ 0, u > 0 -> ValueError.'
    with pytest.raises(ValueError):
        ch4.markov_bound(mu=mu, u=u)

@pytest.mark.parametrize("mu,var,u,expected", [(100.0, 64.0, 20.0, 0.16), (0.0, 0.0, 1.0, 0.0), (0.0, 100.0, 2.0, 1.0), (0.0, 4.0, 1.0, 1.0)])
def test_chebyshev_bound(mu, var, u, expected):
    '§11.2: min(1, Var/u²); tham số thứ hai là PHƯƠNG SAI (§2.5).'
    assert math.isclose(ch4.chebyshev_bound(mu=mu, var=var, u=u), expected, rel_tol=1e-14, abs_tol=0)

@pytest.mark.parametrize("mu,var,u", [(0.0, -1.0, 1.0), (0.0, 1.0, 0.0), (0.0, 1.0, -1.0), (math.nan, 1.0, 1.0)])
def test_chebyshev_bound_invalid(mu, var, u):
    '§11.2: var ≥ 0, u > 0, μ hữu hạn -> ValueError.'
    with pytest.raises(ValueError):
        ch4.chebyshev_bound(mu=mu, var=var, u=u)

def test_bounds_decrease_with_threshold():
    '§11.1–§11.2: cận không tăng khi ngưỡng u tăng (giữ từ bản của nhóm).'
    us = [1.0, 2.0, 4.0, 8.0]
    markov = [ch4.markov_bound(mu=3.0, u=u) for u in us]
    cheb = [ch4.chebyshev_bound(mu=0.0, var=9.0, u=u) for u in us]
    assert all(b <= a for a, b in zip(markov, markov[1:]))
    assert all(b <= a for a, b in zip(cheb, cheb[1:]))

@pytest.mark.parametrize("mu,sigma,u,expected", [(0.0, 1.0, 2.0, math.exp(-2)), (1.0, 2.0, 5.0, math.exp(-2)), (0.0, 1.0, 1.0, math.exp(-0.5)), (2.0, 3.0, 5.0, math.exp(-0.5)), (0.0, 1.0, 0.0, 1.0), (0.0, 1.0, -3.0, 1.0)])
def test_chernoff_bound_normal(mu, sigma, u, expected):
    '§11.3: exp(−(u−μ)²/(2σ²)) khi u > μ; u ≤ μ trả cận tầm thường 1.'
    assert math.isclose(ch4.chernoff_bound_normal(mu=mu, sigma=sigma, u=u), expected, rel_tol=1e-14)

@pytest.mark.parametrize("sigma", [0.0, -1.0, math.nan])
def test_chernoff_bound_invalid(sigma):
    '§11.3: σ > 0 -> ValueError.'
    with pytest.raises(ValueError):
        ch4.chernoff_bound_normal(mu=0.0, sigma=sigma, u=1.0)

def test_chernoff_bound_dominates_exact_tail():
    '§11.3: cận luôn ≥ xác suất đuôi đúng P(X ≥ u) của N(0, 1).'
    for u in (0.5, 1.0, 2.0, 3.0, 5.0):
        assert ch4.chernoff_bound_normal(mu=0.0, sigma=1.0, u=u) >= stats.norm.sf(u)

def test_bounds_tight_cases():
    'Câu hỏi phản biện "Chebyshev chặt cỡ nào?" — tồn tại phân phối đạt dấu bằng:'
    M = ch4.DiscreteRV([0.0, 4.0], [0.75, 0.25])
    assert math.isclose(ch4.markov_bound(mu=M.mean(), u=4.0), 0.25, rel_tol=1e-14)
    C = ch4.DiscreteRV([-2.0, 0.0, 2.0], [0.125, 0.75, 0.125])
    assert math.isclose(C.var(), 1.0, rel_tol=1e-14)
    assert math.isclose(ch4.chebyshev_bound(mu=0.0, var=C.var(), u=2.0), 0.25, rel_tol=1e-14)

def test_bounds_loose_for_normal():
    'Cùng câu hỏi: với N(0, 1), u = 2, Chebyshev cho 0,25 còn P(|X| ≥ 2) = 0,0455, cận lớn gấp'
    ratio = ch4.chebyshev_bound(mu=0.0, var=1.0, u=2.0) / (2 * stats.norm.sf(2.0))
    assert 5.4 < ratio < 5.6

def test_bounds_hold_empirically():
    '§11.3 "xác suất thực nghiệm không vượt quá cận": thực nghiệm ≤ cận + 5·SE (ở ca đạt dấu'
    r = rng_of(31)
    n = 1_000_000
    e = r.exponential(1.0, n)       # E = 1, Var = 1
    z = r.standard_normal(n)
    for u in (0.5, 1.0, 2.0, 3.0, 5.0):
        p = (e >= u).mean()
        assert p <= ch4.markov_bound(mu=1.0, u=u) + 5 * math.sqrt(p * (1 - p) / n)
        p = (np.abs(e - 1.0) >= u).mean()
        assert p <= ch4.chebyshev_bound(mu=1.0, var=1.0, u=u) + 5 * math.sqrt(p * (1 - p) / n)
        p = (z >= u).mean()
        assert p <= ch4.chernoff_bound_normal(mu=0.0, sigma=1.0, u=u) + 5 * math.sqrt(p * (1 - p) / n)

def test_markov_rejects_infinite_threshold():
    """§11.1: ngưỡng phải hữu hạn."""
    with pytest.raises(ValueError):
        ch4.markov_bound(mu=1.0, u=math.inf)

# §12 — CategoricalNaiveBayes
PLAY_X = np.array([
    [0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [2, 1, 0, 0], [2, 2, 1, 0], [2, 2, 1, 1], [1, 2, 1, 1],
    [0, 1, 0, 0], [0, 2, 1, 0], [2, 1, 1, 0], [0, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 0], [2, 1, 0, 1],
])
PLAY_Y = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0])
PLAY_K = [3, 3, 2, 2]

def _hand_posterior(alpha, no_counts, yes_counts, K=PLAY_K, n_no=5, n_yes=9):
    'Hậu nghiệm tính tay bằng phân số từ số đếm đọc trên bảng (không dùng code đếm).'
    a = Fraction(alpha)

    def lik(counts, n_c):
        out = Fraction(1)
        for c, k in zip(counts, K):
            out *= (c + a) / (n_c + a * k)
        return out

    no = Fraction(n_no, n_no + n_yes) * lik(no_counts, n_no)
    yes = Fraction(n_yes, n_no + n_yes) * lik(yes_counts, n_yes)
    return float(no / (no + yes)), float(yes / (no + yes))

def _sk(alpha, X=PLAY_X, y=PLAY_Y, K=PLAY_K):
    with warnings.catch_warnings(), np.errstate(divide="ignore"):
        warnings.simplefilter("ignore")
        return CategoricalNB(alpha=alpha, force_alpha=True, min_categories=K).fit(X, y)

def _fit(alpha, X=PLAY_X, y=PLAY_Y):
    m = ch4.CategoricalNaiveBayes(alpha=alpha)
    m.fit(X, y)
    return m

@pytest.mark.parametrize(
    "q,alpha,no_counts,yes_counts",
    [
        ([0, 2, 0, 1], 0.0, [3, 1, 4, 3], [2, 3, 3, 3]),   # Sunny, Cool, High, Strong
        ([0, 2, 0, 1], 1.0, [3, 1, 4, 3], [2, 3, 3, 3]),
        ([0, 0, 0, 0], 1.0, [3, 2, 4, 2], [2, 2, 3, 6]),   # Sunny, Hot, High, Weak (ví dụ của nhóm)
    ],
)
def test_nb_playtennis_hand(q, alpha, no_counts, yes_counts):
    '§12.1, đếm tay từ bảng 14 dòng (No có 5 mẫu, Yes có 9 mẫu), tính bằng phân số.'
    m = _fit(alpha)
    p = m.predict_proba(np.array([q]))[0]
    np.testing.assert_allclose(p, _hand_posterior(alpha, no_counts, yes_counts), rtol=1e-12, atol=0)
    assert m.predict(np.array([q]))[0] == int(np.argmax(p))

@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.5])
def test_nb_vs_sklearn(alpha):
    '§12: đối chiếu ``CategoricalNB`` (force_alpha=True, cùng K_j) trên PlayTennis — dữ liệu'
    Q = np.array([[0, 2, 0, 1], [1, 0, 1, 0], [2, 1, 0, 1], [0, 0, 1, 1], [1, 2, 0, 0]])
    m, ref = _fit(alpha), _sk(alpha)
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(m.predict_proba(Q), ref.predict_proba(Q), rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(m.predict_log_proba(Q), ref.predict_log_proba(Q), rtol=1e-10, atol=0)
    np.testing.assert_array_equal(m.predict(Q), ref.predict(Q))

def test_nb_probabilities_consistent():
    '§12.3: predict_proba mỗi hàng tổng 1 và ≥ 0; exp(predict_log_proba) = predict_proba;'
    m = _fit(1.0)
    p, lp = m.predict_proba(PLAY_X), m.predict_log_proba(PLAY_X)
    assert p.shape == (14, 2) and np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.exp(lp), p, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.logaddexp.reduce(lp, axis=1), 0.0, rtol=0, atol=1e-12)

def test_nb_value_unseen_within_class():
    '§12.2 "giá trị chưa xuất hiện": Overcast (mã 1) có trong dữ liệu nhưng không có ở lớp No.'
    q = np.array([[1, 0, 0, 1]])
    p1 = _fit(1.0).predict_proba(q)
    np.testing.assert_allclose(p1, _sk(1.0).predict_proba(q), rtol=1e-10, atol=0)
    assert p1[0, 0] > 0
    with np.errstate(divide="ignore"):
        lp0 = _fit(0.0).predict_log_proba(q)
    assert np.isneginf(lp0[0, 0]) and math.isclose(lp0[0, 1], 0.0, abs_tol=1e-12)

def test_nb_returns_original_labels():
    '§12.3 "predict: dự đoán nhãn": trả NHÃN gốc, không trả chỉ số lớp. Với nhãn 0..C−1 hai thứ'
    y = np.where(PLAY_Y == 1, 7, 3)
    np.testing.assert_array_equal(_fit(1.0, y=y).predict(np.array([[0, 2, 0, 1]])), [3])
    ys = np.where(PLAY_Y == 1, "Yes", "No")
    np.testing.assert_array_equal(_fit(1.0, y=ys).predict(np.array([[0, 2, 0, 1], [1, 0, 1, 0]])), ["No", "Yes"])

def test_nb_log_space_many_features():
    '§12.2 "log-space để tránh underflow": 1000 đặc trưng, tích xác suất trực tiếp cỡ'
    r = rng_of(41)
    X = r.integers(0, 3, size=(60, 1000))
    y = r.integers(0, 2, size=60)
    Q = r.integers(0, 3, size=(5, 1000))
    ref = CategoricalNB(alpha=1.0, force_alpha=True, min_categories=3).fit(X, y)
    m = _fit(1.0, X=X, y=y)
    p = m.predict_proba(Q)
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-12, atol=0)
    np.testing.assert_allclose(m.predict_log_proba(Q), ref.predict_log_proba(Q), rtol=1e-9, atol=1e-11)

@pytest.mark.parametrize("alpha", [-1.0, math.nan, math.inf])
def test_nb_invalid_alpha(alpha):
    '§12.1: α ≥ 0 hữu hạn -> ValueError (ở hàm khởi tạo hoặc ở ``fit``; spec không nói chỗ nào).'
    with pytest.raises(ValueError):
        _fit(alpha)

def test_nb_unknown_category_rejected():
    '§12.3: giá trị ngoài tập danh mục đã biết (mã 3 cho Outlook có K = 3).'
    with pytest.raises(ValueError):
        _fit(1.0).predict_proba(np.array([[3, 0, 0, 0]]))

# Bài tự đặt (đề yêu cầu ≥ 2 bài: 1 cơ bản, 1 ứng dụng ML). Không thuộc spec.md:
def test_problem1_hypergeom_exact():
    'Bài 1 (cơ bản — phân phối): hộp 20 sản phẩm có 6 lỗi, lấy không hoàn lại 5.'
    assert math.isclose(ch4.hypergeom_pmf(n=5, M=6, N=20, k=2), 455 / 1292, rel_tol=1e-12)
    assert math.isclose(1 - ch4.hypergeom_pmf(n=5, M=6, N=20, k=0), 6751 / 7752, rel_tol=1e-12)

def test_problem1_hypergeom_monte_carlo():
    'Bài 1, kiểm bằng mô phỏng: bốc 5 từ hộp 20 (6 lỗi) 200 000 lần, tần suất từng k = 0..5 so'
    trials = 200_000
    counts = rng_of(2026).hypergeometric(ngood=6, nbad=14, nsample=5, size=trials)
    for k in range(6):
        p = ch4.hypergeom_pmf(n=5, M=6, N=20, k=k)
        assert abs((counts == k).mean() - p) <= 5 * math.sqrt(p * (1 - p) / trials)

def test_problem1b_spam_bayes():
    'Bài 1b (Bayes + mô phỏng): P(gắn cờ) = 0,2·0,9 + 0,8·0,05 = 0,22 = 11/50;'
    total = ch4.total_probability(SPAM_PRIORS, SPAM_LIK)
    assert math.isclose(total[0], 11 / 50, rel_tol=1e-12)
    n = 250_000
    post, n_acc = ch4.simulate_bayes(SPAM_PRIORS, SPAM_LIK, evidence=0, n_samples=n, rng=rng_of(2026))
    assert abs(n_acc - 0.22 * n) <= 5 * math.sqrt(n * 0.22 * 0.78)
    assert abs(post[0] - 9 / 11) <= 5 * math.sqrt((9 / 11) * (2 / 11) / n_acc)

SPAM_X = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],    # spam
                   [0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]])   # thường
SPAM_Y = np.array([1, 1, 1, 1, 0, 0, 0, 0])

@pytest.mark.parametrize("alpha,expected", [(1.0, (1 / 3, 2 / 3)), (0.0, (1 / 4, 3 / 4))])
def test_problem2_naive_bayes_smoothing(alpha, expected):
    'Bài 2: thư x = (1, 1, 0). Đếm tay: spam có x1=1: 3/4, x2=1: 3/4, x3=0: 1/4;'
    q = np.array([[1, 1, 0]])
    m = _fit(alpha, X=SPAM_X, y=SPAM_Y)
    np.testing.assert_allclose(m.predict_proba(q)[0], expected, rtol=1e-12, atol=0)
    assert m.predict(q)[0] == 1
    ref = _sk(alpha, X=SPAM_X, y=SPAM_Y, K=[2, 2, 2])
    np.testing.assert_allclose(m.predict_proba(SPAM_X), ref.predict_proba(SPAM_X), rtol=1e-10, atol=1e-15)

@pytest.mark.parametrize("name,args,error", [
    ("binom_pmf", (5, .3, 2.5), TypeError),
    ("poisson_pmf", (3., 2.5), TypeError),
    ("normal_pdf", (0., "0", 1.), TypeError),
    ("normal_cdf", (0., 0., "1"), TypeError),
    ("uniform_pdf", (0., "0", 1.), TypeError),
    ("expon_cdf", (0., "1"), TypeError),
    ("poisson_pmf", (3., -1), ValueError),
    ("poisson_cdf", (3., "2"), TypeError),
    ("binom_cdf", (5, .3, "2"), TypeError),
])
def test_invalid_argument_types_and_domains(name, args, error):
    with pytest.raises(error):
        getattr(ch4, name)(*args)


# Verification bổ sung: chuẩn đa biến và tính bất biến.
def test_mvn_logpdf_correlated_exact():
    # Sigma = [[4,2],[2,2]], det = 4; tại (2,1), quadratic form = 1.
    mu = np.zeros(2)
    cov = np.array([[4., 2.], [2., 2.]])
    x = np.array([2., 1.])
    expected = -math.log(2 * math.pi) - math.log(2) - 0.5
    assert math.isclose(ch4.mvn_logpdf(x, mu, cov), expected, rel_tol=1e-13)


@pytest.mark.parametrize("scales", [[1e-4, 1., 1e4], [1., 1., 1.]])
def test_mvn_logpdf_scaled_covariance(scales):
    # Oracle độc lập qua phép đổi biến từ ma trận tương quan.
    scales = np.array(scales)
    corr = np.array([[1., .3, .2], [.3, 1., .1], [.2, .1, 1.]])
    cov = corr * np.outer(scales, scales)
    z = np.array([[.5, -1., 2.], [0., 0., 0.]])
    expected = stats.multivariate_normal.logpdf(z, cov=corr) - np.log(scales).sum()
    np.testing.assert_allclose(ch4.mvn_logpdf(z * scales, np.zeros(3), cov), expected, rtol=1e-12, atol=1e-12)


def test_mvn_does_not_modify_inputs():
    mu, cov, x = MVN_MU.copy(), MVN_COV.copy(), np.array([1., 2., 3.])
    originals = [a.copy() for a in (mu, cov, x)]
    for a in (mu, cov, x):
        a.flags.writeable = False
    ch4.sample_mvn(mu, cov, 10, rng_of(7))
    ch4.mvn_logpdf(x, mu, cov)
    for a, original in zip((mu, cov, x), originals):
        np.testing.assert_array_equal(a, original)


# Kiểm chứng trực tiếp các hàm bài tập có giá trị trả về trong src/.
def test_src_hypergeom():
    from chapters.ch4_probability.src import excercises
    exact, empirical = excercises.problem1_hypergeom(rng_of(2026))
    ref = np.array([math.comb(6, k) * math.comb(14, 5-k) / math.comb(20, 5) for k in range(6)])
    np.testing.assert_allclose(exact, ref, rtol=1e-12, atol=0)
    assert np.shape(empirical) == (6,)
    assert np.all(np.isfinite(empirical)) and np.all(empirical >= 0)
    assert math.isclose(float(np.sum(empirical)), 1., abs_tol=1e-12)
    assert np.all(np.abs(empirical-ref) <= 5*np.sqrt(ref*(1-ref)/200_000))


@pytest.mark.parametrize("name,evidence,p_e,posterior,n", [
    ("example_vd2", 1, 4.1/13, [1.6/4.1, 1.5/4.1, 1./4.1], 200_000),
    ("problem1b_spam_bayes", 0, .22, [9/11, 2/11], 250_000),
])
def test_src_bayes(name, evidence, p_e, posterior, n):
    from chapters.ch4_probability.src import excercises
    total, exact, estimated, accepted = getattr(excercises, name)(rng_of(2026))
    ref = np.array(posterior)
    assert math.isclose(total[evidence], p_e, rel_tol=1e-12)
    np.testing.assert_allclose(exact, ref, rtol=1e-12, atol=0)
    assert 0 < accepted <= n
    assert abs(accepted-n*p_e) <= 5*math.sqrt(n*p_e*(1-p_e))
    assert np.shape(estimated) == ref.shape
    assert np.all(np.abs(estimated-ref) <= 5*np.sqrt(ref*(1-ref)/accepted))
    assert math.isclose(float(np.sum(estimated)), 1., abs_tol=1e-12)
