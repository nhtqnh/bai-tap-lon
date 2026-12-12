"""Chương 4 – Tổ hợp và xác suất.

Hàm phân phối tự cài; scipy.stats chỉ dùng trong tests/bài tập để đối chiếu.
Hàm đặc biệt dùng từ thư viện chuẩn Python: math.lgamma, math.erf, math.exp/log.
Quy ước bài giảng: F(x) = P(X ≤ x) (liên tục phải).
"""

from __future__ import annotations

import math
from numbers import Real, Integral

import numpy as np
from numpy.typing import ArrayLike

# Sai số kiểm tra tổng xác suất; spec chưa quy định giá trị cụ thể.
_PROB_ATOL = 1e-12


def _validate_integer(value: int, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    """value là số nguyên cần kiểm tra; name dùng trong thông báo lỗi; minimum/maximum là
    cận bao gồm, None bỏ cận. Trả int Python, từ chối bool. TypeError nếu sai kiểu,
    ValueError nếu ngoài cận. Số phép kiểm tra cố định.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside the allowed range")
    return value


def _validate_real(value: float, name: str, *, finite: bool = True) -> float:
    """value là số thực vô hướng, name dùng báo lỗi; finite=False cho phép vô cực nhưng
    không NaN. Trả float; từ chối bool, sai kiểu (TypeError), NaN hoặc ngoài miền float
    (ValueError). Số phép kiểm tra cố định.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} cannot be represented as float") from exc
    if math.isnan(value) or (finite and not math.isfinite(value)):
        raise ValueError(f"{name} must be valid and finite when required")
    return value


def _validate_probability(value: float, name: str) -> float:
    """value là xác suất, name dùng báo lỗi. Trả float trong [0,1], gồm cả hai đầu mút.
    TypeError nếu sai kiểu, ValueError nếu ngoài miền hoặc không hữu hạn. Số phép kiểm
    tra cố định.
    """
    value = _validate_real(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def _as_real_array(values: ArrayLike, name: str, *, ndim: int | None = None, finite: bool = True) -> np.ndarray:
    """values là dữ liệu thực, name dùng báo lỗi; ndim là số chiều yêu cầu hoặc None;
    finite=False cho phép vô cực. Trả bản sao float64 giữ shape, kể cả mảng rỗng.
    TypeError nếu phần tử sai kiểu, ValueError nếu sai chiều, NaN hoặc ngoài miền. Thời
    gian và bộ nhớ O(N) với N phần tử.
    """
    # Kiểm tra trước khi NumPy có thể ép chuỗi/bool thành số.
    raw = np.asarray(values, dtype=object)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in raw.flat):
        raise TypeError(f"{name} must contain real numbers")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float64 range") from exc
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if np.isnan(arr).any() or (finite and not np.isfinite(arr).all()):
        raise ValueError(f"{name} contains invalid values")
    return arr


def _validate_probability_vector(values: ArrayLike, name: str) -> np.ndarray:
    """values là vector xác suất, name dùng báo lỗi. Trả bản sao float64 không rỗng, mỗi p
    trong [0,1], tổng bằng 1 trong sai số _PROB_ATOL; không chuẩn hóa. TypeError nếu sai
    kiểu, ValueError nếu sai miền hoặc shape. O(N) thời gian và bộ nhớ.
    """
    p = _as_real_array(values, name, ndim=1)
    if p.size == 0 or np.any((p < 0) | (p > 1)):
        raise ValueError(f"{name} must be a nonempty probability vector")
    if not math.isclose(math.fsum(p), 1.0, rel_tol=0.0, abs_tol=_PROB_ATOL):
        raise ValueError(f"{name} must sum to 1")
    return p


def _validate_probability_table(values: ArrayLike, name: str, *, shape: tuple[int, int] | None = None, conditional: bool = False) -> np.ndarray:
    """values là bảng xác suất, name dùng báo lỗi; shape là kích thước yêu cầu hoặc None;
    conditional=True kiểm tổng từng hàng, False kiểm tổng toàn bảng. Trả bảng float64
    không rỗng, không chuẩn hóa. TypeError nếu sai kiểu, ValueError nếu sai shape, miền
    hoặc tổng. O(m*n) thời gian và bộ nhớ.
    """
    p = _as_real_array(values, name, ndim=2)
    if p.size == 0 or (shape is not None and p.shape != shape):
        raise ValueError(f"{name} has invalid shape")
    if np.any((p < 0) | (p > 1)):
        raise ValueError(f"{name} must contain probabilities in [0, 1]")
    totals = p.sum(axis=1) if conditional else p.sum()
    if not np.allclose(totals, 1.0, rtol=0.0, atol=_PROB_ATOL):
        raise ValueError(f"{name} has invalid probability totals")
    return p


def _validate_rng(rng: np.random.Generator) -> np.random.Generator:
    """rng là Generator do người gọi cung cấp. Trả chính rng, không đổi trạng thái hay
    seed. TypeError nếu sai kiểu. O(1).
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return rng


def _validate_size(size: int | tuple[int, ...], *, allow_tuple: bool = True) -> int | tuple[int, ...]:
    """size là số nguyên hoặc tuple kích thước không âm; allow_tuple=False chỉ nhận số
    nguyên. Trả int hoặc tuple int; cho phép 0 và tuple rỗng. TypeError nếu sai kiểu
    hoặc bool, ValueError nếu chiều âm. O(r) với r số chiều, O(1) nếu size nguyên.
    """
    if allow_tuple and isinstance(size, tuple):
        return tuple(_validate_integer(v, "size dimension", minimum=0) for v in size)
    return _validate_integer(size, "size", minimum=0)


def _cholesky(cov: np.ndarray) -> np.ndarray:
    """cov là ma trận đối xứng hữu hạn (d,d) đã kiểm tra. Tính L sao cho cov=L@L.T:
    L[i,i]=sqrt(cov[i,i]-sum(L[i,k]²)); L[i,j]=(cov[i,j]-sum(L[i,k]*L[j,k]))/L[j,j],
    tổng theo k<j (j=i trên đường chéo). Trả L tam giác dưới float64, không sửa cov.
    ValueError nếu pivot không dương hoặc không hữu hạn. O(d³) thời gian, O(d²) bộ nhớ.
    """
    d = cov.shape[0]
    L = np.zeros_like(cov, dtype=np.float64)
    for i in range(d):
        for j in range(i + 1):
            residual = float(cov[i, j]) - float(L[i, :j] @ L[j, :j])
            if i == j:
                if residual <= 0 or not math.isfinite(residual):
                    raise ValueError("cov must be positive definite")
                L[i, j] = math.sqrt(residual)
            else:
                L[i, j] = residual / L[j, j]
    return L


def _forward_substitution(L: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """L là ma trận tam giác dưới đã kiểm tra, đường chéo dương; rhs có shape (d,m). Tính
    z[i]=(rhs[i]-L[i,:i]@z[:i])/L[i,i]. Trả z float64 (d,m), kể cả m=0. Giả định đầu vào
    hợp lệ. O(d²*m+d) thời gian, O(d*m) bộ nhớ.
    """
    z = np.empty_like(rhs, dtype=np.float64)
    for i in range(L.shape[0]):
        z[i] = (rhs[i] - L[i, :i] @ z[:i]) / L[i, i]
    return z


def _validate_covariance(mu: ArrayLike, cov: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mu là vector kỳ vọng (d,), cov là ma trận (d,d). Trả (mu,cov,L) float64, cov=L@L.T;
    d>0, đối xứng chính xác và xác định dương. TypeError nếu sai kiểu, ValueError nếu
    sai shape, không hữu hạn hoặc không SPD. Không sửa đầu vào. O(d³) thời gian, O(d²)
    bộ nhớ.
    """
    mu = _as_real_array(mu, "mu", ndim=1)
    cov = _as_real_array(cov, "cov", ndim=2)
    if mu.size == 0 or cov.shape != (mu.size, mu.size):
        raise ValueError("mu and cov have incompatible shapes")
    if not np.array_equal(cov, cov.T):
        raise ValueError("cov must be symmetric")
    L = _cholesky(cov)
    return mu, cov, L

# §3 — Combinatorics

def permutations(n: int) -> int:
    """n là số phần tử nguyên không âm. Trả n! bằng math.factorial dưới dạng int chính xác;
    0!=1. TypeError nếu sai kiểu, ValueError nếu n âm. Chi phí phụ thuộc thuật toán
    factorial và kích thước số nguyên; tích có n thừa số.
    """
    return math.factorial(_validate_integer(n, 'n', minimum=0))


def _nk(n: int, k: int) -> tuple[int, int]:
    """n là tổng số phần tử, k là số chọn; yêu cầu 0<=k<=n, cả hai nguyên. Trả (n,k) dạng
    int, chấp nhận n=k=0. TypeError nếu sai kiểu, ValueError nếu ngoài miền. O(1) phép
    kiểm tra.
    """
    n = _validate_integer(n, 'n', minimum=0)
    return n, _validate_integer(k, 'k', minimum=0, maximum=n)


def arrangements(n: int, k: int) -> int:
    """n là tổng số phần tử, k là số chọn có thứ tự, 0<=k<=n. Trả A(n,k)=n!/(n-k)! bằng
    tích k thừa số nguyên; k=0 trả 1. TypeError nếu sai kiểu, ValueError nếu ngoài miền.
    O(k) phép nhân, chi phí bit phụ thuộc độ lớn kết quả.
    """
    n, k = _nk(n, k)
    return math.prod(range(n-k+1, n+1))


def comb(n: int, k: int) -> int:
    """n là tổng số phần tử, k là số chọn, 0<=k<=n. Trả C(n,k) nguyên chính xác bằng truy
    hồi C(n,i)=C(n,i-1)*(n-i+1)//i, dùng đối xứng. k=0 hoặc k=n trả 1. TypeError nếu sai
    kiểu, ValueError nếu ngoài miền. min(k,n-k) vòng lặp; chi phí bit phụ thuộc độ lớn
    số nguyên.
    """
    n, k = _nk(n, k)
    k = min(k, n-k)
    result = 1
    for i in range(1, k+1):
        result = result*(n-i+1)//i
    return result


def log_comb(n: int, k: int) -> float:
    """n,k là số nguyên với 0<=k<=n. Trả ln C(n,k) dạng float bằng hiệu
    lgamma(n+1)-lgamma(n-k+1)-lgamma(k+1), dùng đối xứng. k=0 hoặc n trả 0. TypeError
    nếu sai kiểu, ValueError nếu ngoài miền. Số lời gọi lgamma cố định.
    """
    n, k = _nk(n, k)
    k = min(k, n-k)
    return 0.0 if k == 0 else math.lgamma(n+1)-math.lgamma(n-k+1)-math.lgamma(k+1)

# §4 — Bayes

def _bayes_inputs(priors: ArrayLike, likelihoods: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """priors là vector (m,), likelihoods là bảng (m,r) có tổng từng hàng bằng 1. Trả hai
    bản sao float64; không rỗng, số hàng phải khớp. TypeError nếu sai kiểu, ValueError
    nếu sai miền/shape/tổng. O(m*r) thời gian và bộ nhớ.
    """
    p = _validate_probability_vector(priors, 'priors')
    l = _validate_probability_table(likelihoods, 'likelihoods', conditional=True)
    if l.shape[0] != p.size:
        raise ValueError('incompatible prior and likelihood shapes')
    return p, l


def total_probability(priors: ArrayLike, likelihoods: ArrayLike) -> np.ndarray:
    """priors (m,) là xác suất giả thuyết, likelihoods (m,r) là xác suất quan sát có điều
    kiện. Trả vector float64 (r,) với P(E_j)=sum_i p_i*l_ij; xác suất 0 được phép.
    TypeError/ValueError nếu đầu vào không hợp lệ. O(m*r) thời gian và bộ nhớ kiểm tra.
    """
    p, l = _bayes_inputs(priors, likelihoods)
    return p @ l


def bayes_posterior(priors: ArrayLike, likelihoods: ArrayLike, evidence: int) -> np.ndarray:
    """priors (m,), likelihoods (m,r), evidence là chỉ số cột nguyên từ 0 đến r-1. Trả
    vector hậu nghiệm p_i*l_ie/sum(p*l_e), tính trong miền log và dịch theo max.
    TypeError nếu sai kiểu, ValueError nếu sai miền hoặc P(E)=0. O(m*r) thời gian và bộ
    nhớ gồm kiểm tra.
    """
    p, l = _bayes_inputs(priors, likelihoods)
    e = _validate_integer(evidence, 'evidence', minimum=0, maximum=l.shape[1]-1)
    with np.errstate(divide='ignore'):
        logw = np.log(p)+np.log(l[:, e])
    if np.all(np.isneginf(logw)):
        raise ValueError('zero evidence probability')
    w = np.exp(logw-np.max(logw))
    return w/w.sum()


def simulate_bayes(priors: ArrayLike, likelihoods: ArrayLike, evidence: int, n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """priors (m,), likelihoods (m,r), evidence là chỉ số cột; n_samples=N>0 nguyên; rng là
    Generator. Sinh giả thuyết và quan sát bằng CDF ngược, đếm tần suất giả thuyết trong
    mẫu khớp evidence. Trả (vector hậu nghiệm float64 (m,), số mẫu khớp int).
    TypeError/ValueError nếu đầu vào sai; ValueError nếu không mẫu nào khớp.
    O(m*r+N*m+N*log(m+1)+N*log(r+1)) thời gian, O(m*r+N) bộ nhớ.
    """
    p, l = _bayes_inputs(priors, likelihoods)
    e = _validate_integer(evidence, 'evidence', minimum=0, maximum=l.shape[1]-1)
    n = _validate_integer(n_samples, 'n_samples', minimum=1)
    rng = _validate_rng(rng)
    c = np.cumsum(p); c[-1] = 1.0
    h = np.searchsorted(c, rng.random(n), side='right')
    u = rng.random(n)
    c = np.cumsum(l, axis=1); c[:, -1] = 1.0
    obs = np.empty(n, dtype=int)
    for i in range(p.size):
        mask = h == i
        obs[mask] = np.searchsorted(c[i], u[mask], side='right')
    accepted = h[obs == e]
    if not accepted.size:
        raise ValueError('no samples matched evidence')
    return np.bincount(accepted, minlength=p.size)/accepted.size, int(accepted.size)

# §5 — Discrete distributions

def _binom_inputs(n: int, p: float) -> tuple[int, float]:
    """n là số phép thử nguyên không âm, p là xác suất thành công trong [0,1]. Trả
    (int,float), gồm n=0 và p=0/1. TypeError nếu sai kiểu, ValueError nếu ngoài miền.
    O(1).
    """
    return _validate_integer(n,'n',minimum=0), _validate_probability(p,'p')


def most_likely_successes(n: int, p: float) -> tuple[int, ...]:
    """n là số phép thử nguyên không âm, p trong [0,1]. Trả tuple mode tăng dần:
    floor((n+1)*p), hoặc hai mode k-1,k khi (n+1)*p gần số nguyên k trong sai số 2 ulp.
    n=0 hoặc p=0 trả (0,), p=1 trả (n,). TypeError/ValueError nếu sai đầu vào. O(1).
    """
    n,p = _binom_inputs(n,p)
    if n == 0 or p == 0: return (0,)
    if p == 1: return (n,)
    a = (n+1)*p
    r = round(a)
    if 1 <= r <= n and abs(a-r) <= 2*math.ulp(a): return (r-1,r)
    return (min(n,math.floor(a)),)


def binom_pmf(n: int, p: float, k: int) -> float:
    """n nguyên không âm, p trong [0,1], k nguyên là số thành công. Trả
    C(n,k)*p^k*(1-p)^(n-k) dạng float, tính qua log_comb và log1p. k ngoài [0,n] trả 0;
    p=0/1 là phân phối suy biến. TypeError/ValueError nếu sai đầu vào. Số phép tính đặc
    biệt cố định.
    """
    n,p = _binom_inputs(n,p); k = _validate_integer(k,'k')
    if not 0 <= k <= n: return 0.0
    if p == 0 or p == 1: return float(k == (n if p == 1 else 0))
    return min(1.0, math.exp(log_comb(n,k)+k*math.log(p)+(n-k)*math.log1p(-p)))


def binom_cdf(n: int, p: float, x: float) -> float:
    """n nguyên không âm, p trong [0,1], x là ngưỡng thực (cho phép vô cực). Trả P(X<=x)
    dạng float bằng truy hồi PMF ở đuôi dưới hoặc 1 trừ đuôi trên. x<0 trả 0, x>=n trả
    1; xử lý riêng p=0/1. TypeError/ValueError nếu sai đầu vào hoặc NaN. O(n) thời gian
    và bộ nhớ trong trường hợp xấu nhất.
    """
    n,p = _binom_inputs(n,p); x = _validate_real(x,'x',finite=False)
    if x < 0: return 0.0
    if x >= n: return 1.0
    k = math.floor(x)
    if p == 0: return 1.0
    if p == 1: return 0.0
    # Sum the smaller tail when possible, with a stable recurrence from its endpoint.
    if k < n*p:
        term = binom_pmf(n,p,k); terms = [term]
        for j in range(k,0,-1):
            term *= j/(n-j+1)*(1-p)/p
            terms.append(term)
        return min(1.0,math.fsum(terms))
    term = binom_pmf(n,p,k+1); terms = [term]
    for j in range(k+1,n):
        term *= (n-j)/(j+1)*p/(1-p)
        terms.append(term)
    return max(0.0,1-math.fsum(terms))


def hypergeom_pmf(n: int, M: int, N: int, k: float) -> float:
    """N là kích thước tổng thể nguyên dương, M số phần tử thành công, n số lấy không hoàn
    lại, 0<=M,n<=N; k là số thành công thực. Trả C(M,k)*C(N-M,n-k)/C(N,n) dạng float. k
    không nguyên hoặc ngoài hỗ trợ trả 0; n=0 cho khối lượng 1 tại k=0.
    TypeError/ValueError nếu sai tham số. O(N) vòng lặp tối đa, chi phí bit phụ thuộc tổ
    hợp.
    """
    N = _validate_integer(N,'N',minimum=1)
    M = _validate_integer(M,'M',minimum=0,maximum=N)
    n = _validate_integer(n,'n',minimum=0,maximum=N)
    if isinstance(k,(bool,np.bool_)): raise TypeError('k must not be bool')
    k = _validate_real(k,'k',finite=False)
    if not k.is_integer() or not max(0,n+M-N)<=k<=min(n,M): return 0.0
    k = int(k)
    return comb(M,k)*comb(N-M,n-k)/comb(N,n)


def _rate(lam: float, positive: bool = False) -> float:
    """lam là cường độ hữu hạn không âm; positive=True yêu cầu lam>0. Trả float. TypeError
    nếu sai kiểu, ValueError nếu ngoài miền. O(1).
    """
    lam = _validate_real(lam,'lam')
    if lam < 0 or (positive and lam == 0): raise ValueError('invalid rate')
    return lam


def poisson_pmf(lam: float, k: int) -> float:
    """lam là cường độ hữu hạn không âm, k là số đếm nguyên không âm. Trả
    exp(-lam+k*log(lam)-lgamma(k+1)) dạng float. lam=0 trả 1 tại k=0, còn lại 0.
    TypeError/ValueError nếu sai đầu vào. Số phép tính đặc biệt cố định.
    """
    lam = _rate(lam); k = _validate_integer(k,'k',minimum=0)
    if lam == 0: return float(k==0)
    return math.exp(-lam+k*math.log(lam)-math.lgamma(k+1))


def poisson_cdf(lam: float, x: float) -> float:
    """lam là cường độ hữu hạn không âm, x là ngưỡng thực, cho phép vô cực. Trả P(X<=x)
    dạng float, truy hồi từ PMF tại floor(x) hoặc đuôi trên; dừng khi số hạng bằng 0
    hoặc rất nhỏ so với số hạng đầu. x<0 trả 0; x=+inf hoặc lam=0 với x>=0 trả 1.
    TypeError/ValueError nếu sai đầu vào. O(t) thời gian và bộ nhớ với t số hạng thực
    tế.
    """
    lam = _rate(lam); x = _validate_real(x,'x',finite=False)
    if x < 0: return 0.0
    if x == math.inf or lam == 0: return 1.0
    k = math.floor(x)
    if k < lam:
        term = poisson_pmf(lam,k); terms = [term]
        for j in range(k,0,-1):
            term *= j/lam
            if term == 0: break
            terms.append(term)
        return min(1.0,math.fsum(terms))
    term = poisson_pmf(lam,k+1); terms = [term]; j=k+1
    while term > 0:
        j+=1; term *= lam/j; terms.append(term)
        if term <= math.fsum(terms[:1])*1e-16: break
    return max(0.0,1-math.fsum(terms))


def poisson_mode(lam: float) -> tuple[int, ...]:
    """lam là cường độ hữu hạn không âm. Trả tuple mode: floor(lam), hoặc (lam-1,lam) nếu
    lam nguyên dương; lam=0 trả (0,). TypeError/ValueError nếu sai đầu vào. O(1).
    """
    lam = _rate(lam); k = math.floor(lam)
    return (k-1,k) if lam>0 and lam.is_integer() else (k,)

# §6 — Continuous distributions

def _normal_params(mu: float, sigma: float) -> tuple[float, float]:
    """mu là kỳ vọng hữu hạn, sigma là độ lệch chuẩn hữu hạn dương. Trả hai float.
    TypeError nếu sai kiểu, ValueError nếu ngoài miền. O(1).
    """
    mu = _validate_real(mu,'mu'); sigma = _validate_real(sigma,'sigma')
    if sigma<=0: raise ValueError('sigma must be positive')
    return mu,sigma


def _scalar_or_array(y: ArrayLike) -> float | np.ndarray:
    """y là kết quả số đã tính. Trả float nếu vô hướng (0 chiều), nếu không trả ndarray
    float64 giữ shape, kể cả rỗng. Giả định dữ liệu số hợp lệ. O(N) tối đa khi cần
    chuyển dtype.
    """
    return float(y) if np.ndim(y)==0 else np.asarray(y,dtype=np.float64)


def normal_pdf(x: ArrayLike, mu: float, sigma: float) -> float | np.ndarray:
    """Tính exp(-z²/2)/(sigma*sqrt(2*pi)), z=(x-mu)/sigma. x là điểm đánh giá thực hoặc
    mảng thực; mu hữu hạn, sigma>0 hữu hạn là tham số vô hướng. Trả float hoặc ndarray
    float64 cùng shape x. Biên: x=±inf cho 0. TypeError nếu sai kiểu, ValueError nếu sai
    miền hoặc NaN. O(N) thời gian và bộ nhớ với N phần tử x.
    """
    mu,sigma = _normal_params(mu,sigma); x = _as_real_array(x,'x',finite=False)
    with np.errstate(over='ignore',under='ignore'):
        return _scalar_or_array(np.exp(-0.5*((x-mu)/sigma)**2)/math.sqrt(2*math.pi)/sigma)


def normal_cdf(x: ArrayLike, mu: float, sigma: float) -> float | np.ndarray:
    """Tính 0.5*erfc(-(x-mu)/(sigma*sqrt(2))). x là điểm đánh giá thực hoặc mảng thực; mu
    hữu hạn, sigma>0 hữu hạn là tham số vô hướng. Trả float hoặc ndarray float64 cùng
    shape x. Biên: x=-inf/+inf cho 0/1. TypeError nếu sai kiểu, ValueError nếu sai miền
    hoặc NaN. O(N) thời gian và bộ nhớ với N phần tử x.
    """
    mu,sigma = _normal_params(mu,sigma); x = _as_real_array(x,'x',finite=False)
    z = (x-mu)/sigma
    return _scalar_or_array(np.vectorize(lambda t: 0.5*math.erfc(-t/math.sqrt(2)),otypes=[float])(z))


def _interval(a: float, b: float) -> tuple[float, float]:
    """a,b là hai đầu mút hữu hạn với a<b. Trả hai float. TypeError nếu sai kiểu,
    ValueError nếu a>=b hoặc không hữu hạn. O(1).
    """
    a = _validate_real(a,'a'); b = _validate_real(b,'b')
    if a>=b: raise ValueError('a must be less than b')
    return a,b


def uniform_pdf(x: ArrayLike, a: float, b: float) -> float | np.ndarray:
    """Tính 1/(b-a) trên [a,b], 0 ngoài khoảng. x là điểm đánh giá thực hoặc mảng thực; a<b
    hữu hạn là tham số vô hướng. Trả float hoặc ndarray float64 cùng shape x. Biên: hai
    đầu mút thuộc hỗ trợ. TypeError nếu sai kiểu, ValueError nếu sai miền hoặc NaN. O(N)
    thời gian và bộ nhớ với N phần tử x.
    """
    a,b = _interval(a,b); x = _as_real_array(x,'x',finite=False)
    return _scalar_or_array(np.where((x>=a)&(x<=b),1/(b-a),0.0))


def uniform_cdf(x: ArrayLike, a: float, b: float) -> float | np.ndarray:
    """Tính clip((x-a)/(b-a),0,1). x là điểm đánh giá thực hoặc mảng thực; a<b hữu hạn là
    tham số vô hướng. Trả float hoặc ndarray float64 cùng shape x. Biên: x<=a cho 0,
    x>=b cho 1. TypeError nếu sai kiểu, ValueError nếu sai miền hoặc NaN. O(N) thời gian
    và bộ nhớ với N phần tử x.
    """
    a,b = _interval(a,b); x = _as_real_array(x,'x',finite=False)
    return _scalar_or_array(np.clip((x-a)/(b-a),0,1))


def expon_pdf(x: ArrayLike, lam: float) -> float | np.ndarray:
    """Tính lam*exp(-lam*x) khi x>=0, 0 nếu x<0. x là điểm đánh giá thực hoặc mảng thực;
    lam>0 hữu hạn là tham số vô hướng. Trả float hoặc ndarray float64 cùng shape x.
    Biên: x=0 cho lam, +inf cho 0. TypeError nếu sai kiểu, ValueError nếu sai miền hoặc
    NaN. O(N) thời gian và bộ nhớ với N phần tử x.
    """
    lam = _rate(lam,True); x = _as_real_array(x,'x',finite=False)
    return _scalar_or_array(np.where(x>=0,lam*np.exp(-lam*np.maximum(x,0)),0.0))


def expon_cdf(x: ArrayLike, lam: float) -> float | np.ndarray:
    """Tính -expm1(-lam*max(x,0)). x là điểm đánh giá thực hoặc mảng thực; lam>0 hữu hạn là
    tham số vô hướng. Trả float hoặc ndarray float64 cùng shape x. Biên: x<=0 cho 0,
    +inf cho 1. TypeError nếu sai kiểu, ValueError nếu sai miền hoặc NaN. O(N) thời gian
    và bộ nhớ với N phần tử x.
    """
    lam = _rate(lam,True); x = _as_real_array(x,'x',finite=False)
    return _scalar_or_array(-np.expm1(-lam*np.maximum(x,0)))

# §7 — Sampling

def sample_uniform(a: float, b: float, size: int | tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Sinh mẫu bằng a+(b-a)*U; a<b hữu hạn. size là int hoặc tuple chiều không âm, rng là
    Generator cung cấp U (và V nếu cần) đều trên [0,1). Trả ndarray float64 theo size,
    cho phép chiều 0. Biên: U=0 cho a. TypeError/ValueError nếu đầu vào sai. O(N+r) thời
    gian kỳ vọng và O(N+r) bộ nhớ với N mẫu, r số chiều.
    """
    a,b = _interval(a,b); size = _validate_size(size); rng = _validate_rng(rng)
    return np.asarray(a+(b-a)*rng.random(size),dtype=np.float64)


def sample_exponential(lam: float, size: int | tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Sinh mẫu bằng -log1p(-U)/lam; lam>0 hữu hạn. size là int hoặc tuple chiều không âm,
    rng là Generator cung cấp U (và V nếu cần) đều trên [0,1). Trả ndarray float64 theo
    size, cho phép chiều 0. Biên: U=0 cho 0. TypeError/ValueError nếu đầu vào sai.
    O(N+r) thời gian kỳ vọng và O(N+r) bộ nhớ với N mẫu, r số chiều.
    """
    lam = _rate(lam,True); size = _validate_size(size); rng = _validate_rng(rng)
    return np.asarray(-np.log1p(-rng.random(size))/lam,dtype=np.float64)


def sample_normal(mu: float, sigma: float, size: int | tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Sinh mẫu bằng Box–Muller: r=sqrt(-2*log(U)), theta=2*pi*V; mu+sigma*r*cos(theta)
    hoặc sin(theta); mu hữu hạn, sigma>0 hữu hạn. size là int hoặc tuple chiều không âm,
    rng là Generator cung cấp U (và V nếu cần) đều trên [0,1). Trả ndarray float64 theo
    size, cho phép chiều 0. Biên: lấy lại U=0, bỏ mẫu dư nếu N lẻ. TypeError/ValueError
    nếu đầu vào sai. O(N+r) thời gian kỳ vọng và O(N+r) bộ nhớ với N mẫu, r số chiều.
    """
    mu,sigma = _normal_params(mu,sigma); size = _validate_size(size); rng = _validate_rng(rng)
    shape = (size,) if isinstance(size,int) else size
    n = math.prod(shape); pairs = (n+1)//2
    u = rng.random(pairs)
    while np.any(u==0):
        mask = u==0; u[mask] = rng.random(int(mask.sum()))
    v = rng.random(pairs); r = np.sqrt(-2*np.log(u)); angle=2*math.pi*v
    z = np.empty(2*pairs); z[::2]=r*np.cos(angle); z[1::2]=r*np.sin(angle)
    return (mu+sigma*z[:n]).reshape(shape)


def sample_mvn(mu: ArrayLike, cov: ArrayLike, size: int | None, rng: np.random.Generator) -> np.ndarray:
    """mu (d,) là kỳ vọng, cov (d,d) đối xứng xác định dương; size=None hoặc số nguyên
    không âm; rng là Generator. Sinh Z chuẩn độc lập rồi X=mu+LZ, cov=L@L.T. Trả float64
    (d,) nếu None, (size,d) nếu nguyên, kể cả (0,d). TypeError/ValueError nếu đầu vào
    sai. O(d³+N*d²) thời gian, O(d²+N*d) bộ nhớ với N số mẫu (None tương ứng 1).
    """
    mu,cov,L = _validate_covariance(mu,cov); rng = _validate_rng(rng)
    if size is None: return mu+L@sample_normal(0,1,mu.size,rng)
    size = _validate_size(size,allow_tuple=False)
    return mu+sample_normal(0,1,(size,mu.size),rng)@L.T

# §8 — Multivariate density

def mvn_logpdf(x: ArrayLike, mu: ArrayLike, cov: ArrayLike) -> float | np.ndarray:
    """x là điểm (d,) hoặc batch (...,d), mu (d,), cov (d,d) SPD, tất cả hữu hạn. Tính
    -d/2*log(2*pi)-sum(log(diag(L)))-sum(z²)/2 với Lz=x-mu bằng thế tiến. Trả float cho
    một điểm, mảng float64 theo shape đầu của batch, kể cả batch rỗng.
    TypeError/ValueError nếu đầu vào sai. O(d³+N*d²) thời gian, O(d²+N*d) bộ nhớ.
    """
    mu,cov,L = _validate_covariance(mu,cov); x = _as_real_array(x,'x')
    if x.ndim<1 or x.shape[-1]!=mu.size: raise ValueError('invalid x shape')
    z = _forward_substitution(L,(x-mu).reshape(-1,mu.size).T)
    result = -0.5*mu.size*math.log(2*math.pi)-np.log(np.diag(L)).sum()-0.5*np.sum(z*z,axis=0)
    return _scalar_or_array(result.reshape(x.shape[:-1]))

# §9 — Discrete random variable

def _support(values: ArrayLike, name: str) -> np.ndarray:
    """values là vector giá trị thực hữu hạn, name dùng báo lỗi. Trả bản sao float64 không
    rỗng, không trùng. TypeError/ValueError nếu sai kiểu, shape hoặc miền. O(N log(N+1))
    thời gian do unique, O(N) bộ nhớ.
    """
    v = _as_real_array(values,name,ndim=1)
    if not v.size or np.unique(v).size!=v.size: raise ValueError('support must be nonempty and unique')
    return v


class DiscreteRV:
    """Finite discrete distribution; values and probabilities are equal-length vectors. Invalid types raise TypeError, invalid tables ValueError."""
    def __init__(self, values: ArrayLike, probabilities: ArrayLike) -> None:
        """values là hỗ trợ thực hữu hạn không trùng, probabilities là vector xác suất cùng
        chiều dài n>0. Sắp xếp hỗ trợ và xác suất tương ứng, lưu bản sao; trả None. Cho
        phép xác suất 0. TypeError/ValueError nếu đầu vào sai. O(n log(n+1)) thời gian,
        O(n) bộ nhớ.
        """
        v = _support(values,'values'); p = _validate_probability_vector(probabilities,'probabilities')
        if v.shape!=p.shape: raise ValueError('incompatible shapes')
        order=np.argsort(v); self.values=v[order]; self.probabilities=p[order]

    def mean(self) -> float:
        """Tính E[X]=sum(x_i*p_i) từ phân phối của self bằng fsum. Trả float; xác suất 0
        không đóng góp. O(n) thời gian và bộ nhớ với n điểm hỗ trợ.
        """
        return math.fsum(self.values*self.probabilities)

    def var(self) -> float:
        """Tính Var(X)=sum(p_i*(x_i-E[X])²) từ self, không dùng hiệu hai moment. Trả float;
        phân phối suy biến cho 0. O(n) thời gian và bộ nhớ.
        """
        return math.fsum(self.probabilities*(self.values-self.mean())**2)

    def std(self) -> float:
        """Tính sqrt(Var(X)) của self, trả float; phương sai 0 cho 0. O(n) thời gian và bộ
        nhớ.
        """
        return math.sqrt(self.var())

    def mode(self) -> np.ndarray:
        """Trả mảng float64 chứa mọi điểm hỗ trợ của self có xác suất cực đại, theo thứ tự
        tăng; giữ mọi mode đồng hạng. O(n) thời gian và bộ nhớ.
        """
        return self.values[self.probabilities==self.probabilities.max()].copy()

    def quantiles(self, alpha: float) -> float:
        """alpha là mức xác suất trong [0,1]. Trả phân vị dưới inf{x:F(x)>=alpha} dạng
        float; alpha=0 trả -inf, alpha=1 trả điểm lớn nhất có khối lượng dương. Tìm nhị
        phân trên hỗ trợ dương, tính tổng tiền tố bằng fsum. TypeError/ValueError nếu
        alpha sai. O(n log(n+1)) thời gian tối đa, O(n) bộ nhớ.
        """
        alpha = _validate_probability(alpha, 'alpha')
        if alpha == 0:
            return -math.inf
        mask = self.probabilities > 0
        v = self.values[mask]
        p = self.probabilities[mask]
        if alpha == 1:
            return float(v[-1])
        # Binary search with accurate sums, without a broad tolerance.
        lo, hi = 0, v.size - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if math.fsum(p[:mid + 1]) >= alpha:
                hi = mid
            else:
                lo = mid + 1
        return float(v[lo])

    def median(self) -> float:
        """Trả phân vị dưới mức 0.5 của self dạng float, kể cả khi trung vị không duy nhất.
        O(n log(n+1)) thời gian tối đa, O(n) bộ nhớ.
        """
        return self.quantiles(0.5)

    def cdf(self, x: ArrayLike) -> float | np.ndarray:
        """x là ngưỡng thực hoặc mảng, cho phép vô cực. Tính F(x)=sum(p_i với x_i<=x) bằng
        tổng tích lũy và tìm nhị phân. Trả float hoặc mảng float64 cùng shape x; dưới hỗ
        trợ cho 0, từ điểm lớn nhất cho 1. TypeError/ValueError nếu x sai hoặc NaN.
        O(n+q log(n+1)) thời gian, O(n+q) bộ nhớ với q ngưỡng.
        """
        x=_as_real_array(x,'x',finite=False)
        c=np.concatenate(([0.0],np.cumsum(self.probabilities))); c[-1]=1.0
        return _scalar_or_array(c[np.searchsorted(self.values,x,side='right')])

    def cv(self) -> float:
        """Tính CV=std/abs(mean) của self, trả float; mean=0 và std>0 trả inf, cả hai bằng
        0 trả nan. O(n) thời gian và bộ nhớ.
        """
        m=self.mean(); s=self.std()
        return s/abs(m) if m else (math.inf if s else math.nan)

# §10 — Joint distribution
class JointDiscrete:
    """Joint finite distribution: unique x/y vectors and joint table shape (len(x),len(y)); invalid types/domains raise TypeError/ValueError."""
    def __init__(self, x_values: ArrayLike, y_values: ArrayLike, joint_probabilities: ArrayLike) -> None:
        """x_values (m,), y_values (n,) là hỗ trợ thực hữu hạn không trùng;
        joint_probabilities (m,n) là bảng xác suất tổng 1. Lưu bản sao, giữ thứ tự, trả
        None; cho phép ô xác suất 0. TypeError/ValueError nếu đầu vào sai. O(m*n+m
        log(m+1)+n log(n+1)) thời gian, O(m*n) bộ nhớ.
        """
        self.x_values=_support(x_values,'x_values'); self.y_values=_support(y_values,'y_values')
        self.joint_probabilities=_validate_probability_table(joint_probabilities,'joint_probabilities',shape=(self.x_values.size,self.y_values.size))

    def marginals(self) -> tuple[np.ndarray, np.ndarray]:
        """Tính p_i=sum_j p_ij và q_j=sum_i p_ij từ self. Trả hai vector float64 theo thứ
        tự hỗ trợ gốc, kể cả biên xác suất 0. O(m*n) thời gian, O(m+n) bộ nhớ phụ.
        """
        return self.joint_probabilities.sum(axis=1),self.joint_probabilities.sum(axis=0)

    def E_XY(self) -> float:
        """Tính E[XY]=sum_ij x_i*y_j*p_ij từ self, trả float; ô xác suất 0 không đóng góp.
        O(m*n) thời gian, O(m+n) bộ nhớ phụ.
        """
        return float(self.x_values@self.joint_probabilities@self.y_values)

    def _centered(self) -> tuple[np.ndarray, np.ndarray]:
        """Trả hai vector x-E[X], y-E[Y] từ self; dùng xác suất biên, kể cả biến hằng.
        O(m*n) thời gian, O(m+n) bộ nhớ phụ.
        """
        p,q=self.marginals(); x=self.x_values; y=self.y_values
        return x-float(x@p),y-float(y@q)

    def cov(self) -> float:
        """Tính Cov(X,Y)=sum_ij p_ij*(x_i-E[X])*(y_j-E[Y]) từ self, trả float; biến hằng
        cho 0 về mặt toán học. O(m*n) thời gian, O(m+n) bộ nhớ phụ.
        """
        x,y=self._centered(); return float(x@self.joint_probabilities@y)

    def _variances(self) -> tuple[float, float]:
        """Trả cặp float Var(X), Var(Y) từ tổng bình phương độ lệch có trọng số biên; biến
        suy biến có phương sai 0 về mặt toán học. O(m*n) thời gian, O(m+n) bộ nhớ phụ.
        """
        x,y=self._centered(); p,q=self.marginals(); return float(x*x@p),float(y*y@q)

    def corr(self) -> float:
        """Tính Cov(X,Y)/sqrt(Var(X)*Var(Y)) từ self, trả float; nếu một phương sai bằng 0
        trả nan. O(m*n) thời gian, O(m+n) bộ nhớ phụ.
        """
        a,b=self._variances(); return self.cov()/math.sqrt(a*b) if a and b else math.nan

    def cond_expectation(self, x: float) -> float:
        """x là giá trị thực hữu hạn trong hỗ trợ X. Trả E[Y|X=x]=sum_j y_j*p_ij/sum_j p_ij
        dạng float. TypeError nếu sai kiểu, ValueError nếu x không có hoặc xác suất biên
        bằng 0. O(m+n) thời gian, O(m) bộ nhớ phụ.
        """
        x=_validate_real(x,'x'); idx=np.flatnonzero(self.x_values==x)
        if not idx.size: raise ValueError('unknown x')
        p=self.joint_probabilities[idx[0]]; total=p.sum()
        if total==0: raise ValueError('zero marginal probability')
        return float(p@self.y_values/total)

    def portfolio_variance(self, s: float) -> float:
        """s là tỷ trọng X trong [0,1], Y có tỷ trọng 1-s. Trả Var(sX+(1-s)Y) bằng tổng
        bình phương độ lệch có trọng số; s=0/1 tương ứng Y/X. TypeError/ValueError nếu s
        sai. O(m*n) thời gian và bộ nhớ.
        """
        s=_validate_probability(s,'s'); x,y=self._centered()
        return float(np.sum(self.joint_probabilities*(s*x[:,None]+(1-s)*y[None,:])**2))

    def min_variance_share(self) -> float:
        """Tìm s tối ưu trong [0,1] bằng clip((Var(Y)-Cov(X,Y))/Var(X-Y),0,1), tính qua độ
        lệch đã định tâm. Trả float, gồm hai biên; ValueError nếu mẫu số bằng 0 (không
        duy nhất). O(m*n) thời gian và bộ nhớ.
        """
        x,y=self._centered(); delta=x[:,None]-y[None,:]; p=self.joint_probabilities
        d=float(np.sum(p*delta**2))
        if d==0: raise ValueError('nonunique optimum')
        return float(np.clip(-np.sum(p*delta*y[None,:])/d,0,1))

# §11 — Bounds

def markov_bound(mu: float, u: float) -> float:
    """mu là kỳ vọng hữu hạn không âm của X>=0, u là ngưỡng hữu hạn dương. Trả min(1,mu/u),
    chặn P(X>=u); mu=0 cho 0. TypeError/ValueError nếu sai đầu vào. O(1).
    """
    mu=_validate_real(mu,'mu'); u=_validate_real(u,'u')
    if mu<0 or u<=0: raise ValueError('invalid mean or threshold')
    return min(1.0,mu/u)


def chebyshev_bound(mu: float, var: float, u: float) -> float:
    """mu là kỳ vọng hữu hạn, var là phương sai hữu hạn không âm, u là độ lệch hữu hạn
    dương. Trả min(1,(var/u)/u), chặn P(|X-mu|>=u); var=0 cho 0. TypeError/ValueError
    nếu sai đầu vào. O(1).
    """
    _validate_real(mu,'mu'); var=_validate_real(var,'var'); u=_validate_real(u,'u')
    if var<0 or u<=0: raise ValueError('invalid variance or threshold')
    return min(1.0,(var/u)/u)


def chernoff_bound_normal(mu: float, sigma: float, u: float) -> float:
    """mu hữu hạn, sigma>0 hữu hạn là tham số chuẩn; u là ngưỡng thực, cho phép vô cực. Trả
    chặn P(X>=u): 1 nếu u<=mu, ngược lại exp(-((u-mu)/sigma)²/2); +inf cho 0.
    TypeError/ValueError nếu sai đầu vào. O(1).
    """
    mu,sigma=_normal_params(mu,sigma); u=_validate_real(u,'u',finite=False)
    if u<=mu: return 1.0
    z=(u-mu)/sigma
    return math.exp(-0.5*z*z)

# §12 — Categorical Naive Bayes
class CategoricalNaiveBayes:
    """Categorical classifier with empirical class priors and additive smoothing alpha>=0. Categories are inferred per feature; unknown categories raise ValueError."""
    def __init__(self, alpha: float = 1.0) -> None:
        """alpha là hệ số làm trơn hữu hạn không âm; alpha=0 không làm trơn. Khởi tạo self
        chưa huấn luyện, trả None. TypeError nếu sai kiểu, ValueError nếu ngoài miền.
        O(1).
        """
        self.alpha=_validate_real(alpha,'alpha')
        if self.alpha<0: raise ValueError('alpha must be nonnegative')

    def fit(self, X: ArrayLike, y: ArrayLike) -> CategoricalNaiveBayes:
        """X (n,f) là bảng đặc trưng phân loại, y (n,) là nhãn, n,f>0. Học prior count_c/n
        và log likelihood log((count_cjv+alpha)/(count_c+alpha*K_j)), K_j là số giá trị
        quan sát của đặc trưng j. Trả self; alpha=0 cho log(0)=-inf. ValueError nếu
        shape sai; dữ liệu phải hỗ trợ np.unique. O((f+1)*n log(n+1)+C*sum(K_j)) thời
        gian, O(n+ C*sum(K_j)+n*f) bộ nhớ tối đa gồm đầu vào chuyển đổi; C số lớp.
        """
        X=np.asarray(X); y=np.asarray(y)
        if X.ndim!=2 or y.ndim!=1 or X.shape[0]!=y.size or not X.size: raise ValueError('invalid training shapes')
        classes, labels=np.unique(y,return_inverse=True); counts=np.bincount(labels)
        categories=[]; tables=[]
        for j in range(X.shape[1]):
            vals, idx=np.unique(X[:,j],return_inverse=True)
            table=np.zeros((classes.size,vals.size))
            np.add.at(table,(labels,idx),1)
            with np.errstate(divide='ignore'):
                tables.append(np.log((table+self.alpha)/(counts[:,None]+self.alpha*vals.size)))
            categories.append(vals)
        self.classes_=classes; self._categories=categories; self._tables=tables
        self._log_prior=np.log(counts/y.size)
        return self

    def predict_log_proba(self, X: ArrayLike) -> np.ndarray:
        """X (q,f) chứa đặc trưng đã biết, f khớp lúc fit. Tính score_c=log prior_c+sum_j
        log likelihood_cj rồi chuẩn hóa bằng log-sum-exp. Trả mảng (q,C) theo classes_,
        kể cả q=0. ValueError nếu chưa fit, sai shape, giá trị lạ hoặc mọi lớp bất khả
        thi. O(sum(K_j)+q*f*C) thời gian kỳ vọng, O(q*C+q+max(K_j)+q*f) bộ nhớ phụ tối
        đa.
        """
        X=np.asarray(X)
        if not hasattr(self,'classes_'): raise ValueError('model is not fitted')
        if X.ndim!=2 or X.shape[1]!=len(self._categories): raise ValueError('invalid prediction shape')
        scores=np.tile(self._log_prior,(X.shape[0],1))
        for j,(vals,table) in enumerate(zip(self._categories,self._tables)):
            mapping={v:i for i,v in enumerate(vals)}
            try: idx=np.array([mapping[v] for v in X[:,j]],dtype=int)
            except KeyError as exc: raise ValueError('unknown category') from exc
            scores+=table[:,idx].T
        if np.any(np.all(np.isneginf(scores),axis=1)): raise ValueError('all classes impossible')
        shifted=scores-np.max(scores,axis=1,keepdims=True)
        return shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """X (q,f) như predict_log_proba. Trả exp(log posterior) dạng mảng (q,C), kể cả
        batch rỗng; lớp bất khả thi có xác suất 0. Ngoại lệ như predict_log_proba. Cùng
        độ phức tạp với predict_log_proba, thêm O(q*C) phép exp.
        """
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: ArrayLike) -> np.ndarray:
        """X (q,f) như predict_log_proba. Trả nhãn gốc classes_[argmax(log posterior)]
        shape (q,), hòa chọn lớp đầu theo classes_; batch rỗng được phép. Ngoại lệ như
        predict_log_proba. Cùng độ phức tạp với predict_log_proba, thêm O(q*C) phép so
        sánh.
        """
        return self.classes_[np.argmax(self.predict_log_proba(X),axis=1)]
