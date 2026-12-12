"""Chương 4 – Tổ hợp và xác suất.

Hàm phân phối tự cài; scipy.stats chỉ dùng trong tests/bài tập để đối chiếu.
Hàm đặc biệt dùng từ thư viện chuẩn Python: math.lgamma, math.erf, math.exp/log.
Quy ước bài giảng: F(x) = P(X ≤ x) (liên tục phải).
"""

import math
from numbers import Real, Integral

import numpy as np

# Sai số kiểm tra tổng xác suất; spec chưa quy định giá trị cụ thể.
_PROB_ATOL = 1e-12


def _validate_integer(value, name, *, minimum=None, maximum=None):
    """Kiểm tra value nguyên, thuộc [minimum, maximum] nếu có giới hạn.

    Trả về int Python. TypeError nếu sai kiểu hoặc bool;
    ValueError nếu ngoài miền. None nghĩa là không đặt giới hạn tương ứng.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside the allowed range")
    return value


def _validate_real(value, name, *, finite=True):
    """Kiểm tra số thực vô hướng, trả về float.

    finite=False cho phép ±inf (ví dụ đối số CDF), không cho NaN.
    TypeError nếu sai kiểu hoặc bool; ValueError nếu không hữu hạn
    khi finite=True, hoặc NaN, hoặc vượt miền biểu diễn float.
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


def _validate_probability(value, name):
    """Kiểm tra 0 <= value <= 1; trả về float, kể cả hai biên.

    TypeError nếu sai kiểu; ValueError nếu ngoài miền hoặc không hữu hạn.
    """
    value = _validate_real(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def _as_real_array(values, name, *, ndim=None, finite=True):
    """Chuyển dữ liệu số thực thành bản sao ndarray float64, giữ shape.

    ndim: số chiều yêu cầu hoặc None. finite=False cho phép ±inf.
    TypeError nếu chứa kiểu không phải số thực; ValueError nếu shape
    không hợp lệ, chứa NaN hoặc vô cực khi yêu cầu hữu hạn.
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


def _validate_probability_vector(values, name):
    """Trả về vector float64 không rỗng, 0 <= p_i <= 1, sum(p_i)=1.

    Không chuẩn hóa đầu vào. TypeError nếu sai kiểu; ValueError nếu
    sai shape, miền xác suất hoặc tổng lệch 1 quá _PROB_ATOL.
    """
    p = _as_real_array(values, name, ndim=1)
    if p.size == 0 or np.any((p < 0) | (p > 1)):
        raise ValueError(f"{name} must be a nonempty probability vector")
    if not math.isclose(math.fsum(p), 1.0, rel_tol=0.0, abs_tol=_PROB_ATOL):
        raise ValueError(f"{name} must sum to 1")
    return p


def _validate_probability_table(values, name, *, shape=None, conditional=False):
    """Trả về bảng xác suất float64 hai chiều không rỗng.

    conditional=True: tổng từng hàng bằng 1; False: tổng toàn bảng bằng 1.
    shape: kích thước yêu cầu hoặc None. Không tự chuẩn hóa.
    TypeError nếu sai kiểu; ValueError nếu sai shape, miền hoặc tổng.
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


def _validate_rng(rng):
    """Trả về chính Generator được truyền vào; TypeError nếu sai kiểu.

    Không tạo generator mới, không thay đổi seed hoặc trạng thái RNG.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return rng


def _validate_size(size, *, allow_tuple=True):
    """Trả về int hoặc tuple[int, ...] gồm các kích thước không âm.

    allow_tuple=False chỉ nhận số nguyên. Cho phép kích thước 0.
    TypeError nếu sai kiểu/bool; ValueError nếu có chiều âm.
    """
    if allow_tuple and isinstance(size, tuple):
        return tuple(_validate_integer(v, "size dimension", minimum=0) for v in size)
    return _validate_integer(size, "size", minimum=0)


def _validate_covariance(mu, cov):
    """Kiểm tra mu shape (d,), cov shape (d,d), đối xứng xác định dương.

    Trả về (mu, cov, L) dạng float64, với cov = L @ L.T (Cholesky).
    TypeError nếu sai kiểu; ValueError nếu sai shape, không hữu hạn,
    không đối xứng hoặc không xác định dương. Không sửa dữ liệu gốc.
    """
    mu = _as_real_array(mu, "mu", ndim=1)
    cov = _as_real_array(cov, "cov", ndim=2)
    if mu.size == 0 or cov.shape != (mu.size, mu.size):
        raise ValueError("mu and cov have incompatible shapes")
    if not np.array_equal(cov, cov.T):
        raise ValueError("cov must be symmetric")
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("cov must be positive definite") from exc
    return mu, cov, L

# §3 — Combinatorics

def permutations(n):
    """Return n! as Python int for nonnegative integer n; TypeError for wrong type, ValueError for negative n."""
    return math.factorial(_validate_integer(n, 'n', minimum=0))


def _nk(n, k):
    """Validate integer n >= 0 and 0 <= k <= n; return both as ints."""
    n = _validate_integer(n, 'n', minimum=0)
    return n, _validate_integer(k, 'k', minimum=0, maximum=n)


def arrangements(n, k):
    """Return n!/(n-k)! as int by multiplication; invalid types raise TypeError, invalid domain ValueError."""
    n, k = _nk(n, k)
    return math.prod(range(n-k+1, n+1))


def comb(n, k):
    """Return exact integer C(n,k) using C(n,i)=C(n,i-1)*(n-i+1)//i; TypeError for nonintegers, ValueError outside 0<=k<=n."""
    n, k = _nk(n, k)
    k = min(k, n-k)
    result = 1
    for i in range(1, k+1):
        result = result*(n-i+1)//i
    return result


def log_comb(n, k):
    """Return float ln C(n,k) via lgamma differences; TypeError for nonintegers, ValueError outside 0<=k<=n."""
    n, k = _nk(n, k)
    k = min(k, n-k)
    return 0.0 if k == 0 else math.lgamma(n+1)-math.lgamma(n-k+1)-math.lgamma(k+1)

# §4 — Bayes

def _bayes_inputs(priors, likelihoods):
    """Validate prior vector and conditional probability rows; return float64 arrays."""
    p = _validate_probability_vector(priors, 'priors')
    l = _validate_probability_table(likelihoods, 'likelihoods', conditional=True)
    if l.shape[0] != p.size:
        raise ValueError('incompatible prior and likelihood shapes')
    return p, l


def total_probability(priors, likelihoods):
    """Return shape (n,) prior-weighted likelihood sums for priors (m,) and likelihoods (m,n); TypeError for types, ValueError for invalid tables."""
    p, l = _bayes_inputs(priors, likelihoods)
    return p @ l


def bayes_posterior(priors, likelihoods, evidence):
    """Return posterior vector p_i*l_i,e / sum(p*l_e); evidence is a column index. TypeError for types, ValueError for invalid inputs or zero evidence probability."""
    p, l = _bayes_inputs(priors, likelihoods)
    e = _validate_integer(evidence, 'evidence', minimum=0, maximum=l.shape[1]-1)
    with np.errstate(divide='ignore'):
        logw = np.log(p)+np.log(l[:, e])
    if np.all(np.isneginf(logw)):
        raise ValueError('zero evidence probability')
    w = np.exp(logw-np.max(logw))
    return w/w.sum()


def simulate_bayes(priors, likelihoods, evidence, n_samples, rng):
    """Draw hypotheses then conditional observations using rng.random; return (posterior frequencies, accepted int count). TypeError for types, ValueError for invalid inputs or no accepted samples."""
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

def _binom_inputs(n,p):
    return _validate_integer(n,'n',minimum=0), _validate_probability(p,'p')


def most_likely_successes(n, p):
    """Return ascending tuple of binomial modes using (n+1)*p; TypeError for types, ValueError for invalid n or p."""
    n,p = _binom_inputs(n,p)
    if n == 0 or p == 0: return (0,)
    if p == 1: return (n,)
    a = (n+1)*p
    r = round(a)
    if 1 <= r <= n and abs(a-r) <= 2*math.ulp(a): return (r-1,r)
    return (min(n,math.floor(a)),)


def binom_pmf(n, p, k):
    """Return C(n,k)*p**k*(1-p)**(n-k) in log space; zero outside support. TypeError for types, ValueError for invalid n,p."""
    n,p = _binom_inputs(n,p); k = _validate_integer(k,'k')
    if not 0 <= k <= n: return 0.0
    if p == 0 or p == 1: return float(k == (n if p == 1 else 0))
    return min(1.0, math.exp(log_comb(n,k)+k*math.log(p)+(n-k)*math.log1p(-p)))


def binom_cdf(n, p, x):
    """Return sum of binomial masses through floor(x), with exact support boundaries; TypeError for types, ValueError for invalid n,p or NaN x."""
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


def hypergeom_pmf(n, M, N, k):
    """Return C(M,k)*C(N-M,n-k)/C(N,n) as float; n sample size, M successes, N population. Nonintegral or unsupported k returns zero; invalid population parameters raise TypeError/ValueError."""
    N = _validate_integer(N,'N',minimum=1)
    M = _validate_integer(M,'M',minimum=0,maximum=N)
    n = _validate_integer(n,'n',minimum=0,maximum=N)
    if isinstance(k,(bool,np.bool_)): raise TypeError('k must not be bool')
    k = _validate_real(k,'k',finite=False)
    if not k.is_integer() or not max(0,n+M-N)<=k<=min(n,M): return 0.0
    k = int(k)
    return comb(M,k)*comb(N-M,n-k)/comb(N,n)


def _rate(lam, positive=False):
    lam = _validate_real(lam,'lam')
    if lam < 0 or (positive and lam == 0): raise ValueError('invalid rate')
    return lam


def poisson_pmf(lam, k):
    """Return exp(-lam)*lam**k/k! using logarithms; lam finite nonnegative, k nonnegative integer. Invalid types/domains raise TypeError/ValueError."""
    lam = _rate(lam); k = _validate_integer(k,'k',minimum=0)
    if lam == 0: return float(k==0)
    return math.exp(-lam+k*math.log(lam)-math.lgamma(k+1))


def poisson_cdf(lam, x):
    """Return sum of Poisson masses through floor(x); negative x gives zero, +inf gives one. Invalid types/domains raise TypeError/ValueError."""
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


def poisson_mode(lam):
    """Return tuple of Poisson modes: floor(lam), or two adjacent modes for positive integral lam; invalid rate raises TypeError/ValueError."""
    lam = _rate(lam); k = math.floor(lam)
    return (k-1,k) if lam>0 and lam.is_integer() else (k,)

# §6 — Continuous distributions

def _normal_params(mu,sigma):
    mu = _validate_real(mu,'mu'); sigma = _validate_real(sigma,'sigma')
    if sigma<=0: raise ValueError('sigma must be positive')
    return mu,sigma


def _scalar_or_array(y):
    return float(y) if np.ndim(y)==0 else np.asarray(y,dtype=np.float64)


def normal_pdf(x, mu, sigma):
    """Return exp(-z²/2)/(sigma*sqrt(2*pi)), z=(x-mu)/sigma. Scalar x -> float; array x -> same shape; scalar parameters. Invalid types/domains raise TypeError/ValueError."""
    mu,sigma = _normal_params(mu,sigma); x = _as_real_array(x,'x',finite=False)
    with np.errstate(over='ignore',under='ignore'):
        return _scalar_or_array(np.exp(-0.5*((x-mu)/sigma)**2)/math.sqrt(2*math.pi)/sigma)


def normal_cdf(x, mu, sigma):
    """Return 0.5*erfc(-(x-mu)/(sigma*sqrt(2))) for stable tails. Scalar x -> float, array -> same shape. Invalid types/domains raise TypeError/ValueError."""
    mu,sigma = _normal_params(mu,sigma); x = _as_real_array(x,'x',finite=False)
    z = (x-mu)/sigma
    return _scalar_or_array(np.vectorize(lambda t: 0.5*math.erfc(-t/math.sqrt(2)),otypes=[float])(z))


def _interval(a,b):
    a = _validate_real(a,'a'); b = _validate_real(b,'b')
    if a>=b: raise ValueError('a must be less than b')
    return a,b


def uniform_pdf(x, a, b):
    """Return 1/(b-a) on [a,b], zero outside; scalar x -> float, array -> same shape. Invalid types/domains raise TypeError/ValueError."""
    a,b = _interval(a,b); x = _as_real_array(x,'x',finite=False)
    return _scalar_or_array(np.where((x>=a)&(x<=b),1/(b-a),0.0))


def uniform_cdf(x, a, b):
    """Return clipped (x-a)/(b-a), scalar or same-shape array. Invalid types/domains raise TypeError/ValueError."""
    a,b = _interval(a,b); x = _as_real_array(x,'x',finite=False)
    return _scalar_or_array(np.clip((x-a)/(b-a),0,1))


def expon_pdf(x, lam):
    """Return lam*exp(-lam*x) for x>=0, else zero; scalar or same-shape array. Invalid types/domains raise TypeError/ValueError."""
    lam = _rate(lam,True); x = _as_real_array(x,'x',finite=False)
    return _scalar_or_array(np.where(x>=0,lam*np.exp(-lam*np.maximum(x,0)),0.0))


def expon_cdf(x, lam):
    """Return -expm1(-lam*x) for x>=0, else zero; scalar or same-shape array. Invalid types/domains raise TypeError/ValueError."""
    lam = _rate(lam,True); x = _as_real_array(x,'x',finite=False)
    return _scalar_or_array(-np.expm1(-lam*np.maximum(x,0)))

# §7 — Sampling

def sample_uniform(a, b, size, rng):
    """Return float64 array of shape size via a+(b-a)*U; rng must be Generator. Invalid types/domains raise TypeError/ValueError."""
    a,b = _interval(a,b); size = _validate_size(size); rng = _validate_rng(rng)
    return np.asarray(a+(b-a)*rng.random(size),dtype=np.float64)


def sample_exponential(lam, size, rng):
    """Return float64 array of shape size via -log1p(-U)/lam; U=0 gives zero. Invalid types/domains raise TypeError/ValueError."""
    lam = _rate(lam,True); size = _validate_size(size); rng = _validate_rng(rng)
    return np.asarray(-np.log1p(-rng.random(size))/lam,dtype=np.float64)


def sample_normal(mu, sigma, size, rng):
    """Return float64 array of shape size using paired Box–Muller transforms; resample zero U1. Invalid types/domains raise TypeError/ValueError."""
    mu,sigma = _normal_params(mu,sigma); size = _validate_size(size); rng = _validate_rng(rng)
    shape = (size,) if isinstance(size,int) else size
    n = math.prod(shape); pairs = (n+1)//2
    u = rng.random(pairs)
    while np.any(u==0):
        mask = u==0; u[mask] = rng.random(int(mask.sum()))
    v = rng.random(pairs); r = np.sqrt(-2*np.log(u)); angle=2*math.pi*v
    z = np.empty(2*pairs); z[::2]=r*np.cos(angle); z[1::2]=r*np.sin(angle)
    return (mu+sigma*z[:n]).reshape(shape)


def sample_mvn(mu, cov, size, rng):
    """Return mu+LZ with cov=L L.T; size=None -> (d,), integer size -> (size,d). Invalid types/domains raise TypeError/ValueError."""
    mu,cov,L = _validate_covariance(mu,cov); rng = _validate_rng(rng)
    if size is None: return mu+L@sample_normal(0,1,mu.size,rng)
    size = _validate_size(size,allow_tuple=False)
    return mu+sample_normal(0,1,(size,mu.size),rng)@L.T

# §8 — Multivariate density

def mvn_logpdf(x, mu, cov):
    """Return -d/2*log(2*pi)-sum(log(diag(L)))-||solve(L,x-mu)||²/2. x shape (...,d) -> leading shape, point -> float. Invalid types/domains raise TypeError/ValueError."""
    mu,cov,L = _validate_covariance(mu,cov); x = _as_real_array(x,'x')
    if x.ndim<1 or x.shape[-1]!=mu.size: raise ValueError('invalid x shape')
    z = np.linalg.solve(L,(x-mu).reshape(-1,mu.size).T)
    result = -0.5*mu.size*math.log(2*math.pi)-np.log(np.diag(L)).sum()-0.5*np.sum(z*z,axis=0)
    return _scalar_or_array(result.reshape(x.shape[:-1]))

# §9 — Discrete random variable

def _support(values,name):
    v = _as_real_array(values,name,ndim=1)
    if not v.size or np.unique(v).size!=v.size: raise ValueError('support must be nonempty and unique')
    return v


class DiscreteRV:
    """Finite discrete distribution; values and probabilities are equal-length vectors. Invalid types raise TypeError, invalid tables ValueError."""
    def __init__(self, values, probabilities):
        v = _support(values,'values'); p = _validate_probability_vector(probabilities,'probabilities')
        if v.shape!=p.shape: raise ValueError('incompatible shapes')
        order=np.argsort(v); self.values=v[order]; self.probabilities=p[order]

    def mean(self):
        """Return float E[X]=sum(x*p)."""
        return math.fsum(self.values*self.probabilities)

    def var(self):
        """Return float Var(X)=sum(p*(x-E[X])²), avoiding cancellation."""
        return math.fsum(self.probabilities*(self.values-self.mean())**2)

    def std(self):
        """Return float sqrt(Var(X))."""
        return math.sqrt(self.var())

    def mode(self):
        """Return array of all support values attaining maximum probability."""
        return self.values[self.probabilities==self.probabilities.max()].copy()

    def quantiles(self, alpha):
        """Return the lower quantile; alpha=0 gives -inf, alpha=1 the largest positive-mass value.

        Use accurately rounded prefix sums to avoid cumulative rounding drift.
        Invalid alpha raises TypeError or ValueError.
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

    def median(self):
        """Return float lower quantile at 0.5."""
        return self.quantiles(0.5)

    def cdf(self,x):
        """Return sum of masses at values <= x; scalar or same-shape array. Invalid x raises TypeError/ValueError."""
        x=_as_real_array(x,'x',finite=False)
        c=np.concatenate(([0.0],np.cumsum(self.probabilities))); c[-1]=1.0
        return _scalar_or_array(c[np.searchsorted(self.values,x,side='right')])

    def cv(self):
        """Return std/abs(mean); zero mean -> inf if std>0, otherwise nan."""
        m=self.mean(); s=self.std()
        return s/abs(m) if m else (math.inf if s else math.nan)

# §10 — Joint distribution
class JointDiscrete:
    """Joint finite distribution: unique x/y vectors and joint table shape (len(x),len(y)); invalid types/domains raise TypeError/ValueError."""
    def __init__(self,x_values,y_values,joint_probabilities):
        self.x_values=_support(x_values,'x_values'); self.y_values=_support(y_values,'y_values')
        self.joint_probabilities=_validate_probability_table(joint_probabilities,'joint_probabilities',shape=(self.x_values.size,self.y_values.size))

    def marginals(self):
        """Return pair of probability vectors in original x/y order, by row and column sums."""
        return self.joint_probabilities.sum(axis=1),self.joint_probabilities.sum(axis=0)

    def E_XY(self):
        """Return float sum(x_i*y_j*p_ij)."""
        return float(self.x_values@self.joint_probabilities@self.y_values)

    def _centered(self):
        p,q=self.marginals(); x=self.x_values; y=self.y_values
        return x-float(x@p),y-float(y@q)

    def cov(self):
        """Return float covariance via centered product expectation."""
        x,y=self._centered(); return float(x@self.joint_probabilities@y)

    def _variances(self):
        x,y=self._centered(); p,q=self.marginals(); return float(x*x@p),float(y*y@q)

    def corr(self):
        """Return covariance divided by product of standard deviations; zero variance -> nan."""
        a,b=self._variances(); return self.cov()/math.sqrt(a*b) if a and b else math.nan

    def cond_expectation(self,x):
        """Return E[Y|X=x] from the corresponding row; TypeError for wrong type, ValueError for absent x or zero marginal."""
        x=_validate_real(x,'x'); idx=np.flatnonzero(self.x_values==x)
        if not idx.size: raise ValueError('unknown x')
        p=self.joint_probabilities[idx[0]]; total=p.sum()
        if total==0: raise ValueError('zero marginal probability')
        return float(p@self.y_values/total)

    def portfolio_variance(self,s):
        """Return variance of sX+(1-s)Y; s in [0,1], invalid s raises TypeError/ValueError."""
        s=_validate_probability(s,'s'); x,y=self._centered()
        return float(np.sum(self.joint_probabilities*(s*x[:,None]+(1-s)*y[None,:])**2))

    def min_variance_share(self):
        """Return clipped (Var(Y)-Cov(X,Y))/Var(X-Y); ValueError for nonunique optimum."""
        x,y=self._centered(); delta=x[:,None]-y[None,:]; p=self.joint_probabilities
        d=float(np.sum(p*delta**2))
        if d==0: raise ValueError('nonunique optimum')
        return float(np.clip(-np.sum(p*delta*y[None,:])/d,0,1))

# §11 — Bounds

def markov_bound(mu,u):
    """Return min(1,mu/u) for nonnegative mean mu and positive u; invalid types/domains raise TypeError/ValueError."""
    mu=_validate_real(mu,'mu'); u=_validate_real(u,'u')
    if mu<0 or u<=0: raise ValueError('invalid mean or threshold')
    return min(1.0,mu/u)


def chebyshev_bound(mu,var,u):
    """Return min(1,var/u²) for finite mean mu, nonnegative variance var, positive threshold u; invalid types/domains raise TypeError/ValueError."""
    _validate_real(mu,'mu'); var=_validate_real(var,'var'); u=_validate_real(u,'u')
    if var<0 or u<=0: raise ValueError('invalid variance or threshold')
    return min(1.0,(var/u)/u)


def chernoff_bound_normal(mu,sigma,u):
    """Return 1 for u<=mu, otherwise exp(-((u-mu)/sigma)²/2); invalid types/domains raise TypeError/ValueError."""
    mu,sigma=_normal_params(mu,sigma); u=_validate_real(u,'u',finite=False)
    if u<=mu: return 1.0
    z=(u-mu)/sigma
    return math.exp(-0.5*z*z)

# §12 — Categorical Naive Bayes
class CategoricalNaiveBayes:
    """Categorical classifier with empirical class priors and additive smoothing alpha>=0. Categories are inferred per feature; unknown categories raise ValueError."""
    def __init__(self,alpha=1.0):
        self.alpha=_validate_real(alpha,'alpha')
        if self.alpha<0: raise ValueError('alpha must be nonnegative')

    def fit(self,X,y):
        """Learn class priors and log((count+alpha)/(class_count+alpha*K)); X (n,f), y (n,). Return self; ValueError for invalid shapes/categories."""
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

    def predict_log_proba(self,X):
        """Return normalized log posterior (n,classes) using log-sum-exp. ValueError if unfitted, invalid shape, unknown category or all classes impossible."""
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

    def predict_proba(self,X):
        """Return posterior probability matrix (n,classes); errors as predict_log_proba."""
        return np.exp(self.predict_log_proba(X))

    def predict(self,X):
        """Return original class labels of maximum posterior, shape (n,); errors as predict_log_proba."""
        return self.classes_[np.argmax(self.predict_log_proba(X),axis=1)]
