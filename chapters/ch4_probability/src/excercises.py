"""Minh họa chương 4 và lời giải các bài tự đặt.
Chạy từ thư mục gốc: python -m chapters.ch4_probability.src.excercises
Không thay thế unit tests; các thuật toán dùng chung nằm trong mlmath.ch4.
"""

import math
import numpy as np
from mlmath import ch4

def counting_demo():
    """Minh họa hoán vị, chỉnh hợp, tổ hợp và nhị thức."""
    print('Hoán vị 5:', ch4.permutations(5))
    print('Chỉnh hợp 5, 2:', ch4.arrangements(5, 2))
    print('Tổ hợp 5, 2:', ch4.comb(5, 2))
    print('P(Bin(5, 0.5) = 2):', ch4.binom_pmf(5, .5, 2))
    print('log C(10000, 5000):', ch4.log_comb(10000, 5000))

def bayes_demo(priors, likelihoods, evidence, n_samples, rng):
    """Đối chiếu xác suất toàn phần và hậu nghiệm với Monte Carlo."""
    total = ch4.total_probability(priors, likelihoods)
    exact = ch4.bayes_posterior(priors, likelihoods, evidence)
    estimated, accepted = ch4.simulate_bayes(
        priors, likelihoods, evidence, n_samples, rng)
    print('P(evidence) lý thuyết:', total[evidence])
    print('P(evidence) mô phỏng:', accepted / n_samples)
    print('Hậu nghiệm lý thuyết:', exact)
    print('Hậu nghiệm mô phỏng:', estimated)
    print('Sai số tuyệt đối:', np.abs(estimated - exact))
    print('Số mẫu phù hợp:', accepted)
    return total, exact, estimated, accepted

def example_vd2(rng):
    """VD2: xác suất sản phẩm không đạt và nguồn phân xưởng."""
    return bayes_demo(np.array([4, 5, 4]) / 13,
                      [[.6, .4], [.7, .3], [.75, .25]], 1, 200_000, rng)

def example_vd3():
    """VD3: 10 câu, 5 lựa chọn; đúng +10, sai -2."""
    modes = ch4.most_likely_successes(10, .2)
    print('Số câu đúng có xác suất lớn nhất:', modes)
    print('Điểm tương ứng:', [12*k - 20 for k in modes])

def example_vd5():
    """VD5: đặc trưng của biến ngẫu nhiên rời rạc."""
    rv = ch4.DiscreteRV([-15, -10, 0, 10, 20, 30],
                        [.05, .05, .1, .25, .45, .1])
    print('Kỳ vọng:', rv.mean(), 'Phương sai:', rv.var())
    print('Độ lệch chuẩn:', rv.std(), 'Mode:', rv.mode())
    print('Trung vị:', rv.median(), 'CV:', rv.cv())
    print('P(X > 10):', 1 - rv.cdf(10))

def example_vd12():
    """VD12: tuổi thọ trung bình 4 năm, bảo hành 1 năm."""
    p = ch4.expon_cdf(1., .25)
    print('Xác suất hỏng trong năm đầu:', p)
    print('Lợi nhuận kỳ vọng:', 180 - 300*p)
    print('Thời hạn ứng với xác suất hỏng 20%:', -4*math.log(.8))

def example_vd16(rng):
    """VD16: phân phối đồng thời và phương sai danh mục."""
    x = np.array([-10, 0, 10, 20])
    y = np.array([6, 8, 10])
    p = np.array([[0, 0, .1], [0, .1, .1], [.1, .3, 0], [.1, .2, 0]])
    joint = ch4.JointDiscrete(x, y, p)
    s = joint.min_variance_share()
    cdf = np.cumsum(p.ravel()); cdf[-1] = 1.
    indices = np.searchsorted(cdf, rng.random(400_000), side='right')
    samples = s*x[indices // y.size] + (1-s)*y[indices % y.size]
    print('Phân phối biên:', joint.marginals())
    print('Cov:', joint.cov(), 'Corr:', joint.corr())
    print('Tỷ trọng tối ưu:', s, '; đáp án:', 48/533)
    print('Phương sai lý thuyết:', joint.portfolio_variance(s))
    print('Phương sai mô phỏng:', samples.var())

def distribution_demo(rng):
    """Minh họa các phân phối và phương pháp sinh mẫu trong spec."""
    print('Poisson PMF/CDF/mode:', ch4.poisson_pmf(3, 2), ch4.poisson_cdf(3, 2), ch4.poisson_mode(3))
    print('Chuẩn PDF/CDF tại 0:', ch4.normal_pdf(0, 0, 1), ch4.normal_cdf(0, 0, 1))
    print('Đều PDF/CDF tại 1:', ch4.uniform_pdf(1, 0, 4), ch4.uniform_cdf(1, 0, 4))
    print('Mũ PDF/CDF tại 1:', ch4.expon_pdf(1, .25), ch4.expon_cdf(1, .25))
    for name, samples in [('Đều', ch4.sample_uniform(0, 4, 100_000, rng)),
                          ('Mũ', ch4.sample_exponential(.25, 100_000, rng)),
                          ('Chuẩn', ch4.sample_normal(0, 1, 100_000, rng))]:
        print(name, 'trung bình/phương sai mẫu:', samples.mean(), samples.var())
    mu = [1., -2., .5]
    cov = [[4., 1.2, .5], [1.2, 2., .3], [.5, .3, 1.]]
    samples = ch4.sample_mvn(mu, cov, 100_000, rng)
    print('MVN trung bình mẫu:', samples.mean(axis=0))
    print('MVN hiệp phương sai mẫu:', np.cov(samples, rowvar=False))
    print('MVN logpdf tại mu:', ch4.mvn_logpdf(mu, mu, cov))
    print('Markov:', ch4.markov_bound(2, 5))
    print('Chebyshev:', ch4.chebyshev_bound(0, 1, 3))
    print('Chernoff chuẩn:', ch4.chernoff_bound_normal(0, 1, 3))

def problem1_hypergeom(rng):
    """Bài cơ bản: hộp 20 sản phẩm, 6 lỗi; lấy 5 không hoàn lại."""
    exact = np.array([ch4.hypergeom_pmf(5, 6, 20, k) for k in range(6)])
    # Mỗi lượt lấy phần tử có xác suất lỗi bằng số lỗi còn lại / số còn lại.
    trials = 200_000
    remaining = np.full(trials, 6)
    counts = np.zeros(trials, dtype=int)
    for j in range(5):
        defective = rng.random(trials) < remaining / (20-j)
        counts += defective
        remaining -= defective
    empirical = np.bincount(counts, minlength=6) / trials
    print('P(đúng 2 lỗi):', exact[2], '; đáp án:', 455/1292)
    print('P(ít nhất 1 lỗi):', 1-exact[0], '; đáp án:', 6751/7752)
    print('k | lý thuyết | mô phỏng | sai số tuyệt đối')
    for k, (p, q) in enumerate(zip(exact, empirical)):
        print(f'{k} | {p:.8f} | {q:.8f} | {abs(p-q):.8f}')
    return exact, empirical

def problem1b_spam_bayes(rng):
    """Bài bổ sung: tỷ lệ spam 20%, gắn cờ đúng 90%, nhầm 5%."""
    return bayes_demo([.2, .8], [[.9, .1], [.05, .95]], 0, 250_000, rng)

def problem2_naive_bayes():
    """Bài ML: phân loại thư với ba đặc trưng nhị phân, 1=spam."""
    X = np.array([[1,1,1], [1,1,0], [1,0,1], [0,1,1],
                  [0,0,0], [0,1,0], [1,0,0], [0,0,1]])
    y = np.array([1,1,1,1,0,0,0,0])
    q = np.array([[1,1,0]])
    for alpha, expected in [(1., [1/3, 2/3]), (0., [1/4, 3/4])]:
        model = ch4.CategoricalNaiveBayes(alpha).fit(X, y)
        print('alpha:', alpha, 'P(thường, spam):', model.predict_proba(q)[0])
        print('Đáp án tính tay:', expected, 'Nhãn:', model.predict(q)[0])

def main():
    """Chạy minh họa và bài tự đặt với seed cố định."""
    tasks = [('Tổ hợp và nhị thức', counting_demo), ('VD2', example_vd2),
             ('VD3', example_vd3), ('VD5', example_vd5), ('VD12', example_vd12),
             ('VD16', example_vd16), ('Các phân phối', distribution_demo),
             ('Bài 1', problem1_hypergeom), ('Bài 1b', problem1b_spam_bayes),
             ('Bài 2', problem2_naive_bayes)]
    stochastic = {example_vd2, example_vd16, distribution_demo,
                  problem1_hypergeom, problem1b_spam_bayes}
    for title, task in tasks:
        print('\n===', title, '===')
        if task in stochastic:
            task(np.random.default_rng(2026))
        else:
            task()

if __name__ == '__main__':
    main()
