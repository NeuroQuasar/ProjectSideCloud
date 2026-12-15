"""Statistics calculator: descriptive statistics, regression, correlation,
probability distributions, z-scores and confidence intervals."""

from __future__ import annotations

import math
import statistics as st
from collections import Counter

from ._shell import Shell, parse_numbers
from .expression import CalculatorError


def _data(values) -> list[float]:
    data = list(values)
    if not data:
        raise CalculatorError("Enter at least one number")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in data):
        raise CalculatorError("Data must be numbers")
    return data


def quartiles(values):
    data = sorted(_data(values))
    if len(data) < 2:
        return data[0], data[0], data[0]
    q1, q2, q3 = st.quantiles(data, n=4, method="inclusive")
    return q1, q2, q3


def describe(values) -> dict:
    """Count, mean, median, mode, spread, quartiles, skewness."""
    data = _data(values)
    n = len(data)
    mean = st.fmean(data)
    counts = Counter(data)
    top = max(counts.values())
    modes = sorted(v for v, c in counts.items() if c == top) if top > 1 else "none (all values unique)"
    q1, q2, q3 = quartiles(data)
    info = {
        "count": n,
        "sum": math.fsum(data),
        "mean": mean,
        "median": st.median(data),
        "mode": modes,
        "min": min(data),
        "max": max(data),
        "range": max(data) - min(data),
        "Q1": q1,
        "Q3": q3,
        "IQR": q3 - q1,
        "population variance": st.pvariance(data),
        "population std dev": st.pstdev(data),
    }
    if n > 1:
        info["sample variance"] = st.variance(data)
        info["sample std dev"] = st.stdev(data)
        info["standard error"] = st.stdev(data) / math.sqrt(n)
        sd = st.pstdev(data)
        if sd > 0:
            info["skewness"] = sum((x - mean) ** 3 for x in data) / (n * sd**3)
    if all(x > 0 for x in data):
        info["geometric mean"] = st.geometric_mean(data)
        info["harmonic mean"] = st.harmonic_mean(data)
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    outliers = [x for x in data if x < lo or x > hi]
    info["outliers (1.5×IQR)"] = outliers or "none"
    return info


def linear_regression(xs, ys) -> dict:
    """Least-squares line y = slope·x + intercept with r and r²."""
    xs, ys = _data(xs), _data(ys)
    if len(xs) != len(ys):
        raise CalculatorError("x and y need the same number of values")
    if len(xs) < 2:
        raise CalculatorError("Need at least two points")
    if len(set(xs)) == 1:
        raise CalculatorError("x values must not all be equal")
    slope, intercept = st.linear_regression(xs, ys)
    r = st.correlation(xs, ys) if len(set(ys)) > 1 else 1.0
    return {"slope": slope, "intercept": intercept, "r": r, "r²": r * r,
            "equation": f"y = {slope:.6g}x + {intercept:.6g}".replace("+ -", "- ")}


def polynomial_regression(xs, ys, degree: int) -> list[float]:
    """Least-squares polynomial coefficients [c0, c1, ..., c_degree]."""
    from .matrix import solve

    xs, ys = _data(xs), _data(ys)
    degree = int(degree)
    if len(xs) != len(ys) or len(xs) <= degree:
        raise CalculatorError("Need more points than the degree, and equal-length lists")
    a = [[sum(x ** (i + j) for x in xs) for j in range(degree + 1)] for i in range(degree + 1)]
    b = [sum(y * x**i for x, y in zip(xs, ys)) for i in range(degree + 1)]
    return [float(c) for c in solve(a, b)]


def zscore(x, mean, sd) -> float:
    if sd <= 0:
        raise CalculatorError("Standard deviation must be positive")
    return (x - mean) / sd


def normal(x, mean=0.0, sd=1.0) -> dict:
    if sd <= 0:
        raise CalculatorError("Standard deviation must be positive")
    dist = st.NormalDist(mean, sd)
    return {"pdf": dist.pdf(x), "P(X <= x)": dist.cdf(x), "P(X > x)": 1 - dist.cdf(x), "z": (x - mean) / sd}


def normal_between(a, b, mean=0.0, sd=1.0) -> float:
    dist = st.NormalDist(mean, sd)
    return dist.cdf(b) - dist.cdf(a)


def inverse_normal(p, mean=0.0, sd=1.0) -> float:
    if not 0 < p < 1:
        raise CalculatorError("Probability must be between 0 and 1")
    return st.NormalDist(mean, sd).inv_cdf(p)


def binomial(k, n, p) -> dict:
    k, n = int(k), int(n)
    if not (0 <= k <= n) or not 0 <= p <= 1:
        raise CalculatorError("Need 0 <= k <= n and 0 <= p <= 1")
    pmf = lambda i: math.comb(n, i) * p**i * (1 - p) ** (n - i)  # noqa: E731
    cdf = math.fsum(pmf(i) for i in range(k + 1))
    return {"P(X = k)": pmf(k), "P(X <= k)": min(1.0, cdf), "P(X > k)": max(0.0, 1 - cdf),
            "mean": n * p, "std dev": math.sqrt(n * p * (1 - p))}


def poisson(k, lam) -> dict:
    k = int(k)
    if k < 0 or lam <= 0:
        raise CalculatorError("Need k >= 0 and λ > 0")
    pmf = lambda i: math.exp(-lam + i * math.log(lam) - math.lgamma(i + 1))  # noqa: E731
    cdf = math.fsum(pmf(i) for i in range(k + 1))
    return {"P(X = k)": pmf(k), "P(X <= k)": min(1.0, cdf), "P(X > k)": max(0.0, 1 - cdf)}


def _t_critical(confidence, df):
    """Two-sided Student-t critical value by bisection on the t CDF."""
    def t_cdf(t):
        x = df / (df + t * t)
        # regularised incomplete beta via continued fraction
        ib = _betainc(df / 2, 0.5, x)
        return 1 - 0.5 * ib if t > 0 else 0.5 * ib

    target = 1 - (1 - confidence) / 2
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x)
    # Lentz's continued fraction
    tiny = 1e-300
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    f = d
    for m in range(1, 300):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 + numerator * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + numerator / c
            c = c if abs(c) > tiny else tiny
            f *= c * d
        if abs(c * d - 1) < 1e-15:
            break
    return math.exp(ln_front) * f / a


def confidence_interval(values, confidence=0.95) -> dict:
    """Confidence interval for the mean using the t distribution."""
    data = _data(values)
    if len(data) < 2:
        raise CalculatorError("Need at least two values")
    if not 0 < confidence < 1:
        raise CalculatorError("Confidence must be between 0 and 1 (e.g. 0.95)")
    mean, sd = st.fmean(data), st.stdev(data)
    t = _t_critical(confidence, len(data) - 1)
    margin = t * sd / math.sqrt(len(data))
    return {"mean": mean, "margin of error": margin, "lower": mean - margin, "upper": mean + margin, "t*": t}


def build_shell() -> Shell:
    shell = Shell(
        "Statistics Calculator",
        "Type a list of numbers (e.g. 2 4 4 4 5 5 7 9) for a full summary.",
        "stats> ",
    )
    shell.default = lambda line: describe(parse_numbers(line))

    def split_xy(text):
        if "|" not in text:
            raise CalculatorError("Separate x values and y values with |, e.g. 1 2 3 | 2 4 6")
        left, right = text.split("|", 1)
        return parse_numbers(left), parse_numbers(right)

    def cmd_poly(text):
        degree_text, _, rest = text.partition(" ")
        xs, ys = split_xy(rest)
        coeffs = polynomial_regression(xs, ys, int(degree_text))
        return {f"c{i} (x^{i})": c for i, c in enumerate(coeffs)}

    def cmd_ci(text):
        level, _, rest = text.partition(" ")
        return confidence_interval(parse_numbers(rest), float(level))

    shell.add("describe", lambda t: describe(parse_numbers(t)), "describe x1 x2 ...", "full summary", raw=True)
    shell.add("regress", lambda t: linear_regression(*split_xy(t)), "regress x... | y...", "linear regression",
              raw=True, aliases=("linreg",))
    shell.add("polyfit", cmd_poly, "polyfit degree x... | y...", "polynomial regression", raw=True)
    shell.add("z", zscore, "z x mean sd", "z-score")
    shell.add("normal", normal, "normal x [mean sd]", "normal distribution probabilities")
    shell.add("between", normal_between, "between a b [mean sd]", "P(a < X < b) for a normal")
    shell.add("invnorm", inverse_normal, "invnorm p [mean sd]", "value with P(X <= x) = p")
    shell.add("binom", binomial, "binom k n p", "binomial distribution")
    shell.add("poisson", poisson, "poisson k lambda", "Poisson distribution")
    shell.add("ci", cmd_ci, "ci 0.95 x1 x2 ...", "confidence interval for the mean", raw=True)
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
