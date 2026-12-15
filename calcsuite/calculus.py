"""Calculus calculator: derivatives, integrals, limits, roots, extrema,
sums/products, Taylor series and arc length.

Every function accepts either a Python callable or an expression string in
``x`` (for example ``"x^2 sin(x)"``).
"""

from __future__ import annotations

import math
from ._shell import Shell, parse_number
from .expression import CalculatorError, as_function, format_number


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


# --------------------------------------------------------------------------
# Derivatives
# --------------------------------------------------------------------------


def derivative(f, x: float, order: int = 1, h: float | None = None) -> float:
    """Numerical derivative of ``f`` at ``x`` (orders 1-4) using Richardson
    extrapolation of central differences."""
    f = as_function(f)
    if order not in (1, 2, 3, 4):
        raise CalculatorError("Derivative order must be 1, 2, 3 or 4")
    # Step sizes and extrapolation depth tuned to balance truncation and
    # round-off error for each order.
    base_h, levels = {1: (0.2, 5), 2: (0.2, 4), 3: (0.4, 4), 4: (0.4, 4)}[order]
    base_h = h or base_h * max(1.0, abs(x))

    def central(step):
        if order == 1:
            return (f(x + step) - f(x - step)) / (2 * step)
        if order == 2:
            return (f(x + step) - 2 * f(x) + f(x - step)) / step**2
        if order == 3:
            return (f(x + 2 * step) - 2 * f(x + step) + 2 * f(x - step) - f(x - 2 * step)) / (2 * step**3)
        return (
            f(x + 2 * step) - 4 * f(x + step) + 6 * f(x) - 4 * f(x - step) + f(x - 2 * step)
        ) / step**4

    # Richardson extrapolation table
    table = [[central(base_h / 2**i)] for i in range(levels)]
    for i in range(1, levels):
        for k in range(1, i + 1):
            factor = 4**k
            table[i].append((factor * table[i][k - 1] - table[i - 1][k - 1]) / (factor - 1))
    result = table[-1][-1]
    if not _finite(result):
        raise CalculatorError("Derivative does not exist here")
    return _clean(result)


def _clean(value: float, tol: float = 1e-9) -> float:
    """Round values that are within numerical noise of a simple number."""
    if not _finite(value):
        return value
    for digits in (0, 1, 2, 3, 4, 6):
        rounded = round(value, digits)
        if abs(rounded - value) < tol * max(1.0, abs(value)):
            return float(rounded)
    return value


# --------------------------------------------------------------------------
# Integration
# --------------------------------------------------------------------------

_GK_NODES = [
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144845693013,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
    0.000000000000000000000000000000000,
]
_GK_WEIGHTS = [
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
]
_G_WEIGHTS = [  # Gauss weights for nodes 1, 3, 5, 7 (odd indices) above
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
]


def _gauss_kronrod(f, a, b):
    centre = (a + b) / 2
    half = (b - a) / 2
    fc = f(centre)
    kronrod = fc * _GK_WEIGHTS[7]
    gauss = fc * _G_WEIGHTS[3]
    for i in range(7):
        dx = half * _GK_NODES[i]
        pair = f(centre - dx) + f(centre + dx)
        kronrod += _GK_WEIGHTS[i] * pair
        if i % 2 == 1:
            gauss += _G_WEIGHTS[i // 2] * pair
    return kronrod * half, abs((kronrod - gauss) * half)


def integral(f, a: float, b: float, tol: float = 1e-10, max_intervals: int = 2000) -> float:
    """Definite integral of ``f`` from ``a`` to ``b`` (adaptive Gauss-Kronrod).

    Infinite limits (``math.inf`` / ``-math.inf``) are supported through a
    change of variables.
    """
    f = as_function(f)
    if a == b:
        return 0.0
    if a > b:
        return -integral(f, b, a, tol, max_intervals)

    if math.isinf(a) and math.isinf(b):
        def g(t):
            x = t / (1 - t * t)
            return f(x) * (1 + t * t) / (1 - t * t) ** 2
        a, b = -1.0, 1.0
    elif math.isinf(b):
        a0 = a

        def g(t):
            return f(a0 + t / (1 - t)) / (1 - t) ** 2
        a, b = 0.0, 1.0
    elif math.isinf(a):
        b0 = b

        def g(t):
            return f(b0 - (1 - t) / t) / t**2
        a, b = 0.0, 1.0
    else:
        g = f

    def safe(x):
        try:
            value = g(x)
        except (ZeroDivisionError, OverflowError, ValueError):
            return math.nan
        return value

    intervals = []
    total = 0.0
    error = 0.0
    value, err = _gauss_kronrod(safe, a, b)
    intervals.append((err, a, b, value))
    total, error = value, err
    while error > tol * max(1.0, abs(total)) and len(intervals) < max_intervals:
        intervals.sort(key=lambda item: item[0])
        err, lo, hi, value = intervals.pop()
        mid = (lo + hi) / 2
        left, left_err = _gauss_kronrod(safe, lo, mid)
        right, right_err = _gauss_kronrod(safe, mid, hi)
        intervals += [(left_err, lo, mid, left), (right_err, mid, hi, right)]
        total += left + right - value
        error += left_err + right_err - err
        if not _finite(total):
            break
    if not _finite(total):
        raise CalculatorError("Integral does not converge (singularity or divergence)")
    if error > 1e-4 * max(1.0, abs(total)):
        raise CalculatorError("Integral did not converge to a reliable value")
    return _clean(total, 1e-10)


def arc_length(f, a: float, b: float) -> float:
    """Length of the curve y = f(x) between ``a`` and ``b``."""
    f = as_function(f)
    return integral(lambda x: math.sqrt(1 + derivative(f, x) ** 2), a, b, tol=1e-8)


def area_between(f, g, a: float, b: float) -> float:
    """Area enclosed between two curves (always positive)."""
    f, g = as_function(f), as_function(g)
    return integral(lambda x: abs(f(x) - g(x)), a, b, tol=1e-8)


# --------------------------------------------------------------------------
# Limits
# --------------------------------------------------------------------------


def limit(f, x0: float, direction: str = "both") -> float:
    """Numerical limit of ``f`` as x approaches ``x0``.

    ``direction`` is ``"both"``, ``"left"`` (x -> x0-) or ``"right"`` (x -> x0+).
    ``x0`` may be ``math.inf`` or ``-math.inf``.
    """
    f = as_function(f)
    if math.isinf(x0):
        sign = 1 if x0 > 0 else -1
        values = [f(sign * 10.0**k) for k in range(1, 9)]
        return _converge(values)
    if direction not in ("both", "left", "right"):
        raise CalculatorError("direction must be 'both', 'left' or 'right'")
    scale = max(1.0, abs(x0))
    steps = [scale * 10.0**-k for k in range(1, 9)]
    sides = {}
    if direction in ("both", "right"):
        sides["right"] = _converge([f(x0 + h) for h in steps])
    if direction in ("both", "left"):
        sides["left"] = _converge([f(x0 - h) for h in steps])
    if direction != "both":
        return sides[direction]
    left, right = sides["left"], sides["right"]
    if math.isinf(left) and math.isinf(right) and left == right:
        return left
    if math.isinf(left) or math.isinf(right) or abs(left - right) > 1e-5 * max(1.0, abs(left)):
        raise CalculatorError(
            f"Limit does not exist: left → {format_number(left)}, right → {format_number(right)}"
        )
    return _clean((left + right) / 2, 1e-7)


def _converge(values) -> float:
    finite = [v for v in values if _finite(v)]
    if len(finite) < 3:
        raise CalculatorError("Function is undefined near this point")
    last = finite[-4:]
    growing = all(abs(b) > abs(a) for a, b in zip(last, last[1:]))
    if growing and abs(last[-1]) > 1e6 and abs(last[-1]) > 10 * abs(last[0]):
        if all(v > 0 for v in last):
            return math.inf
        if all(v < 0 for v in last):
            return -math.inf
    spread = max(last) - min(last)
    if spread > 1e-4 * max(1.0, abs(last[-1])):
        raise CalculatorError("Limit does not converge (oscillates or diverges)")
    return _clean(last[-1], 1e-7)


# --------------------------------------------------------------------------
# Roots and extrema
# --------------------------------------------------------------------------


def bisect(f, a: float, b: float, tol: float = 4e-16, max_iter: int = 300) -> float:
    """Root of ``f`` in [a, b] where f(a) and f(b) have opposite signs (Brent-style
    safeguarded secant/bisection)."""
    f = as_function(f)
    fa, fb = f(a), f(b)
    if not (_finite(fa) and _finite(fb)):
        raise CalculatorError("Function is undefined at an endpoint")
    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        raise CalculatorError("f(a) and f(b) must have opposite signs")
    for _ in range(max_iter):
        # Try a secant (regula falsi) step, fall back to bisection.
        m = (a + b) / 2
        c = b - fb * (b - a) / (fb - fa) if fb != fa else m
        if not (min(a, b) < c < max(a, b)) or abs(c - m) > abs(b - a) / 4:
            c = m
        fc = f(c)
        if not _finite(fc):
            c = m
            fc = f(c)
        if fc == 0 or abs(b - a) < tol * max(1.0, abs(c)):
            return c
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return (a + b) / 2


def newton(f, x0: float, tol: float = 1e-12, max_iter: int = 100) -> float:
    """Root of ``f`` near ``x0`` using Newton's method."""
    f = as_function(f)
    x = float(x0)
    for _ in range(max_iter):
        fx = f(x)
        if not _finite(fx):
            raise CalculatorError("Function is undefined during iteration")
        if abs(fx) < 1e-15:
            return x
        slope = derivative(f, x)
        if slope == 0:
            raise CalculatorError("Zero derivative: pick another starting point")
        step = fx / slope
        x -= step
        if abs(step) < tol * max(1.0, abs(x)):
            return _clean(x, 1e-11)
    raise CalculatorError("Newton's method did not converge")


def find_roots(f, a: float, b: float, samples: int = 2000) -> list[float]:
    """All real roots of ``f`` in [a, b] found by sign-change scanning.

    Sign changes caused by poles (like tan at pi/2) are discarded.
    """
    f = as_function(f)
    if a >= b:
        raise CalculatorError("Need a < b")
    xs = [a + (b - a) * i / samples for i in range(samples + 1)]
    ys = [f(x) for x in xs]
    roots: list[float] = []

    def add(r):
        if all(abs(r - other) > 1e-9 * max(1.0, abs(r)) for other in roots):
            roots.append(r)

    for i in range(samples):
        x1, x2, y1, y2 = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if not (_finite(y1) and _finite(y2)):
            continue
        if y1 == 0:
            add(x1)
        elif y1 * y2 < 0:
            r = bisect(f, x1, x2)
            fr = f(r)
            if _finite(fr) and abs(fr) < 1e-6 * max(1.0, abs(y1), abs(y2)):
                add(r)
        elif i > 0 and _finite(ys[i - 1]) and abs(y1) < abs(ys[i - 1]) and abs(y1) < abs(y2):
            # Possible touching root (double root): refine minimum of |f|
            r = _golden(lambda x: abs(f(x)), x1 - (b - a) / samples, x2)
            if abs(f(r)) < 1e-10:
                add(r)
    if _finite(ys[-1]) and ys[-1] == 0:
        add(xs[-1])
    return sorted(_clean(r, 1e-10) for r in roots)


def _golden(f, a, b, tol=1e-12):
    ratio = (math.sqrt(5) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(200):
        if abs(b - a) < tol * max(1.0, abs(a)):
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = f(d)
    return (a + b) / 2


def extrema(f, a: float, b: float, samples: int = 2000) -> list[dict]:
    """Local minima and maxima of ``f`` inside (a, b)."""
    f = as_function(f)
    xs = [a + (b - a) * i / samples for i in range(samples + 1)]
    ys = [f(x) for x in xs]
    found = []
    for i in range(1, samples):
        y0, y1, y2 = ys[i - 1], ys[i], ys[i + 1]
        if not all(_finite(v) for v in (y0, y1, y2)):
            continue
        if y1 <= y0 and y1 <= y2 and not (y1 == y0 == y2):
            x = _golden(f, xs[i - 1], xs[i + 1])
            found.append({"type": "min", "x": _clean(x, 1e-6), "y": _clean(f(x), 1e-9)})
        elif y1 >= y0 and y1 >= y2 and not (y1 == y0 == y2):
            x = _golden(lambda t: -f(t), xs[i - 1], xs[i + 1])
            found.append({"type": "max", "x": _clean(x, 1e-6), "y": _clean(f(x), 1e-9)})
    unique = []
    for item in found:
        if not unique or abs(unique[-1]["x"] - item["x"]) > (b - a) / samples:
            unique.append(item)
    return unique


# --------------------------------------------------------------------------
# Series
# --------------------------------------------------------------------------


def summation(expr, start: int, end: int, var: str = "n") -> float:
    """Σ expr for var = start..end (inclusive). ``end`` may be ``inf``."""
    f = as_function(expr, (var,))
    if math.isinf(end):
        return _infinite_sum(f, int(start))
    start, end = int(start), int(end)
    if end - start > 1_000_000:
        raise CalculatorError("Too many terms (max 1,000,000)")
    return _clean(math.fsum(f(k) for k in range(start, end + 1)), 1e-12)


def _infinite_sum(f, start):
    """Sum f(start) + f(start+1) + ... to infinity.

    Alternating series are accelerated by repeated averaging of partial sums;
    other series use the Euler-Maclaurin formula for the tail.
    """
    n_terms = 2000
    terms = [f(start + k) for k in range(n_terms)]
    if not all(_finite(t) for t in terms):
        raise CalculatorError("Series has undefined terms")
    tail = terms[-200:]
    if not all(abs(b) <= abs(a) * (1 + 1e-12) for a, b in zip(tail, tail[1:])):
        raise CalculatorError("Series terms do not shrink: it diverges")
    if abs(tail[-1]) < 1e-300:
        return _clean(math.fsum(terms), 1e-12)
    alternating = all(a * b < 0 for a, b in zip(tail, tail[1:]))
    if alternating:
        partial = []
        running = math.fsum(terms[:-40])
        for t in terms[-40:]:
            running += t
            partial.append(running)
        while len(partial) > 1:
            partial = [(a + b) / 2 for a, b in zip(partial, partial[1:])]
        return _clean(partial[0], 1e-10)

    def euler_maclaurin(n):
        head = math.fsum(terms[: n - start])
        tail_integral = integral(f, n, math.inf, tol=1e-12)
        correction = f(n) / 2 - derivative(f, n) / 12 + derivative(f, n, 3) / 720
        return head + tail_integral + correction

    try:
        estimate_a = euler_maclaurin(start + 1000)
        estimate_b = euler_maclaurin(start + 2000)
    except CalculatorError as exc:
        raise CalculatorError("Series does not appear to converge") from exc
    if abs(estimate_a - estimate_b) > 1e-8 * max(1.0, abs(estimate_b)):
        raise CalculatorError("Series does not appear to converge")
    return _clean(estimate_b, 1e-10)


def product(expr, start: int, end: int, var: str = "n") -> float:
    """Π expr for var = start..end (inclusive)."""
    f = as_function(expr, (var,))
    start, end = int(start), int(end)
    if end - start > 100_000:
        raise CalculatorError("Too many terms (max 100,000)")
    result = 1.0
    for k in range(start, end + 1):
        result *= f(k)
    return _clean(result, 1e-12)


def taylor(f, x0: float = 0.0, order: int = 4) -> list[float]:
    """Taylor-series coefficients c0..c_order of ``f`` about ``x0``
    (f(x) ≈ Σ c_k (x - x0)^k).  Orders up to 4 are supported numerically."""
    f = as_function(f)
    order = int(order)
    if not 0 <= order <= 4:
        raise CalculatorError("Taylor order must be between 0 and 4")
    coeffs = [_clean(f(x0), 1e-12)]
    for k in range(1, order + 1):
        coeffs.append(_clean(derivative(f, x0, k) / math.factorial(k), 1e-6))
    return coeffs


def taylor_string(coeffs, x0=0.0) -> str:
    var = "x" if x0 == 0 else f"(x - {format_number(x0)})"
    terms = []
    for k, c in enumerate(coeffs):
        if c == 0:
            continue
        coef = format_number(c)
        if k == 0:
            terms.append(coef)
        elif k == 1:
            terms.append(f"{coef}·{var}")
        else:
            terms.append(f"{coef}·{var}^{k}")
    return " + ".join(terms).replace("+ -", "- ") or "0"


# --------------------------------------------------------------------------
# Interactive shell
# --------------------------------------------------------------------------


def split_args(text: str) -> list[str]:
    """Split on commas that are not inside parentheses."""
    parts, depth, current = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    parts.append("".join(current).strip())
    return [p for p in parts if p]


def _args(text: str, usage: str, required: int, optional: int = 0):
    parts = split_args(text)
    if not required <= len(parts) <= required + optional:
        raise CalculatorError(f"Usage: {usage}")
    return parts


def _split_expr(text: str, count: int):
    parts = _args(text, "f(x), " + ", ".join(["number"] * count), count + 1)
    return parts[0], [parse_number(p) for p in parts[1:]]


def build_shell() -> Shell:
    shell = Shell(
        "Calculus Calculator",
        "Functions are written in x, e.g. x^3 - 2x + sin(x). Separate arguments with commas.",
        "calculus> ",
    )

    def cmd_derivative(text):
        parts = _args(text, "d f(x), x0 [, order]", 2, 1)
        order = int(parse_number(parts[2])) if len(parts) == 3 else 1
        return derivative(parts[0], parse_number(parts[1]), order)

    def cmd_integral(text):
        expr, (a, b) = _split_expr(text, 2)
        return integral(expr, a, b)

    def cmd_limit(text):
        parts = _args(text, "limit f(x), x0 [, left|right]", 2, 1)
        direction = parts[2].lower() if len(parts) == 3 else "both"
        return limit(parts[0], parse_number(parts[1]), direction)

    def cmd_roots(text):
        expr, (a, b) = _split_expr(text, 2)
        return find_roots(expr, a, b) or "No real roots in this interval"

    def cmd_extrema(text):
        expr, (a, b) = _split_expr(text, 2)
        return extrema(expr, a, b) or "No local extrema in this interval"

    def cmd_newton(text):
        expr, (x0,) = _split_expr(text, 1)
        return newton(expr, x0)

    def cmd_sum(text):
        expr, (a, b) = _split_expr(text, 2)
        return summation(expr, a, b)

    def cmd_product(text):
        expr, (a, b) = _split_expr(text, 2)
        return product(expr, a, b)

    def cmd_taylor(text):
        parts = _args(text, "taylor f(x) [, x0 [, order]]", 1, 2)
        x0 = parse_number(parts[1]) if len(parts) > 1 else 0.0
        order = int(parse_number(parts[2])) if len(parts) > 2 else 4
        return taylor_string(taylor(parts[0], x0, order), x0)

    def cmd_arc(text):
        expr, (a, b) = _split_expr(text, 2)
        return arc_length(expr, a, b)

    def cmd_area(text):
        parts = _args(text, "area f(x), g(x), a, b", 4)
        return area_between(parts[0], parts[1], parse_number(parts[2]), parse_number(parts[3]))

    shell.add("d", cmd_derivative, "d f(x), x0 [, order]", "derivative at a point (order 1-4)", raw=True,
              aliases=("derivative", "diff"))
    shell.add("int", cmd_integral, "int f(x), a, b", "definite integral (a, b may be inf/-inf)", raw=True,
              aliases=("integral", "integrate"))
    shell.add("limit", cmd_limit, "limit f(x), x0 [, left|right]", "limit as x -> x0 (x0 may be inf)", raw=True,
              aliases=("lim",))
    shell.add("roots", cmd_roots, "roots f(x), a, b", "all real roots in [a, b]", raw=True, aliases=("zeros",))
    shell.add("newton", cmd_newton, "newton f(x), x0", "root near x0 (Newton's method)", raw=True)
    shell.add("extrema", cmd_extrema, "extrema f(x), a, b", "local minima and maxima in [a, b]", raw=True)
    shell.add("sum", cmd_sum, "sum f(n), start, end", "Σ over n (end may be inf)", raw=True)
    shell.add("prod", cmd_product, "prod f(n), start, end", "Π over n", raw=True, aliases=("product",))
    shell.add("taylor", cmd_taylor, "taylor f(x) [, x0 [, order]]", "Taylor polynomial (order <= 4)", raw=True)
    shell.add("arc", cmd_arc, "arc f(x), a, b", "arc length of y = f(x)", raw=True)
    shell.add("area", cmd_area, "area f(x), g(x), a, b", "area between two curves", raw=True)
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
