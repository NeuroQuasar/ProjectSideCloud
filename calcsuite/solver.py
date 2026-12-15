"""Equation solver: linear, quadratic, cubic and any polynomial (including
complex roots), arbitrary equations like ``cos(x) = x``, and systems of
linear equations."""

from __future__ import annotations

import cmath
import math
import re

from . import calculus
from ._shell import Shell, parse_number
from .expression import CalculatorError, Evaluator, compile_function


def _clean(z, tol=1e-9):
    if isinstance(z, complex):
        real = 0.0 if abs(z.real) < tol else z.real
        imag = 0.0 if abs(z.imag) < tol else z.imag
        real = calculus._clean(real, 1e-10)
        imag = calculus._clean(imag, 1e-10)
        return real if imag == 0 else complex(real, imag)
    return calculus._clean(float(z), 1e-10)


def linear(a, b) -> float:
    """Solve a·x + b = 0."""
    if a == 0:
        raise CalculatorError("No unique solution: a is 0")
    return _clean(-b / a)


def quadratic(a, b, c) -> dict:
    """Solve a·x² + b·x + c = 0, giving discriminant, roots and vertex."""
    if a == 0:
        return {"roots": [linear(b, c)] if b else [], "note": "a = 0, so this is linear"}
    disc = b * b - 4 * a * c
    sq = cmath.sqrt(disc)
    r1, r2 = (-b + sq) / (2 * a), (-b - sq) / (2 * a)
    roots = sorted({_clean(r1), _clean(r2)}, key=lambda z: (complex(z).real, complex(z).imag))
    return {
        "discriminant": disc,
        "roots": roots,
        "nature": "two real roots" if disc > 0 else ("one repeated real root" if disc == 0 else "two complex roots"),
        "vertex": [_clean(-b / (2 * a)), _clean(c - b * b / (4 * a))],
    }


def cubic(a, b, c, d) -> list:
    """Solve a·x³ + b·x² + c·x + d = 0."""
    return polynomial_roots([a, b, c, d])


def polynomial_roots(coeffs) -> list:
    """All roots (real and complex) of a polynomial, highest power first.

    Uses the Durand-Kerner method followed by Newton polishing.
    """
    coeffs = [complex(c) for c in coeffs]
    while coeffs and abs(coeffs[0]) == 0:
        coeffs.pop(0)
    if len(coeffs) < 2:
        raise CalculatorError("Polynomial must have degree at least 1")
    if len(coeffs) > 51:
        raise CalculatorError("Degree is limited to 50")
    zero_roots = 0
    while abs(coeffs[-1]) == 0:
        coeffs.pop()
        zero_roots += 1
    lead = coeffs[0]
    monic = [c / lead for c in coeffs]
    n = len(monic) - 1
    roots = []
    if n >= 1:
        radius = 1 + max(abs(c) for c in monic[1:])
        guesses = [radius * 0.5 * cmath.exp(2j * math.pi * k / n + 0.4j) for k in range(n)]

        def p(z, poly=monic):
            value = 0j
            for c in poly:
                value = value * z + c
            return value

        for _ in range(1000):
            delta = 0.0
            new = []
            for i, z in enumerate(guesses):
                denominator = 1 + 0j
                for j, w in enumerate(guesses):
                    if i != j:
                        diff = z - w
                        denominator *= diff if diff != 0 else 1e-12
                step = p(z) / denominator
                new.append(z - step)
                delta = max(delta, abs(step))
            guesses = new
            if delta < 1e-14:
                break
        derivative = [c * (n - i) for i, c in enumerate(monic[:-1])]
        for z in guesses:
            for _ in range(5):  # Newton polish
                dz = p(z, derivative)
                if dz == 0:
                    break
                z -= p(z) / dz
            roots.append(z)
    roots += [0j] * zero_roots
    cleaned = [_clean(z, 1e-7) for z in roots]
    return sorted(cleaned, key=lambda z: (isinstance(z, complex), complex(z).real, complex(z).imag))


def parse_polynomial(text: str) -> list:
    """Turn ``"x^3 - 6x^2 + 11x - 6"`` into coefficients [1, -6, 11, -6]."""
    text = text.replace(" ", "").replace("**", "^").replace("−", "-").lower()
    if not text:
        raise CalculatorError("Empty polynomial")
    terms = re.findall(r"[+-]?[^+-]+", text)
    powers: dict[int, float] = {}
    for term in terms:
        m = re.fullmatch(r"([+-]?)([\d.]*(?:/[\d.]+)?)\*?(x(?:\^(\d+))?)?", term)
        if not m or (not m.group(2) and not m.group(3)):
            raise CalculatorError(f"Cannot read the term {term!r}; use forms like 3x^2, -x, 5")
        sign = -1 if m.group(1) == "-" else 1
        coef = parse_number(m.group(2)) if m.group(2) else 1
        power = (int(m.group(4)) if m.group(4) else 1) if m.group(3) else 0
        powers[power] = powers.get(power, 0) + sign * coef
    degree = max(powers)
    return [powers.get(p, 0) for p in range(degree, -1, -1)]


def solve_equation(equation: str, xmin=-100.0, xmax=100.0) -> list:
    """Real solutions of an equation in x such as ``"x^2 = 2"`` or ``"cos(x) = x"``."""
    if equation.count("=") > 1:
        raise CalculatorError("Use a single '='")
    left, _, right = equation.partition("=")
    expr = f"({left}) - ({right})" if right.strip() else left
    roots = calculus.find_roots(compile_function(expr), xmin, xmax, samples=20000)
    return roots


def solve_system(equations: list[str]) -> dict:
    """Solve linear equations such as ``["2x + y = 5", "x - y = 1"]``."""
    from .matrix import solve

    names = sorted({n for eq in equations for n in re.findall(r"[a-z]", eq.lower())} - {"e"})
    if not names:
        raise CalculatorError("No variables found")
    if len(names) != len(equations):
        raise CalculatorError(f"Need {len(names)} equations for the variables {', '.join(names)}")
    ev = Evaluator()
    rows, rhs = [], []
    for eq in equations:
        if eq.count("=") != 1:
            raise CalculatorError(f"Each equation needs exactly one '=': {eq}")
        left, right = eq.split("=")
        expr = f"({left}) - ({right})"
        zero = {n: 0 for n in names}
        constant = ev.evaluate(expr, **zero)
        row = []
        for n in names:
            unit = dict(zero, **{n: 1})
            row.append(ev.evaluate(expr, **unit) - constant)
        # verify linearity with a second probe point
        probe = {n: 2 for n in names}
        if abs(ev.evaluate(expr, **probe) - (constant + 2 * sum(row))) > 1e-9:
            raise CalculatorError(f"Equation is not linear: {eq}")
        rows.append(row)
        rhs.append(-constant)
    values = solve(rows, rhs)
    return dict(zip(names, values))


def build_shell() -> Shell:
    shell = Shell(
        "Equation Solver",
        "Examples:  quad 1 -3 2   |   poly x^3 - 6x^2 + 11x - 6   |   eq cos(x) = x   |   "
        "system 2x + y = 5; x - y = 1",
        "solve> ",
    )
    shell.add("linear", linear, "linear a b", "a·x + b = 0")
    shell.add("quad", quadratic, "quad a b c", "a·x² + b·x + c = 0", aliases=("quadratic",))
    shell.add("cubic", cubic, "cubic a b c d", "a·x³ + b·x² + c·x + d = 0")
    shell.add("roots", lambda *c: polynomial_roots(c), "roots c_n ... c_1 c_0", "polynomial from coefficients")
    shell.add("poly", lambda text: polynomial_roots(parse_polynomial(text)), "poly x^3 - 2x + 1",
              "polynomial typed normally", raw=True)

    def cmd_eq(text):
        roots = solve_equation(text)
        return roots or "No real solutions found between -100 and 100"

    shell.add("eq", cmd_eq, "eq f(x) = g(x)", "any equation in x (real solutions in [-100, 100])", raw=True,
              aliases=("equation",))
    shell.add("system", lambda text: solve_system([e for e in text.split(";") if e.strip()]),
              "system eq1; eq2; ...", "linear system", raw=True)
    shell.default = lambda line: cmd_eq(line) if "=" in line else polynomial_roots(parse_polynomial(line))
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
