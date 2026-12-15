"""Matrix and vector calculator with exact fractions where possible:
add, multiply, transpose, determinant, inverse, RREF, rank, solve linear
systems, eigenvalues, dot/cross products."""

from __future__ import annotations

import math
from fractions import Fraction

from ._shell import Shell, format_value, parse_number
from .expression import CalculatorError, format_number

Matrix = list[list]


def _exact(value):
    if isinstance(value, bool):
        raise CalculatorError("Matrix entries must be numbers")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        frac = Fraction(value).limit_denominator(10**9)
        return frac if abs(float(frac) - value) < 1e-12 * max(1, abs(value)) else value
    if isinstance(value, Fraction):
        return value
    raise CalculatorError("Matrix entries must be real numbers")


def matrix(rows) -> Matrix:
    """Validate and copy a matrix given as a list of rows."""
    rows = [list(r) for r in rows]
    if not rows or not rows[0]:
        raise CalculatorError("Matrix must not be empty")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise CalculatorError("All rows must have the same length")
    if len(rows) * width > 10_000:
        raise CalculatorError("Matrix is too large (max 10,000 entries)")
    return [[_exact(v) for v in r] for r in rows]


def parse_matrix(text: str) -> Matrix:
    """Parse ``"1 2; 3 4"`` or ``"[[1,2],[3,4]]"``."""
    text = text.strip()
    if text.startswith("["):
        text = text.replace("],", ";").replace("[", "").replace("]", "")
    rows = [r for r in text.split(";") if r.strip()]
    return matrix([[parse_number(tok) for tok in r.replace(",", " ").split()] for r in rows])


def shape(a) -> tuple[int, int]:
    return len(a), len(a[0])


def identity(n: int) -> Matrix:
    return [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]


def add(a, b) -> Matrix:
    a, b = matrix(a), matrix(b)
    if shape(a) != shape(b):
        raise CalculatorError("Matrices must be the same size to add")
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def subtract(a, b) -> Matrix:
    return add(a, scale(b, -1))


def scale(a, k) -> Matrix:
    return [[x * _exact(k) for x in row] for row in matrix(a)]


def multiply(a, b) -> Matrix:
    a, b = matrix(a), matrix(b)
    if shape(a)[1] != shape(b)[0]:
        raise CalculatorError(f"Cannot multiply {shape(a)} by {shape(b)}: inner sizes differ")
    cols = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols] for row in a]


def transpose(a) -> Matrix:
    return [list(col) for col in zip(*matrix(a))]


def power(a, n: int) -> Matrix:
    a = matrix(a)
    n = int(n)
    if shape(a)[0] != shape(a)[1]:
        raise CalculatorError("Only square matrices have powers")
    if n < 0:
        a, n = inverse(a), -n
    result = identity(len(a))
    while n:
        if n & 1:
            result = multiply(result, a)
        a = multiply(a, a)
        n >>= 1
    return result


def rref(a) -> tuple[Matrix, list[int]]:
    """Reduced row-echelon form and pivot columns."""
    m = [row[:] for row in matrix(a)]
    rows, cols = shape(m)
    pivots = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        pivot = max(range(r, rows), key=lambda i: abs(m[i][c]))
        if abs(m[pivot][c]) < 1e-12:
            continue
        m[r], m[pivot] = m[pivot], m[r]
        lead = m[r][c]
        m[r] = [x / lead for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                factor = m[i][c]
                m[i] = [x - factor * y for x, y in zip(m[i], m[r])]
        pivots.append(c)
        r += 1
    return m, pivots


def rank(a) -> int:
    return len(rref(a)[1])


def determinant(a):
    m = [row[:] for row in matrix(a)]
    n, cols = shape(m)
    if n != cols:
        raise CalculatorError("Only square matrices have a determinant")
    det = Fraction(1)
    for c in range(n):
        pivot = max(range(c, n), key=lambda i: abs(m[i][c]))
        if abs(m[pivot][c]) < 1e-12:
            return 0
        if pivot != c:
            m[c], m[pivot] = m[pivot], m[c]
            det = -det
        det *= m[c][c]
        for i in range(c + 1, n):
            factor = m[i][c] / m[c][c]
            m[i] = [x - factor * y for x, y in zip(m[i], m[c])]
    return _simplify(det)


def inverse(a) -> Matrix:
    m = matrix(a)
    n, cols = shape(m)
    if n != cols:
        raise CalculatorError("Only square matrices can be inverted")
    augmented = [row + ident for row, ident in zip(m, identity(n))]
    reduced, pivots = rref(augmented)
    if pivots[:n] != list(range(n)):
        raise CalculatorError("Matrix is singular (determinant 0) and has no inverse")
    return [row[n:] for row in reduced]


def solve(a, b) -> list:
    """Solve A·x = b. Raises if there is no unique solution."""
    a = matrix(a)
    n, cols = shape(a)
    if len(b) != n:
        raise CalculatorError("b must have one value per row of A")
    augmented = [row + [_exact(v)] for row, v in zip(a, b)]
    reduced, pivots = rref(augmented)
    if cols in pivots:
        raise CalculatorError("The system has no solution (inconsistent)")
    if len(pivots) < cols:
        raise CalculatorError("The system has infinitely many solutions")
    return [_simplify(reduced[i][cols]) for i in range(cols)]


def trace(a):
    a = matrix(a)
    if shape(a)[0] != shape(a)[1]:
        raise CalculatorError("Trace needs a square matrix")
    return _simplify(sum(a[i][i] for i in range(len(a))))


def characteristic_polynomial(a) -> list:
    """Coefficients [1, c1, ..., cn] of det(λI - A) (Faddeev-LeVerrier)."""
    a = matrix(a)
    n = len(a)
    if n != len(a[0]):
        raise CalculatorError("Eigenvalues need a square matrix")
    coeffs = [Fraction(1)]
    m = [[Fraction(0)] * n for _ in range(n)]
    for k in range(1, n + 1):
        am = multiply(a, m) if k > 1 else [[Fraction(0)] * n for _ in range(n)]
        m = [[am[i][j] + (coeffs[-1] if i == j else 0) for j in range(n)] for i in range(n)]
        am = multiply(a, m)
        coeffs.append(-sum(am[i][i] for i in range(n)) / k)
    return [_simplify(c) for c in coeffs]


def eigenvalues(a) -> list:
    from .solver import polynomial_roots

    return polynomial_roots([float(c) for c in characteristic_polynomial(a)])


def dot(u, v):
    if len(u) != len(v):
        raise CalculatorError("Vectors must have the same length")
    return _simplify(sum(_exact(x) * _exact(y) for x, y in zip(u, v)))


def cross(u, v) -> list:
    if len(u) != 3 or len(v) != 3:
        raise CalculatorError("Cross product needs two 3-D vectors")
    u, v = [_exact(x) for x in u], [_exact(x) for x in v]
    return [_simplify(x) for x in (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])]


def norm(u) -> float:
    return math.sqrt(sum(float(x) ** 2 for x in u))


def angle_between(u, v) -> float:
    """Angle between two vectors in degrees."""
    nu, nv = norm(u), norm(v)
    if nu == 0 or nv == 0:
        raise CalculatorError("Zero vector has no direction")
    cosine = max(-1.0, min(1.0, float(dot(u, v)) / (nu * nv)))
    return round(math.degrees(math.acos(cosine)), 10)


def _simplify(value):
    if isinstance(value, Fraction) and value.denominator == 1:
        return int(value)
    return value


def to_string(a) -> str:
    cells = [[format_number(_simplify(x), compact=True) for x in row] for row in a]
    width = max(len(c) for row in cells for c in row)
    lines = ["  ".join(c.rjust(width) for c in row) for row in cells]
    if len(lines) == 1:
        return f"[ {lines[0]} ]"
    out = []
    for i, line in enumerate(lines):
        left, right = ("┌", "┐") if i == 0 else (("└", "┘") if i == len(lines) - 1 else ("│", "│"))
        out.append(f"{left} {line} {right}")
    return "\n".join(out)


def build_shell() -> Shell:
    store: dict[str, Matrix] = {}
    shell = Shell(
        "Matrix Calculator",
        "Define matrices with rows separated by ';', e.g.  A = 1 2; 3 4   then  det A, inv A, A * B",
        "matrix> ",
    )

    def get(name) -> Matrix:
        name = str(name).strip()
        if name in store:
            return store[name]
        return parse_matrix(name)

    def show(value):
        if isinstance(value, list) and value and isinstance(value[0], list):
            return to_string(value)
        return format_value(value)

    def default(line):
        if "=" in line:
            name, _, body = line.partition("=")
            name = name.strip()
            if not name.isidentifier():
                raise CalculatorError("Matrix names must be words like A or M1")
            store[name] = parse_matrix(body)
            return f"{name} =\n{to_string(store[name])}"
        for symbol, func in (("*", multiply), ("+", add), ("-", subtract)):
            if symbol in line:
                left, _, right = line.partition(symbol)
                left, right = left.strip(), right.strip()
                if symbol == "*" and _is_number(left):
                    return show(scale(get(right), parse_number(left)))
                return show(func(get(left), get(right)))
        if "^" in line:
            left, _, right = line.partition("^")
            return show(power(get(left), int(parse_number(right))))
        return show(get(line))

    shell.default = default

    def unary(func):
        return lambda text: show(func(get(text)))

    shell.add("det", unary(determinant), "det A", "determinant", raw=True)
    shell.add("inv", unary(inverse), "inv A", "inverse", raw=True, aliases=("inverse",))
    shell.add("t", unary(transpose), "t A", "transpose", raw=True, aliases=("transpose",))
    shell.add("rref", lambda text: show(rref(get(text))[0]), "rref A", "reduced row-echelon form", raw=True)
    shell.add("rank", unary(rank), "rank A", "rank", raw=True)
    shell.add("trace", unary(trace), "trace A", "trace", raw=True)
    shell.add("eig", unary(eigenvalues), "eig A", "eigenvalues", raw=True, aliases=("eigen",))
    shell.add("charpoly", unary(characteristic_polynomial), "charpoly A", "characteristic polynomial", raw=True)

    def cmd_solve(text):
        if "|" not in text:
            raise CalculatorError("Usage: solve A | b1 b2 ...   (e.g. solve 2 1; 1 3 | 3 5)")
        left, right = text.split("|", 1)
        return solve(get(left), [parse_number(t) for t in right.replace(",", " ").split()])

    def vectors(text):
        if "|" not in text:
            raise CalculatorError("Separate the two vectors with |, e.g. 1 2 3 | 4 5 6")
        left, right = text.split("|", 1)
        return ([parse_number(t) for t in left.replace(",", " ").split()],
                [parse_number(t) for t in right.replace(",", " ").split()])

    shell.add("solve", cmd_solve, "solve A | b", "solve the linear system A·x = b", raw=True)
    shell.add("dot", lambda t: dot(*vectors(t)), "dot u | v", "dot product", raw=True)
    shell.add("cross", lambda t: cross(*vectors(t)), "cross u | v", "cross product", raw=True)
    shell.add("angle", lambda t: angle_between(*vectors(t)), "angle u | v", "angle between vectors (degrees)",
              raw=True)
    shell.add("list", lambda: "\n".join(f"{k} =\n{to_string(v)}" for k, v in store.items()) or "(none)",
              "list", "show stored matrices")
    return shell


def _is_number(text):
    try:
        parse_number(text)
        return True
    except (CalculatorError, ValueError):
        return False


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
