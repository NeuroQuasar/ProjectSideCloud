"""Algebraic (symbolic) calculator.

Works with expressions containing letters, not just numbers:

* simplify, expand and factor (``x^2 - 1`` -> ``(x - 1)(x + 1)``)
* rational expressions: ``(x^2 - 1)/(x - 1)`` -> ``x + 1``
* exact arithmetic with fractions and radicals: ``sqrt(8)`` -> ``2sqrt(2)``
* solve equations exactly, including symbolic ones (``a x + b = 0`` for x)
* symbolic derivatives and integrals
* substitution, numeric evaluation, polynomial division, GCD/LCM,
  partial fractions and completing the square

Everything is built on the standard library.  When simplifying radicals
the variables are assumed to be positive, so ``sqrt(x^2)`` becomes ``x``.
The letters ``e`` and ``i`` mean Euler's number and the imaginary unit.

Internally an expression is a sum of terms.  Each term is a rational
coefficient times a product of *atoms* raised to rational powers.  Atoms
are variables, ``i``, roots of primes (for surds), function calls such as
``sin(x)``, groups such as ``(x + 1)^(-1)``, and powers with symbolic
exponents such as ``e^x``.
"""

from __future__ import annotations

import ast
import cmath
import math
from fractions import Fraction as Q

from . import calculus
from ._shell import Shell
from .calculus import split_args
from .expression import CalculatorError, compile_function, preprocess

MAX_TERMS = 5000
MAX_POWER = 200
CONSTANT_NAMES = ("pi", "e")
FUNCTION_NAMES = (
    "sin", "cos", "tan", "sec", "csc", "cot", "asin", "acos", "atan", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "ln", "log", "abs", "exp", "sqrt", "cbrt", "root", "factorial", "fact",
)
_ALIASES = {"arcsin": "asin", "arccos": "acos", "arctan": "atan", "fact": "factorial"}


# ==========================================================================
# Expression type
# ==========================================================================


def atom_key(atom):
    """Sort key for atoms: roots, constants, i, variables, functions, groups, powers."""
    kind = atom[0]
    if kind == "root":
        return (0, "", atom[1])
    if kind == "sym":
        return (1 if atom[1] in CONSTANT_NAMES else 3, atom[1], 0)
    if kind == "i":
        return (2, "i", 0)
    if kind == "fn":
        return (4, atom[1] + "(" + str(atom[2]), 0)
    if kind == "grp":
        return (5, str(atom[1]), 0)
    return (6, str(atom[1]) + "^" + str(atom[2]), 0)


class Expr:
    """An immutable symbolic expression (a sum of monomial terms)."""

    __slots__ = ("terms", "_hash", "_str")

    def __init__(self, terms=None):
        self.terms = {m: Q(c) for m, c in (terms or {}).items() if c != 0}
        if len(self.terms) > MAX_TERMS:
            raise CalculatorError("Expression is too large")
        self._hash = None
        self._str = None

    # -- constructors -----------------------------------------------------

    @staticmethod
    def num(value) -> "Expr":
        return Expr({(): Q(value)})

    @staticmethod
    def symbol(name: str) -> "Expr":
        return Expr({((("sym", name), Q(1)),): Q(1)})

    @staticmethod
    def atom(atom, exponent=Q(1)) -> "Expr":
        return _from_factors(Q(1), {atom: Q(exponent)})

    # -- queries ----------------------------------------------------------

    def is_number(self) -> bool:
        return all(m == () for m in self.terms)

    def number(self) -> Q:
        return self.terms.get((), Q(0))

    def is_zero(self) -> bool:
        return not self.terms

    def free_symbols(self) -> set[str]:
        names = set()
        for mono in self.terms:
            for atom, _ in mono:
                names |= _atom_symbols(atom)
        return names

    # -- operators --------------------------------------------------------

    def __eq__(self, other):
        if isinstance(other, (int, Q)):
            other = Expr.num(other)
        return isinstance(other, Expr) and self.terms == other.terms

    def __hash__(self):
        if self._hash is None:
            self._hash = hash(frozenset(self.terms.items()))
        return self._hash

    def __add__(self, other):
        return add(self, _coerce(other))

    __radd__ = __add__

    def __sub__(self, other):
        return add(self, neg(_coerce(other)))

    def __rsub__(self, other):
        return add(_coerce(other), neg(self))

    def __mul__(self, other):
        return mul(self, _coerce(other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return mul(self, power(_coerce(other), Expr.num(-1)))

    def __rtruediv__(self, other):
        return mul(_coerce(other), power(self, Expr.num(-1)))

    def __pow__(self, other):
        return power(self, _coerce(other))

    def __neg__(self):
        return neg(self)

    def __str__(self):
        if self._str is None:
            self._str = to_string(self)
        return self._str

    def __repr__(self):
        return f"Expr({str(self)!r})"


def _coerce(value) -> Expr:
    if isinstance(value, Expr):
        return value
    if isinstance(value, (int, Q)) and not isinstance(value, bool):
        return Expr.num(value)
    if isinstance(value, float):
        return Expr.num(Q(str(value)))
    if isinstance(value, str):
        return parse(value)
    raise TypeError(f"Cannot use {value!r} in an expression")


def _atom_symbols(atom) -> set[str]:
    kind = atom[0]
    if kind == "sym":
        return set() if atom[1] in CONSTANT_NAMES else {atom[1]}
    if kind == "fn":
        return atom[2].free_symbols()
    if kind == "grp":
        return atom[1].free_symbols()
    if kind == "pow":
        return atom[1].free_symbols() | atom[2].free_symbols()
    return set()


ZERO = Expr()
ONE = Expr.num(1)
HALF = Expr.num(Q(1, 2))
PI = Expr.symbol("pi")
E = Expr.symbol("e")
I = Expr({((("i",), Q(1)),): Q(1)})  # noqa: E741


# ==========================================================================
# Core arithmetic
# ==========================================================================


def add(a: Expr, b: Expr) -> Expr:
    if not b.terms:
        return a
    if not a.terms:
        return b
    terms = dict(a.terms)
    for m, c in b.terms.items():
        terms[m] = terms.get(m, 0) + c
    return Expr(terms)


def neg(a: Expr) -> Expr:
    return Expr({m: -c for m, c in a.terms.items()})


def scale(a: Expr, k: Q) -> Expr:
    return Expr({m: c * k for m, c in a.terms.items()})


def mul(a: Expr, b: Expr) -> Expr:
    if not a.terms or not b.terms:
        return ZERO
    if a.is_number():
        return scale(b, a.number())
    if b.is_number():
        return scale(a, b.number())
    if len(a.terms) * len(b.terms) > 250_000:
        raise CalculatorError("Expression is too large to expand")
    result: dict = {}
    for m1, c1 in a.terms.items():
        for m2, c2 in b.terms.items():
            factors = dict(m1)
            for atom, e in m2:
                factors[atom] = factors.get(atom, 0) + e
            term = _from_factors(c1 * c2, factors)
            for m, c in term.terms.items():
                result[m] = result.get(m, 0) + c
    return Expr(result)


def _from_factors(coef: Q, factors: dict) -> Expr:
    """Normalise coef × Π atom^exponent into an expression."""
    clean = {}
    extras = []
    pows: dict = {}
    for atom, e in factors.items():
        e = Q(e)
        if e == 0:
            continue
        kind = atom[0]
        if kind == "pow":
            pows[atom[1]] = add(pows.get(atom[1], ZERO), scale(atom[2], e))
        elif kind == "i":
            if e.denominator != 1:
                raise CalculatorError("Fractional powers of i are not supported")
            k = int(e) % 4
            if k >= 2:
                coef = -coef
            if k % 2:
                clean[atom] = Q(1)
        elif kind == "root":
            whole = math.floor(e)
            coef *= Q(atom[1]) ** whole
            if e - whole:
                clean[atom] = e - whole
        elif kind == "grp" and e.denominator == 1 and e > 0:
            extras.append(_int_power(atom[1], int(e)))
        else:
            clean[atom] = e
    for base, exponent in pows.items():
        if exponent.is_number():
            extras.append(power(base, exponent))
        else:
            clean[("pow", base, exponent)] = Q(1)
    mono = tuple(sorted(clean.items(), key=lambda item: atom_key(item[0])))
    result = Expr({mono: coef})
    for extra in extras:
        result = mul(result, extra)
    return result


def _int_power(base: Expr, n: int) -> Expr:
    if n > MAX_POWER:
        raise CalculatorError(f"Powers above {MAX_POWER} are not expanded")
    if (len(base.terms) - 1) * n + 1 > MAX_TERMS:
        raise CalculatorError("Expression is too large to expand")
    result, square = ONE, base
    while n:
        if n & 1:
            result = mul(result, square)
        n >>= 1
        if n:
            square = mul(square, square)
    return result


def _number_power(c: Q, q: Q) -> Expr:
    """Exact value of the rational number c raised to the rational power q."""
    if q.denominator == 1:
        if c == 0 and q < 0:
            raise CalculatorError("Cannot divide by zero")
        if abs(c) != 1 and abs(q) * max(abs(c.numerator).bit_length(), c.denominator.bit_length()) > 100_000:
            raise CalculatorError("Result is too large")
        return Expr.num(c ** int(q))
    if c == 0:
        if q < 0:
            raise CalculatorError("Cannot divide by zero")
        return ZERO
    result = ONE
    if c < 0:
        if q.denominator == 2:
            result = _from_factors(Q(1), {("i",): q * 2})
        elif q.denominator % 2 == 1:
            result = Expr.num(-1 if q.numerator % 2 else 1)
        else:
            raise CalculatorError("Even roots of negative numbers are only supported for square roots")
        c = -c
    from .number_theory import prime_factors

    factors: dict = {}
    for part, sign in ((c.numerator, 1), (c.denominator, -1)):
        if part == 1:
            continue
        try:
            primes = prime_factors(part)
        except CalculatorError:
            raise CalculatorError("Number is too large for an exact root") from None
        for p, k in primes.items():
            factors[("root", p)] = factors.get(("root", p), 0) + sign * k * q
    return mul(result, _from_factors(Q(1), factors))


def _primitive(expr: Expr, allow_sign=True):
    """Split expr into (content, primitive part) with integer coprime coefficients."""
    coefs = list(expr.terms.values())
    num_gcd = 0
    den_lcm = 1
    for c in coefs:
        num_gcd = math.gcd(num_gcd, c.numerator)
        den_lcm = den_lcm * c.denominator // math.gcd(den_lcm, c.denominator)
    content = Q(num_gcd, den_lcm)
    if allow_sign and _leading_coef(expr) < 0:
        content = -content
    return content, scale(expr, 1 / content)


def _leading_coef(expr: Expr) -> Q:
    names = sorted(expr.free_symbols())
    first = min(expr.terms.items(), key=lambda item: _term_order(item, names))
    return first[1]


def power(base: Expr, exponent: Expr) -> Expr:
    """base ** exponent, simplified."""
    if exponent.is_number():
        q = exponent.number()
        if q == 0:
            return ONE
        if q == 1:
            return base
        if base.is_zero():
            if q < 0:
                raise CalculatorError("Cannot divide by zero")
            return ZERO
        if len(base.terms) == 1:
            ((mono, coef),) = base.terms.items()
            factors = {atom: e * q for atom, e in mono}
            return mul(_number_power(coef, q), _from_factors(Q(1), factors))
        if q.denominator == 1 and q > 0:
            return _int_power(base, int(q))
        content, prim = _primitive(base, allow_sign=q.denominator == 1)
        if content != 1:
            return mul(_number_power(content, q), power(prim, exponent))
        return _from_factors(Q(1), {("grp", prim): q})
    if base == ONE:
        return ONE
    if base.is_zero():
        return ZERO
    if base == E and len(exponent.terms) == 1:
        ((mono, coef),) = exponent.terms.items()
        if len(mono) == 1 and mono[0][0][0] == "fn" and mono[0][0][1] == "ln" and mono[0][1] == 1:
            return power(mono[0][0][2], Expr.num(coef))  # e^(k ln u) = u^k
    return _from_factors(Q(1), {("pow", base, exponent): Q(1)})


# ==========================================================================
# Functions
# ==========================================================================

_SIN_VALUES = None


def _exact_candidates():
    global _SIN_VALUES
    if _SIN_VALUES is None:
        r2, r3 = power(Expr.num(2), HALF), power(Expr.num(3), HALF)
        values = [ZERO, Expr.num(Q(1, 2)), scale(r2, Q(1, 2)), scale(r3, Q(1, 2)), ONE, r3, scale(r3, Q(1, 3))]
        _SIN_VALUES = [(to_number(v), v) for v in values] + [(-to_number(v), neg(v)) for v in values[1:]]
    return _SIN_VALUES


def _pi_multiple(arg: Expr):
    """Return c if arg == c·pi for rational c (or 0), else None."""
    if arg.is_zero():
        return Q(0)
    if len(arg.terms) == 1:
        ((mono, coef),) = arg.terms.items()
        if mono == ((("sym", "pi"), Q(1)),):
            return coef
    return None


def _leading_negative(arg: Expr) -> bool:
    return bool(arg.terms) and _leading_coef(arg) < 0


def apply_function(name: str, args: list[Expr]) -> Expr:
    name = _ALIASES.get(name, name)
    if name == "log" and len(args) == 2:
        return mul(apply_function("ln", [args[0]]), power(apply_function("ln", [args[1]]), Expr.num(-1)))
    if name == "root":
        if len(args) != 2 or not args[1].is_number() or args[1].number() == 0:
            raise CalculatorError("root(x, n) needs a non-zero number n")
        return power(args[0], Expr.num(1 / args[1].number()))
    if len(args) != 1:
        raise CalculatorError(f"{name} takes one argument")
    (u,) = args
    if name == "sqrt":
        return power(u, HALF)
    if name == "cbrt":
        return power(u, Expr.num(Q(1, 3)))
    if name == "exp":
        return power(E, u)
    if name == "factorial":
        if u.is_number() and u.number().denominator == 1 and 0 <= u.number() <= 1000:
            return Expr.num(math.factorial(int(u.number())))
        raise CalculatorError("factorial needs a whole number from 0 to 1000")
    if name == "abs":
        if not u.free_symbols():
            value = to_number(u)
            if not isinstance(value, complex):
                return u if value >= 0 else neg(u)
    if name == "ln":
        if u == ONE:
            return ZERO
        if u == E:
            return ONE
        if len(u.terms) == 1:
            ((mono, coef),) = u.terms.items()
            if coef == 1 and len(mono) == 1:
                atom, e = mono[0]
                if atom[0] == "pow" and atom[1] == E:
                    return atom[2]
                if atom == ("sym", "e"):
                    return Expr.num(e)
    if name == "log" and u.is_number() and u.number() > 0:
        value = u.number()
        k = round(math.log10(value))
        if Q(10) ** k == value:
            return Expr.num(k)
    if name in ("sin", "cos", "tan"):
        c = _pi_multiple(u)
        if c is not None and (c * 12).denominator == 1:
            exact = _exact_trig(name, c)
            if exact is not None:
                return exact
        if _leading_negative(u):
            inner = apply_function(name, [neg(u)])
            return inner if name == "cos" else neg(inner)
    if name in ("asin", "atan", "sinh", "tanh") and _leading_negative(u):
        return neg(apply_function(name, [neg(u)]))
    if name == "cosh" and _leading_negative(u):
        return apply_function(name, [neg(u)])
    if u.is_zero():
        zero_values = {"asin": ZERO, "atan": ZERO, "acos": scale(PI, Q(1, 2)), "sinh": ZERO, "cosh": ONE,
                       "tanh": ZERO}
        if name in zero_values:
            return zero_values[name]
    if u == ONE:
        one_values = {"asin": scale(PI, Q(1, 2)), "acos": ZERO, "atan": scale(PI, Q(1, 4))}
        if name in one_values:
            return one_values[name]
    if name not in FUNCTION_NAMES:
        raise CalculatorError(f"Unknown function: {name}")
    return Expr.atom(("fn", name, u))


def _exact_trig(name: str, c: Q):
    angle = float(c % 2) * math.pi
    value = {"sin": math.sin, "cos": math.cos, "tan": math.tan}[name](angle)
    if name == "tan" and abs(math.cos(angle)) < 1e-12:
        raise CalculatorError("tan is undefined at odd multiples of pi/2")
    for number, exact in _exact_candidates():
        if abs(number - value) < 1e-12:
            return exact
    return None


# ==========================================================================
# Parsing
# ==========================================================================


def parse(text: str) -> Expr:
    """Parse calculator syntax (``3x^2 - 2xy``, ``sqrt(8)``, ``(x+1)/(x-1)``)."""
    if isinstance(text, Expr):
        return text
    source = preprocess(str(text), FUNCTION_NAMES, lowercase=False)
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError:
        raise CalculatorError("Invalid syntax") from None
    try:
        return _build(tree.body)
    except RecursionError:
        raise CalculatorError("Expression is nested too deeply") from None


def _build(node) -> Expr:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalculatorError("Only real numbers can be used here")
        return Expr.num(Q(str(value)) if isinstance(value, float) else value)
    if isinstance(node, ast.Name):
        name = node.id
        if name == "i":
            return I
        if name in FUNCTION_NAMES:
            raise CalculatorError(f"{name} is a function: use {name}(...)")
        if name == "inf":
            raise CalculatorError("Infinity cannot be used in algebra")
        return Expr.symbol(name)
    if isinstance(node, ast.BinOp):
        left, right = _build(node.left), _build(node.right)
        if isinstance(node.op, ast.Add):
            return add(left, right)
        if isinstance(node.op, ast.Sub):
            return add(left, neg(right))
        if isinstance(node.op, ast.Mult):
            return mul(left, right)
        if isinstance(node.op, ast.Div):
            if right.is_zero():
                raise CalculatorError("Cannot divide by zero")
            return mul(left, power(right, Expr.num(-1)))
        if isinstance(node.op, ast.Pow):
            return power(left, right)
        if isinstance(node.op, (ast.Mod, ast.FloorDiv)) and left.is_number() and right.is_number():
            if right.number() == 0:
                raise CalculatorError("Cannot divide by zero")
            a, b = left.number(), right.number()
            return Expr.num(a % b if isinstance(node.op, ast.Mod) else a // b)
        raise CalculatorError("Unsupported operator in algebra")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _build(node.operand)
        return neg(value) if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id not in FUNCTION_NAMES:
            raise CalculatorError(f"Unknown function: {node.func.id}")
        return apply_function(node.func.id, [_build(a) for a in node.args])
    if isinstance(node, ast.Compare):
        raise CalculatorError("Use 'solve' for equations and inequalities")
    raise CalculatorError("Unsupported expression")


# ==========================================================================
# Printing
# ==========================================================================


def _degree(mono) -> Q:
    return sum((e for atom, e in mono if atom[0] == "sym" and atom[1] not in CONSTANT_NAMES), Q(0))


def _term_order(item, names):
    mono, _ = item
    exps = dict((atom[1], e) for atom, e in mono if atom[0] == "sym")
    # Polynomials put the constant last (x + 1); pure numbers first (1 + sqrt(2), -1 - 2i).
    constant_rank = (mono == ()) if names else (mono != ())
    return (-_degree(mono), tuple(-abs(exps.get(n, 0)) for n in names), constant_rank,
            tuple((atom_key(a), -e) for a, e in mono))


def _frac(e: Q) -> str:
    return str(e.numerator) if e.denominator == 1 else f"({e.numerator}/{e.denominator})"


def _is_simple(expr: Expr) -> bool:
    if expr.is_number():
        n = expr.number()
        return n >= 0 and n.denominator == 1
    if len(expr.terms) == 1:
        ((mono, coef),) = expr.terms.items()
        return coef == 1 and len(mono) == 1 and mono[0][1] == 1 and mono[0][0][0] in ("sym", "fn")
    return False


def _power_text(base_text: str, e: Q, wrap: bool) -> str:
    if e == 1:
        return f"({base_text})" if wrap else base_text
    if e == Q(1, 2):
        return f"sqrt({base_text})"
    if e == Q(1, 3):
        return f"cbrt({base_text})"
    text = f"({base_text})" if wrap else base_text
    return f"{text}^{_frac(e)}"


def _factors_text(factors) -> str:
    """Text for a product of atoms with positive exponents."""
    roots: dict = {}
    parts = []
    for atom, e in factors:
        kind = atom[0]
        if kind == "root":
            roots[e] = roots.get(e, 1) * atom[1]
            continue
        if kind == "sym":
            parts.append(_power_text(atom[1], e, False))
        elif kind == "i":
            parts.append("i")
        elif kind == "fn":
            parts.append(_power_text(f"{atom[1]}({atom[2]})", e, False))
        elif kind == "grp":
            parts.append(_power_text(str(atom[1]), e, True))
        else:
            base, exponent = atom[1], atom[2]
            b = str(base) if _is_simple(base) else f"({base})"
            x = str(exponent) if _is_simple(exponent) else f"({exponent})"
            parts.append(_power_text(f"{b}^{x}", e, e != 1))
    root_parts = [_power_text(str(n), e, False) for e, n in sorted(roots.items())]
    return "·".join(root_parts + parts)


def _term_text(num, den, coef: Q):
    sign = "-" if coef < 0 else "+"
    c = abs(coef)
    p, q = c.numerator, c.denominator
    num_text = _factors_text(num)
    top = (str(p) if p != 1 else "") + num_text if num_text else str(p)
    den_text = _factors_text(den)
    if q != 1 and den_text:
        return sign, f"{top}/({q}{den_text})"
    if q != 1:
        return sign, f"{top}/{q}"
    if den_text:
        return sign, f"{top}/({den_text})" if len(den) > 1 else f"{top}/{den_text}"
    return sign, top


def to_string(expr: Expr) -> str:
    if not expr.terms:
        return "0"
    names = sorted(expr.free_symbols())
    items = sorted(expr.terms.items(), key=lambda item: _term_order(item, names))
    groups: dict = {}
    for mono, coef in items:
        num = tuple((a, e) for a, e in mono if e > 0)
        den = tuple((a, -e) for a, e in mono if e < 0)
        groups.setdefault(den, []).append((num, coef))
    pieces = []
    for den, members in groups.items():
        if not den or len(members) == 1:
            pieces += [_term_text(num, den, coef) for num, coef in members]
            continue
        numer = Expr({num: coef for num, coef in members})
        lcm = 1
        for c in numer.terms.values():
            lcm = lcm * c.denominator // math.gcd(lcm, c.denominator)
        numer = scale(numer, Q(lcm))
        sign = "+"
        if all(c < 0 for c in numer.terms.values()):
            numer, sign = neg(numer), "-"
        bottom = _factors_text(den)
        if lcm != 1 or len(den) > 1:
            bottom = f"({lcm if lcm != 1 else ''}{bottom})"
        pieces.append((sign, f"({numer})/{bottom}"))
    is_complex_number = not names and any(atom == ("i",) for mono in expr.terms for atom, _ in mono)
    if pieces[0][0] == "-" and not is_complex_number:
        # Prefer a positive first term: 1 - x^2 rather than -x^2 + 1 (but keep -1 + 2i).
        positive = next((k for k, piece in enumerate(pieces) if piece[0] == "+"), None)
        if positive is not None:
            pieces.insert(0, pieces.pop(positive))
    first_sign, first = pieces[0]
    out = ("-" if first_sign == "-" else "") + first
    for sign, text in pieces[1:]:
        out += f" {sign} {text}"
    return out


# ==========================================================================
# Evaluation and substitution
# ==========================================================================

_NUMERIC = {
    "sin": (math.sin, cmath.sin), "cos": (math.cos, cmath.cos), "tan": (math.tan, cmath.tan),
    "sec": (lambda x: 1 / math.cos(x), lambda x: 1 / cmath.cos(x)),
    "csc": (lambda x: 1 / math.sin(x), lambda x: 1 / cmath.sin(x)),
    "cot": (lambda x: 1 / math.tan(x), lambda x: 1 / cmath.tan(x)),
    "asin": (math.asin, cmath.asin), "acos": (math.acos, cmath.acos), "atan": (math.atan, cmath.atan),
    "sinh": (math.sinh, cmath.sinh), "cosh": (math.cosh, cmath.cosh), "tanh": (math.tanh, cmath.tanh),
    "ln": (math.log, cmath.log), "log": (math.log10, cmath.log10), "abs": (abs, abs),
}


def to_number(expr: Expr, values: dict | None = None):
    """Numeric value of an expression (variables taken from ``values``)."""
    values = values or {}
    total = 0
    try:
        for mono, coef in expr.terms.items():
            term = float(coef)
            for atom, e in mono:
                term *= _atom_value(atom, values) ** float(e)
            total += term
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise CalculatorError(f"Cannot evaluate: {exc}") from None
    if isinstance(total, complex) and abs(total.imag) < 1e-12 * max(1.0, abs(total.real)):
        return total.real
    return total


def _atom_value(atom, values):
    kind = atom[0]
    if kind == "sym":
        if atom[1] in values:
            return values[atom[1]]
        if atom[1] == "pi":
            return math.pi
        if atom[1] == "e":
            return math.e
        raise CalculatorError(f"No value given for {atom[1]}")
    if kind == "i":
        return 1j
    if kind == "root":
        return atom[1]
    if kind == "fn":
        arg = to_number(atom[2], values)
        real, complex_ = _NUMERIC[atom[1]]
        if isinstance(arg, complex):
            return complex_(arg)
        try:
            return real(arg)
        except ValueError:
            return complex_(arg)
    if kind == "grp":
        return to_number(atom[1], values)
    return to_number(atom[1], values) ** to_number(atom[2], values)


def substitute(expr: Expr, mapping: dict) -> Expr:
    """Replace variables by expressions, e.g. substitute(f, {"x": parse("y + 1")})."""
    mapping = {k: _coerce(v) for k, v in mapping.items()}
    result = ZERO
    for mono, coef in expr.terms.items():
        term = Expr.num(coef)
        for atom, e in mono:
            term = mul(term, power(_substitute_atom(atom, mapping), Expr.num(e)))
        result = add(result, term)
    return result


def _substitute_atom(atom, mapping) -> Expr:
    kind = atom[0]
    if kind == "sym":
        return mapping.get(atom[1], Expr.symbol(atom[1]))
    if kind == "i":
        return I
    if kind == "root":
        return Expr.num(atom[1])
    if kind == "fn":
        return apply_function(atom[1], [substitute(atom[2], mapping)])
    if kind == "grp":
        return substitute(atom[1], mapping)
    return power(substitute(atom[1], mapping), substitute(atom[2], mapping))


# ==========================================================================
# Polynomials
# ==========================================================================


def polynomial_coefficients(expr: Expr, var: str):
    """{degree: coefficient Expr} if expr is a polynomial in ``var``, else None."""
    coeffs: dict = {}
    for mono, coef in expr.terms.items():
        degree = 0
        rest = []
        for atom, e in mono:
            if atom == ("sym", var):
                if e.denominator != 1 or e < 0:
                    return None
                degree = int(e)
            elif var in _atom_symbols(atom):
                return None
            else:
                rest.append((atom, e))
        coeffs[degree] = add(coeffs.get(degree, ZERO), Expr({tuple(rest): coef}))
    return {d: c for d, c in coeffs.items() if not c.is_zero()}


def _rational_coeffs(expr: Expr, var: str):
    """Coefficient list (lowest degree first) of a polynomial with rational coefficients."""
    coeffs = polynomial_coefficients(expr, var)
    if coeffs is None or any(not c.is_number() for c in coeffs.values()):
        return None
    degree = max(coeffs, default=0)
    return [coeffs[d].number() if d in coeffs else Q(0) for d in range(degree + 1)]


def _from_coeffs(coeffs, var: str) -> Expr:
    """Build Σ c_k var^k from a coefficient list (lowest degree first)."""
    terms = {}
    for k, c in enumerate(coeffs):
        if c:
            terms[(((("sym", var), Q(k)),) if k else ())] = Q(c)
    return Expr(terms)


def _ptrim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def _pdivmod(a, b):
    a, b = _ptrim(a), _ptrim(b)
    if not b:
        raise CalculatorError("Cannot divide by the zero polynomial")
    quotient = [Q(0)] * max(1, len(a) - len(b) + 1)
    rem = list(a)
    while len(rem) >= len(b) and rem:
        shift = len(rem) - len(b)
        factor = rem[-1] / b[-1]
        quotient[shift] = factor
        for i, c in enumerate(b):
            rem[shift + i] -= factor * c
        rem = _ptrim(rem)
    return _ptrim(quotient), rem


def _pgcd(a, b):
    a, b = _ptrim(a), _ptrim(b)
    while b:
        a, b = b, _pdivmod(a, b)[1]
    return [c / a[-1] for c in a] if a else a


def _pmul(a, b):
    out = [Q(0)] * (len(a) + len(b) - 1) if a and b else []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _divisors(n: int) -> list[int]:
    from .number_theory import divisors

    return divisors(n)


def _find_rational_root(poly):
    a0, an = int(poly[0]), int(poly[-1])
    if a0 == 0:
        return Q(0)
    try:
        ps, qs = _divisors(abs(a0)), _divisors(abs(an))
    except CalculatorError:
        return None
    if len(ps) * len(qs) > 50_000:
        return None
    n = len(poly) - 1
    for p in ps:
        for q in qs:
            if math.gcd(p, q) != 1:
                continue
            for cand in (p, -p):
                if sum(int(c) * cand**k * q ** (n - k) for k, c in enumerate(poly)) == 0:
                    return Q(cand, q)
    return None


def _peval_int(poly, x):
    return sum(int(c) * x**k for k, c in enumerate(poly))


def _find_quadratic_factor(poly):
    """Kronecker's method: an integer quadratic factor of an integer polynomial."""
    values = [_peval_int(poly, x) for x in (0, 1, -1)]
    if 0 in values:
        return None
    try:
        divs = [_divisors(abs(v)) for v in values]
    except CalculatorError:
        return None
    if 8 * len(divs[0]) * len(divs[1]) * len(divs[2]) > 400_000:
        return None
    for d0 in divs[0]:
        for d1 in divs[1]:
            for s1 in (1, -1):
                for d2 in divs[2]:
                    for s2 in (1, -1):
                        v1, v2 = s1 * d1, s2 * d2
                        if (v1 + v2) % 2 or (v1 - v2) % 2:
                            continue
                        a = (v1 + v2) // 2 - d0
                        b = (v1 - v2) // 2
                        if a <= 0:
                            continue
                        for c in (d0, -d0):
                            a2 = (v1 + v2) // 2 - c
                            if a2 <= 0:
                                continue
                            cand = [Q(c), Q(b), Q(a2)]
                            quotient, rem = _pdivmod(poly, cand)
                            if not rem and all(x.denominator == 1 for x in quotient):
                                return cand
    return None


def _factor_int_poly(poly):
    """Factor a primitive integer polynomial (lowest degree first) over the rationals."""
    poly = [Q(c) for c in poly]
    factors = []

    def pull(divisor):
        nonlocal poly
        count = 0
        while len(poly) > 1:
            quotient, rem = _pdivmod(poly, divisor)
            if rem or any(c.denominator != 1 for c in quotient):
                break
            poly = quotient
            count += 1
        if count:
            factors.append((divisor, count))
        return count

    while len(poly) > 2:
        root = _find_rational_root(poly)
        if root is None:
            break
        pull([Q(-root.numerator), Q(root.denominator)])
    while len(poly) > 4:
        quad = _find_quadratic_factor(poly)
        if quad is None or not pull(quad):
            break
    if len(poly) > 1:
        factors.append((poly, 1))
    elif poly and poly[0] != 1:
        factors.append((poly, 1))
    return factors


def factor_list(expr: Expr):
    """Factor into (constant, [(factor, multiplicity), ...]) over the rationals."""
    if expr.is_zero():
        return Q(0), []
    if expr.is_number():
        return expr.number(), []
    content, prim = _primitive(expr)
    factors = []
    # common monomial factor
    monos = list(prim.terms)
    common = {}
    for atom, e in monos[0]:
        exps = [dict(m).get(atom) for m in monos]
        if all(x is not None and x > 0 for x in exps):
            common[atom] = min(exps)
    if common and len(monos) > 1:
        divisor = {atom: -e for atom, e in common.items()}
        prim = Expr({tuple(sorted(_merge(m, divisor).items(), key=lambda it: atom_key(it[0]))): c
                     for m, c in prim.terms.items()})
    for atom, e in sorted(common.items(), key=lambda it: atom_key(it[0])):
        if e.denominator == 1 and atom[0] != "root":
            factors.append((Expr.atom(atom), int(e)))
        else:
            factors.append((Expr.atom(atom, e), 1))
    if len(prim.terms) == 1:
        ((mono, coef),) = prim.terms.items()
        if mono:
            if not common:
                factors.append((Expr({mono: Q(1)}), 1))
        content *= coef
        return content, factors
    factors += _factor_primitive(prim)
    return content, factors


def _merge(mono, extra):
    out = dict(mono)
    for atom, e in extra.items():
        out[atom] = out.get(atom, 0) + e
        if out[atom] == 0:
            del out[atom]
    return out


def _factor_primitive(prim: Expr):
    atoms = set()
    integral = True
    for mono in prim.terms:
        for atom, e in mono:
            atoms.add(atom)
            integral &= e.denominator == 1 and e > 0
    if not integral or not 1 <= len(atoms) <= 2:
        return [(prim, 1)]
    atoms = sorted(atoms, key=atom_key)
    u = atoms[0]
    if len(atoms) == 1:
        poly = [Q(0)] * (1 + max(int(dict(m).get(u, 0)) for m in prim.terms))
        for m, c in prim.terms.items():
            poly[int(dict(m).get(u, 0))] = c
        return [(_poly_in_atom(p, u, None, len(p) - 1), mult) for p, mult in _factor_int_poly(poly)]
    w = atoms[1]
    degrees = {int(sum(e for _, e in m)) for m in prim.terms}
    if len(degrees) != 1:
        return [(prim, 1)]
    (n,) = degrees
    poly = [Q(0)] * (n + 1)
    for m, c in prim.terms.items():
        poly[int(dict(m).get(u, 0))] = c
    out = []
    for p, mult in _factor_int_poly(_ptrim(poly)):
        out.append((_poly_in_atom(p, u, w, len(p) - 1), mult))
    return out


def _poly_in_atom(poly, u, w, degree) -> Expr:
    """Σ c_k u^k (w^(degree-k)) as an expression with positive leading coefficient."""
    terms = {}
    for k, c in enumerate(poly):
        if not c:
            continue
        factors = {}
        if k:
            factors[u] = Q(k)
        if w is not None and degree - k:
            factors[w] = Q(degree - k)
        terms[tuple(sorted(factors.items(), key=lambda it: atom_key(it[0])))] = c
    expr = Expr(terms)
    if _leading_coef(expr) < 0:
        expr = neg(expr)
    return expr


def factor_string(constant: Q, factors, bare: bool = True) -> str:
    """Text for constant × Π factor^multiplicity, e.g. ``2x(x - 1)^2``.

    With ``bare`` a lone factor is written without parentheses (``x^2 + 1``).
    """
    if not factors:
        return str(Expr.num(constant))
    if bare and len(factors) == 1 and factors[0][1] == 1 and constant in (1, -1):
        text = str(factors[0][0])
        if constant == 1:
            return text
        return f"-({text})" if len(factors[0][0].terms) > 1 else f"-{text}"
    parts = []
    for f, m in factors:
        text = str(f)
        if len(f.terms) > 1 or (m > 1 and not _is_simple(f)):
            text = f"({text})"
        parts.append(text + (f"^{m}" if m > 1 else ""))
    body = parts[0]
    for part in parts[1:]:
        joined = part.startswith("(") or body.endswith(")") or body[-1].isdigit()
        body += part if joined and part.startswith("(") else "·" + part
    if constant == 1:
        return body
    if constant == -1:
        return "-" + body
    const_text = str(Expr.num(constant))
    if constant.denominator != 1:
        const_text = f"({const_text})"
    return const_text + body if body[0] in "(" or body[0].isalpha() else f"{const_text}·{body}"


# ==========================================================================
# Rational expressions and simplification
# ==========================================================================


def together(expr: Expr):
    """Write expr as one fraction: (numerator, denominator)."""
    den = {}
    for mono in expr.terms:
        for atom, e in mono:
            if e < 0:
                den[atom] = max(den.get(atom, Q(0)), -e)
    numerator = ZERO
    for mono, coef in expr.terms.items():
        numerator = add(numerator, _from_factors(coef, _merge(mono, den)))
    denominator = _from_factors(Q(1), den)
    lcm = 1
    for c in list(numerator.terms.values()) + list(denominator.terms.values()):
        lcm = lcm * c.denominator // math.gcd(lcm, c.denominator)
    return scale(numerator, Q(lcm)), scale(denominator, Q(lcm))


def _cancel(numerator: Expr, denominator: Expr):
    """Cancel common factors; returns (constant, numerator factors, denominator factors)."""
    names = numerator.free_symbols() | denominator.free_symbols()
    if len(names) == 1:
        (var,) = names
        a, b = _rational_coeffs(numerator, var), _rational_coeffs(denominator, var)
        if a is not None and b is not None and len(b) > 1:
            g = _pgcd(a, b)
            if len(g) > 1:
                numerator = _from_coeffs(_pdivmod(a, g)[0], var)
                denominator = _from_coeffs(_pdivmod(b, g)[0], var)
    cn, fn = factor_list(numerator)
    cd, fd = factor_list(denominator)
    constant = cn / cd if cd else cn
    fn = [list(item) for item in fn]
    remaining_den = []
    for f, m in fd:
        for item in fn:
            g, k = item
            if not k:
                continue
            match = g == f
            if not match and g == neg(f):
                match = True
                constant *= (-1) ** min(m, k)
            if match:
                common = min(m, k)
                item[1] -= common
                m -= common
                if not m:
                    break
        if m:
            remaining_den.append((f, m))
    return constant, [(f, m) for f, m in fn if m], remaining_den


def _product(constant: Q, factors) -> Expr:
    result = Expr.num(constant)
    for f, m in factors:
        result = mul(result, power(f, Expr.num(m)))
    return result


def simplify(expr) -> Expr:
    """Combine into a single simplified fraction, cancel common factors,
    and apply sin² + cos² = 1 where it makes the result shorter.

    The returned expression prints as one fraction, e.g. ``(x + y)/(x·y)``.
    """
    expr = _coerce(expr)
    numerator, denominator = together(expr)
    if denominator.is_number():
        return _trig_simplify(scale(numerator, 1 / denominator.number()))
    constant, num_factors, den_factors = _cancel(numerator, denominator)
    if not den_factors:
        return _trig_simplify(_product(constant, num_factors))
    top = _trig_simplify(_product(Q(constant.numerator), num_factors))
    value = scale(top, Q(1, constant.denominator))
    for f, m in den_factors:
        if len(f.terms) == 1:
            value = mul(value, power(f, Expr.num(-m)))
        else:
            value = mul(value, _from_factors(Q(1), {("grp", f): Q(-m)}))
    top_text = str(top) if len(top.terms) == 1 else f"({top})"
    den_text = factor_string(Q(constant.denominator), den_factors, bare=False)
    single = len(den_factors) == 1 and constant.denominator == 1 and (
        len(den_factors[0][0].terms) > 1 or _is_simple(den_factors[0][0]))
    value._str = f"{top_text}/{den_text}" if single else f"{top_text}/({den_text})"
    return value


def _trig_simplify(expr: Expr) -> Expr:
    best = expr
    args = {atom[2] for mono in expr.terms for atom, e in mono if atom[0] == "fn" and atom[1] in ("sin", "cos")}
    for arg in args:
        for name, other in (("cos", "sin"), ("sin", "cos")):
            atom = ("fn", name, arg)
            replacement = add(ONE, neg(power(apply_function(other, [arg]), Expr.num(2))))
            candidate = _rewrite_square(best, atom, replacement)
            if len(str(candidate)) < len(str(best)):
                best = candidate
    return best


def _rewrite_square(expr, atom, replacement):
    result = ZERO
    for mono, coef in expr.terms.items():
        factors = dict(mono)
        e = factors.get(atom, Q(0))
        if e.denominator == 1 and e >= 2:
            pairs = int(e) // 2
            factors[atom] = e - 2 * pairs
            term = mul(_from_factors(coef, factors), _int_power(replacement, pairs))
        else:
            term = Expr({mono: coef})
        result = add(result, term)
    return result


def expand(expr) -> Expr:
    return _coerce(expr)


def factor(expr) -> str:
    """Factored form as text, e.g. ``"2(x - 1)(x + 3)^2"``."""
    expr = _coerce(expr)
    numerator, denominator = together(expr)
    if denominator.is_number():
        constant, factors = factor_list(scale(numerator, 1 / denominator.number()))
        return factor_string(constant, factors)
    constant, top, bottom = _cancel(numerator, denominator)
    if not bottom:
        return factor_string(constant, top)
    num_text = factor_string(Q(constant.numerator), top) if top else str(constant.numerator)
    den_text = factor_string(Q(constant.denominator), bottom, bare=False)
    if len(bottom) + (constant.denominator != 1) > 1 or (bottom and len(bottom[0][0].terms) > 1 and
                                                         bottom[0][1] == 1 and constant.denominator != 1):
        den_text = f"({den_text})"
    if top and len(top) == 1 and len(top[0][0].terms) > 1 and top[0][1] == 1 and constant.numerator in (1, -1):
        num_text = num_text if num_text.startswith(("(", "-(")) else f"({num_text})"
    return f"{num_text}/{den_text}"


def best_form(expr: Expr) -> Expr:
    """The shorter of the expanded and the simplified forms."""
    simplified = simplify(expr)
    return simplified if len(str(simplified)) <= len(str(expr)) else expr


# ==========================================================================
# Calculus
# ==========================================================================


def derivative(expr, var: str = "x", order: int = 1) -> Expr:
    expr = _coerce(expr)
    if order < 1 or order > 20:
        raise CalculatorError("Order must be between 1 and 20")
    for _ in range(order):
        expr = _diff(expr, var)
    return best_form(expr)


def _diff(expr: Expr, var: str) -> Expr:
    result = ZERO
    for mono, coef in expr.terms.items():
        for index, (atom, e) in enumerate(mono):
            d_atom = _diff_atom(atom, var)
            if d_atom.is_zero():
                continue
            rest = {a: x for j, (a, x) in enumerate(mono) if j != index}
            if e != 1:
                rest[atom] = e - 1
            result = add(result, mul(_from_factors(coef * e, rest), d_atom))
    return result


def _diff_atom(atom, var: str) -> Expr:
    kind = atom[0]
    if kind == "sym":
        return ONE if atom[1] == var else ZERO
    if kind in ("i", "root"):
        return ZERO
    if kind == "grp":
        return _diff(atom[1], var)
    if kind == "pow":
        base, exponent = atom[1], atom[2]
        d_exp, d_base = _diff(exponent, var), _diff(base, var)
        inner = ZERO
        if not d_exp.is_zero():
            inner = add(inner, mul(d_exp, apply_function("ln", [base])))
        if not d_base.is_zero():
            inner = add(inner, mul(mul(exponent, d_base), power(base, Expr.num(-1))))
        return mul(Expr.atom(atom), inner)
    name, u = atom[1], atom[2]
    du = _diff(u, var)
    if du.is_zero():
        return ZERO
    f = lambda n: apply_function(n, [u])  # noqa: E731
    minus_one = Expr.num(-1)
    table = {
        "sin": lambda: f("cos"),
        "cos": lambda: neg(f("sin")),
        "tan": lambda: power(f("cos"), Expr.num(-2)),
        "sec": lambda: mul(f("sec"), f("tan")),
        "csc": lambda: neg(mul(f("csc"), f("cot"))),
        "cot": lambda: neg(power(f("sin"), Expr.num(-2))),
        "asin": lambda: power(add(ONE, neg(mul(u, u))), Expr.num(Q(-1, 2))),
        "acos": lambda: neg(power(add(ONE, neg(mul(u, u))), Expr.num(Q(-1, 2)))),
        "atan": lambda: power(add(ONE, mul(u, u)), minus_one),
        "sinh": lambda: f("cosh"),
        "cosh": lambda: f("sinh"),
        "tanh": lambda: power(f("cosh"), Expr.num(-2)),
        "ln": lambda: power(u, minus_one),
        "log": lambda: power(mul(u, apply_function("ln", [Expr.num(10)])), minus_one),
        "abs": lambda: mul(u, power(f("abs"), minus_one)),
    }
    return mul(table[name](), du)


def _linear_slope(u: Expr, var: str):
    """a if u = a·var + b (a free of var), else None."""
    coeffs = polynomial_coefficients(u, var)
    if coeffs is None or max(coeffs, default=0) != 1:
        return None
    return coeffs[1]


def integrate(expr, var: str = "x") -> Expr:
    """Indefinite integral (without the + C)."""
    expr = _coerce(expr)
    numerator, denominator = together(expr)
    if var in denominator.free_symbols():
        try:
            expr = partial_fractions(expr, var)
        except CalculatorError:
            pass
    result = ZERO
    for mono, coef in expr.terms.items():
        result = add(result, _integrate_term(mono, coef, var))
    return result


def _integrate_term(mono, coef, var):
    const = {a: e for a, e in mono if var not in _atom_symbols(a)}
    parts = [(a, e) for a, e in mono if var in _atom_symbols(a)]
    c = _from_factors(coef, const)
    x = Expr.symbol(var)
    fail = CalculatorError("No symbolic antiderivative found (try the calculus calculator for a numeric "
                           "definite integral)")
    if not parts:
        return mul(c, x)
    if len(parts) == 1:
        atom, e = parts[0]
        kind = atom[0]
        if kind == "sym":
            if e == -1:
                return mul(c, apply_function("ln", [x]))
            return mul(c, scale(power(x, Expr.num(e + 1)), 1 / (e + 1)))
        if kind == "grp":
            a = _linear_slope(atom[1], var)
            if a is not None:
                base = atom[1]
                if e == -1:
                    return mul(c, mul(apply_function("ln", [base]), power(a, Expr.num(-1))))
                return mul(c, mul(power(base, Expr.num(e + 1)), power(scale(a, e + 1), Expr.num(-1))))
            if e == -1:
                return mul(c, _integrate_inverse_quadratic(atom[1], var))
        if kind == "pow" and var not in atom[1].free_symbols():
            a = _linear_slope(atom[2], var)
            if a is not None and e == 1:
                log_base = apply_function("ln", [atom[1]])
                return mul(c, mul(Expr.atom(atom), power(mul(a, log_base), Expr.num(-1))))
        if kind == "fn":
            u = atom[2]
            a = _linear_slope(u, var)
            if a is not None:
                inv_a = power(a, Expr.num(-1))
                f = lambda n, arg=u: apply_function(n, [arg])  # noqa: E731
                name = atom[1]
                table = {
                    ("sin", 1): lambda: neg(f("cos")),
                    ("cos", 1): lambda: f("sin"),
                    ("tan", 1): lambda: neg(apply_function("ln", [f("cos")])),
                    ("sinh", 1): lambda: f("cosh"),
                    ("cosh", 1): lambda: f("sinh"),
                    ("cos", -2): lambda: f("tan"),
                    ("sec", 2): lambda: f("tan"),
                    ("sin", -2): lambda: neg(power(f("tan"), Expr.num(-1))),
                    ("sin", 2): lambda: add(scale(u, Q(1, 2)), scale(f("sin", scale(u, 2)), Q(-1, 4))),
                    ("cos", 2): lambda: add(scale(u, Q(1, 2)), scale(f("sin", scale(u, 2)), Q(1, 4))),
                }
                if (name, e) in table:
                    return mul(c, mul(table[(name, e)](), inv_a))
        raise fail
    if len(parts) == 2:
        sym = [p for p in parts if p[0] == ("sym", var)]
        other = [p for p in parts if p[0] != ("sym", var)]
        if sym and other:
            n = sym[0][1]
            atom, e = other[0]
            if atom[0] == "grp" and e == -1 and n == 1:
                return mul(c, _integrate_x_over_quadratic(atom[1], var))
            if n.denominator == 1 and 0 < n <= 20 and e == 1 and atom[0] in ("pow", "fn"):
                # integration by parts, tabular method
                poly, g = power(x, Expr.num(n)), Expr.atom(atom)
                total, sign = ZERO, 1
                for _ in range(int(n) + 1):
                    g = integrate(g, var)
                    total = add(total, scale(mul(poly, g), Q(sign)))
                    poly, sign = _diff(poly, var), -sign
                    if poly.is_zero():
                        break
                return mul(c, total)
    raise fail


def _quadratic_parts(q: Expr, var: str):
    coeffs = _rational_coeffs(q, var)
    if coeffs is None or len(coeffs) != 3:
        raise CalculatorError("No symbolic antiderivative found")
    return coeffs[2], coeffs[1], coeffs[0]


def _integrate_inverse_quadratic(q: Expr, var: str) -> Expr:
    """∫ 1/(a x² + b x + c) dx."""
    a, b, c = _quadratic_parts(q, var)
    disc = b * b - 4 * a * c
    lin = add(scale(Expr.symbol(var), 2 * a), Expr.num(b))
    if disc < 0:
        root = power(Expr.num(-disc), HALF)
        return mul(scale(power(root, Expr.num(-1)), Q(2)), apply_function("atan", [mul(lin, power(root, Expr.num(-1)))]))
    if disc == 0:
        return scale(power(lin, Expr.num(-1)), Q(-2))
    root = power(Expr.num(disc), HALF)
    ratio = mul(add(lin, neg(root)), power(add(lin, root), Expr.num(-1)))
    return mul(power(root, Expr.num(-1)), apply_function("ln", [ratio]))


def _integrate_x_over_quadratic(q: Expr, var: str) -> Expr:
    """∫ x/(a x² + b x + c) dx = ln(q)/(2a) - b/(2a) ∫ 1/q dx."""
    a, b, _ = _quadratic_parts(q, var)
    log_part = scale(apply_function("ln", [q]), 1 / (2 * a))
    if b == 0:
        return log_part
    return add(log_part, scale(_integrate_inverse_quadratic(q, var), -b / (2 * a)))


def definite_integral(expr, var: str, lower, upper) -> Expr:
    antiderivative = integrate(expr, var)
    upper_value = substitute(antiderivative, {var: _coerce(upper)})
    lower_value = substitute(antiderivative, {var: _coerce(lower)})
    return simplify(add(upper_value, neg(lower_value)))


# ==========================================================================
# Solving
# ==========================================================================


def _pick_variable(exprs, var=None) -> str:
    if var:
        return var
    names = set()
    for e in exprs:
        names |= e.free_symbols()
    if not names:
        raise CalculatorError("There is no variable to solve for")
    if len(names) == 1:
        return names.pop()
    for preferred in ("x", "y", "z", "t"):
        if preferred in names:
            return preferred
    raise CalculatorError(f"Say which variable to solve for: {', '.join(sorted(names))}")


def parse_equation(text: str):
    if text.count("=") > 1:
        raise CalculatorError("Use a single '='")
    left, _, right = text.partition("=")
    return parse(left), parse(right) if right.strip() else ZERO


def solve(equation: str, var: str | None = None) -> list:
    """Solve an equation for ``var``.

    Returns a list of exact expressions; roots that can only be found
    numerically are returned as floats or complex numbers.
    """
    left, right = parse_equation(equation)
    f = add(left, neg(right))
    var = _pick_variable([left, right], var)
    if var not in f.free_symbols():
        if simplify(f).is_zero():
            raise CalculatorError("Every value is a solution (the equation is an identity)")
        return []
    numerator, denominator = together(f)
    coeffs = polynomial_coefficients(numerator, var)
    if coeffs is None:
        if f.free_symbols() == {var}:
            func = compile_function(str(f), (var,))
            return calculus.find_roots(func, -100, 100, samples=20000)
        raise CalculatorError(f"Can only solve polynomial or rational equations in {var} exactly")
    degree = max(coeffs, default=0)
    if degree == 0:
        if numerator.is_zero():
            raise CalculatorError("Every value is a solution (the equation is an identity)")
        return []
    solutions: list = []
    if all(c.is_number() for c in coeffs.values()):
        _, factors = factor_list(numerator)
        for factor_expr, _ in factors:
            solutions += _solve_polynomial(factor_expr, var)
    else:
        solutions = _solve_polynomial(numerator, var)
    valid = []
    for s in solutions:
        if _makes_zero(denominator, var, s):
            continue
        if not any(_same(s, other) for other in valid):
            valid.append(s)
    return sorted(valid, key=_solution_order)


def _solve_polynomial(expr: Expr, var: str) -> list:
    coeffs = polynomial_coefficients(expr, var)
    if not coeffs:
        return []
    degree = max(coeffs)
    get = lambda k: coeffs.get(k, ZERO)  # noqa: E731
    if degree == 1:
        return [simplify(mul(neg(get(0)), power(get(1), Expr.num(-1))))]
    if degree == 2:
        a, b, c = get(2), get(1), get(0)
        disc = add(mul(b, b), scale(mul(a, c), Q(-4)))
        root = power(disc, HALF)
        inv = power(scale(a, 2), Expr.num(-1))
        return [simplify(mul(add(neg(b), root), inv)), simplify(mul(add(neg(b), neg(root)), inv))]
    if all(c.is_number() for c in coeffs.values()):
        if len(coeffs) == 2 and 0 in coeffs:
            return _solve_binomial(coeffs[degree].number(), coeffs[0].number(), degree)
        from .solver import polynomial_roots

        return polynomial_roots([float(get(k).number()) for k in range(degree, -1, -1)])
    raise CalculatorError("Exact solutions with letters are only available up to degree 2")


def _solve_binomial(a: Q, b: Q, n: int) -> list:
    """Roots of a·x^n + b = 0: the n-th roots of -b/a, exact where possible."""
    r = -b / a
    magnitude = power(Expr.num(abs(r)), Expr.num(Q(1, n)))
    offset = 0 if r > 0 else 1
    roots = []
    for k in range(n):
        angle = Q(offset + 2 * k, n)
        cos_part = apply_function("cos", [scale(PI, angle)])
        sin_part = apply_function("sin", [scale(PI, angle)])
        root = mul(magnitude, add(cos_part, mul(I, sin_part)))
        if any(atom[0] == "fn" for mono in root.terms for atom, _ in mono):
            value = abs(float(r)) ** (1 / n) * cmath.exp(1j * math.pi * float(angle))
            roots.append(value.real if abs(value.imag) < 1e-12 else value)
        else:
            roots.append(root)
    return roots


def _makes_zero(denominator, var, solution) -> bool:
    if var not in denominator.free_symbols():
        return False
    try:
        if isinstance(solution, Expr):
            return simplify(substitute(denominator, {var: solution})).is_zero()
        value = to_number(denominator, {var: solution})
        return abs(value) < 1e-9
    except CalculatorError:
        return True


def _same(a, b) -> bool:
    if isinstance(a, Expr) and isinstance(b, Expr):
        return a == b
    try:
        av = to_number(a) if isinstance(a, Expr) else a
        bv = to_number(b) if isinstance(b, Expr) else b
        return abs(av - bv) < 1e-9
    except CalculatorError:
        return False


def _solution_order(s):
    try:
        value = to_number(s) if isinstance(s, Expr) else s
        value = complex(value)
        return (0, value.real, value.imag, "")
    except (CalculatorError, TypeError):
        return (1, 0, 0, str(s))


# ==========================================================================
# More polynomial tools
# ==========================================================================


def _main_variable(exprs, var=None):
    return _pick_variable(exprs, var)


def divide(dividend, divisor, var: str | None = None) -> dict:
    """Polynomial long division: dividend = quotient · divisor + remainder."""
    p, q = _coerce(dividend), _coerce(divisor)
    var = _main_variable([p, q], var)
    pc, qc = polynomial_coefficients(p, var), polynomial_coefficients(q, var)
    if pc is None or qc is None or not qc:
        raise CalculatorError(f"Both must be polynomials in {var}")
    lead_degree = max(qc)
    lead_inverse = power(qc[lead_degree], Expr.num(-1))
    x = Expr.symbol(var)
    quotient, remainder = ZERO, p
    for _ in range(200):
        rc = polynomial_coefficients(remainder, var) or {}
        if not rc or max(rc) < lead_degree:
            break
        shift = max(rc) - lead_degree
        term = mul(mul(rc[max(rc)], lead_inverse), power(x, Expr.num(shift)))
        quotient = add(quotient, term)
        remainder = simplify(add(remainder, neg(mul(term, q))))
    return {"quotient": simplify(quotient), "remainder": remainder}


def gcd(a, b) -> str:
    """Greatest common divisor of two polynomials, in factored form."""
    ca, fa = factor_list(simplify(_coerce(a)))
    cb, fb = factor_list(simplify(_coerce(b)))
    common = []
    for f, m in fa:
        for g, k in fb:
            if f == g:
                common.append((f, min(m, k)))
    names = _coerce(a).free_symbols() | _coerce(b).free_symbols()
    if not common and len(names) == 1:
        (var,) = names
        pa, pb = _rational_coeffs(_coerce(a), var), _rational_coeffs(_coerce(b), var)
        if pa and pb:
            g = _pgcd(pa, pb)
            if len(g) > 1:
                return factor(_from_coeffs(g, var))
    content = Q(math.gcd(ca.numerator, cb.numerator), 1) if ca and cb else Q(1)
    return factor_string(content, common) if common else str(Expr.num(content))


def lcm(a, b) -> str:
    """Least common multiple of two polynomials, in factored form."""
    ca, fa = factor_list(simplify(_coerce(a)))
    cb, fb = factor_list(simplify(_coerce(b)))
    merged: list = []
    for f, m in fa + fb:
        for item in merged:
            if item[0] == f:
                item[1] = max(item[1], m)
                break
        else:
            merged.append([f, m])
    content = Q(math.lcm(ca.numerator, cb.numerator)) if ca and cb else Q(1)
    return factor_string(content, [(f, m) for f, m in merged])


def complete_square(expr, var: str | None = None) -> dict:
    """a·x² + b·x + c  ->  a(x + h)² + k."""
    expr = _coerce(expr)
    var = _main_variable([expr], var)
    coeffs = polynomial_coefficients(expr, var)
    if coeffs is None or max(coeffs, default=0) != 2:
        raise CalculatorError(f"Need a quadratic in {var}")
    a, b, c = coeffs[2], coeffs.get(1, ZERO), coeffs.get(0, ZERO)
    shift = simplify(mul(b, power(scale(a, 2), Expr.num(-1))))
    k = simplify(add(c, neg(mul(mul(b, b), power(scale(a, 4), Expr.num(-1))))))
    if shift.is_zero():
        inner = var
    else:
        shift_text = str(shift)
        if len(shift.terms) > 1:
            inner = f"{var} + ({shift_text})"
        elif shift_text.startswith("-"):
            inner = f"{var} - {shift_text[1:]}"
        else:
            inner = f"{var} + {shift_text}"
    a_text = "" if a == ONE else "-" if a == Expr.num(-1) else (str(a) if len(a.terms) == 1 else f"({a})")
    text = f"{a_text}{var}^2" if shift.is_zero() else f"{a_text}({inner})^2"
    if not k.is_zero():
        k_text = str(k)
        if len(k.terms) > 1:
            k_text = f"({k_text})"
            text += f" + {k_text}"
        elif k_text.startswith("-"):
            text += f" - {k_text[1:]}"
        else:
            text += f" + {k_text}"
    result = {"completed square": text}
    if a.is_number() and not shift.free_symbols() and not k.free_symbols():
        result["vertex"] = f"({simplify(neg(shift))}, {k})"
    return result


def partial_fractions(expr, var: str | None = None) -> Expr:
    """Partial-fraction decomposition of a rational function with rational coefficients."""
    from .matrix import solve as solve_linear

    expr = _coerce(expr)
    var = _main_variable([expr], var)
    numerator, denominator = together(expr)
    constant, top, bottom = _cancel(numerator, denominator)
    numerator = _product(constant, top)
    denominator = _product(Q(1), bottom)
    n, d = _rational_coeffs(numerator, var), _rational_coeffs(denominator, var)
    if n is None or d is None:
        raise CalculatorError(f"Need a ratio of polynomials in {var} with number coefficients")
    if len(d) <= 1:
        return expr
    quotient, remainder = _pdivmod(n, d)
    result = _from_coeffs(quotient, var)
    if not remainder:
        return result
    pieces = []  # (factor coefficient list, power)
    for f, m in bottom:
        fc = _rational_coeffs(f, var)
        if fc is None:
            raise CalculatorError("Denominator does not factor into polynomials in one variable")
        for j in range(1, m + 1):
            pieces.append((fc, j, m))
    unknowns = []  # (piece index, power of x in numerator)
    columns = []
    for index, (fc, j, m) in enumerate(pieces):
        cofactor = [Q(1)]
        for g, k in bottom:
            gc = _rational_coeffs(g, var)
            exponent = k - j if gc == fc else k
            for _ in range(exponent):
                cofactor = _pmul(cofactor, gc)
        for t in range(len(fc) - 1):
            unknowns.append((index, t))
            columns.append(_pmul([Q(0)] * t + [Q(1)], cofactor))
    size = len(d) - 1
    matrix_rows = [[col[r] if r < len(col) else Q(0) for col in columns] for r in range(size)]
    rhs = [remainder[r] if r < len(remainder) else Q(0) for r in range(size)]
    values = solve_linear(matrix_rows, rhs)
    lead = d[-1]
    numerators: dict = {}
    for (index, t), value in zip(unknowns, values):
        numerators.setdefault(index, [Q(0)] * len(pieces[index][0]))[t] = Q(value) / lead
    for index, (fc, j, _) in enumerate(pieces):
        num = _from_coeffs(_ptrim(numerators.get(index, [])), var)
        if num.is_zero():
            continue
        factor_expr = _from_coeffs(fc, var)
        if len(factor_expr.terms) == 1:
            result = add(result, mul(num, power(factor_expr, Expr.num(-j))))
        else:
            result = add(result, mul(num, _from_factors(Q(1), {("grp", factor_expr): Q(-j)})))
    return result


def evaluate(expr, **values):
    """Substitute numbers and return the numeric value."""
    expr = _coerce(expr)
    return to_number(expr, {k: float(v) if not isinstance(v, complex) else v for k, v in values.items()})


# ==========================================================================
# Interactive shell
# ==========================================================================


def _parse_assignments(parts):
    mapping = {}
    for part in parts:
        if "=" not in part:
            raise CalculatorError("Give values like x = 2")
        name, _, value = part.partition("=")
        name = name.strip().lower()
        if not name.isidentifier():
            raise CalculatorError(f"{name!r} is not a variable name")
        mapping[name] = parse(value)
    return mapping


def _format_solutions(var, solutions):
    if not solutions:
        return "No solutions"
    from .expression import format_number

    lines = []
    for s in solutions:
        if isinstance(s, Expr):
            line = f"{var} = {s}"
            if s.free_symbols() == set() and not s.is_number():
                try:
                    approx = format_number(to_number(s))
                except CalculatorError:
                    approx = str(s)
                if approx != str(s):
                    line += f"  (≈ {approx})"
        else:
            line = f"{var} ≈ {format_number(s)}"
        lines.append(line)
    return "\n".join(lines)


def solve_command(text: str) -> str:
    var = None
    if " for " in text:
        text, _, var = text.rpartition(" for ")
        var = var.strip().lower()
    left, right = parse_equation(text)
    var = _pick_variable([left, right], var)
    return _format_solutions(var, solve(text, var))


def build_shell() -> Shell:
    shell = Shell(
        "Algebraic Calculator",
        "Work with letters: simplify, factor, expand, solve, differentiate, integrate.\n"
        "Type an expression to simplify it, or an equation to solve it.\n"
        "Variables are assumed positive when simplifying roots; e and i are constants.",
        "algebra> ",
    )

    def default(line):
        return solve_command(line) if "=" in line else str(simplify(parse(line)))

    shell.default = default

    def with_var(text, usage, n_numbers=0):
        parts = split_args(text)
        if not parts:
            raise CalculatorError(f"Usage: {usage}")
        expr = parse(parts[0])
        var = parts[1].strip().lower() if len(parts) > 1 else _pick_variable([expr])
        return expr, var, parts[2:]

    def cmd_diff(text):
        expr, var, rest = with_var(text, "diff f [, x [, order]]")
        order = int(rest[0]) if rest else 1
        return str(derivative(expr, var, order))

    def cmd_integrate(text):
        expr, var, rest = with_var(text, "integrate f [, x [, a, b]]")
        if len(rest) == 2:
            from .expression import format_number

            value = definite_integral(expr, var, parse(rest[0]), parse(rest[1]))
            numeric = ""
            if not value.free_symbols() and not value.is_number():
                numeric = f"  (≈ {format_number(to_number(value))})"
            return f"{value}{numeric}"
        if rest:
            raise CalculatorError("Give both limits: integrate f, x, a, b")
        return f"{best_form(integrate(expr, var))} + C"

    def cmd_subs(text):
        parts = split_args(text)
        if len(parts) < 2:
            raise CalculatorError("Usage: subs f, x = value [, y = value ...]")
        return str(simplify(substitute(parse(parts[0]), _parse_assignments(parts[1:]))))

    def cmd_eval(text):
        from .expression import format_number

        parts = split_args(text)
        mapping = _parse_assignments(parts[1:]) if len(parts) > 1 else {}
        exact = simplify(substitute(parse(parts[0]), mapping))
        if exact.free_symbols():
            return str(exact)
        if exact.is_number():
            return str(exact)
        return f"{exact}  ≈ {format_number(to_number(exact))}"

    def cmd_divide(text):
        parts = split_args(text)
        if len(parts) not in (2, 3):
            raise CalculatorError("Usage: divide p, q [, x]")
        return divide(parts[0], parts[1], parts[2].strip() if len(parts) == 3 else None)

    def two(func, usage):
        def run(text):
            parts = split_args(text)
            if len(parts) != 2:
                raise CalculatorError(f"Usage: {usage}")
            return func(parse(parts[0]), parse(parts[1]))
        return run

    def cmd_square(text):
        parts = split_args(text)
        return complete_square(parts[0], parts[1].strip() if len(parts) > 1 else None)

    def cmd_partial(text):
        parts = split_args(text)
        return str(partial_fractions(parts[0], parts[1].strip() if len(parts) > 1 else None))

    shell.add("simplify", lambda t: str(simplify(parse(t))), "simplify f", "simplify and cancel fractions",
              raw=True, aliases=("simp",))
    shell.add("expand", lambda t: str(expand(t)), "expand f", "multiply everything out", raw=True)
    shell.add("factor", lambda t: factor(t), "factor f", "factor over the rationals", raw=True)
    shell.add("solve", solve_command, "solve lhs = rhs [for x]", "solve an equation exactly", raw=True)
    shell.add("diff", cmd_diff, "diff f [, x [, order]]", "derivative", raw=True, aliases=("d", "derivative"))
    shell.add("integrate", cmd_integrate, "integrate f [, x [, a, b]]", "antiderivative or exact definite integral",
              raw=True, aliases=("int", "integral"))
    shell.add("subs", cmd_subs, "subs f, x = y + 1", "substitute expressions", raw=True)
    shell.add("eval", cmd_eval, "eval f, x = 2, y = 3", "exact and decimal value", raw=True)
    shell.add("divide", cmd_divide, "divide p, q [, x]", "polynomial long division", raw=True, aliases=("div",))
    shell.add("gcd", two(gcd, "gcd p, q"), "gcd p, q", "greatest common divisor of polynomials", raw=True)
    shell.add("lcm", two(lcm, "lcm p, q"), "lcm p, q", "least common multiple of polynomials", raw=True)
    shell.add("partial", cmd_partial, "partial f [, x]", "partial fractions", raw=True, aliases=("apart",))
    shell.add("square", cmd_square, "square f [, x]", "complete the square", raw=True)
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
