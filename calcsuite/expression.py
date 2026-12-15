"""Safe math-expression engine shared by the calculators.

Expressions are parsed with :mod:`ast` and evaluated against a whitelist of
operators, functions and constants, so user input can never run Python code.

Calculator-friendly syntax is supported on top of Python's:

* ``^`` for powers, ``mod`` for remainders, postfix ``!`` for factorials
* implicit multiplication: ``2x``, ``3sin(x)``, ``2pi``, ``(x+1)(x-1)``
* degree or radian angle mode
* complex numbers (``i`` or ``j``) in complex mode
* exact rational arithmetic in exact mode (``1/3 + 1/6`` -> ``1/2``)
"""

from __future__ import annotations

import ast
import cmath
import math
import operator
import re
from fractions import Fraction
from numbers import Number
from typing import Callable, Iterable

MAX_EXPRESSION_LENGTH = 2000
MAX_RESULT_DIGITS = 10_000
MAX_FACTORIAL = 5000

ANGLE_MODES = ("rad", "deg")


class CalculatorError(ValueError):
    """Raised for any invalid, unsafe or unsolvable expression."""


# --------------------------------------------------------------------------
# Tokenising: turns calculator syntax into valid Python syntax.
# --------------------------------------------------------------------------

_TOKEN = re.compile(
    r"""
    (?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?j?)
  | (?P<name>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op>\*\*|//|==|!=|<=|>=|[-+*/%(),!<>])
  | (?P<space>\s+)
    """,
    re.VERBOSE,
)


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens = []
    pos = 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if not match:
            raise CalculatorError(f"Unexpected character {text[pos]!r}")
        kind = match.lastgroup
        if kind != "space":
            tokens.append((kind, match.group()))
        pos = match.end()
    return tokens


def _insert_implicit_multiplication(tokens, functions):
    result = []
    for kind, value in tokens:
        if result:
            prev_kind, prev_value = result[-1]
            prev_is_operand = (
                prev_kind == "number"
                or prev_value == ")"
                or prev_value == "!"
                or (prev_kind == "name" and prev_value not in functions)
            )
            starts_operand = kind in ("number", "name") or value == "("
            if prev_is_operand and starts_operand:
                result.append(("op", "*"))
        result.append((kind, value))
    return result


def _apply_factorials(tokens):
    """Rewrite postfix ``!`` into ``factorial(...)`` calls."""
    out: list[tuple[str, str]] = []
    for kind, value in tokens:
        if value != "!":
            out.append((kind, value))
            continue
        if not out:
            raise CalculatorError("'!' needs a number before it")
        end = len(out)
        if out[-1][1] == ")":
            depth = 0
            start = end - 1
            while start >= 0:
                if out[start][1] == ")":
                    depth += 1
                elif out[start][1] == "(":
                    depth -= 1
                    if depth == 0:
                        break
                start -= 1
            if start < 0:
                raise CalculatorError("Unbalanced parentheses")
            if start > 0 and out[start - 1][0] == "name":
                start -= 1  # include a function name: sqrt(9)!
        elif out[-1][0] in ("number", "name"):
            start = end - 1
        else:
            raise CalculatorError("'!' needs a number before it")
        operand = out[start:end]
        del out[start:end]
        out.extend([("name", "factorial"), ("op", "(")] + operand + [("op", ")")])
    return out


def preprocess(text: str, functions: Iterable[str] = (), lowercase: bool = True) -> str:
    """Convert calculator syntax into a Python expression string.

    With ``lowercase=False`` letter case is kept, so ``E`` and ``e`` are
    different names (used by the algebraic calculator).
    """
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise CalculatorError("Expression is too long")
    text = text.strip()
    if lowercase:
        text = text.lower()
    text = text.rstrip("?").strip()
    if text.endswith("=") and not text.endswith("=="):
        text = text[:-1]
    if text.lower().startswith("what is "):
        text = text[len("what is "):]
    text = text.replace("^", "**").replace("×", "*").replace("·", "*").replace("÷", "/")
    text = text.replace("π", "pi").replace("√", "sqrt")
    text = re.sub(r"\bmod\b", "%", text)
    if not text:
        raise CalculatorError("Empty expression")
    tokens = _tokenize(text)
    tokens = _insert_implicit_multiplication(tokens, set(functions))
    tokens = _apply_factorials(tokens)
    return " ".join(value for _, value in tokens)


# --------------------------------------------------------------------------
# Function library
# --------------------------------------------------------------------------


def _factorial(n):
    if isinstance(n, Fraction) and n.denominator == 1:
        n = int(n)
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    if isinstance(n, int):
        if n < 0:
            raise CalculatorError("Factorial of a negative number")
        if n > MAX_FACTORIAL:
            raise CalculatorError(f"Factorial is limited to n <= {MAX_FACTORIAL}")
        return math.factorial(n)
    if isinstance(n, complex):
        raise CalculatorError("Factorial of a complex number")
    return math.gamma(float(n) + 1)


def _as_int(value, name):
    if isinstance(value, Fraction) and value.denominator == 1:
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, int):
        return value
    raise CalculatorError(f"{name} needs whole numbers")


def _check_combinatorics(n, r, name):
    n, r = _as_int(n, name), _as_int(r, name)
    if n < 0 or r < 0:
        raise CalculatorError(f"{name} needs non-negative numbers")
    if n > 100_000:
        raise CalculatorError(f"{name} is limited to n <= 100000")
    return n, r


def _ncr(n, r):
    return math.comb(*_check_combinatorics(n, r, "nCr"))


def _npr(n, r):
    return math.perm(*_check_combinatorics(n, r, "nPr"))


def _gcd(*values):
    return math.gcd(*(_as_int(v, "gcd") for v in values))


def _lcm(*values):
    return math.lcm(*(_as_int(v, "lcm") for v in values))


def _log(x, base=None):
    if base is None:
        return math.log10(x)
    return math.log(x, base)


def _clog(x, base=None):
    if base is None:
        return cmath.log10(x)
    return cmath.log(x, base)


def _root(x, n):
    n_int = n
    if isinstance(n, float) and n.is_integer():
        n_int = int(n)
    if isinstance(n_int, int) and n_int % 2 == 1 and x < 0:
        return -((-x) ** (1 / n_int))
    return x ** (1 / n)


def _cbrt(x):
    return _root(x, 3)


def _sign(x):
    return (x > 0) - (x < 0)


def _round(x, digits=0):
    return round(x, _as_int(digits, "round"))


def _real_functions():
    return {
        "sqrt": math.sqrt,
        "cbrt": _cbrt,
        "root": _root,
        "abs": abs,
        "exp": math.exp,
        "ln": math.log,
        "log": _log,
        "log10": math.log10,
        "log2": math.log2,
        "floor": math.floor,
        "ceil": math.ceil,
        "trunc": math.trunc,
        "round": _round,
        "sign": _sign,
        "factorial": _factorial,
        "fact": _factorial,
        "gamma": math.gamma,
        "lgamma": math.lgamma,
        "erf": math.erf,
        "erfc": math.erfc,
        "ncr": _ncr,
        "comb": _ncr,
        "npr": _npr,
        "perm": _npr,
        "gcd": _gcd,
        "lcm": _lcm,
        "min": min,
        "max": max,
        "hypot": math.hypot,
        "degrees": math.degrees,
        "radians": math.radians,
        "deg": math.degrees,
        "rad": math.radians,
        "sinh": math.sinh,
        "cosh": math.cosh,
        "tanh": math.tanh,
        "asinh": math.asinh,
        "acosh": math.acosh,
        "atanh": math.atanh,
    }


def _snap(value, argument=1.0):
    """Remove floating-point noise from trig results (sin(pi) -> 0, sin(30°) -> 0.5)."""
    if isinstance(value, complex) or isinstance(argument, complex):
        return value
    if abs(argument) <= 1e-6 or not math.isfinite(value):
        return value
    if abs(value) < 1e-15:
        return 0.0
    rounded = round(value, 6)
    return rounded if abs(rounded - value) < 1e-14 * max(1.0, abs(value)) else value


def _trig_functions(module, angle_mode):
    degrees = angle_mode == "deg"

    def to_rad(angle):
        return angle * math.pi / 180 if degrees else angle

    def from_rad(angle):
        return angle * 180 / math.pi if degrees else angle

    def is_real(angle):
        return not isinstance(angle, complex)

    def sin(a):
        if degrees and is_real(a) and float(a) % 180 == 0:
            return 0.0
        return _snap(module.sin(to_rad(a)), a)

    def cos(a):
        if degrees and is_real(a) and float(a) % 180 == 90:
            return 0.0
        return _snap(module.cos(to_rad(a)), a)

    def tan(a):
        if degrees and is_real(a) and float(a) % 180 == 90:
            raise CalculatorError("tan is undefined at 90 degrees + k*180")
        if degrees and is_real(a) and float(a) % 180 == 0:
            return 0.0
        return _snap(module.tan(to_rad(a)), a)

    def inverse(func):
        return lambda x: _snap(from_rad(func(x)))

    funcs = {
        "sin": sin,
        "cos": cos,
        "tan": tan,
        "sec": lambda a: 1 / cos(a),
        "csc": lambda a: 1 / sin(a),
        "cot": lambda a: cos(a) / sin(a),
        "asin": inverse(module.asin),
        "acos": inverse(module.acos),
        "atan": inverse(module.atan),
        "arcsin": inverse(module.asin),
        "arccos": inverse(module.acos),
        "arctan": inverse(module.atan),
    }
    if module is math:
        funcs["atan2"] = lambda y, x: _snap(from_rad(math.atan2(y, x)))
    return funcs


def _complex_functions():
    return {
        "sqrt": cmath.sqrt,
        "exp": cmath.exp,
        "ln": cmath.log,
        "log": _clog,
        "log10": cmath.log10,
        "sinh": cmath.sinh,
        "cosh": cmath.cosh,
        "tanh": cmath.tanh,
        "asinh": cmath.asinh,
        "acosh": cmath.acosh,
        "atanh": cmath.atanh,
        "re": lambda z: complex(z).real,
        "im": lambda z: complex(z).imag,
        "conj": lambda z: complex(z).conjugate(),
        "arg": lambda z: cmath.phase(z),
        "phase": lambda z: cmath.phase(z),
        "polar": lambda z: abs(z),
    }


CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "phi": (1 + math.sqrt(5)) / 2,
    "inf": math.inf,
}

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {ast.USub: operator.neg, ast.UAdd: operator.pos}

_COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _digits(value) -> float:
    """Rough number of decimal digits of the magnitude of ``value``."""
    magnitude = abs(value)
    if magnitude <= 1:
        return 1
    if isinstance(magnitude, int):
        return magnitude.bit_length() * 0.30103
    return math.log10(magnitude)


def _safe_pow(left, right):
    if isinstance(right, (int, Fraction)) and not isinstance(left, (float, complex)):
        if right > 0 and _digits(left) * right > MAX_RESULT_DIGITS:
            raise CalculatorError("Result is too large")
    if isinstance(left, Fraction) and isinstance(right, Fraction):
        if right.denominator == 1:
            return left ** int(right)
        return float(left) ** float(right)
    return left ** right


class Evaluator:
    """Evaluate calculator expressions safely.

    :param angle_mode: ``"rad"`` or ``"deg"`` for trigonometric functions.
    :param complex_mode: allow complex results and the constants ``i``/``j``.
    :param exact: use exact fractions for rational arithmetic.
    """

    def __init__(self, angle_mode="rad", complex_mode=False, exact=False):
        if angle_mode not in ANGLE_MODES:
            raise CalculatorError("angle_mode must be 'rad' or 'deg'")
        self.angle_mode = angle_mode
        self.complex_mode = complex_mode
        self.exact = exact
        self.variables: dict[str, Number] = {}
        self._build_tables()

    def _build_tables(self):
        functions = _real_functions()
        functions.update(_trig_functions(math, self.angle_mode))
        if self.complex_mode:
            functions.update(_complex_functions())
            functions.update(_trig_functions(cmath, self.angle_mode))
        self.functions: dict[str, Callable] = functions
        self.constants = dict(CONSTANTS)
        if self.complex_mode:
            self.constants["i"] = 1j
            self.constants["j"] = 1j

    def set_angle_mode(self, mode):
        if mode not in ANGLE_MODES:
            raise CalculatorError("angle mode must be 'rad' or 'deg'")
        self.angle_mode = mode
        self._build_tables()

    def set_complex_mode(self, enabled):
        self.complex_mode = bool(enabled)
        self._build_tables()

    # -- public API -------------------------------------------------------

    def parse(self, text: str) -> ast.Expression:
        source = preprocess(text, self.functions)
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError as exc:
            raise CalculatorError("Invalid syntax") from exc
        return tree

    def evaluate(self, text: str, **variables):
        """Evaluate ``text`` and return a number."""
        return self.evaluate_tree(self.parse(text), variables)

    def evaluate_tree(self, tree: ast.Expression, variables=None):
        scope = dict(self.variables)
        if variables:
            scope.update(variables)
        try:
            result = self._eval(tree.body, scope)
        except CalculatorError:
            raise
        except ZeroDivisionError as exc:
            raise CalculatorError("Cannot divide by zero") from exc
        except OverflowError as exc:
            raise CalculatorError("Result is too large") from exc
        except RecursionError as exc:
            raise CalculatorError("Expression is nested too deeply") from exc
        except (TypeError, ValueError, ArithmeticError) as exc:
            message = str(exc) or exc.__class__.__name__
            if "math domain error" in message:
                message = "Math domain error (try complex mode)"
            raise CalculatorError(message) from exc
        return self._normalise(result)

    def compile(self, text: str, params: Iterable[str] = ("x",)):
        """Parse once and return a fast ``f(*args)`` callable.

        The callable returns ``nan`` instead of raising for points where the
        expression is undefined, which is what plotting and numerical methods
        need.
        """
        params = tuple(params)
        tree = self.parse(text)
        known = set(self.constants) | set(self.functions) | set(self.variables)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in known and node.id not in params:
                raise CalculatorError(f"Unknown name: {node.id}")

        def func(*args):
            scope = dict(self.variables)
            scope.update(zip(params, args))
            try:
                value = self._eval(tree.body, scope)
            except (ArithmeticError, ValueError, TypeError, RecursionError):
                return math.nan
            if isinstance(value, complex):
                return value.real if abs(value.imag) < 1e-12 else math.nan
            return float(value)

        return func

    # -- internals --------------------------------------------------------

    def _literal(self, value):
        if isinstance(value, bool):
            raise CalculatorError("Unsupported value")
        if isinstance(value, complex):
            if not self.complex_mode:
                raise CalculatorError("Complex numbers need complex mode")
            return value
        if isinstance(value, (int, float)):
            if self.exact:
                return Fraction(str(value)) if isinstance(value, float) else Fraction(value)
            return value
        raise CalculatorError("Unsupported value")

    def _eval(self, node, scope):
        if isinstance(node, ast.Constant):
            return self._literal(node.value)
        if isinstance(node, ast.Name):
            if node.id in scope:
                return scope[node.id]
            if node.id in self.constants:
                return self.constants[node.id]
            if node.id in self.functions:
                raise CalculatorError(f"{node.id} is a function: use {node.id}(...)")
            raise CalculatorError(f"Unknown name: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = self._eval(node.left, scope)
            right = self._eval(node.right, scope)
            if isinstance(node.op, ast.Pow):
                result = _safe_pow(left, right)
                if isinstance(result, complex) and not self.complex_mode:
                    raise CalculatorError("Result is complex (try complex mode)")
                return result
            if isinstance(node.op, ast.Mult) and _digits(left) + _digits(right) > MAX_RESULT_DIGITS:
                raise CalculatorError("Result is too large")
            return _BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](self._eval(node.operand, scope))
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, scope)
            for op, comparator in zip(node.ops, node.comparators):
                if type(op) not in _COMPARISONS:
                    raise CalculatorError("Unsupported comparison")
                right = self._eval(comparator, scope)
                if not _COMPARISONS[type(op)](left, right):
                    return 0
                left = right
            return 1
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in self.functions:
                name = getattr(node.func, "id", "?")
                raise CalculatorError(f"Unknown function: {name}")
            if node.keywords:
                raise CalculatorError("Keyword arguments are not supported")
            if len(node.args) > 20:
                raise CalculatorError("Too many arguments")
            args = [self._eval(arg, scope) for arg in node.args]
            func = self.functions[node.func.id]
            if self.exact and func not in (_ncr, _npr, _gcd, _lcm, abs, min, max, _factorial):
                args = [float(a) if isinstance(a, Fraction) else a for a in args]
            return func(*args)
        raise CalculatorError("Unsupported expression")

    def _normalise(self, value):
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, complex):
            if not self.complex_mode and value.imag != 0:
                raise CalculatorError("Result is complex (try complex mode)")
            if abs(value.imag) < 1e-15 * max(1.0, abs(value.real)):
                return value.real
            return value
        if isinstance(value, Fraction) and value.denominator == 1:
            return int(value)
        return value


_default = Evaluator()


def evaluate(text: str, **variables):
    """Evaluate ``text`` with a default (radian, real) evaluator."""
    return _default.evaluate(text, **variables)


def compile_function(text: str, params: Iterable[str] = ("x",), **options):
    """Return a numeric callable for ``text`` (see :meth:`Evaluator.compile`)."""
    return Evaluator(**options).compile(text, params)


def as_function(f, params: Iterable[str] = ("x",)):
    """Accept a callable or an expression string and return a callable."""
    if callable(f):
        return f
    if isinstance(f, str):
        return compile_function(f, params)
    raise TypeError("Expected a function or an expression string")


def format_number(value, digits: int = 12, compact: bool = False) -> str:
    """Format a result for display without float noise.

    Fractions are shown with their mixed-number and decimal forms unless
    ``compact`` is true.
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        if compact:
            return f"{value.numerator}/{value.denominator}"
        whole, rest = divmod(abs(value.numerator), value.denominator)
        text = f"{value.numerator}/{value.denominator}"
        if whole:
            sign = "-" if value < 0 else ""
            text += f"  (= {sign}{whole} {rest}/{value.denominator} ≈ {format_number(float(value))})"
        else:
            text += f"  (≈ {format_number(float(value))})"
        return text
    if isinstance(value, complex):
        real, imag = value.real, value.imag
        if abs(imag) < 1e-15:
            return format_number(real, digits)
        imag_text = "" if abs(imag) == 1 else format_number(abs(imag), digits)
        if abs(real) < 1e-15:
            return f"{'-' if imag < 0 else ''}{imag_text}i"
        sign = "-" if imag < 0 else "+"
        return f"{format_number(real, digits)} {sign} {imag_text}i"
    if isinstance(value, float):
        if math.isnan(value):
            return "undefined"
        if math.isinf(value):
            return "∞" if value > 0 else "-∞"
        if value == 0:
            return "0"
        text = f"{value:.{digits}g}"
        if "e" in text:
            mantissa, exponent = text.split("e")
            if "." in mantissa:
                mantissa = mantissa.rstrip("0").rstrip(".")
            return f"{mantissa}e{int(exponent)}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
    return str(value)
