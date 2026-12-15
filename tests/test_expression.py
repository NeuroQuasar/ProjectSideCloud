import math
from fractions import Fraction

import pytest

from calcsuite.expression import CalculatorError, Evaluator, compile_function, evaluate, format_number
from calcsuite.scientific import ScientificCalculator, calc


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("10 - 3", 7),
        ("2^8", 256),
        ("16 mod 3", 1),
        ("7 // 2", 3),
        ("sin(radians(90))", 1),
        ("sqrt(16)", 4),
        ("abs(-7)", 7),
        ("log(100)", 2),
        ("log10(100)", 2),
        ("log(8, 2)", 3),
        ("ln(e)", 1),
        ("floor(pi)", 3),
        ("ceil(pi)", 4),
        ("pi", math.pi),
        ("5!", 120),
        ("(2+1)!", 6),
        ("sqrt(9)!", 6),
        ("2pi", 2 * math.pi),
        ("(1+1)(2+1)", 6),
        ("3(4)", 12),
        ("ncr(5, 2)", 10),
        ("npr(5, 2)", 20),
        ("gcd(12, 18)", 6),
        ("lcm(4, 6)", 12),
        ("root(-8, 3)", -2),
        ("cbrt(27)", 3),
        ("1e3", 1000),
        ("What is 2+2?", 4),
        ("3 > 2", 1),
        ("hypot(3, 4)", 5),
        ("sin(pi)", 0),
        ("cos(pi/2)", 0),
    ],
)
def test_evaluate(expression, expected):
    assert evaluate(expression) == pytest.approx(expected)


def test_implicit_multiplication_with_variables():
    assert evaluate("2x^2 + 3x", x=2) == 14
    assert evaluate("x(x+1)", x=3) == 12


def test_tiny_arguments_are_not_snapped_to_zero():
    assert evaluate("sin(1e-20)") == pytest.approx(1e-20)


def test_degree_mode():
    ev = Evaluator(angle_mode="deg")
    assert ev.evaluate("sin(30)") == 0.5
    assert ev.evaluate("cos(60)") == 0.5
    assert ev.evaluate("tan(45)") == 1
    assert ev.evaluate("asin(1)") == 90
    with pytest.raises(CalculatorError):
        ev.evaluate("tan(90)")


def test_complex_mode():
    ev = Evaluator(complex_mode=True)
    assert ev.evaluate("sqrt(-4)") == 2j
    assert ev.evaluate("(1+2i)(3-i)") == 5 + 5j
    assert ev.evaluate("e^(i pi)") == pytest.approx(-1)
    assert ev.evaluate("abs(3+4i)") == 5


def test_exact_mode():
    ev = Evaluator(exact=True)
    assert ev.evaluate("1/3 + 1/6") == Fraction(1, 2)
    assert ev.evaluate("0.1 + 0.2") == Fraction(3, 10)
    assert ev.evaluate("(2/3)^2") == Fraction(4, 9)
    assert ev.evaluate("4/2") == 2


@pytest.mark.parametrize(
    "expression",
    [
        "1 / 0",
        "__import__('os')",
        "open('/tmp/test')",
        "().__class__",
        "x.y",
        "2 +",
        "",
        "9**9**9",
        "10000!",
        "sqrt(-1)",
        "(-8)^(1/3)",
        "2j",
        "unknown(3)",
        "lambda: 1",
    ],
)
def test_rejects_invalid_or_unsafe_input(expression):
    with pytest.raises(CalculatorError):
        evaluate(expression)


def test_calculator_error_is_value_error():
    with pytest.raises(ValueError):
        calc("1/0")


def test_compile_returns_nan_where_undefined():
    f = compile_function("1/x")
    assert math.isnan(f(0))
    assert f(4) == 0.25
    with pytest.raises(CalculatorError):
        compile_function("y + 1")


@pytest.mark.parametrize(
    ("value", "text"),
    [(3, "3"), (0.1 + 0.2, "0.3"), (2.5, "2.5"), (1e20, "1e20"), (1j, "i"), (2 - 3j, "2 - 3i"),
     (Fraction(7, 4), "7/4  (= 1 3/4 ≈ 1.75)"), (float("nan"), "undefined"), (float("inf"), "∞")],
)
def test_format_number(value, text):
    assert format_number(value) == text


def test_scientific_calculator_state():
    sc = ScientificCalculator()
    assert sc.evaluate("x = 4") == 4
    assert sc.evaluate("3x^2") == 48
    assert sc.handle("+ 2") == "50"  # continues from ans
    sc.handle("m+")
    assert sc.memory == 50
    assert sc.handle("deg") == "Angle mode: degrees"
    assert sc.handle("sin(90)") == "1"
    with pytest.raises(CalculatorError):
        sc.evaluate("pi = 3")
