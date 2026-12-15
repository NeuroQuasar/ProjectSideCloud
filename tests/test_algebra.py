import math

import pytest

from calcsuite import algebra
from calcsuite.algebra import (
    complete_square, definite_integral, derivative, divide, factor, gcd, integrate, lcm, parse,
    partial_fractions, simplify, solve, substitute, to_number,
)
from calcsuite.expression import CalculatorError


def s(text):
    return str(simplify(parse(text)))


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("(x + 1)^2", "x^2 + 2x + 1"),
        ("(x + y)^3", "x^3 + 3x^2·y + 3x·y^2 + y^3"),
        ("3(x + 2)/6", "x/2 + 1"),
        ("2x*y + 3y^2 - x", "2x·y + 3y^2 - x"),
        ("1 - x^2", "1 - x^2"),
        ("e^x * e^(2x)", "e^(3x)"),
        ("2E", "2E"),  # capital E is a variable, e is Euler's number
    ],
)
def test_expand_and_print(expression, expected):
    assert str(parse(expression)) == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("sqrt(8)", "2sqrt(2)"),
        ("sqrt(50) + sqrt(18)", "8sqrt(2)"),
        ("1/sqrt(2)", "sqrt(2)/2"),
        ("sqrt(-4)", "2i"),
        ("(1 + i)^2", "2i"),
        ("ln(e^3)", "3"),
        ("exp(ln(x))", "x"),
        ("sin(pi/6)", "1/2"),
        ("cos(pi/4)", "sqrt(2)/2"),
        ("sin(-x)", "-sin(x)"),
        ("sin(x)^2 + cos(x)^2", "1"),
        ("(x^2 - 1)/(x - 1)", "x + 1"),
        ("(a^2 - b^2)/(a + b)", "a - b"),
        ("1/x + 1/y", "(x + y)/(x·y)"),
        ("1/(x + 1) + 1/(x - 1)", "2x/((x - 1)(x + 1))"),
        ("x/(2x + 2)", "x/(2(x + 1))"),
        ("x/(x + 1) - 1", "-1/(x + 1)"),
    ],
)
def test_simplify(expression, expected):
    assert s(expression) == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("x^2 - 1", "(x - 1)(x + 1)"),
        ("2x^2 + 4x + 2", "2(x + 1)^2"),
        ("x^3 - 6x^2 + 11x - 6", "(x - 1)(x - 2)(x - 3)"),
        ("6x^2 + x - 2", "(2x - 1)(3x + 2)"),
        ("x^4 + 4", "(x^2 - 2x + 2)(x^2 + 2x + 2)"),
        ("x^6 - 1", "(x - 1)(x + 1)(x^2 - x + 1)(x^2 + x + 1)"),
        ("x^2 - 4y^2", "(x - 2y)(x + 2y)"),
        ("12x^3*y^2 - 18x^2*y^3", "6x^2·y^2(2x - 3y)"),
        ("x^2 + 1", "x^2 + 1"),
        ("sin(x)^2 - 1", "(sin(x) - 1)(sin(x) + 1)"),
        ("(x^2 + 2x + 1)/(x^2 - 1)", "(x + 1)/(x - 1)"),
    ],
)
def test_factor(expression, expected):
    assert factor(expression) == expected


@pytest.mark.parametrize(
    ("equation", "var", "expected"),
    [
        ("x^2 - 5x + 6 = 0", None, ["2", "3"]),
        ("x^2 = 2", None, ["-sqrt(2)", "sqrt(2)"]),
        ("x^2 + 2x + 5 = 0", None, ["-1 - 2i", "-1 + 2i"]),
        ("a x + b = c", "x", ["(c - b)/a"]),
        ("E = m c^2", "m", ["E/c^2"]),
        ("1/x + 1/(x + 1) = 1", None, ["1/2 - sqrt(5)/2", "1/2 + sqrt(5)/2"]),
        ("(x^2 - 1)/(x - 1) = 0", None, ["-1"]),  # x = 1 is excluded
        ("x^3 = -8", None, ["-2", "1 - sqrt(3)·i", "1 + sqrt(3)·i"]),
        ("3x + 1 = 3x + 2", None, []),
    ],
)
def test_solve(equation, var, expected):
    assert [str(x) for x in solve(equation, var)] == expected


def test_solve_quadratic_formula_symbolically():
    roots = solve("a x^2 + b x + c = 0", "x")
    assert len(roots) == 2
    values = {"a": 1, "b": -3, "c": 2}
    assert sorted(to_number(r, values) for r in roots) == pytest.approx([1, 2])


def test_solve_falls_back_to_numbers():
    assert solve("cos(x) = x") == pytest.approx([0.7390851332])
    with pytest.raises(CalculatorError):
        solve("2x = 2x")


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("x^3 + 2x", "3x^2 + 2"),
        ("sin(x)*x^2", "x^2·cos(x) + 2x·sin(x)"),
        ("e^(2x)", "2e^(2x)"),
        ("ln(x^2 + 1)", "2x/(x^2 + 1)"),
        ("x/(x + 1)", "1/(x + 1)^2"),
        ("sqrt(x)", "1/(2sqrt(x))"),
        ("asin(x)", "1/sqrt(1 - x^2)"),
        ("2^x", "ln(2)·2^x"),
    ],
)
def test_derivative(expression, expected):
    assert str(derivative(expression)) == expected


def test_partial_and_higher_derivatives():
    assert str(derivative("x^2 y^3", "y")) == "3x^2·y^2"
    assert str(derivative("x^4", "x", 2)) == "12x^2"


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("3x^2 + 2x + 1", "x^3 + x^2 + x"),
        ("1/x", "ln(x)"),
        ("sin(2x)", "-cos(2x)/2"),
        ("x e^x", "x·e^x - e^x"),
        ("x*sin(x)", "sin(x) - x·cos(x)"),
        ("1/(x^2 + 1)", "atan(x)"),
        ("x/(x^2 + 1)", "ln(x^2 + 1)/2"),
        ("1/(x^2 - 1)", "ln(x - 1)/2 - ln(x + 1)/2"),
        ("sin(x)^2", "x/2 - sin(2x)/4"),
        ("sqrt(x)", "2x^(3/2)/3"),
    ],
)
def test_integrate(expression, expected):
    assert str(algebra.best_form(integrate(expression))) == expected


def test_integrals_check_out_by_differentiating():
    for text in ["x^2 sin(x)", "(x + 1)/(x^2 - 3x + 2)", "1/(x^2 + 2x + 5)", "e^(3x) + 2^x"]:
        difference = simplify(parse(text) - derivative(integrate(text)))
        assert to_number(difference, {"x": 0.7}) == pytest.approx(0, abs=1e-9)


def test_definite_integral():
    assert str(definite_integral("x^2", "x", parse("0"), parse("3"))) == "9"
    assert str(definite_integral("1/(x^2 + 1)", "x", parse("0"), parse("1"))) == "pi/4"
    assert str(definite_integral("e^x", "x", parse("0"), parse("1"))) == "e - 1"


def test_cannot_integrate_everything():
    with pytest.raises(CalculatorError):
        integrate("e^(x^2)")


def test_polynomial_tools():
    result = divide("x^3 - 2x^2 + 4", "x - 3")
    assert (str(result["quotient"]), str(result["remainder"])) == ("x^2 + x + 3", "13")
    assert gcd("x^2 - 1", "x^2 + 2x + 1") == "x + 1"
    assert lcm("x^2 - 1", "x^2 + 2x + 1") == "(x - 1)(x + 1)^2"
    assert complete_square("x^2 + 6x + 5") == {"completed square": "(x + 3)^2 - 4", "vertex": "(-3, -4)"}
    assert str(partial_fractions("(3x + 5)/((x + 1)^2 (x + 2))")) == "1/(x + 1) + 2/(x + 1)^2 - 1/(x + 2)"
    assert str(partial_fractions("1/(x(x^2 + 1))")) == "1/x - x/(x^2 + 1)"


def test_substitute_and_evaluate():
    assert str(simplify(substitute(parse("x^2 + 2x"), {"x": "y - 1"}))) == "y^2 - 1"
    assert algebra.evaluate("x^2 + y", x=3, y=1) == 10
    assert to_number(parse("sqrt(2)")) == pytest.approx(math.sqrt(2))


@pytest.mark.parametrize(
    "expression",
    ["1/0", "2^(10^10)", "(x + 1)^1000", "((x + 1)^200)^200", "__import__('os')", "x.y", "2 +", "x < 2"],
)
def test_rejects_bad_input(expression):
    with pytest.raises(CalculatorError):
        parse(expression)


def test_shell():
    shell = algebra.build_shell()
    assert shell.execute("(x^2 - 1)/(x - 1)") == "x + 1"
    assert shell.execute("x^2 - 5x + 6 = 0") == "x = 2\nx = 3"
    assert shell.execute("solve a x + b = c for x") == "x = (c - b)/a"
    assert shell.execute("integrate x^2, x, 0, 3") == "9"
    assert shell.execute("integrate 1/(1 + x^2), x, 0, 1").startswith("pi/4")
    assert shell.execute("subs x^2 + 1, x = y + 1") == "y^2 + 2y + 2"
    assert shell.execute("integrate cos(x)") == "sin(x) + C"
