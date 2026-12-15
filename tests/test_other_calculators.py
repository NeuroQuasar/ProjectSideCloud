import datetime as dt
from fractions import Fraction

import pytest

from calcsuite import (
    date_calc, electrical, financial, geometry, health, matrix, number_theory, programmer, rpn,
    statistics_calc, units,
)
from calcsuite.__main__ import main as cli_main
from calcsuite.expression import CalculatorError


# -- programmer --------------------------------------------------------------

def test_programmer():
    assert programmer.evaluate("0xff & 0b1010 << 2") == 40
    assert programmer.evaluate("5 xor 3") == 6
    assert programmer.evaluate("~5") == -6
    assert programmer.convert("255", 10, 16) == "FF"
    assert programmer.convert("zz", 36, 10) == "1295"
    assert programmer.twos_complement(-1, 8) == "11111111"
    assert programmer.from_twos_complement("10000000") == -128
    assert programmer.describe(65, 16)["16-bit pattern"] == "0000 0000 0100 0001"
    with pytest.raises(CalculatorError):
        programmer.evaluate("1 << 999999999")
    with pytest.raises(CalculatorError):
        programmer.evaluate("1.5 + 2")


# -- number theory -----------------------------------------------------------

def test_number_theory():
    assert number_theory.is_prime(2**61 - 1)
    assert not number_theory.is_prime(561)  # Carmichael number
    assert number_theory.factor_string(360) == "2^3 × 3^2 × 5"
    assert number_theory.prime_factors(2**64 + 1) == {274177: 1, 67280421310721: 1}
    assert number_theory.divisors(28) == [1, 2, 4, 7, 14, 28]
    assert number_theory.totient(36) == 12
    assert number_theory.mod_inverse(3, 11) == 4
    assert number_theory.crt([2, 3, 2], [3, 5, 7]) == {"x": 23, "modulus": 105}
    assert number_theory.fibonacci(100) == 354224848179261915075
    assert number_theory.nth_prime(1000) == 7919
    assert number_theory.classify(28)["kind"] == "perfect"


# -- statistics --------------------------------------------------------------

def test_statistics():
    info = statistics_calc.describe([2, 4, 4, 4, 5, 5, 7, 9])
    assert info["mean"] == 5 and info["median"] == 4.5 and info["mode"] == [4]
    assert info["population std dev"] == 2
    reg = statistics_calc.linear_regression([1, 2, 3, 4], [2, 4, 6, 8])
    assert reg["slope"] == pytest.approx(2) and reg["r"] == pytest.approx(1)
    assert statistics_calc.polynomial_regression([0, 1, 2, 3], [1, 2, 5, 10], 2) == pytest.approx([1, 0, 1])
    assert statistics_calc.normal(1.96)["P(X <= x)"] == pytest.approx(0.975, abs=1e-4)
    assert statistics_calc.binomial(3, 10, 0.5)["P(X = k)"] == pytest.approx(0.1171875)
    ci = statistics_calc.confidence_interval([10, 12, 11, 13, 9], 0.95)
    assert ci["t*"] == pytest.approx(2.776, abs=1e-3)


# -- matrix ------------------------------------------------------------------

def test_matrix():
    a = matrix.parse_matrix("1 2; 3 4")
    assert matrix.determinant(a) == -2
    assert matrix.inverse(a) == [[-2, 1], [Fraction(3, 2), Fraction(-1, 2)]]
    assert matrix.solve([[2, 1], [1, 3]], [3, 5]) == [Fraction(4, 5), Fraction(7, 5)]
    assert matrix.rank([[1, 2], [2, 4]]) == 1
    assert matrix.power(a, 2) == [[7, 10], [15, 22]]
    assert matrix.eigenvalues([[2, 0], [0, 3]]) == [2, 3]
    assert matrix.eigenvalues([[0, -1], [1, 0]]) == [-1j, 1j]
    assert matrix.cross([1, 0, 0], [0, 1, 0]) == [0, 0, 1]
    with pytest.raises(CalculatorError):
        matrix.inverse([[1, 2], [2, 4]])
    with pytest.raises(CalculatorError):
        matrix.multiply([[1, 2]], [[1, 2]])


# -- financial ---------------------------------------------------------------

def test_financial():
    assert financial.loan_payment(250000, 6.5, 30)["payment"] == 1580.17
    assert financial.compound_interest(1000, 5, 10, 12)["future value"] == 1647.01
    assert financial.npv(10, [-1000, 300, 400, 500]) == -21.04
    assert financial.irr([-1000, 300, 400, 500]) == pytest.approx(8.8963, abs=1e-3)
    assert financial.tip(80, 20, 4) == {"tip": 16, "total": 96, "per person": 24}
    schedule = financial.amortization(1000, 12, 1)
    assert len(schedule) == 12 and schedule[-1]["balance"] == 0
    with pytest.raises(CalculatorError):
        financial.payoff_time(10000, 24, 100)


# -- units -------------------------------------------------------------------

def test_units():
    assert units.convert(5, "km", "mi") == pytest.approx(3.10685596)
    assert units.convert(100, "f", "c") == pytest.approx(37.7777778)
    assert units.convert(0, "celsius", "kelvin") == 273.15
    assert units.convert(1, "gib", "mib") == 1024
    assert units.convert(1, "ft", "in") == 12
    with pytest.raises(CalculatorError):
        units.convert(1, "kg", "m")
    with pytest.raises(CalculatorError):
        units.convert(-500, "c", "k")
    shell = units.build_shell()
    assert shell.execute("12 in in cm") == "30.48"


# -- date --------------------------------------------------------------------

def test_dates():
    assert date_calc.days_between("2024-01-01", "2025-01-01")["days"] == 366
    assert date_calc.add_to_date("2024-01-31", 1, "months") == dt.date(2024, 2, 29)
    assert date_calc.add_to_date("2024-02-29", 1, "years") == dt.date(2025, 2, 28)
    assert date_calc.business_days("2026-12-14", "2026-12-21") == 5
    assert date_calc.add_business_days("2026-12-11", 1) == dt.date(2026, 12, 14)
    assert date_calc.age("2000-01-15", "2026-12-15")["age"] == "26 years, 11 months, 0 days"
    assert date_calc.duration_math("2h 30m + 45m - 10m")["total"] == "3h 5m"
    shell = date_calc.build_shell()
    assert "366" in shell.execute("between 2024-01-01 2025-01-01")


# -- health / geometry / electrical / rpn ----------------------------------------

def test_health():
    assert health.bmi(70, 175)["BMI"] == 22.9
    assert health.bmr(70, 175, 30, "m") == 1649
    with pytest.raises(CalculatorError):
        health.bmi(-1, 170)


def test_geometry():
    assert geometry.triangle_area(3, 4, 5) == 6
    (tri,) = geometry.solve_triangle(a=3, b=4, C=90)
    assert tri["c"] == pytest.approx(5) and tri["area"] == pytest.approx(6)
    assert len(geometry.solve_triangle(a=8, b=10, A=40)) == 2  # ambiguous SSA case
    assert geometry.polygon_area([(0, 0), (4, 0), (4, 3)]) == 6
    with pytest.raises(CalculatorError):
        geometry.triangle_area(1, 2, 10)


def test_electrical():
    assert electrical.ohms_law(voltage=12, resistance=4)["current (A)"] == 3
    assert electrical.parallel(100, 100) == 50
    assert electrical.resistor_colour_code("yellow", "violet", "red", "gold")["ohms"] == 4700
    assert electrical.resistor_to_colours(4700).startswith("yellow violet red")


def test_rpn():
    assert rpn.evaluate("3 4 + 2 *") == 14
    assert rpn.evaluate("5 !") == 120
    assert rpn.evaluate("2 sqrt") == pytest.approx(2**0.5)
    with pytest.raises(CalculatorError):
        rpn.evaluate("9 9 9 ^ ^")
    with pytest.raises(CalculatorError):
        rpn.evaluate("+")


# -- launcher ----------------------------------------------------------------

def test_cli(capsys):
    assert cli_main(["calc", "2^10"]) == 0
    assert cli_main(["convert", "1", "ft", "in"]) == 0
    assert cli_main(["calc", "1/0"]) == 1
    out = capsys.readouterr().out
    assert "1024" in out and "12 in" in out
