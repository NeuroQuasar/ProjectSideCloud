import math

import pytest

from calcsuite import calculus, graphing, solver
from calcsuite.expression import CalculatorError


def test_derivatives():
    assert calculus.derivative("x^3", 2) == pytest.approx(12)
    assert calculus.derivative("x^3", 2, order=2) == pytest.approx(12)
    assert calculus.derivative("e^x", 1, order=3) == pytest.approx(math.e, rel=1e-8)
    assert calculus.derivative(math.sin, 0) == pytest.approx(1)


def test_integrals_including_infinite_limits():
    assert calculus.integral("x^2", 0, 3) == pytest.approx(9)
    assert calculus.integral("sin(x)", 0, math.pi) == pytest.approx(2)
    assert calculus.integral("e^(-x^2)", -math.inf, math.inf) == pytest.approx(math.sqrt(math.pi))
    assert calculus.integral("1/x^2", 1, math.inf) == pytest.approx(1)
    assert calculus.integral("1/sqrt(x)", 0, 1) == pytest.approx(2, rel=1e-6)
    with pytest.raises(CalculatorError):
        calculus.integral("1/x", -1, 1)


def test_limits():
    assert calculus.limit("sin(x)/x", 0) == pytest.approx(1)
    assert calculus.limit("1/x", 0, "right") == math.inf
    assert calculus.limit("1/x", math.inf) == pytest.approx(0)
    with pytest.raises(CalculatorError):
        calculus.limit("abs(x)/x", 0)


def test_roots_skip_poles():
    assert calculus.find_roots("x^2 - 2", -5, 5) == pytest.approx([-math.sqrt(2), math.sqrt(2)])
    assert calculus.find_roots("tan(x)", -4, 4) == pytest.approx([-math.pi, 0, math.pi], abs=1e-9)
    assert calculus.find_roots("(x-1)^2", -3, 3) == pytest.approx([1], abs=1e-6)


def test_extrema_and_newton():
    found = calculus.extrema("x^3 - 3x", -3, 3)
    assert [(e["type"], e["x"]) for e in found] == [("max", -1), ("min", 1)]
    assert calculus.newton("cos(x) - x", 1) == pytest.approx(0.7390851332)


def test_series():
    assert calculus.summation("n", 1, 100) == 5050
    assert calculus.summation("1/n^2", 1, math.inf) == pytest.approx(math.pi**2 / 6, rel=1e-9)
    assert calculus.summation("(-1)^n/n", 1, math.inf) == pytest.approx(-math.log(2), rel=1e-9)
    assert calculus.product("n", 1, 5) == 120
    with pytest.raises(CalculatorError):
        calculus.summation("1/n", 1, math.inf)


def test_taylor():
    assert calculus.taylor("e^x", 0, 3) == pytest.approx([1, 1, 0.5, 1 / 6], rel=1e-5)


def test_ascii_plot_contains_curve_and_legend():
    text = graphing.plot(["sin(x)", "x/5"], -6, 6, width=40, height=12)
    assert "y = sin(x)" in text and "y = x/5" in text
    assert "*" in text and "o" in text
    assert len(text.splitlines()) == 12 + 2 + 2


def test_plot_rejects_bad_windows_and_names():
    with pytest.raises(CalculatorError):
        graphing.plot("x", 5, 1)
    with pytest.raises(CalculatorError):
        graphing.plot("y + 1")
    with pytest.raises(CalculatorError):
        graphing.plot("sqrt(x)", -10, -1)  # undefined everywhere


def test_polar_and_parametric_plots():
    assert "r = 1" in graphing.plot_polar("1")
    assert "*" in graphing.plot_parametric("cos(t)", "sin(t)")


def test_svg_export(tmp_path):
    path = tmp_path / "plot.svg"
    graphing.save_svg(str(path), ["x^2", "tan(x)"], -3, 3)
    text = path.read_text()
    assert text.startswith("<svg") and "polyline" in text and "y = x^2" in text


def test_table_and_intersections():
    rows = graphing.table("x^2", 0, 2, 0.5)
    assert [r["f(x)"] for r in rows] == [0, 0.25, 1, 2.25, 4]
    points = graphing.intersections("x^2", "x + 2", -10, 10)
    assert [(p["x"], p["y"]) for p in points] == [(-1, 1), (2, 4)]


def test_graphing_shell():
    shell = graphing.build_shell()
    assert "y = x^2-4" in shell.execute("plot x^2-4")
    assert "[-2, 2]" in shell.execute("roots")


def test_quadratic_and_polynomials():
    assert solver.quadratic(1, -3, 2)["roots"] == [1, 2]
    assert solver.quadratic(1, 2, 5)["roots"] == [complex(-1, -2), complex(-1, 2)]
    assert solver.polynomial_roots(solver.parse_polynomial("x^3 - 6x^2 + 11x - 6")) == [1, 2, 3]
    roots = solver.polynomial_roots([1, 0, 0, -1])
    assert roots[0] == 1 and len(roots) == 3


def test_equation_and_system():
    assert solver.solve_equation("cos(x) = x") == pytest.approx([0.7390851332])
    assert solver.solve_system(["2x + y = 5", "x - y = 1"]) == {"x": 2, "y": 1}
    with pytest.raises(CalculatorError):
        solver.solve_system(["x*y = 2", "x + y = 3"])
