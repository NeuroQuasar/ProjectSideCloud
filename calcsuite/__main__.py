"""Entry point: ``python -m calcsuite`` (or the ``calcsuite`` command)."""

from __future__ import annotations

import argparse
import importlib
import sys

from . import __version__
from .expression import CalculatorError

# (command, module, title, description)
CALCULATORS = [
    ("scientific", "scientific", "Scientific", "functions, constants, variables, degrees/radians, complex, fractions"),
    ("algebra", "algebra", "Algebraic", "simplify, factor, expand, solve, differentiate and integrate with letters"),
    ("graphing", "graphing", "Graphing", "plot functions, parametric and polar curves; roots, intersections, SVG"),
    ("calculus", "calculus", "Calculus", "derivatives, integrals, limits, series, Taylor polynomials"),
    ("solver", "solver", "Equation solver", "quadratic, cubic, polynomial, any f(x) = g(x), linear systems"),
    ("matrix", "matrix", "Matrix", "determinant, inverse, RREF, eigenvalues, solve A·x = b, vectors"),
    ("statistics", "statistics_calc", "Statistics", "summary stats, regression, distributions, confidence intervals"),
    ("quantum", "quantum", "Quantum", "qubit circuit simulator and quantum physics formulas"),
    ("programmer", "programmer", "Programmer", "bases 2-36, bitwise operators, two's complement"),
    ("numbertheory", "number_theory", "Number theory", "primes, factorisation, GCD/LCM, modular arithmetic"),
    ("financial", "financial", "Financial", "loans, mortgages, interest, NPV/IRR, tips, discounts"),
    ("units", "units", "Unit converter", "length, mass, volume, temperature, energy, data and more"),
    ("date", "date_calc", "Date & time", "days between dates, add months, ages, business days, durations"),
    ("health", "health", "Health & fitness", "BMI, calories, body fat, heart-rate zones, pace"),
    ("geometry", "geometry", "Geometry", "areas, volumes, triangle solver, coordinate geometry"),
    ("electrical", "electrical", "Electrical", "Ohm's law, resistors, RC/LC circuits, colour codes"),
    ("rpn", "rpn", "RPN", "reverse Polish (stack) calculator"),
    ("cipher", "cipher", "Caesar cipher", "encrypt, decrypt and crack Caesar/Vigenère ciphers"),
]


def _open(module_name: str):
    module = importlib.import_module(f".{module_name}", __package__)
    if module_name == "cipher":
        module.interactive()
    else:
        module.main()


def run_line(module_name: str, line: str) -> str:
    """Run a single command in one calculator and return its output."""
    module = importlib.import_module(f".{module_name}", __package__)
    if module_name == "scientific":
        return module.ScientificCalculator().handle(line) or ""
    if module_name == "rpn":
        calc = module.RPNCalculator()
        calc.run(line)
        return calc.show()
    return module.build_shell().execute(line) or ""


def menu(input_func=input, output=print):
    while True:
        output(f"\ncalcsuite {__version__} — choose a calculator")
        for i, (_, _, title, description) in enumerate(CALCULATORS, 1):
            output(f"  {i:>2}. {title:<16} {description}")
        output("   q. quit")
        try:
            choice = input_func("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output("")
            return
        if choice in ("q", "quit", "exit"):
            return
        selected = None
        if choice.isdigit() and 1 <= int(choice) <= len(CALCULATORS):
            selected = CALCULATORS[int(choice) - 1]
        else:
            selected = next((c for c in CALCULATORS if c[0] == choice or c[2].lower() == choice), None)
        if selected is None:
            output("Please pick a number from the list.")
            continue
        _open(selected[1])


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="calcsuite",
        description="A suite of calculators. Run with no arguments for the interactive menu.",
    )
    parser.add_argument("--version", action="version", version=f"calcsuite {__version__}")
    sub = parser.add_subparsers(dest="command")
    for name, _, title, description in CALCULATORS:
        if name != "cipher":
            p = sub.add_parser(name, help=f"open the {title} calculator ({description})")
            p.add_argument("line", nargs="*", help="run one command instead of opening the calculator")

    p = sub.add_parser("calc", help="evaluate one expression, e.g. calcsuite calc \"2^10 + sqrt(16)\"")
    p.add_argument("expression", nargs="+")
    p.add_argument("--deg", action="store_true", help="use degrees for trig functions")
    p.add_argument("--complex", action="store_true", help="allow complex numbers")
    p.add_argument("--exact", action="store_true", help="exact fractions")

    p = sub.add_parser("plot", help="plot functions of x, e.g. calcsuite plot \"sin(x)\" \"x/3\"")
    p.add_argument("functions", nargs="+")
    p.add_argument("--xmin", type=float, default=-10)
    p.add_argument("--xmax", type=float, default=10)
    p.add_argument("--ymin", type=float)
    p.add_argument("--ymax", type=float)
    p.add_argument("--width", type=int, default=72)
    p.add_argument("--height", type=int, default=22)
    p.add_argument("--svg", metavar="FILE", help="also save the plot as an SVG image")

    p = sub.add_parser("convert", help="convert units, e.g. calcsuite convert 5 km mi")
    p.add_argument("value", type=float)
    p.add_argument("from_unit")
    p.add_argument("to_unit")

    p = sub.add_parser("cipher", help="Caesar cipher tool (run 'calcsuite cipher -h')")
    p.add_argument("args", nargs=argparse.REMAINDER)
    sub.add_parser("list", help="list every calculator")
    return parser


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        menu()
        return 0
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "calc":
            from .expression import Evaluator, format_number

            ev = Evaluator("deg" if args.deg else "rad", complex_mode=args.complex, exact=args.exact)
            print(format_number(ev.evaluate(" ".join(args.expression))))
        elif args.command == "plot":
            from . import graphing

            if args.svg:
                graphing.save_svg(args.svg, args.functions, args.xmin, args.xmax, args.ymin, args.ymax)
            print(graphing.plot(args.functions, args.xmin, args.xmax, args.ymin, args.ymax, args.width, args.height))
            if args.svg:
                print(f"Saved {args.svg}")
        elif args.command == "convert":
            from .expression import format_number
            from .units import convert

            print(f"{format_number(convert(args.value, args.from_unit, args.to_unit))} {args.to_unit}")
        elif args.command == "cipher":
            from . import cipher

            return cipher.main(args.args)
        elif args.command == "list":
            for name, _, title, description in CALCULATORS:
                print(f"{name:<13} {title}: {description}")
        else:
            module = next(m for name, m, _, _ in CALCULATORS if name == args.command)
            if args.line:
                print(run_line(module, " ".join(args.line)))
            else:
                _open(module)
    except (CalculatorError, ValueError, ArithmeticError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
