"""calcsuite: a collection of calculators for the terminal and for Python.

Calculators: scientific, algebraic (symbolic), graphing, calculus, equation solver, matrix,
statistics, quantum (circuit simulator and quantum physics), programmer,
number theory, financial, unit converter, date & time, health & fitness,
geometry, electrical, RPN, plus a Caesar/Vigenère cipher tool.

Run ``python -m calcsuite`` for the interactive menu.
"""

from .expression import CalculatorError, Evaluator, evaluate, format_number

__version__ = "2.1.0"

__all__ = ["CalculatorError", "Evaluator", "evaluate", "format_number", "__version__"]
