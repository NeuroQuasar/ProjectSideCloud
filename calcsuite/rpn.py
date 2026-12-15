"""Reverse Polish Notation (stack) calculator, in the style of classic
engineering calculators: ``3 4 + 2 *`` gives 14."""

from __future__ import annotations

import math

from .expression import CalculatorError, Evaluator, _factorial, _ncr, _npr, _safe_pow, format_number

_BINARY = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "^": _safe_pow,
    "**": _safe_pow,
    "%": lambda a, b: a % b,
    "mod": lambda a, b: a % b,
    "//": lambda a, b: a // b,
    "root": lambda a, b: a ** (1 / b),
    "log": lambda a, b: math.log(a, b),
    "ncr": _ncr,
    "npr": _npr,
    "hypot": math.hypot,
    "atan2": math.atan2,
}

_UNARY = {
    "neg": lambda a: -a,
    "chs": lambda a: -a,
    "inv": lambda a: 1 / a,
    "1/x": lambda a: 1 / a,
    "sq": lambda a: a * a,
    "x2": lambda a: a * a,
    "!": _factorial,
}


class RPNCalculator:
    def __init__(self):
        self.stack: list = []
        self.functions = Evaluator().functions
        self.constants = {"pi": math.pi, "e": math.e, "tau": math.tau}

    def _pop(self, n=1):
        if len(self.stack) < n:
            raise CalculatorError(f"Stack needs {n} value(s) but has {len(self.stack)}")
        values = self.stack[-n:]
        del self.stack[-n:]
        return values

    def push(self, token: str):
        tok = token.lower()
        try:
            self.stack.append(int(tok) if tok.lstrip("-").isdigit() else float(tok))
            return
        except ValueError:
            pass
        if tok in self.constants:
            self.stack.append(self.constants[tok])
        elif tok in _BINARY:
            a, b = self._pop(2)
            try:
                self.stack.append(_BINARY[tok](a, b))
            except ZeroDivisionError:
                self.stack += [a, b]
                raise CalculatorError("Cannot divide by zero") from None
            except (ValueError, OverflowError, TypeError) as exc:
                self.stack += [a, b]
                raise CalculatorError(str(exc) or "Invalid operation") from None
            if isinstance(self.stack[-1], complex):
                self.stack[-2:] = []
                self.stack += [a, b]
                raise CalculatorError("Result is complex")
        elif tok in _UNARY or tok in self.functions:
            (a,) = self._pop(1)
            func = _UNARY.get(tok) or self.functions[tok]
            try:
                self.stack.append(func(a))
            except (ValueError, ZeroDivisionError, OverflowError, TypeError) as exc:
                self.stack.append(a)
                raise CalculatorError(str(exc) or "Invalid operation") from None
        elif tok == "swap":
            a, b = self._pop(2)
            self.stack += [b, a]
        elif tok == "dup":
            (a,) = self._pop(1)
            self.stack += [a, a]
        elif tok in ("drop", "pop"):
            self._pop(1)
        elif tok in ("clear", "clr"):
            self.stack.clear()
        elif tok == "sum":
            total = math.fsum(self.stack)
            self.stack = [total]
        elif tok == "rot":
            a, b, c = self._pop(3)
            self.stack += [b, c, a]
        else:
            raise CalculatorError(f"Unknown token {token!r}")

    def run(self, line: str):
        for token in line.split():
            self.push(token)
        return self.stack[-1] if self.stack else None

    def show(self) -> str:
        if not self.stack:
            return "(empty stack)"
        return "\n".join(f"{len(self.stack) - i}: {format_number(v)}" for i, v in enumerate(self.stack))


def evaluate(expression: str):
    """Evaluate a complete RPN expression and return the top of the stack."""
    calc = RPNCalculator()
    result = calc.run(expression)
    if result is None:
        raise CalculatorError("Empty expression")
    return result


HELP = """\
Type numbers and operators separated by spaces:  3 4 + 2 *   ->  14
Binary:  + - * / ^ % // root log ncr npr hypot atan2
Unary:   neg inv sq ! and every scientific function (sqrt sin ln ...)
Stack:   swap dup drop rot clear sum
Constants: pi e tau"""


def main(input_func=input, output=print):
    calc = RPNCalculator()
    output("\n=== RPN Calculator ===")
    output("Type 'help' for operators, 'quit' to go back.")
    while True:
        try:
            line = input_func("rpn> ")
        except (EOFError, KeyboardInterrupt):
            output("")
            return
        if line.strip().lower() in ("quit", "exit", "q", "back"):
            return
        if line.strip().lower() == "help":
            output(HELP)
            continue
        try:
            calc.run(line)
        except CalculatorError as exc:
            output(f"Error: {exc}")
        output(calc.show())


if __name__ == "__main__":
    main()
