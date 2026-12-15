"""Scientific calculator: functions, constants, variables, memory, history,
degree/radian mode, complex numbers and exact fractions."""

from __future__ import annotations

import re

from .expression import CalculatorError, Evaluator, format_number

_ASSIGNMENT = re.compile(r"^\s*([A-Za-z_][A-Za-z_0-9]*)\s*=(?!=)\s*(.+)$")

HELP = """\
Type any expression, e.g.  2(3+4)^2   sin(30)   5!   nCr(10,3)   log(8, 2)
Variables:   x = 5   then   3x^2 + 1          'ans' is the last result
Memory:      m+  m-  mr  mc                    (adds/subtracts 'ans')
Modes:       deg | rad                         angle unit for trig
             complex on|off                    allow i, sqrt(-1), e^(i pi)
             exact on|off                      exact fractions: 1/3 + 1/6 = 1/2
Other:       vars   history   clear   functions   help   quit"""

FUNCTION_LIST = """\
Trig:        sin cos tan sec csc cot asin acos atan atan2
Hyperbolic:  sinh cosh tanh asinh acosh atanh
Powers/logs: sqrt cbrt root(x,n) exp ln log(x[,base]) log10 log2
Rounding:    abs floor ceil trunc round(x[,n]) sign
Counting:    n!  factorial  gamma  nCr(n,r)  nPr(n,r)  gcd  lcm
Other:       min max hypot erf erfc deg(x) rad(x)
Complex:     re im conj arg  (complex mode)
Constants:   pi e tau phi inf  (i, j in complex mode)
Operators:   + - * / // (floor div) % or mod  ^ or **  !  < > == (give 1/0)"""


class ScientificCalculator:
    """Stateful calculator holding variables, memory and history."""

    def __init__(self, angle_mode="rad"):
        self.evaluator = Evaluator(angle_mode=angle_mode)
        self.memory = 0
        self.history: list[tuple[str, object]] = []
        self.evaluator.variables["ans"] = 0

    @property
    def ans(self):
        return self.evaluator.variables["ans"]

    def evaluate(self, expression: str):
        """Evaluate an expression or ``name = expression`` assignment."""
        match = _ASSIGNMENT.match(expression)
        if match:
            name, body = match.group(1).lower(), match.group(2)
            ev = self.evaluator
            if name in ev.functions or name in ev.constants:
                raise CalculatorError(f"'{name}' is a built-in name")
            value = ev.evaluate(body)
            ev.variables[name] = value
        else:
            value = self.evaluator.evaluate(expression)
        self.evaluator.variables["ans"] = value
        self.history.append((expression.strip(), value))
        return value

    def handle(self, line: str) -> str | None:
        """Process one line of REPL input and return the text to show."""
        text = line.strip()
        lower = text.lower()
        ev = self.evaluator
        if not text:
            return None
        if lower in ("help", "?"):
            return HELP
        if lower in ("functions", "funcs"):
            return FUNCTION_LIST
        if lower in ("deg", "rad"):
            ev.set_angle_mode(lower)
            return f"Angle mode: {'degrees' if lower == 'deg' else 'radians'}"
        if lower.startswith("complex"):
            ev.set_complex_mode(_on_off(lower, ev.complex_mode))
            return f"Complex mode: {'on' if ev.complex_mode else 'off'}"
        if lower.startswith("exact"):
            ev.exact = _on_off(lower, ev.exact)
            return f"Exact fraction mode: {'on' if ev.exact else 'off'}"
        if lower == "m+":
            self.memory += self.ans
            return f"M = {format_number(self.memory)}"
        if lower == "m-":
            self.memory -= self.ans
            return f"M = {format_number(self.memory)}"
        if lower == "mr":
            ev.variables["ans"] = self.memory
            return format_number(self.memory)
        if lower == "mc":
            self.memory = 0
            return "Memory cleared"
        if lower == "vars":
            if not ev.variables:
                return "(no variables)"
            return "\n".join(f"{k} = {format_number(v)}" for k, v in ev.variables.items())
        if lower == "history":
            if not self.history:
                return "(empty)"
            return "\n".join(
                f"{i:>3}. {expr} = {format_number(val)}" for i, (expr, val) in enumerate(self.history, 1)
            )
        if lower == "clear":
            ev.variables.clear()
            ev.variables["ans"] = 0
            self.history.clear()
            return "Variables and history cleared"
        # Expressions starting with an operator continue from the last answer.
        if text[0] in "+*/^%" and not text.startswith("**"):
            text = "ans " + text
        return format_number(self.evaluate(text))


def _on_off(text: str, current: bool) -> bool:
    words = text.split()
    if len(words) == 1:
        return not current
    if words[1] in ("on", "1", "true", "yes"):
        return True
    if words[1] in ("off", "0", "false", "no"):
        return False
    raise CalculatorError("Use 'on' or 'off'")


def calc(term: str):
    """Evaluate a single expression (kept for backwards compatibility)."""
    return Evaluator().evaluate(term)


def main(input_func=input, output=print):
    calc_ = ScientificCalculator()
    output("\n=== Scientific Calculator ===")
    output("Type an expression, 'help' for features, 'quit' to go back.")
    while True:
        try:
            line = input_func("calc> ")
        except (EOFError, KeyboardInterrupt):
            output("")
            return
        if line.strip().lower() in ("quit", "exit", "q", "back"):
            return
        try:
            result = calc_.handle(line)
        except (CalculatorError, ValueError, ArithmeticError) as exc:
            output(f"Error: {exc}")
            continue
        if result is not None:
            output(result)


if __name__ == "__main__":
    main()
