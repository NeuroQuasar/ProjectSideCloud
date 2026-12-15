"""Small scientific calculator used from the terminal."""

import ast
import math
import operator
import re


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "cosh": math.cosh,
    "sinh": math.sinh,
    "tanh": math.tanh,
    "sqrt": math.sqrt,
    "abs": abs,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
    "radians": math.radians,
    "pow": pow,
}

_CONSTANTS = {"pi": math.pi, "e": math.e}


def calc(term):
    """Evaluate a limited arithmetic expression safely."""
    term = term.strip().lower().replace("^", "**")
    term = re.sub(r"\bmod\b", "%", term)
    term = term.replace("=", "").replace("?", "").replace(" ", "")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            raise NameError("Unknown constant: " + node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and (abs(left) > 1000 or abs(right) > 100):
                raise ValueError("Expression is too complex")
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
                raise NameError("Unknown function")
            if len(node.args) > 2:
                raise ValueError("Too many arguments")
            args = [evaluate(arg) for arg in node.args]
            return _FUNCTIONS[node.func.id](*args)
        raise ValueError("Unsupported expression")

    try:
        return evaluate(ast.parse(term, mode="eval"))
    except ZeroDivisionError as exc:
        raise ValueError("Cannot divide by zero") from exc
    except (SyntaxError, NameError, TypeError, OverflowError) as exc:
        raise ValueError(str(exc)) from exc


def main():
    print("Scientific Calculator")
    print("Examples: sin(radians(90)) + 50 / 100 * sqrt(16)")

    while True:
        try:
            term = input("\nWhat is ")
        except (EOFError, KeyboardInterrupt):
            break
        if term.strip().lower() in {"quit", "exit"}:
            break
        try:
            print(calc(term))
        except ValueError as exc:
            print("Invalid input:", exc)


if __name__ == "__main__":
    main()
