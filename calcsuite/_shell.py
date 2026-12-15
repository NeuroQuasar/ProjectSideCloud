"""A tiny command-shell helper shared by the interactive calculators."""

from __future__ import annotations

import inspect
import re
import shlex
from dataclasses import dataclass
from typing import Callable

from .expression import CalculatorError, Evaluator, format_number

_number_parser = Evaluator()


def parse_number(token: str):
    """Parse a number token, allowing simple expressions such as ``1/3`` or ``2pi``."""
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        pass
    return _number_parser.evaluate(token)


def parse_numbers(text: str) -> list:
    """Parse a list of numbers separated by spaces and/or commas."""
    parts = [p for p in text.replace(",", " ").split() if p]
    if not parts:
        raise CalculatorError("Enter at least one number")
    return [parse_number(p) for p in parts]


def format_value(value, indent: str = "", compact: bool = False) -> str:
    """Pretty-print results: numbers, dicts, lists and tables."""
    if isinstance(value, dict):
        width = max((len(str(k)) for k in value), default=0)
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item and not _is_flat_list(item):
                lines.append(f"{indent}{key}:")
                lines.append(format_value(item, indent + "  "))
            else:
                lines.append(f"{indent}{str(key).ljust(width)} : {format_value(item, compact=True)}")
        return "\n".join(lines)
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, dict) for v in value):
            return format_table(value, indent)
        if _is_flat_list(value):
            return "[" + ", ".join(format_value(v, compact=True) for v in value) + "]"
        return "\n".join(indent + format_value(v, indent) for v in value)
    if isinstance(value, str):
        return value
    return format_number(value, compact=compact)


def format_table(rows: list[dict], indent: str = "") -> str:
    """Render a list of dicts as an aligned text table."""
    headers = list(rows[0])
    for row in rows[1:]:
        headers += [k for k in row if k not in headers]
    cells = [[format_value(row.get(h, ""), compact=True) for h in headers] for row in rows]
    widths = [max(len(str(h)), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]
    lines = [indent + "  ".join(str(h).rjust(w) for h, w in zip(headers, widths))]
    lines.append(indent + "  ".join("-" * w for w in widths))
    lines += [indent + "  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in cells]
    return "\n".join(lines)


def _is_flat_list(value) -> bool:
    return isinstance(value, (list, tuple)) and all(
        not isinstance(v, (list, tuple, dict)) for v in value
    )


@dataclass
class Command:
    func: Callable
    usage: str
    help: str
    raw: bool = False  # pass the rest of the line as one string


class Shell:
    """Read-eval-print loop that dispatches ``command arg1 arg2 ...`` lines."""

    def __init__(self, title: str, intro: str = "", prompt: str = "> "):
        self.title = title
        self.intro = intro
        self.prompt = prompt
        self.commands: dict[str, Command] = {}
        self.default: Callable[[str], object] | None = None

    def command(self, name, usage="", help="", raw=False, aliases=()):
        def decorator(func):
            cmd = Command(func, usage or name, help, raw)
            self.commands[name] = cmd
            for alias in aliases:
                self.commands[alias] = cmd
            return func

        return decorator

    def add(self, name, func, usage="", help="", raw=False, aliases=()):
        self.command(name, usage, help, raw, aliases)(func)

    def help_text(self) -> str:
        seen = set()
        rows = []
        for cmd in self.commands.values():
            if id(cmd) in seen:
                continue
            seen.add(id(cmd))
            rows.append((cmd.usage, cmd.help))
        width = max((len(u) for u, _ in rows), default=0)
        lines = [f"  {u.ljust(width)}  {h}" for u, h in rows]
        lines.append(f"  {'help'.ljust(width)}  show this list")
        lines.append(f"  {'quit'.ljust(width)}  leave this calculator")
        return "\n".join(lines)

    def execute(self, line: str) -> str | None:
        """Run one line and return the text to print (``None`` for nothing)."""
        line = line.strip()
        if not line:
            return None
        if line.lower() in ("help", "?", "h"):
            return self.help_text()
        name, _, rest = line.partition(" ")
        cmd = self.commands.get(name.lower())
        if cmd is None:
            if self.default is not None:
                return format_value(self.default(line))
            raise CalculatorError(f"Unknown command {name!r}. Type 'help' for a list.")
        if cmd.raw:
            result = cmd.func(rest.strip())
        else:
            args = [_convert(tok) for tok in shlex.split(rest)]
            _check_arity(cmd, args)
            result = cmd.func(*args)
        return None if result is None else format_value(result)

    def run(self, input_func=input, output=print):
        output(f"\n=== {self.title} ===")
        if self.intro:
            output(self.intro)
        output("Type 'help' for commands, 'quit' to go back.")
        while True:
            try:
                line = input_func(self.prompt)
            except (EOFError, KeyboardInterrupt):
                output("")
                return
            if line.strip().lower() in ("quit", "exit", "q", "back"):
                return
            try:
                text = self.execute(line)
            except (CalculatorError, ValueError, ArithmeticError, TypeError, KeyError) as exc:
                output(f"Error: {exc}")
                continue
            if text:
                output(text)


_LITERAL_TEXT = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}\.\d{1,2}\.\d{4}|[\d.]+(:[\d.]+)+")


def _convert(token: str):
    """Turn a token into a number when it is one; keep dates, times and words as text."""
    if _LITERAL_TEXT.fullmatch(token):
        return token
    try:
        return parse_number(token)
    except (CalculatorError, ValueError):
        return token


def _check_arity(cmd: Command, args) -> None:
    try:
        inspect.signature(cmd.func).bind(*args)
    except TypeError:
        raise CalculatorError(f"Usage: {cmd.usage}") from None
    except ValueError:
        pass  # builtins without a signature
