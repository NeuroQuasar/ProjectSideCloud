"""Programmer calculator: base conversion (2-36), bitwise arithmetic,
two's complement, word sizes and bit inspection."""

from __future__ import annotations

import ast
import operator
import string

from ._shell import Shell
from .expression import CalculatorError

DIGITS = string.digits + string.ascii_uppercase
WORD_SIZES = (8, 16, 32, 64, 128)
PREFIXES = {"0b": 2, "0o": 8, "0x": 16}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.floordiv,  # integer calculator: / is integer division
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}


def parse_int(text: str, base: int | None = None) -> int:
    """Parse an integer such as ``"0xff"``, ``"0b1010"``, ``"-42"`` or ``"zz"`` (base 36)."""
    text = str(text).strip().replace("_", "").replace(" ", "")
    if not text:
        raise CalculatorError("Empty number")
    sign = -1 if text.startswith("-") else 1
    text = text.lstrip("+-")
    prefix = text[:2].lower()
    if prefix in PREFIXES and (base is None or base == PREFIXES[prefix]):
        base, text = PREFIXES[prefix], text[2:]
    base = base or 10
    if not 2 <= base <= 36:
        raise CalculatorError("Base must be between 2 and 36")
    try:
        return sign * int(text, base)
    except ValueError:
        raise CalculatorError(f"{text!r} is not a valid base-{base} number") from None


def to_base(value: int, base: int, group: int = 0) -> str:
    """Write ``value`` in ``base`` (2-36). Optionally group digits, e.g. group=4."""
    if not isinstance(value, int):
        raise CalculatorError("Only whole numbers can be converted")
    if not 2 <= base <= 36:
        raise CalculatorError("Base must be between 2 and 36")
    if value == 0:
        digits = "0"
    else:
        n, out = abs(value), []
        while n:
            n, r = divmod(n, base)
            out.append(DIGITS[r])
        digits = "".join(reversed(out))
    if group:
        pad = (-len(digits)) % group
        padded = "0" * pad + digits if base == 2 else digits
        chunks = [padded[max(0, i - group):i] for i in range(len(padded), 0, -group)]
        digits = " ".join(reversed(chunks))
    return ("-" if value < 0 else "") + digits


def convert(value: str, from_base: int, to_base_: int) -> str:
    return to_base(parse_int(value, from_base), to_base_)


def twos_complement(value: int, bits: int = 8) -> str:
    """Bit pattern of a signed integer in ``bits``-bit two's complement."""
    _check_bits(bits)
    if not -(1 << (bits - 1)) <= value < (1 << bits):
        raise CalculatorError(f"{value} does not fit in {bits} bits")
    return format(value & ((1 << bits) - 1), f"0{bits}b")


def from_twos_complement(bit_pattern: str, bits: int | None = None) -> int:
    """Signed value of a two's-complement bit pattern such as ``"11111111"`` (-1)."""
    bit_pattern = bit_pattern.replace(" ", "").replace("_", "")
    if bit_pattern[:2].lower() == "0b":
        bit_pattern = bit_pattern[2:]
    if not bit_pattern or set(bit_pattern) - {"0", "1"}:
        raise CalculatorError("Give a pattern of 0s and 1s")
    bits = bits or len(bit_pattern)
    value = int(bit_pattern, 2)
    if value >= 1 << (bits - 1):
        value -= 1 << bits
    return value


def _check_bits(bits):
    if bits not in WORD_SIZES:
        raise CalculatorError(f"Word size must be one of {WORD_SIZES}")


def wrap(value: int, bits: int, signed: bool = True) -> int:
    """Wrap ``value`` to a fixed-width integer, like C integer overflow."""
    _check_bits(bits)
    value &= (1 << bits) - 1
    if signed and value >= 1 << (bits - 1):
        value -= 1 << bits
    return value


def evaluate(expression: str) -> int:
    """Evaluate integer arithmetic with bitwise operators.

    Supports ``+ - * / // % ** & | ^ ~ << >>`` and the words ``and or xor not
    shl shr``; literals may be ``0x``/``0b``/``0o`` prefixed.  ``^`` means XOR
    here, as in programming languages; use ``**`` for powers.
    """
    text = expression.strip()
    if len(text) > 1000:
        raise CalculatorError("Expression is too long")
    for word, symbol in (("xor", "^"), ("and", "&"), ("or", "|"), ("not", "~"), ("shl", "<<"), ("shr", ">>")):
        text = _replace_word(text, word, symbol)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise CalculatorError("Invalid syntax") from None

    def ev(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (right < 0 or right * max(1, left.bit_length()) > 100_000):
                raise CalculatorError("Exponent too large (or negative)")
            if isinstance(node.op, ast.LShift) and (right < 0 or right > 100_000):
                raise CalculatorError("Shift amount out of range")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise CalculatorError("Cannot divide by zero")
            if isinstance(node.op, ast.RShift) and right < 0:
                raise CalculatorError("Negative shift")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](ev(node.operand))
        raise CalculatorError("Only whole numbers and integer/bitwise operators are allowed")

    return ev(tree.body)


def _replace_word(text, word, symbol):
    import re

    return re.sub(rf"\b{word}\b", f" {symbol} ", text, flags=re.IGNORECASE)


def describe(value: int, bits: int = 32) -> dict:
    """Show a value in every common base plus its fixed-width forms."""
    _check_bits(bits)
    info = {
        "decimal": value,
        "hex": to_base(value, 16),
        "octal": to_base(value, 8),
        "binary": to_base(value, 2, group=4 if value >= 0 else 0),
    }
    if -(1 << (bits - 1)) <= value < (1 << bits):
        unsigned = value & ((1 << bits) - 1)
        pattern = format(unsigned, f"0{bits}b")
        info[f"{bits}-bit pattern"] = " ".join(pattern[i:i + 4] for i in range(0, bits, 4))
        info[f"{bits}-bit unsigned"] = unsigned
        info[f"{bits}-bit signed"] = wrap(value, bits)
        info["set bits"] = bin(unsigned).count("1")
    else:
        info["note"] = f"does not fit in {bits} bits"
    if 32 <= value < 127:
        info["ASCII"] = repr(chr(value))
    return info


def bit_ops(value: int) -> dict:
    """Useful facts about the bits of a non-negative integer."""
    if value < 0:
        raise CalculatorError("Use a non-negative number")
    return {
        "bit length": value.bit_length(),
        "popcount": bin(value).count("1"),
        "trailing zeros": (value & -value).bit_length() - 1 if value else 0,
        "is power of two": bool(value) and value & (value - 1) == 0,
        "next power of two": 1 << (value - 1).bit_length() if value else 1,
    }


def build_shell() -> Shell:
    state = {"bits": 32}
    shell = Shell(
        "Programmer Calculator",
        "Type integer expressions like  0xff & 0b1010 << 2  or  ~5  (^ is XOR, ** is power).",
        "prog> ",
    )

    def default(line):
        return describe(evaluate(line), state["bits"])

    shell.default = default

    def cmd_convert(value, from_base, to_base_):
        return convert(str(value), int(from_base), int(to_base_))

    def cmd_bits(n):
        _check_bits(int(n))
        state["bits"] = int(n)
        return f"Word size: {int(n)} bits"

    shell.add("conv", lambda text: _conv_raw(text), "conv VALUE FROM_BASE TO_BASE", "convert between bases 2-36",
              raw=True, aliases=("convert",))
    shell.add("bits", cmd_bits, "bits 8|16|32|64|128", "set the word size")
    shell.add("twos", lambda v: twos_complement(int(v), state["bits"]), "twos VALUE",
              "two's-complement bit pattern")
    shell.add("fromtwos", lambda text: from_twos_complement(text.strip()), "fromtwos 11111111",
              "signed value of a bit pattern", raw=True)
    shell.add("info", lambda v: bit_ops(int(v)), "info VALUE", "bit length, popcount, power of two...")
    shell.add("ascii", lambda text: {c: f"{ord(c)} = 0x{ord(c):02X} = 0b{ord(c):08b}" for c in text},
              "ascii TEXT", "character codes", raw=True)
    return shell


def _conv_raw(text):
    parts = text.split()
    if len(parts) != 3:
        raise CalculatorError("Usage: conv VALUE FROM_BASE TO_BASE")
    return convert(parts[0], int(parts[1]), int(parts[2]))


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
