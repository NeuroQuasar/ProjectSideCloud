"""Caesar cipher tool: encrypt, decrypt and crack shifted-alphabet messages.

A Caesar cipher replaces every letter with the letter ``key`` places later in
the alphabet (with key 3, A -> D, B -> E, ... Z -> C).  Decrypting shifts
back by the same amount.  Case is kept, and anything that is not an English
letter (digits, spaces, punctuation, accented letters) is left unchanged.

Because there are only 26 possible keys, a Caesar cipher is easy to break:
:func:`crack` tries every key and picks the one whose letter frequencies
look most like English.

A Vigenère cipher (a Caesar shift that changes with every letter, driven by
a keyword) is included too.

Command line::

    python -m calcsuite.cipher encrypt 3 "Attack at dawn"
    python -m calcsuite.cipher decrypt 3 "Dwwdfn dw gdzq"
    python -m calcsuite.cipher crack "Dwwdfn dw gdzq"
    python -m calcsuite.cipher bruteforce "Dwwdfn dw gdzq"
    python -m calcsuite.cipher vigenere-encrypt LEMON "Attack at dawn"
"""

from __future__ import annotations

import argparse
import string
import sys

ALPHABET_SIZE = 26

# Relative frequency (%) of each letter in typical English text.
ENGLISH_FREQUENCIES = [
    8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153, 0.772, 4.025, 2.406,
    6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056, 2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
]


def _validate_key(key) -> int:
    # bool is a subclass of int, but Caesar(True) is almost certainly a mistake.
    if isinstance(key, bool) or not isinstance(key, int):
        raise TypeError("Caesar key must be an integer")
    return key


def _shift(message: str, shift: int) -> str:
    if not isinstance(message, str):
        raise TypeError("Message must be a string")
    shift %= ALPHABET_SIZE
    out = []
    for symbol in message:
        if "a" <= symbol <= "z":
            out.append(chr((ord(symbol) - 97 + shift) % 26 + 97))
        elif "A" <= symbol <= "Z":
            out.append(chr((ord(symbol) - 65 + shift) % 26 + 65))
        else:
            out.append(symbol)
    return "".join(out)


class Caesar:
    """Encrypt and decrypt text with a Caesar shift.

    >>> Caesar(3).encrypt("Hello, World!")
    'Khoor, Zruog!'
    >>> Caesar(3).decrypt("Khoor, Zruog!")
    'Hello, World!'

    A key passed to :meth:`encrypt` or :meth:`decrypt` applies to that call
    only; it does not change the cipher's stored key.
    """

    LETTERS = string.ascii_uppercase

    def __init__(self, key: int = 0):
        self.key = _validate_key(key)

    def __repr__(self):
        return f"Caesar(key={self.key})"

    def _key_for_call(self, key):
        return self.key if key is None else _validate_key(key)

    def encrypt(self, message: str, key: int | None = None) -> str:
        return _shift(message, self._key_for_call(key))

    def decrypt(self, message: str, key: int | None = None) -> str:
        return _shift(message, -self._key_for_call(key))


def rot13(message: str) -> str:
    """ROT13 is a Caesar shift of 13; applying it twice gives the original."""
    return _shift(message, 13)


def _english_score(text: str) -> float:
    """Chi-squared distance from English letter frequencies (lower = more English)."""
    counts = [0] * ALPHABET_SIZE
    for ch in text.lower():
        if "a" <= ch <= "z":
            counts[ord(ch) - 97] += 1
    total = sum(counts)
    if total == 0:
        return float("inf")
    score = 0.0
    for observed, percent in zip(counts, ENGLISH_FREQUENCIES):
        expected = total * percent / 100
        score += (observed - expected) ** 2 / expected
    return score


def brute_force(ciphertext: str) -> list[tuple[int, str]]:
    """Every possible decryption as (key, plaintext) pairs, keys 0-25."""
    return [(key, _shift(ciphertext, -key)) for key in range(ALPHABET_SIZE)]


def crack(ciphertext: str) -> tuple[int, str]:
    """Guess the key of a Caesar-encrypted English message.

    Returns ``(key, plaintext)``.  Works best on a sentence or more of text;
    very short messages may have several equally plausible answers, so check
    :func:`brute_force` for those.
    """
    if not any(ch.isascii() and ch.isalpha() for ch in ciphertext):
        raise ValueError("The message contains no letters to analyse")
    return min(brute_force(ciphertext), key=lambda pair: _english_score(pair[1]))


class Vigenere:
    """Vigenère cipher: each letter is shifted by the matching letter of a keyword.

    >>> Vigenere("LEMON").encrypt("ATTACK AT DAWN")
    'LXFOPV EF RNHR'
    """

    def __init__(self, keyword: str):
        if not isinstance(keyword, str) or not keyword.isascii() or not keyword.isalpha():
            raise ValueError("Vigenère keyword must contain only letters A-Z")
        self.shifts = [ord(c) - 65 for c in keyword.upper()]

    def _crypt(self, message: str, direction: int) -> str:
        out = []
        i = 0
        for symbol in message:
            if symbol.isascii() and symbol.isalpha():
                out.append(_shift(symbol, direction * self.shifts[i % len(self.shifts)]))
                i += 1
            else:
                out.append(symbol)
        return "".join(out)

    def encrypt(self, message: str) -> str:
        return self._crypt(message, 1)

    def decrypt(self, message: str) -> str:
        return self._crypt(message, -1)


# --------------------------------------------------------------------------
# Command line and interactive use
# --------------------------------------------------------------------------


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m calcsuite.cipher",
        description="Encrypt, decrypt or crack Caesar ciphers (and Vigenère).",
    )
    sub = parser.add_subparsers(dest="command")
    for name, text in (("encrypt", "shift letters forward by KEY"), ("decrypt", "shift letters back by KEY")):
        p = sub.add_parser(name, help=text)
        p.add_argument("key", type=int)
        p.add_argument("message", nargs="+")
    p = sub.add_parser("crack", help="guess the key of an encrypted English message")
    p.add_argument("message", nargs="+")
    p = sub.add_parser("bruteforce", help="show all 26 possible decryptions")
    p.add_argument("message", nargs="+")
    p = sub.add_parser("rot13", help="apply ROT13")
    p.add_argument("message", nargs="+")
    for name in ("vigenere-encrypt", "vigenere-decrypt"):
        p = sub.add_parser(name, help=f"{name.split('-')[1]} with a Vigenère keyword")
        p.add_argument("keyword")
        p.add_argument("message", nargs="+")
    return parser, parser.parse_args(argv)


def run_command(argv) -> str:
    parser, args = _parse_args(argv)
    if args.command is None:
        return parser.format_help()
    message = " ".join(args.message)
    if args.command == "encrypt":
        return Caesar(args.key).encrypt(message)
    if args.command == "decrypt":
        return Caesar(args.key).decrypt(message)
    if args.command == "crack":
        key, plain = crack(message)
        return f"key {key}: {plain}"
    if args.command == "bruteforce":
        return "\n".join(f"{k:2}: {text}" for k, text in brute_force(message))
    if args.command == "rot13":
        return rot13(message)
    if args.command == "vigenere-encrypt":
        return Vigenere(args.keyword).encrypt(message)
    return Vigenere(args.keyword).decrypt(message)


INTERACTIVE_HELP = """\
  encrypt KEY TEXT        e.g. encrypt 3 Attack at dawn
  decrypt KEY TEXT        e.g. decrypt 3 Dwwdfn dw gdzq
  crack TEXT              guess the key automatically
  bruteforce TEXT         list all 26 decryptions
  rot13 TEXT
  vigenere-encrypt KEYWORD TEXT  /  vigenere-decrypt KEYWORD TEXT"""


def interactive(input_func=input, output=print):
    output("\n=== Caesar Cipher ===")
    output(INTERACTIVE_HELP)
    output("Type 'quit' to go back.")
    while True:
        try:
            line = input_func("cipher> ").strip()
        except (EOFError, KeyboardInterrupt):
            output("")
            return
        if line.lower() in ("quit", "exit", "q", "back"):
            return
        if not line:
            continue
        if line.lower() == "help":
            output(INTERACTIVE_HELP)
            continue
        command, _, rest = line.partition(" ")
        argv = [command.lower()]
        if command.lower() in ("encrypt", "decrypt", "vigenere-encrypt", "vigenere-decrypt"):
            first, _, text = rest.strip().partition(" ")
            argv += [first, text] if text else [first]
        else:
            argv.append(rest)
        try:
            output(run_command(argv))
        except SystemExit:
            output("Usage:\n" + INTERACTIVE_HELP)
        except (ValueError, TypeError) as exc:
            output(f"Error: {exc}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        interactive()
        return 0
    try:
        print(run_command(argv))
    except (ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
