"""Number-theory calculator: primes, factorisation, divisors, GCD/LCM,
modular arithmetic, totient, Fibonacci and more."""

from __future__ import annotations

import math
import random

from ._shell import Shell
from .expression import CalculatorError

MAX_SIEVE = 10_000_000


def _int(n, name="n"):
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    if not isinstance(n, int) or isinstance(n, bool):
        raise CalculatorError(f"{name} must be a whole number")
    return n


def is_prime(n) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24, strong probable-prime beyond."""
    n = _int(n)
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_rho(n):
    if n % 2 == 0:
        return 2
    rng = random.Random(n)
    while True:
        c = rng.randrange(1, n)
        f = lambda x: (x * x + c) % n  # noqa: E731
        x = y = rng.randrange(2, n)
        d = 1
        while d == 1:
            x, y = f(x), f(f(y))
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d


def prime_factors(n) -> dict[int, int]:
    """Prime factorisation as {prime: exponent}."""
    n = _int(n)
    if n == 0:
        raise CalculatorError("0 has no prime factorisation")
    n = abs(n)
    if n.bit_length() > 200:
        raise CalculatorError("Number is too large to factor quickly")
    factors: dict[int, int] = {}
    for p in (2, 3, 5):
        while n % p == 0:
            factors[p] = factors.get(p, 0) + 1
            n //= p
    p = 7
    while p * p <= n and p < 10_000:
        while n % p == 0:
            factors[p] = factors.get(p, 0) + 1
            n //= p
        p += 2
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if is_prime(m):
            factors[m] = factors.get(m, 0) + 1
            continue
        d = _pollard_rho(m)
        stack += [d, m // d]
    return dict(sorted(factors.items()))


def factor_string(n) -> str:
    n = _int(n)
    parts = [f"{p}^{e}" if e > 1 else str(p) for p, e in prime_factors(n).items()]
    return ("-" if n < 0 else "") + (" × ".join(parts) or "1")


def divisors(n) -> list[int]:
    n = abs(_int(n))
    if n == 0:
        raise CalculatorError("0 has infinitely many divisors")
    divs = [1]
    for p, e in prime_factors(n).items():
        divs = [d * p**k for d in divs for k in range(e + 1)]
    if len(divs) > 100_000:
        raise CalculatorError("Too many divisors to list")
    return sorted(divs)


def totient(n) -> int:
    """Euler's φ(n): count of 1 <= k <= n coprime to n."""
    n = _int(n)
    if n < 1:
        raise CalculatorError("n must be positive")
    result = n
    for p in prime_factors(n):
        result -= result // p
    return result


def gcd(*values) -> int:
    return math.gcd(*(_int(v) for v in values))


def lcm(*values) -> int:
    return math.lcm(*(_int(v) for v in values))


def extended_gcd(a, b) -> dict:
    """Return g, x, y with a·x + b·y = g = gcd(a, b)."""
    a, b = _int(a, "a"), _int(b, "b")
    old_r, r, old_s, s, old_t, t = a, b, 1, 0, 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return {"gcd": old_r, "x": old_s, "y": old_t}


def mod_inverse(a, m) -> int:
    a, m = _int(a, "a"), _int(m, "m")
    if m < 2:
        raise CalculatorError("Modulus must be at least 2")
    try:
        return pow(a, -1, m)
    except ValueError:
        raise CalculatorError(f"{a} has no inverse mod {m} (they share a factor)") from None


def mod_pow(base, exponent, modulus) -> int:
    base, exponent, modulus = _int(base), _int(exponent), _int(modulus)
    if modulus < 1:
        raise CalculatorError("Modulus must be positive")
    if exponent < 0:
        return pow(mod_inverse(base, modulus), -exponent, modulus)
    return pow(base, exponent, modulus)


def crt(remainders, moduli) -> dict:
    """Chinese remainder theorem: x ≡ r_i (mod m_i)."""
    if len(remainders) != len(moduli) or not remainders:
        raise CalculatorError("Give matching lists of remainders and moduli")
    x, m = 0, 1
    for r, mi in zip(remainders, moduli):
        r, mi = _int(r), _int(mi)
        g = math.gcd(m, mi)
        if (r - x) % g:
            raise CalculatorError("The congruences have no common solution")
        lcm_ = m // g * mi
        step = ((r - x) // g) * pow(m // g, -1, mi // g) if mi // g > 1 else 0
        x = (x + m * step) % lcm_
        m = lcm_
    return {"x": x, "modulus": m}


def primes_up_to(n) -> list[int]:
    n = _int(n)
    if n > MAX_SIEVE:
        raise CalculatorError(f"Limit is {MAX_SIEVE:,}")
    if n < 2:
        return []
    sieve = bytearray([1]) * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, math.isqrt(n) + 1):
        if sieve[p]:
            sieve[p * p::p] = bytearray(len(range(p * p, n + 1, p)))
    return [i for i, flag in enumerate(sieve) if flag]


def nth_prime(k) -> int:
    k = _int(k, "k")
    if k < 1:
        raise CalculatorError("k must be at least 1")
    if k > 500_000:
        raise CalculatorError("k is limited to 500,000")
    limit = 15 if k < 6 else int(k * (math.log(k) + math.log(math.log(k)))) + 10
    return primes_up_to(limit)[k - 1]


def next_prime(n) -> int:
    n = _int(n)
    candidate = max(2, n + 1)
    while not is_prime(candidate):
        candidate += 1
    return candidate


def fibonacci(n) -> int:
    """n-th Fibonacci number (F0 = 0, F1 = 1) by fast doubling."""
    n = _int(n)
    if n < 0:
        return (-1) ** (n + 1) * fibonacci(-n)
    if n > 100_000:
        raise CalculatorError("n is limited to 100,000")

    def fib(k):
        if k == 0:
            return 0, 1
        a, b = fib(k >> 1)
        c = a * (2 * b - a)
        d = a * a + b * b
        return (d, c + d) if k & 1 else (c, d)

    return fib(n)[0]


def collatz(n) -> dict:
    n = _int(n)
    if n < 1:
        raise CalculatorError("n must be positive")
    steps, peak = 0, n
    while n != 1:
        n = 3 * n + 1 if n % 2 else n // 2
        peak = max(peak, n)
        steps += 1
    return {"steps": steps, "peak": peak}


def classify(n) -> dict:
    """Prime? perfect? square? and friends."""
    n = _int(n)
    info: dict = {"prime": is_prime(n)}
    if n > 0:
        info["factorisation"] = factor_string(n)
        sigma = sum(divisors(n)) - n
        info["divisor count"] = len(divisors(n))
        info["kind"] = "perfect" if sigma == n else ("abundant" if sigma > n else "deficient")
        info["perfect square"] = math.isqrt(n) ** 2 == n
        info["totient"] = totient(n)
        info["fibonacci number"] = any(math.isqrt(5 * n * n + s) ** 2 == 5 * n * n + s for s in (4, -4))
    info["even"] = n % 2 == 0
    return info


def build_shell() -> Shell:
    shell = Shell("Number Theory Calculator", "Primes, factors, modular arithmetic and more.", "nt> ")
    shell.add("prime", is_prime, "prime n", "is n prime?", aliases=("isprime",))
    shell.add("factor", factor_string, "factor n", "prime factorisation", aliases=("factors",))
    shell.add("divisors", divisors, "divisors n", "all divisors")
    shell.add("gcd", gcd, "gcd a b [c ...]", "greatest common divisor")
    shell.add("lcm", lcm, "lcm a b [c ...]", "least common multiple")
    shell.add("egcd", extended_gcd, "egcd a b", "Bézout coefficients a·x + b·y = gcd")
    shell.add("modinv", mod_inverse, "modinv a m", "inverse of a modulo m")
    shell.add("modpow", mod_pow, "modpow base exp mod", "base^exp mod m")
    shell.add("phi", totient, "phi n", "Euler's totient", aliases=("totient",))
    shell.add("primes", primes_up_to, "primes n", "all primes up to n")
    shell.add("nthprime", nth_prime, "nthprime k", "the k-th prime")
    shell.add("nextprime", next_prime, "nextprime n", "smallest prime above n")
    shell.add("fib", fibonacci, "fib n", "n-th Fibonacci number")
    shell.add("collatz", collatz, "collatz n", "Collatz sequence length")
    shell.add("about", classify, "about n", "everything about n")

    def cmd_crt(*args):
        if len(args) % 2 or not args:
            raise CalculatorError("Usage: crt r1 m1 r2 m2 ...")
        return crt(args[0::2], args[1::2])

    shell.add("crt", cmd_crt, "crt r1 m1 r2 m2 ...", "Chinese remainder theorem")
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
