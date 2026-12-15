# calcsuite

A suite of calculators for the terminal and for Python: scientific,
algebraic (symbolic), graphing, calculus, equation solving, matrices, statistics, a quantum
circuit simulator, programmer, number theory, financial, unit conversion,
dates, health, geometry, electrical and RPN. It also includes a Caesar and
Vigenère cipher tool.

It uses only the Python standard library (3.10+). You type expressions in
plain calculator syntax (`2x^2 + 3x`, `5!`, `sin(30)` in degree mode), and
they are evaluated safely, so input never runs as Python code.

## Quick start

```bash
python3 -m calcsuite              # interactive menu of every calculator
python3 -m calcsuite graphing     # open one calculator directly
python3 -m calcsuite list         # list them all
```

To get a `calcsuite` command, install it with `pip install .`.

One-shot commands:

```bash
python3 -m calcsuite calc "2^10 + sqrt(16)"
python3 -m calcsuite calc --deg "sin(30) + cos(60)"
python3 -m calcsuite calc --exact "1/3 + 1/6"
python3 -m calcsuite calc --complex "e^(i pi)"
python3 -m calcsuite plot "sin(x)" "x/3" --xmin -6 --xmax 6 --svg plot.svg
python3 -m calcsuite convert 5 km mi
python3 -m calcsuite cipher crack "Wkh txlfn eurzq ira"
python3 -m calcsuite algebra "factor x^4 - 1"     # any calculator can run one command
python3 -m calcsuite algebra "solve a x^2 + b x + c = 0 for x"
```

## Calculators

| Calculator | What it does | Example input |
|---|---|---|
| **Scientific** | Trig/inverse/hyperbolic functions, logs, factorials, nCr/nPr, GCD/LCM, variables, `ans`, memory, history. Degree and radian modes, complex mode and exact-fraction mode | `x = 4` then `3x^2 + 2x`, `deg`, `sin(30)`, `complex on`, `sqrt(-9)` |
| **Algebraic** | Symbolic maths with letters. Simplifies, expands and factors (`x^4 + 4` gives `(x^2 - 2x + 2)(x^2 + 2x + 2)`), cancels fractions, and keeps radicals and complex numbers exact. Solves equations exactly, including ones with letters (`a x + b = c` for x). Also derivatives, integrals (exact definite integrals too), substitution, polynomial division, GCD/LCM, partial fractions and completing the square | `(x^2 - 1)/(x - 1)`, `factor x^3 - x`, `x^2 + 2x + 5 = 0`, `diff x^2 sin(x)`, `integrate 1/(1 + x^2), x, 0, 1` |
| **Graphing** | Plots functions of x (several at once) and parametric and polar curves in the terminal, or exports them as SVG. Also tables of values, roots, intersections and extrema | `plot sin(x), x/5`, `window -5 5 -2 2`, `polar cos(3t)`, `svg out.svg` |
| **Calculus** | Derivatives (orders 1–4), definite integrals including infinite limits, limits, Newton's method, Σ and Π (including infinite series), Taylor polynomials, arc length, area between curves | `int e^(-x^2), -inf, inf`, `limit sin(x)/x, 0`, `sum 1/n^2, 1, inf` |
| **Equation solver** | Linear, quadratic (with vertex) and cubic equations, any polynomial with complex roots, any equation f(x) = g(x), and systems of linear equations | `quad 1 -3 2`, `poly x^3 - 6x^2 + 11x - 6`, `eq cos(x) = x`, `system 2x + y = 5; x - y = 1` |
| **Matrix** | Exact fraction arithmetic: +, −, ×, powers, determinant, inverse, RREF, rank, trace, eigenvalues, solving A·x = b, and dot/cross products of vectors | `A = 1 2; 3 4`, `inv A`, `eig A`, `solve A \| 5 6` |
| **Statistics** | Full summary (mean, median, mode, quartiles, standard deviation, skewness, outliers), linear and polynomial regression, normal, binomial and Poisson distributions, confidence intervals | `2 4 4 4 5 5 7 9`, `regress 1 2 3 \| 2 4 6`, `normal 1.96` |
| **Quantum** | State-vector simulator for up to 12 qubits. Gates: H X Y Z S T, rotations, CNOT/CZ/SWAP, Toffoli/Fredkin, QFT. Shows probabilities, measurement and sampling, Bloch vectors, entanglement entropy and Pauli expectation values. Also quantum-physics formulas: photon energy, de Broglie wavelength, hydrogen lines, particle in a box, tunnelling, Heisenberg uncertainty, Compton shift, black-body radiation | `h 0`, `cx 0 1`, `sample 1000`, `bloch 0`, `transition 3 2` |
| **Programmer** | Converts between bases 2–36. Bitwise operators (`& \| ^ ~ << >>` or `and or xor not`), two's complement, word sizes from 8 to 128 bits, ASCII codes | `0xff & 0b1010 << 2`, `conv ff 16 2`, `twos -5` |
| **Number theory** | Primality test (Miller–Rabin), factorisation (Pollard rho), divisors, totient, modular inverse and power, Chinese remainder theorem, Fibonacci numbers, nth prime | `factor 360`, `modinv 3 11`, `crt 2 3 3 5 2 7` |
| **Financial** | Loan and mortgage payments, amortisation schedules, payoff time, compound and continuous interest with deposits, savings goals, NPV/IRR, ROI, CAGR, inflation, break-even. Also tip, discount, tax, markup and percent change | `loan 250000 6.5 30`, `irr -1000 300 400 500`, `tip 80 20 4` |
| **Unit converter** | Length, area, volume, mass, time, speed, acceleration, force, energy, power, pressure, data, angle, frequency, temperature and fuel economy | `5 km to mi`, `100 f to c`, `1 gib all`, `fuel 30 mpg l/100km` |
| **Date & time** | Time between dates, adding days/weeks/months/years or business days, exact ages, weekday and ISO week, duration arithmetic | `between 2024-01-01 2025-01-01`, `add 2024-01-31 1 months`, `duration 2h 30m + 45m` |
| **Health & fitness** | BMI, BMR, daily calories, body fat (U.S. Navy method), ideal weight, heart-rate zones, water intake, pace. General information only | `bmi 70 175`, `calories 70 175 30 m moderate` |
| **Geometry** | Areas and perimeters, volumes and surface areas, a triangle solver for every case (SSS, SAS, ASA, AAS, and SSA with both solutions), coordinate geometry | `triangle a=3 b=4 C=90`, `cone 3 4`, `line 0 0 2 2` |
| **Electrical** | Ohm's law and power from any two values, series and parallel circuits, voltage dividers, RC/RL time constants, reactance, LC resonance, resistor colour codes, LED resistors | `ohm V=12 R=4`, `colour yellow violet red gold`, `bands 4700` |
| **RPN** | Stack-based reverse Polish notation | `3 4 + 2 *` |
| **Cipher** | Caesar encrypt/decrypt, automatic cracking by English letter frequency, brute force, ROT13, Vigenère | `crack Dwwdfn dw gdzq` |

Type `help` inside any calculator to see all its commands.

Notes on the algebraic calculator:

- Letter case matters: `E` is a variable, while `e` is Euler's number and
  `i` is the imaginary unit.
- Multi-letter names are single variables, so write `a x` or `a*x` for a
  product. `ax` is one variable called `ax`.
- When simplifying roots, variables are assumed to be positive, so
  `sqrt(x^2)` gives `x`. Antiderivatives write `ln(x)` where `ln|x|` is
  meant for negative x.

## Using it from Python

```python
from calcsuite import evaluate, Evaluator
from calcsuite import algebra, calculus, graphing, quantum, matrix

evaluate("2x^2 + 1", x=3)                     # 19
Evaluator(angle_mode="deg").evaluate("sin(30)")  # 0.5
calculus.integral("e^(-x^2)", float("-inf"), float("inf"))  # 1.7724538509...
print(graphing.plot(["sin(x)", "cos(x)"], -6.3, 6.3))
qc = quantum.QuantumCircuit(2).h(0).cx(0, 1)
qc.probabilities()                            # {'00': 0.5, '11': 0.5}
matrix.inverse([[1, 2], [3, 4]])              # exact Fractions
algebra.factor("x^2 - 4y^2")                  # '(x - 2y)(x + 2y)'
algebra.solve("x^2 = 2")                      # [-sqrt(2), sqrt(2)] as exact expressions
algebra.derivative("x^2 sin(x)")              # x^2·cos(x) + 2x·sin(x)
```

## About the cipher tool

`calcsuite/cipher.py` (previously `cipher.py` at the top level) implements
a **Caesar cipher**. Each letter is shifted a fixed number of places along
the alphabet, so with key 3, `A → D` and `Hello → Khoor`. Decrypting shifts
the letters back. Changes in this version:

- **Fixed:** passing a key to `encrypt()`/`decrypt()` used to overwrite the
  cipher's stored key for all later calls. The key now applies to that call
  only.
- **Fixed:** `Caesar(True)` was accepted as key 1. Booleans are now rejected.
- **Fixed:** running the file only printed a hard-coded demo. It now has a
  real command line and an interactive mode.
- **Added:** `crack()` finds the key automatically, `brute_force()` lists all
  26 possible decryptions, and ROT13 and Vigenère are included.

## Tests

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest
```
