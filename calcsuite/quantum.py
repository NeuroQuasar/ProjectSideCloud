"""Quantum calculator.

Two parts:

1. A state-vector **quantum circuit simulator** (up to 12 qubits) with the
   standard gates, measurement, probabilities, Bloch vectors, expectation
   values of Pauli strings and entanglement checks.
2. **Quantum physics formulas**: photon energy, de Broglie wavelength,
   hydrogen energy levels and spectral lines, particle in a box, quantum
   harmonic oscillator, Heisenberg uncertainty, Compton scattering,
   tunnelling probability and black-body peak wavelength.

Qubit 0 is the leftmost character in basis labels: ``|01>`` means qubit 0
is 0 and qubit 1 is 1.
"""

from __future__ import annotations

import cmath
import math
import random

from ._shell import Shell
from .expression import CalculatorError, format_number

MAX_QUBITS = 12

# CODATA 2018 exact / recommended values (SI units)
PLANCK = 6.62607015e-34  # J·s
HBAR = PLANCK / (2 * math.pi)
SPEED_OF_LIGHT = 299_792_458.0  # m/s
ELECTRON_MASS = 9.1093837015e-31  # kg
PROTON_MASS = 1.67262192369e-27  # kg
NEUTRON_MASS = 1.67492749804e-27  # kg
ELECTRON_VOLT = 1.602176634e-19  # J
BOLTZMANN = 1.380649e-23  # J/K
RYDBERG = 10_973_731.568160  # 1/m
WIEN = 2.897771955e-3  # m·K
HYDROGEN_GROUND_EV = 13.605693122994  # eV

SQRT_HALF = 1 / math.sqrt(2)

# --------------------------------------------------------------------------
# Gates (2x2 matrices as ((a, b), (c, d)))
# --------------------------------------------------------------------------

GATES = {
    "i": ((1, 0), (0, 1)),
    "x": ((0, 1), (1, 0)),
    "y": ((0, -1j), (1j, 0)),
    "z": ((1, 0), (0, -1)),
    "h": ((SQRT_HALF, SQRT_HALF), (SQRT_HALF, -SQRT_HALF)),
    "s": ((1, 0), (0, 1j)),
    "sdg": ((1, 0), (0, -1j)),
    "t": ((1, 0), (0, cmath.exp(1j * math.pi / 4))),
    "tdg": ((1, 0), (0, cmath.exp(-1j * math.pi / 4))),
    "sx": ((0.5 + 0.5j, 0.5 - 0.5j), (0.5 - 0.5j, 0.5 + 0.5j)),
}


def rx(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return ((c, -1j * s), (-1j * s, c))


def ry(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return ((c, -s), (s, c))


def rz(theta):
    return ((cmath.exp(-1j * theta / 2), 0), (0, cmath.exp(1j * theta / 2)))


def phase(theta):
    return ((1, 0), (0, cmath.exp(1j * theta)))


def u3(theta, phi, lam):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return (
        (c, -cmath.exp(1j * lam) * s),
        (cmath.exp(1j * phi) * s, cmath.exp(1j * (phi + lam)) * c),
    )


ROTATIONS = {"rx": rx, "ry": ry, "rz": rz, "p": phase, "phase": phase}


def _clean_complex(z: complex, tol=1e-12) -> complex:
    real = 0.0 if abs(z.real) < tol else z.real
    imag = 0.0 if abs(z.imag) < tol else z.imag
    return complex(real, imag)


class QuantumCircuit:
    """A register of ``n`` qubits evolved gate by gate."""

    def __init__(self, n_qubits: int = 1, seed=None):
        if not isinstance(n_qubits, int) or isinstance(n_qubits, bool):
            raise CalculatorError("Number of qubits must be a whole number")
        if not 1 <= n_qubits <= MAX_QUBITS:
            raise CalculatorError(f"Use between 1 and {MAX_QUBITS} qubits")
        self.n = n_qubits
        self.state = [0j] * (2**n_qubits)
        self.state[0] = 1 + 0j
        self.rng = random.Random(seed)
        self.log: list[str] = []

    # -- helpers ----------------------------------------------------------

    def _bit(self, qubit):
        if not isinstance(qubit, int) or isinstance(qubit, bool) or not 0 <= qubit < self.n:
            raise CalculatorError(f"Qubit index must be 0..{self.n - 1}")
        return self.n - 1 - qubit  # qubit 0 is the most significant bit

    def label(self, index: int) -> str:
        return format(index, f"0{self.n}b")

    def reset(self):
        self.state = [0j] * (2**self.n)
        self.state[0] = 1 + 0j
        self.log.clear()
        return self

    def set_state(self, bits: str):
        """Prepare a computational basis state such as ``"0110"``."""
        if len(bits) != self.n or set(bits) - {"0", "1"}:
            raise CalculatorError(f"Give {self.n} binary digits")
        self.state = [0j] * (2**self.n)
        self.state[int(bits, 2)] = 1 + 0j
        self.log.append(f"init |{bits}>")
        return self

    # -- gates ------------------------------------------------------------

    def apply(self, matrix, target: int, controls=()):
        """Apply a 2x2 ``matrix`` to ``target``, conditioned on all ``controls`` being 1."""
        tbit = self._bit(target)
        cmask = 0
        for c in controls:
            if c == target:
                raise CalculatorError("A qubit cannot control itself")
            cmask |= 1 << self._bit(c)
        (a, b), (c_, d) = matrix
        step = 1 << tbit
        state = self.state
        for i in range(len(state)):
            if i & step or (i & cmask) != cmask:
                continue
            j = i | step
            x0, x1 = state[i], state[j]
            state[i] = a * x0 + b * x1
            state[j] = c_ * x0 + d * x1
        return self

    def gate(self, name: str, *qubits, params=()):
        """Apply a gate by name, e.g. ``gate("h", 0)``, ``gate("cx", 0, 1)``,
        ``gate("rx", 0, params=[pi/2])``."""
        name = name.lower()
        qubits = tuple(int(q) if isinstance(q, float) and q.is_integer() else q for q in qubits)

        def need(count):
            if len(qubits) != count:
                raise CalculatorError(f"{name} needs {count} qubit(s)")

        def need_params(count):
            if len(params) != count:
                raise CalculatorError(f"{name} needs {count} angle(s)")

        if name in GATES:
            if not qubits:
                raise CalculatorError(f"{name} needs at least one qubit")
            for q in qubits:  # single-qubit gates broadcast over the listed qubits
                self.apply(GATES[name], q)
        elif name in ROTATIONS:
            need_params(1)
            for q in qubits:
                self.apply(ROTATIONS[name](params[0]), q)
        elif name in ("u", "u3"):
            need_params(3)
            for q in qubits:
                self.apply(u3(*params), q)
        elif name in ("cx", "cnot"):
            need(2)
            self.apply(GATES["x"], qubits[1], (qubits[0],))
        elif name in ("cy", "cz", "ch", "cs", "ct"):
            need(2)
            self.apply(GATES[name[1]], qubits[1], (qubits[0],))
        elif name in ("crx", "cry", "crz", "cp", "cphase"):
            need(2)
            need_params(1)
            base = "p" if name in ("cp", "cphase") else name[1:]
            self.apply(ROTATIONS[base](params[0]), qubits[1], (qubits[0],))
        elif name == "swap":
            need(2)
            a, b = qubits
            self.apply(GATES["x"], b, (a,)).apply(GATES["x"], a, (b,)).apply(GATES["x"], b, (a,))
        elif name in ("ccx", "toffoli"):
            need(3)
            self.apply(GATES["x"], qubits[2], qubits[:2])
        elif name in ("cswap", "fredkin"):
            need(3)
            c, a, b = qubits
            self.apply(GATES["x"], b, (a,)).apply(GATES["x"], a, (c, b)).apply(GATES["x"], b, (a,))
        elif name in ("mcx", "mct"):
            if len(qubits) < 2:
                raise CalculatorError("mcx needs control qubits and a target")
            self.apply(GATES["x"], qubits[-1], qubits[:-1])
        else:
            raise CalculatorError(f"Unknown gate {name!r}")
        angle_text = f"({', '.join(format_number(p, 6) for p in params)})" if params else ""
        self.log.append(f"{name}{angle_text} {' '.join(map(str, qubits))}")
        return self

    # shortcut methods
    def h(self, *q):
        return self.gate("h", *q)

    def x(self, *q):
        return self.gate("x", *q)

    def y(self, *q):
        return self.gate("y", *q)

    def z(self, *q):
        return self.gate("z", *q)

    def cx(self, control, target):
        return self.gate("cx", control, target)

    def qft(self, qubits=None):
        """Quantum Fourier transform on the given qubits (default: all)."""
        qubits = list(range(self.n)) if qubits is None else list(qubits)
        n = len(qubits)
        for i in range(n):
            self.apply(GATES["h"], qubits[i])
            for k in range(i + 1, n):
                self.apply(phase(math.pi / 2 ** (k - i)), qubits[i], (qubits[k],))
        for i in range(n // 2):
            a, b = qubits[i], qubits[n - 1 - i]
            self.apply(GATES["x"], b, (a,)).apply(GATES["x"], a, (b,)).apply(GATES["x"], b, (a,))
        self.log.append(f"qft {' '.join(map(str, qubits))}")
        return self

    # -- measurement and analysis ----------------------------------------

    def probabilities(self, threshold=1e-12) -> dict[str, float]:
        return {
            self.label(i): _round_prob(abs(a) ** 2)
            for i, a in enumerate(self.state)
            if abs(a) ** 2 > threshold
        }

    def amplitudes(self, threshold=1e-12) -> dict[str, complex]:
        return {
            self.label(i): _clean_complex(a)
            for i, a in enumerate(self.state)
            if abs(a) > math.sqrt(threshold)
        }

    def probability_of_one(self, qubit: int) -> float:
        bit = 1 << self._bit(qubit)
        return _round_prob(sum(abs(a) ** 2 for i, a in enumerate(self.state) if i & bit))

    def measure(self, qubit: int) -> int:
        """Measure one qubit, collapsing the state. Returns 0 or 1."""
        bit = 1 << self._bit(qubit)
        p1 = self.probability_of_one(qubit)
        outcome = 1 if self.rng.random() < p1 else 0
        norm = math.sqrt(p1 if outcome else 1 - p1)
        for i in range(len(self.state)):
            if bool(i & bit) == bool(outcome):
                self.state[i] /= norm
            else:
                self.state[i] = 0j
        self.log.append(f"measure {qubit} -> {outcome}")
        return outcome

    def measure_all(self) -> str:
        """Measure every qubit, collapsing to a basis state."""
        r = self.rng.random()
        total = 0.0
        chosen = len(self.state) - 1
        for i, a in enumerate(self.state):
            total += abs(a) ** 2
            if r < total:
                chosen = i
                break
        self.state = [0j] * len(self.state)
        self.state[chosen] = 1 + 0j
        result = self.label(chosen)
        self.log.append(f"measure -> {result}")
        return result

    def sample(self, shots: int = 1024) -> dict[str, int]:
        """Simulate ``shots`` measurements without collapsing the state."""
        shots = int(shots)
        if not 1 <= shots <= 1_000_000:
            raise CalculatorError("shots must be between 1 and 1,000,000")
        weights = [abs(a) ** 2 for a in self.state]
        picks = self.rng.choices(range(len(self.state)), weights=weights, k=shots)
        counts: dict[str, int] = {}
        for i in picks:
            counts[self.label(i)] = counts.get(self.label(i), 0) + 1
        return dict(sorted(counts.items()))

    def reduced_density_matrix(self, qubit: int):
        """2x2 density matrix of one qubit (tracing out the others)."""
        bit = 1 << self._bit(qubit)
        rho00 = rho11 = 0.0
        rho01 = 0j
        for i, a in enumerate(self.state):
            if i & bit:
                rho11 += abs(a) ** 2
            else:
                rho00 += abs(a) ** 2
                rho01 += a * self.state[i | bit].conjugate()
        return ((rho00, rho01), (rho01.conjugate(), rho11))

    def bloch_vector(self, qubit: int) -> tuple[float, float, float]:
        """Bloch-sphere coordinates (x, y, z) of one qubit.

        Length 1 means a pure state; shorter means it is entangled with others.
        """
        (r00, r01), (_, r11) = self.reduced_density_matrix(qubit)
        x = 2 * r01.real
        y = -2 * r01.imag
        z = r00 - r11
        return tuple(_round_small(v) for v in (x, y, z))

    def bloch_angles(self, qubit: int) -> dict[str, float]:
        x, y, z = self.bloch_vector(qubit)
        r = math.sqrt(x * x + y * y + z * z)
        theta = math.acos(max(-1.0, min(1.0, z / r))) if r > 1e-12 else 0.0
        phi = math.atan2(y, x) % (2 * math.pi) if r > 1e-12 else 0.0
        return {"theta (rad)": _round_small(theta), "phi (rad)": _round_small(phi), "radius": _round_small(r)}

    def purity(self, qubit: int) -> float:
        """Tr(ρ²) of one qubit: 1 = not entangled, 0.5 = maximally entangled."""
        (r00, r01), (_, r11) = self.reduced_density_matrix(qubit)
        return _round_small(r00**2 + r11**2 + 2 * abs(r01) ** 2)

    def entanglement_entropy(self, qubit: int) -> float:
        """Von Neumann entropy (bits) of one qubit with the rest of the register."""
        (r00, r01), (_, r11) = self.reduced_density_matrix(qubit)
        trace, det = r00 + r11, r00 * r11 - abs(r01) ** 2
        disc = math.sqrt(max(0.0, trace * trace / 4 - det))
        entropy = 0.0
        for lam in (trace / 2 + disc, trace / 2 - disc):
            if lam > 1e-12:
                entropy -= lam * math.log2(lam)
        return _round_small(entropy)

    def expectation(self, paulis: str) -> float:
        """Expectation value of a Pauli string like ``"ZZ"`` or ``"XIY"``."""
        paulis = paulis.upper()
        if len(paulis) != self.n or set(paulis) - set("IXYZ"):
            raise CalculatorError(f"Give one of I, X, Y, Z for each of the {self.n} qubits")
        work = QuantumCircuit(self.n)
        work.state = list(self.state)
        for q, p in enumerate(paulis):
            if p != "I":
                work.apply(GATES[p.lower()], q)
        value = sum(a.conjugate() * b for a, b in zip(self.state, work.state))
        return _round_small(value.real)

    def state_string(self, digits=4) -> str:
        terms = []
        for label, amp in self.amplitudes().items():
            terms.append(f"({_format_amp(amp, digits)})|{label}>")
        return " + ".join(terms) if terms else "0"


def _round_small(value: float) -> float:
    if abs(value) < 1e-12:
        return 0.0
    rounded = round(value, 12)
    return rounded


def _round_prob(p: float) -> float:
    return round(p, 12)


def _format_amp(z: complex, digits=4) -> str:
    z = _clean_complex(z, 10 ** -(digits + 2))
    if z.imag == 0:
        return format_number(round(z.real, digits))
    if z.real == 0:
        return f"{format_number(round(z.imag, digits))}i"
    sign = "+" if z.imag >= 0 else "-"
    return f"{format_number(round(z.real, digits))}{sign}{format_number(round(abs(z.imag), digits))}i"


def bell_state(kind: str = "phi+") -> QuantumCircuit:
    """Return a 2-qubit circuit in one of the four Bell states."""
    kind = kind.lower()
    qc = QuantumCircuit(2)
    if kind not in ("phi+", "phi-", "psi+", "psi-"):
        raise CalculatorError("Bell state must be phi+, phi-, psi+ or psi-")
    if kind.startswith("psi"):
        qc.x(1)
    if kind.endswith("-"):
        qc.x(0)
    qc.h(0).cx(0, 1)
    return qc


def ghz_state(n: int = 3) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(1, n):
        qc.cx(0, q)
    return qc


# --------------------------------------------------------------------------
# Quantum physics formulas
# --------------------------------------------------------------------------


def _positive(**values):
    for name, v in values.items():
        if not isinstance(v, (int, float)) or v <= 0:
            raise CalculatorError(f"{name} must be a positive number")


def photon_energy(wavelength_nm=None, frequency_hz=None) -> dict:
    """Energy of a photon from its wavelength (nm) or frequency (Hz)."""
    if (wavelength_nm is None) == (frequency_hz is None):
        raise CalculatorError("Give exactly one of wavelength or frequency")
    if wavelength_nm is not None:
        _positive(wavelength=wavelength_nm)
        frequency_hz = SPEED_OF_LIGHT / (wavelength_nm * 1e-9)
    else:
        _positive(frequency=frequency_hz)
        wavelength_nm = SPEED_OF_LIGHT / frequency_hz * 1e9
    energy = PLANCK * frequency_hz
    return {
        "energy (J)": energy,
        "energy (eV)": energy / ELECTRON_VOLT,
        "frequency (Hz)": frequency_hz,
        "wavelength (nm)": wavelength_nm,
        "momentum (kg·m/s)": energy / SPEED_OF_LIGHT,
    }


def photon_from_energy(energy_ev: float) -> dict:
    _positive(energy=energy_ev)
    frequency = energy_ev * ELECTRON_VOLT / PLANCK
    return photon_energy(frequency_hz=frequency)


PARTICLE_MASSES = {"electron": ELECTRON_MASS, "proton": PROTON_MASS, "neutron": NEUTRON_MASS}


def _mass(particle):
    if isinstance(particle, (int, float)):
        _positive(mass=particle)
        return float(particle)
    try:
        return PARTICLE_MASSES[str(particle).lower()]
    except KeyError:
        raise CalculatorError("Particle must be electron, proton, neutron or a mass in kg") from None


def de_broglie(particle="electron", velocity_m_s=None, kinetic_energy_ev=None) -> dict:
    """de Broglie wavelength from velocity or kinetic energy (relativistic)."""
    m = _mass(particle)
    if (velocity_m_s is None) == (kinetic_energy_ev is None):
        raise CalculatorError("Give exactly one of velocity or kinetic energy")
    rest = m * SPEED_OF_LIGHT**2
    if velocity_m_s is not None:
        _positive(velocity=velocity_m_s)
        if velocity_m_s >= SPEED_OF_LIGHT:
            raise CalculatorError("Velocity must be below the speed of light")
        gamma = 1 / math.sqrt(1 - (velocity_m_s / SPEED_OF_LIGHT) ** 2)
        p = gamma * m * velocity_m_s
        ke = (gamma - 1) * rest
    else:
        _positive(kinetic_energy=kinetic_energy_ev)
        ke = kinetic_energy_ev * ELECTRON_VOLT
        p = math.sqrt(ke**2 + 2 * ke * rest) / SPEED_OF_LIGHT
        velocity_m_s = p * SPEED_OF_LIGHT**2 / (ke + rest)
    return {
        "wavelength (m)": PLANCK / p,
        "wavelength (nm)": PLANCK / p * 1e9,
        "momentum (kg·m/s)": p,
        "velocity (m/s)": velocity_m_s,
        "kinetic energy (eV)": ke / ELECTRON_VOLT,
    }


def hydrogen_level(n: int, z: int = 1) -> dict:
    """Bohr-model energy and orbit radius of level ``n`` for a hydrogen-like atom."""
    n, z = int(n), int(z)
    if n < 1 or z < 1:
        raise CalculatorError("n and Z must be positive whole numbers")
    energy = -HYDROGEN_GROUND_EV * z**2 / n**2
    bohr_radius = 5.29177210903e-11
    return {"energy (eV)": energy, "energy (J)": energy * ELECTRON_VOLT, "radius (m)": bohr_radius * n**2 / z}


SERIES_NAMES = {1: "Lyman", 2: "Balmer", 3: "Paschen", 4: "Brackett", 5: "Pfund", 6: "Humphreys"}


def hydrogen_transition(n_upper: int, n_lower: int, z: int = 1) -> dict:
    """Photon emitted when an electron drops from ``n_upper`` to ``n_lower`` (Rydberg formula)."""
    n_upper, n_lower, z = int(n_upper), int(n_lower), int(z)
    if not 1 <= n_lower < n_upper:
        raise CalculatorError("Need 1 <= n_lower < n_upper")
    inverse = RYDBERG * z**2 * (1 / n_lower**2 - 1 / n_upper**2)
    wavelength_nm = 1e9 / inverse
    result = photon_energy(wavelength_nm=wavelength_nm)
    result["series"] = SERIES_NAMES.get(n_lower, f"n={n_lower}")
    result["region"] = spectrum_region(wavelength_nm)
    return result


def spectrum_region(wavelength_nm: float) -> str:
    bands = [
        (0.01, "gamma ray"), (10, "X-ray"), (380, "ultraviolet"), (450, "visible (violet)"),
        (495, "visible (blue)"), (570, "visible (green)"), (590, "visible (yellow)"),
        (620, "visible (orange)"), (750, "visible (red)"), (1e6, "infrared"), (1e9, "microwave"),
    ]
    for limit, name in bands:
        if wavelength_nm < limit:
            return name
    return "radio"


def particle_in_box(n: int, length_nm: float, particle="electron") -> dict:
    """Energy of level ``n`` for a particle in a 1-D infinite well."""
    n = int(n)
    if n < 1:
        raise CalculatorError("n must be a positive whole number")
    _positive(length=length_nm)
    m = _mass(particle)
    length = length_nm * 1e-9
    energy = n**2 * PLANCK**2 / (8 * m * length**2)
    return {"energy (J)": energy, "energy (eV)": energy / ELECTRON_VOLT,
            "wavelength of state (nm)": 2 * length_nm / n}


def harmonic_oscillator(n: int, frequency_hz: float) -> dict:
    """Energy of level ``n`` of a quantum harmonic oscillator: (n + 1/2) h f."""
    n = int(n)
    if n < 0:
        raise CalculatorError("n must be 0 or more")
    _positive(frequency=frequency_hz)
    energy = (n + 0.5) * PLANCK * frequency_hz
    return {"energy (J)": energy, "energy (eV)": energy / ELECTRON_VOLT}


def uncertainty(delta_x_m=None, delta_p=None) -> dict:
    """Heisenberg limit Δx·Δp >= ħ/2: give one, get the minimum of the other."""
    if (delta_x_m is None) == (delta_p is None):
        raise CalculatorError("Give exactly one of Δx or Δp")
    if delta_x_m is not None:
        _positive(delta_x=delta_x_m)
        dp = HBAR / (2 * delta_x_m)
        return {"minimum Δp (kg·m/s)": dp, "electron Δv (m/s)": dp / ELECTRON_MASS}
    _positive(delta_p=delta_p)
    return {"minimum Δx (m)": HBAR / (2 * delta_p)}


def compton_shift(angle_degrees: float, initial_wavelength_nm=None) -> dict:
    """Compton scattering wavelength shift for a photon hitting an electron."""
    compton = PLANCK / (ELECTRON_MASS * SPEED_OF_LIGHT)
    shift = compton * (1 - math.cos(math.radians(angle_degrees)))
    result = {"shift (m)": shift, "shift (pm)": shift * 1e12}
    if initial_wavelength_nm is not None:
        _positive(wavelength=initial_wavelength_nm)
        result["scattered wavelength (nm)"] = initial_wavelength_nm + shift * 1e9
    return result


def tunneling(energy_ev: float, barrier_ev: float, width_nm: float, particle="electron") -> dict:
    """Transmission probability through a rectangular barrier (exact formula)."""
    _positive(energy=energy_ev, barrier=barrier_ev, width=width_nm)
    m = _mass(particle)
    e, v, a = energy_ev * ELECTRON_VOLT, barrier_ev * ELECTRON_VOLT, width_nm * 1e-9
    if math.isclose(e, v):
        k = math.sqrt(2 * m * e) / HBAR
        t = 1 / (1 + (m * a * a * v) / (2 * HBAR**2))
    elif e < v:
        kappa = math.sqrt(2 * m * (v - e)) / HBAR
        if kappa * a > 700:
            t = 16 * (e / v) * (1 - e / v) * math.exp(-2 * kappa * a)
        else:
            t = 1 / (1 + (v**2 * math.sinh(kappa * a) ** 2) / (4 * e * (v - e)))
    else:
        k = math.sqrt(2 * m * (e - v)) / HBAR
        t = 1 / (1 + (v**2 * math.sin(k * a) ** 2) / (4 * e * (e - v)))
    return {"transmission": t, "reflection": 1 - t}


def blackbody_peak(temperature_k: float) -> dict:
    """Wien's law peak wavelength and Stefan-Boltzmann radiated power per m²."""
    _positive(temperature=temperature_k)
    peak_nm = WIEN / temperature_k * 1e9
    sigma = 5.670374419e-8
    return {"peak wavelength (nm)": peak_nm, "region": spectrum_region(peak_nm),
            "power per area (W/m²)": sigma * temperature_k**4}


# --------------------------------------------------------------------------
# Interactive shell
# --------------------------------------------------------------------------

CIRCUIT_HELP = """\
Circuit commands (qubit 0 is the leftmost bit):
  qubits N               start a new N-qubit register in |00..0>
  h 0 | x 1 | y 0 | z 0 | s 0 | t 0 | sdg 0 | tdg 0 | sx 0
  rx 0 pi/2 | ry 0 1.2 | rz 1 pi | p 0 pi/4     rotation gates (qubit, angle)
  cx 0 1 | cz 0 1 | cy 0 1 | ch 0 1 | swap 0 1  two-qubit gates (control, target)
  crx 0 1 pi | cp 0 1 pi/2                       controlled rotations
  ccx 0 1 2 | cswap 0 1 2                        Toffoli / Fredkin
  qft                    quantum Fourier transform on all qubits
  init 0110              prepare a basis state
  bell phi+|phi-|psi+|psi-   ghz N
  state | probs | sample [shots] | measure [qubit] | bloch q | entropy q
  expect ZZ              expectation value of a Pauli string
  circuit                list the gates applied so far
Physics commands:
  photon <wavelength nm> | photon-ev <energy eV> | photon-hz <frequency Hz>
  debroglie <particle|mass kg> v <m/s>   or   debroglie <particle> ke <eV>
  hydrogen n [Z] | transition n_upper n_lower [Z]
  box n length_nm [particle] | oscillator n frequency_hz
  uncertainty dx <m> | uncertainty dp <kg·m/s>
  compton angle_deg [wavelength_nm] | tunnel E_eV V_eV width_nm [particle]
  blackbody temperature_K"""


def build_shell(seed=None) -> Shell:
    shell = Shell("Quantum Calculator", "Simulate qubit circuits or compute quantum physics formulas.", "quantum> ")
    state = {"qc": QuantumCircuit(2, seed=seed)}

    def qc() -> QuantumCircuit:
        return state["qc"]

    def summary():
        return f"{qc().state_string()}"

    def cmd_qubits(n):
        state["qc"] = QuantumCircuit(int(n), seed=seed)
        return f"{int(n)} qubit(s) ready: {summary()}"

    def make_gate(name, n_qubits, n_params):
        def run(*args):
            qubits = args[:n_qubits] if n_qubits else args
            params = args[n_qubits:] if n_qubits else ()
            if n_params and len(params) != n_params:
                raise CalculatorError(f"{name} needs {n_qubits} qubit(s) then {n_params} angle(s)")
            qubits = [int(q) for q in qubits]
            qc().gate(name, *qubits, params=tuple(params))
            return summary()
        return run

    for name in ("h", "x", "y", "z", "s", "t", "sdg", "tdg", "sx", "i"):
        shell.add(name, make_gate(name, 0, 0), f"{name} q [q ...]", f"{name.upper()} gate")
    for name in ("rx", "ry", "rz", "p"):
        shell.add(name, make_gate(name, 1, 1), f"{name} q angle", f"{name.upper()} rotation")
    for name in ("cx", "cnot", "cy", "cz", "ch", "cs", "ct", "swap"):
        shell.add(name, make_gate(name, 2, 0), f"{name} a b", f"{name.upper()} gate")
    for name in ("crx", "cry", "crz", "cp"):
        shell.add(name, make_gate(name, 2, 1), f"{name} c t angle", f"controlled {name[1:].upper()}")
    for name in ("ccx", "toffoli", "cswap"):
        shell.add(name, make_gate(name, 3, 0), f"{name} a b c", f"{name} gate")

    def cmd_qft():
        qc().qft()
        return summary()

    def cmd_init(bits):
        qc().set_state(str(bits) if not isinstance(bits, str) else bits)
        return summary()

    def cmd_bell(kind="phi+"):
        state["qc"] = bell_state(kind)
        return summary()

    def cmd_ghz(n=3):
        state["qc"] = ghz_state(int(n))
        return summary()

    def cmd_sample(shots=1024):
        counts = qc().sample(int(shots))
        width = max(len(str(c)) for c in counts.values())
        total = sum(counts.values())
        return "\n".join(
            f"|{k}>  {str(v).rjust(width)}  {'█' * round(40 * v / total)}" for k, v in counts.items()
        )

    def cmd_measure(qubit=None):
        if qubit is None:
            return f"Measured |{qc().measure_all()}>"
        outcome = qc().measure(int(qubit))
        return f"Qubit {int(qubit)} -> {outcome}; state now {summary()}"

    def cmd_probs():
        return {f"|{k}>": v for k, v in qc().probabilities().items()}

    def cmd_bloch(q):
        q = int(q)
        x, y, z = qc().bloch_vector(q)
        out = {"x": x, "y": y, "z": z}
        out.update(qc().bloch_angles(q))
        out["P(1)"] = qc().probability_of_one(q)
        return out

    def cmd_entropy(q):
        q = int(q)
        return {"purity": qc().purity(q), "entanglement entropy (bits)": qc().entanglement_entropy(q)}

    def cmd_circuit():
        return "\n".join(qc().log) or "(no gates yet)"

    shell.add("qubits", cmd_qubits, "qubits N", "new register of N qubits (max 12)")
    shell.add("qft", cmd_qft, "qft", "quantum Fourier transform")
    shell.add("init", lambda text: cmd_init(text.strip()), "init 0101", "prepare a basis state", raw=True)
    shell.add("bell", cmd_bell, "bell [phi+|phi-|psi+|psi-]", "Bell state")
    shell.add("ghz", cmd_ghz, "ghz N", "GHZ state on N qubits")
    shell.add("state", lambda: summary(), "state", "show the state vector")
    shell.add("probs", cmd_probs, "probs", "measurement probabilities")
    shell.add("sample", cmd_sample, "sample [shots]", "simulate repeated measurements")
    shell.add("measure", cmd_measure, "measure [q]", "measure (collapses the state)")
    shell.add("bloch", cmd_bloch, "bloch q", "Bloch-sphere vector of a qubit")
    shell.add("entropy", cmd_entropy, "entropy q", "entanglement of a qubit with the rest")
    shell.add("expect", lambda text: qc().expectation(text.strip()), "expect ZZ", "Pauli expectation value", raw=True)
    shell.add("circuit", cmd_circuit, "circuit", "list applied gates")
    shell.add("reset", lambda: (qc().reset(), summary())[1], "reset", "back to |00..0>")
    shell.add("gates", lambda: CIRCUIT_HELP, "gates", "full list of circuit and physics commands")

    def cmd_debroglie(particle, kind, value):
        if kind in ("v", "velocity"):
            return de_broglie(particle, velocity_m_s=value)
        if kind in ("ke", "energy"):
            return de_broglie(particle, kinetic_energy_ev=value)
        raise CalculatorError("Use 'v <m/s>' or 'ke <eV>'")

    def cmd_uncertainty(kind, value):
        if kind == "dx":
            return uncertainty(delta_x_m=value)
        if kind == "dp":
            return uncertainty(delta_p=value)
        raise CalculatorError("Use 'dx <m>' or 'dp <kg·m/s>'")

    shell.add("photon", lambda nm: photon_energy(wavelength_nm=nm), "photon wavelength_nm", "photon energy")
    shell.add("photon-ev", photon_from_energy, "photon-ev energy_eV", "photon from energy")
    shell.add("photon-hz", lambda hz: photon_energy(frequency_hz=hz), "photon-hz frequency", "photon from frequency")
    shell.add("debroglie", cmd_debroglie, "debroglie particle v|ke value", "matter wavelength")
    shell.add("hydrogen", hydrogen_level, "hydrogen n [Z]", "Bohr energy level")
    shell.add("transition", hydrogen_transition, "transition n_hi n_lo [Z]", "spectral line")
    shell.add("box", particle_in_box, "box n length_nm [particle]", "particle in a box")
    shell.add("oscillator", harmonic_oscillator, "oscillator n frequency_hz", "harmonic oscillator level")
    shell.add("uncertainty", cmd_uncertainty, "uncertainty dx|dp value", "Heisenberg limit")
    shell.add("compton", compton_shift, "compton angle_deg [nm]", "Compton shift")
    shell.add("tunnel", tunneling, "tunnel E_eV V_eV width_nm [particle]", "barrier tunnelling")
    shell.add("blackbody", blackbody_peak, "blackbody T_kelvin", "Wien peak and radiated power")
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
