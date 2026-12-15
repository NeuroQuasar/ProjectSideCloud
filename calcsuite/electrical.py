"""Electrical calculator: Ohm's law and power, series/parallel resistors,
capacitors and inductors, voltage dividers, RC/RL time constants,
reactance, resonance, resistor colour codes and LED resistors."""

from __future__ import annotations

import math

from ._shell import Shell
from .expression import CalculatorError

COLOURS = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "grey", "white"]
MULTIPLIER = {**{c: 10**i for i, c in enumerate(COLOURS)}, "gold": 0.1, "silver": 0.01}
TOLERANCE = {"brown": 1, "red": 2, "green": 0.5, "blue": 0.25, "violet": 0.1, "grey": 0.05, "gold": 5,
             "silver": 10, "none": 20}
SI_PREFIXES = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]


def si(value: float, unit: str) -> str:
    """Format with an SI prefix, e.g. 4700 -> '4.7 kΩ'."""
    if value == 0:
        return f"0 {unit}"
    for scale, prefix in SI_PREFIXES:
        if abs(value) >= scale:
            return f"{value / scale:.4g} {prefix}{unit}"
    return f"{value:.4g} {unit}"


def ohms_law(voltage=None, current=None, resistance=None, power=None) -> dict:
    """Give any two of V (volts), I (amps), R (ohms), P (watts); get all four."""
    known = {k: v for k, v in (("V", voltage), ("I", current), ("R", resistance), ("P", power)) if v is not None}
    if len(known) != 2:
        raise CalculatorError("Give exactly two of V, I, R, P")
    V, I, R, P = voltage, current, resistance, power
    try:
        if V is not None and I is not None:
            R, P = V / I, V * I
        elif V is not None and R is not None:
            I = V / R
            P = V * I
        elif V is not None and P is not None:
            I = P / V
            R = V / I
        elif I is not None and R is not None:
            V = I * R
            P = V * I
        elif I is not None and P is not None:
            V = P / I
            R = V / I
        else:  # R and P
            if P / R < 0:
                raise CalculatorError("R and P must have the same sign")
            I = math.sqrt(P / R)
            V = I * R
    except ZeroDivisionError:
        raise CalculatorError("A zero value makes this impossible to solve") from None
    return {"voltage (V)": V, "current (A)": I, "resistance (Ω)": R, "power (W)": P}


def series(*values) -> float:
    """Resistors (or inductors) in series; capacitors in parallel."""
    if not values:
        raise CalculatorError("Give at least one value")
    return sum(values)


def parallel(*values) -> float:
    """Resistors (or inductors) in parallel; capacitors in series."""
    if not values:
        raise CalculatorError("Give at least one value")
    if any(v <= 0 for v in values):
        raise CalculatorError("Values must be positive")
    return 1 / sum(1 / v for v in values)


def voltage_divider(v_in, r1, r2) -> dict:
    if r1 + r2 <= 0:
        raise CalculatorError("Resistances must be positive")
    v_out = v_in * r2 / (r1 + r2)
    return {"Vout (V)": v_out, "current (A)": v_in / (r1 + r2), "ratio": r2 / (r1 + r2)}


def rc_time_constant(resistance, capacitance) -> dict:
    tau = resistance * capacitance
    return {"tau (s)": tau, "time to 63% (s)": tau, "time to 99% (5τ) (s)": 5 * tau,
            "cutoff frequency (Hz)": 1 / (2 * math.pi * tau) if tau else math.inf}


def rl_time_constant(resistance, inductance) -> dict:
    if resistance <= 0:
        raise CalculatorError("Resistance must be positive")
    tau = inductance / resistance
    return {"tau (s)": tau, "time to 99% (5τ) (s)": 5 * tau}


def reactance(frequency, capacitance=None, inductance=None) -> dict:
    if frequency <= 0:
        raise CalculatorError("Frequency must be positive")
    result = {}
    if capacitance:
        result["capacitive reactance (Ω)"] = 1 / (2 * math.pi * frequency * capacitance)
    if inductance:
        result["inductive reactance (Ω)"] = 2 * math.pi * frequency * inductance
    if not result:
        raise CalculatorError("Give a capacitance and/or inductance")
    return result


def resonance(inductance, capacitance) -> dict:
    if inductance <= 0 or capacitance <= 0:
        raise CalculatorError("L and C must be positive")
    f = 1 / (2 * math.pi * math.sqrt(inductance * capacitance))
    return {"resonant frequency (Hz)": f, "angular frequency (rad/s)": 2 * math.pi * f}


def resistor_colour_code(*bands) -> dict:
    """Decode a 4-band (digit, digit, multiplier, tolerance) or 5-band resistor."""
    bands = [b.lower().replace("gray", "grey").replace("purple", "violet") for b in bands]
    if len(bands) not in (3, 4, 5):
        raise CalculatorError("Give 3, 4 or 5 colour bands")
    digit_count = 3 if len(bands) == 5 else 2
    try:
        digits = [COLOURS.index(b) for b in bands[:digit_count]]
        multiplier = MULTIPLIER[bands[digit_count]]
        tolerance = TOLERANCE[bands[digit_count + 1]] if len(bands) > digit_count + 1 else 20
    except (ValueError, KeyError):
        raise CalculatorError(f"Unknown or misplaced colour; digits use: {', '.join(COLOURS)}") from None
    value = int("".join(map(str, digits))) * multiplier
    return {"resistance": si(value, "Ω"), "ohms": value, "tolerance": f"±{tolerance}%",
            "range": f"{si(value * (1 - tolerance / 100), 'Ω')} - {si(value * (1 + tolerance / 100), 'Ω')}"}


def resistor_to_colours(ohms: float) -> str:
    """4-band colour code for a resistance value (2 significant digits)."""
    if ohms <= 0:
        raise CalculatorError("Resistance must be positive")
    exponent = math.floor(math.log10(ohms)) - 1
    digits = round(ohms / 10**exponent)
    if digits == 100:
        digits, exponent = 10, exponent + 1
    if exponent < -2 or exponent > 9:
        raise CalculatorError("Value is outside the colour-code range")
    mult = {-2: "silver", -1: "gold"}.get(exponent) or COLOURS[exponent]
    return f"{COLOURS[digits // 10]} {COLOURS[digits % 10]} {mult} gold (±5%)"


def led_resistor(supply_v, led_forward_v, led_current_ma) -> dict:
    if supply_v <= led_forward_v:
        raise CalculatorError("Supply voltage must exceed the LED forward voltage")
    current = led_current_ma / 1000
    r = (supply_v - led_forward_v) / current
    return {"resistor (Ω)": r, "resistor power (W)": (supply_v - led_forward_v) * current}


def build_shell() -> Shell:
    shell = Shell("Electrical Calculator", "Values in base SI units (V, A, Ω, W, F, H, Hz); 4.7e-6 = 4.7 µF.",
                  "elec> ")

    def cmd_ohm(text):
        values = {}
        names = {"v": "voltage", "i": "current", "r": "resistance", "p": "power"}
        for part in text.replace(",", " ").split():
            key, _, val = part.partition("=")
            if key.lower() not in names or not val:
                raise CalculatorError("Give two of V=, I=, R=, P= e.g. ohm V=12 R=4")
            values[names[key.lower()]] = float(val)
        return ohms_law(**values)

    shell.add("ohm", cmd_ohm, "ohm V=12 R=4", "Ohm's law and power from any two values", raw=True)
    shell.add("series", series, "series R1 R2 ...", "resistors in series (capacitors in parallel)")
    shell.add("parallel", parallel, "parallel R1 R2 ...", "resistors in parallel (capacitors in series)")
    shell.add("divider", voltage_divider, "divider Vin R1 R2", "voltage divider output")
    shell.add("rc", rc_time_constant, "rc R C", "RC time constant and cutoff")
    shell.add("rl", rl_time_constant, "rl R L", "RL time constant")
    shell.add("reactance", lambda f, c=0, l=0: reactance(f, c or None, l or None), "reactance f C [L]",
              "capacitive / inductive reactance")
    shell.add("resonance", resonance, "resonance L C", "LC resonant frequency")
    shell.add("colour", lambda text: resistor_colour_code(*text.split()), "colour brown black red gold",
              "decode resistor bands", raw=True, aliases=("color",))
    shell.add("bands", resistor_to_colours, "bands 4700", "colour bands for a value")
    shell.add("led", led_resistor, "led Vsupply Vled mA", "LED series resistor")
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
