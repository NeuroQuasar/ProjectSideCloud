"""Unit converter: length, area, volume, mass, time, speed, acceleration,
force, energy, power, pressure, data, angle, frequency, fuel economy and
temperature."""

from __future__ import annotations

from ._shell import Shell, parse_number
from .expression import CalculatorError

# Each unit maps to its size in the category's base unit.
UNITS: dict[str, dict[str, float]] = {
    "length": {
        "m": 1, "km": 1e3, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "pm": 1e-12,
        "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344, "nmi": 1852,
        "au": 149_597_870_700, "ly": 9_460_730_472_580_800, "pc": 3.0856775814913673e16,
        "angstrom": 1e-10, "mil": 2.54e-5, "furlong": 201.168, "league": 4828.032,
    },
    "area": {
        "m2": 1, "km2": 1e6, "cm2": 1e-4, "mm2": 1e-6, "ha": 1e4, "acre": 4046.8564224,
        "in2": 0.00064516, "ft2": 0.09290304, "yd2": 0.83612736, "mi2": 2_589_988.110336,
    },
    "volume": {
        "m3": 1, "l": 1e-3, "ml": 1e-6, "cl": 1e-5, "dl": 1e-4, "cm3": 1e-6, "mm3": 1e-9, "km3": 1e9,
        "gal": 3.785411784e-3, "qt": 9.46352946e-4, "pt": 4.73176473e-4, "cup": 2.365882365e-4,
        "floz": 2.95735295625e-5, "tbsp": 1.478676478125e-5, "tsp": 4.92892159375e-6,
        "in3": 1.6387064e-5, "ft3": 0.028316846592, "yd3": 0.764554857984,
        "impgal": 4.54609e-3, "imppt": 5.6826125e-4, "barrel": 0.158987294928,
    },
    "mass": {
        "kg": 1, "g": 1e-3, "mg": 1e-6, "ug": 1e-9, "t": 1000, "lb": 0.45359237, "oz": 0.028349523125,
        "st": 6.35029318, "ton": 907.18474, "longton": 1016.0469088, "ct": 2e-4, "grain": 6.479891e-5,
        "amu": 1.66053906660e-27,
    },
    "time": {
        "s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "min": 60, "h": 3600, "day": 86400,
        "week": 604800, "month": 2_629_746, "year": 31_556_952, "decade": 315_569_520, "century": 3_155_695_200,
    },
    "speed": {
        "m/s": 1, "km/h": 1 / 3.6, "mph": 0.44704, "knot": 1852 / 3600, "ft/s": 0.3048,
        "mach": 343, "lightspeed": 299_792_458,
    },
    "acceleration": {"m/s2": 1, "g0": 9.80665, "ft/s2": 0.3048, "gal_accel": 0.01},
    "force": {"n": 1, "kn": 1e3, "dyn": 1e-5, "lbf": 4.4482216152605, "kgf": 9.80665},
    "energy": {
        "j": 1, "kj": 1e3, "mj": 1e6, "cal": 4.184, "kcal": 4184, "wh": 3600, "kwh": 3.6e6,
        "ev": 1.602176634e-19, "btu": 1055.05585262, "erg": 1e-7, "ftlb": 1.3558179483314,
        "therm": 105_480_400,
    },
    "power": {"w": 1, "kw": 1e3, "mw": 1e6, "hp": 745.69987158227, "ps": 735.49875, "btu/h": 0.29307107},
    "pressure": {
        "pa": 1, "kpa": 1e3, "mpa": 1e6, "bar": 1e5, "mbar": 100, "atm": 101_325, "psi": 6894.757293168,
        "mmhg": 133.322387415, "torr": 101_325 / 760, "inhg": 3386.389,
    },
    "data": {
        "bit": 1, "byte": 8, "kb": 8e3, "mb": 8e6, "gb": 8e9, "tb": 8e12, "pb": 8e15,
        "kib": 8 * 1024, "mib": 8 * 1024**2, "gib": 8 * 1024**3, "tib": 8 * 1024**4,
        "kbit": 1e3, "mbit": 1e6, "gbit": 1e9,
    },
    "angle": {
        "rad": 1, "deg": 3.141592653589793 / 180, "grad": 3.141592653589793 / 200,
        "arcmin": 3.141592653589793 / 10800, "arcsec": 3.141592653589793 / 648000,
        "turn": 2 * 3.141592653589793,
    },
    "frequency": {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "rpm": 1 / 60},
}

TEMPERATURE = ("c", "f", "k", "r")

ALIASES = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m", "kilometer": "km", "kilometers": "km",
    "centimeter": "cm", "centimeters": "cm", "millimeter": "mm", "millimeters": "mm",
    "micrometer": "um", "µm": "um", "nanometer": "nm", "inch": "in", "inches": "in", '"': "in",
    "foot": "ft", "feet": "ft", "'": "ft", "yard": "yd", "yards": "yd", "mile": "mi", "miles": "mi",
    "lightyear": "ly", "light-year": "ly", "parsec": "pc",
    "sqm": "m2", "m²": "m2", "km²": "km2", "sqft": "ft2", "ft²": "ft2", "sqmi": "mi2", "hectare": "ha",
    "acres": "acre", "liter": "l", "liters": "l", "litre": "l", "litres": "l", "milliliter": "ml",
    "gallon": "gal", "gallons": "gal", "quart": "qt", "pint": "pt", "cups": "cup", "fl oz": "floz",
    "tablespoon": "tbsp", "teaspoon": "tsp", "m³": "m3", "cc": "cm3",
    "kilogram": "kg", "kilograms": "kg", "gram": "g", "grams": "g", "milligram": "mg", "tonne": "t",
    "pound": "lb", "pounds": "lb", "lbs": "lb", "ounce": "oz", "ounces": "oz", "stone": "st", "carat": "ct",
    "sec": "s", "second": "s", "seconds": "s", "minute": "min", "minutes": "min", "hr": "h", "hour": "h",
    "hours": "h", "days": "day", "d": "day", "weeks": "week", "months": "month", "years": "year", "yr": "year",
    "kph": "km/h", "kmh": "km/h", "knots": "knot", "kt": "knot", "fps": "ft/s", "mps": "m/s",
    "newton": "n", "newtons": "n", "joule": "j", "joules": "j", "calorie": "cal", "calories": "cal",
    "kilocalorie": "kcal", "watt": "w", "watts": "w", "kilowatt": "kw", "horsepower": "hp",
    "pascal": "pa", "atmosphere": "atm", "bytes": "byte", "bits": "bit", "b": "byte",
    "degree": "deg", "degrees": "deg", "°": "deg", "radian": "rad", "radians": "rad", "gradian": "grad",
    "hertz": "hz", "celsius": "c", "°c": "c", "fahrenheit": "f", "°f": "f", "kelvin": "k", "rankine": "r",
    "g-force": "g0", "gee": "g0",
}


def _canonical(unit: str) -> str:
    u = unit.strip().lower()
    u = ALIASES.get(u, u)
    return u


def category_of(unit: str) -> str:
    u = _canonical(unit)
    if u in TEMPERATURE:
        return "temperature"
    for name, table in UNITS.items():
        if u in table:
            return name
    raise CalculatorError(f"Unknown unit {unit!r}. Type 'units' to see the list.")


def _to_kelvin(value, unit):
    return {"c": value + 273.15, "f": (value - 32) * 5 / 9 + 273.15, "k": value, "r": value * 5 / 9}[unit]


def _from_kelvin(value, unit):
    return {"c": value - 273.15, "f": (value - 273.15) * 9 / 5 + 32, "k": value, "r": value * 9 / 5}[unit]


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert ``value`` between two units of the same kind."""
    src, dst = _canonical(from_unit), _canonical(to_unit)
    cat_src, cat_dst = category_of(src), category_of(dst)
    if cat_src != cat_dst:
        raise CalculatorError(f"Cannot convert {cat_src} ({from_unit}) to {cat_dst} ({to_unit})")
    if cat_src == "temperature":
        kelvin = _to_kelvin(value, src)
        if kelvin < -1e-9:
            raise CalculatorError("That is below absolute zero")
        result = _from_kelvin(kelvin, dst)
    else:
        table = UNITS[cat_src]
        result = value * table[src] / table[dst]
    return _tidy(result)


def _tidy(x: float) -> float:
    if x == 0:
        return 0.0
    rounded = float(f"{x:.12g}")
    return rounded


def convert_all(value: float, from_unit: str) -> dict:
    """Convert to every unit in the same category."""
    src = _canonical(from_unit)
    cat = category_of(src)
    targets = TEMPERATURE if cat == "temperature" else UNITS[cat]
    return {u: convert(value, src, u) for u in targets if u != src}


def fuel_economy(value: float, from_unit: str, to_unit: str) -> float:
    """Convert between mpg (US), mpg (imperial), km/l and l/100km."""
    to_kml = {"mpg": 1.609344 / 3.785411784, "mpgimp": 1.609344 / 4.54609, "km/l": 1.0}
    f, t = from_unit.lower(), to_unit.lower()
    if value <= 0:
        raise CalculatorError("Fuel economy must be positive")
    kml = 100 / value if f == "l/100km" else value * to_kml[f] if f in to_kml else None
    if kml is None or (t not in to_kml and t != "l/100km"):
        raise CalculatorError("Use mpg, mpgimp, km/l or l/100km")
    return _tidy(100 / kml if t == "l/100km" else kml / to_kml[t])


def list_units() -> str:
    lines = [f"{name:13} {' '.join(table)}" for name, table in UNITS.items()]
    lines.append(f"{'temperature':13} c f k r")
    lines.append(f"{'fuel':13} mpg mpgimp km/l l/100km   (use: fuel 30 mpg l/100km)")
    return "\n".join(lines)


def build_shell() -> Shell:
    shell = Shell(
        "Unit Converter",
        "Type conversions like  5 km to mi  |  100 f to c  |  3 cups in ml  |  1 gib all",
        "units> ",
    )

    def default(line):
        text = line.replace("->", " to ")
        separator = " to " if " to " in text else (" in " if " in " in text else None)
        if separator:
            left, right = text.rsplit(separator, 1)
            value_text, _, unit = left.strip().partition(" ")
            if not unit:
                raise CalculatorError("Write the value and unit separately, e.g. 5 km to mi")
            return convert(parse_number(value_text), unit, right.strip())
        parts = text.split()
        if len(parts) == 3 and parts[2].lower() == "all":
            return convert_all(parse_number(parts[0]), parts[1])
        if len(parts) == 2:
            return convert_all(parse_number(parts[0]), parts[1])
        raise CalculatorError("Try: 5 km to mi")

    shell.default = default
    shell.add("units", list_units, "units", "list every unit")

    def cmd_fuel(text):
        parts = text.split()
        if len(parts) != 3:
            raise CalculatorError("Usage: fuel VALUE FROM TO")
        return fuel_economy(parse_number(parts[0]), parts[1], parts[2])

    shell.add("fuel", cmd_fuel, "fuel 30 mpg l/100km", "fuel economy", raw=True)
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
