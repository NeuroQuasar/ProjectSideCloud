"""Geometry calculator: areas, perimeters, volumes and surface areas of
common shapes, a full triangle solver, and coordinate geometry."""

from __future__ import annotations

import math

from ._shell import Shell, parse_numbers
from .expression import CalculatorError


def _pos(*values):
    if any(not isinstance(v, (int, float)) or v <= 0 for v in values):
        raise CalculatorError("Lengths must be positive numbers")


# --------------------------------------------------------------------------
# 2-D shapes
# --------------------------------------------------------------------------


def circle(radius) -> dict:
    _pos(radius)
    return {"area": math.pi * radius**2, "circumference": 2 * math.pi * radius, "diameter": 2 * radius}


def rectangle(width, height) -> dict:
    _pos(width, height)
    return {"area": width * height, "perimeter": 2 * (width + height), "diagonal": math.hypot(width, height)}


def square(side) -> dict:
    return rectangle(side, side)


def triangle_area(a, b, c) -> float:
    """Heron's formula."""
    _pos(a, b, c)
    s = (a + b + c) / 2
    product = s * (s - a) * (s - b) * (s - c)
    if product <= 0:
        raise CalculatorError("These sides do not form a triangle")
    return math.sqrt(product)


def trapezoid(a, b, height) -> dict:
    _pos(a, b, height)
    return {"area": (a + b) / 2 * height}


def ellipse(a, b) -> dict:
    _pos(a, b)
    h = ((a - b) / (a + b)) ** 2
    perimeter = math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))  # Ramanujan
    return {"area": math.pi * a * b, "perimeter (approx.)": perimeter}


def regular_polygon(sides, side_length) -> dict:
    n = int(sides)
    if n < 3:
        raise CalculatorError("A polygon needs at least 3 sides")
    _pos(side_length)
    apothem = side_length / (2 * math.tan(math.pi / n))
    return {
        "area": n * side_length * apothem / 2,
        "perimeter": n * side_length,
        "apothem": apothem,
        "circumradius": side_length / (2 * math.sin(math.pi / n)),
        "interior angle (deg)": (n - 2) * 180 / n,
    }


def sector(radius, angle_degrees) -> dict:
    _pos(radius, angle_degrees)
    theta = math.radians(angle_degrees)
    return {"area": radius**2 * theta / 2, "arc length": radius * theta,
            "chord": 2 * radius * math.sin(theta / 2)}


def polygon_area(points) -> float:
    """Shoelace formula for a simple polygon given as [(x, y), ...]."""
    if len(points) < 3:
        raise CalculatorError("Need at least 3 points")
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


# --------------------------------------------------------------------------
# 3-D solids
# --------------------------------------------------------------------------


def sphere(radius) -> dict:
    _pos(radius)
    return {"volume": 4 / 3 * math.pi * radius**3, "surface area": 4 * math.pi * radius**2}


def cylinder(radius, height) -> dict:
    _pos(radius, height)
    return {"volume": math.pi * radius**2 * height,
            "surface area": 2 * math.pi * radius * (radius + height),
            "lateral area": 2 * math.pi * radius * height}


def cone(radius, height) -> dict:
    _pos(radius, height)
    slant = math.hypot(radius, height)
    return {"volume": math.pi * radius**2 * height / 3,
            "surface area": math.pi * radius * (radius + slant), "slant height": slant}


def cuboid(length, width, height) -> dict:
    _pos(length, width, height)
    return {"volume": length * width * height,
            "surface area": 2 * (length * width + width * height + length * height),
            "space diagonal": math.sqrt(length**2 + width**2 + height**2)}


def cube(side) -> dict:
    return cuboid(side, side, side)


def pyramid(base_length, base_width, height) -> dict:
    _pos(base_length, base_width, height)
    sl = math.hypot(base_width / 2, height)
    sw = math.hypot(base_length / 2, height)
    return {"volume": base_length * base_width * height / 3,
            "surface area": base_length * base_width + base_length * sl + base_width * sw}


def torus(major_radius, minor_radius) -> dict:
    _pos(major_radius, minor_radius)
    return {"volume": 2 * math.pi**2 * major_radius * minor_radius**2,
            "surface area": 4 * math.pi**2 * major_radius * minor_radius}


# --------------------------------------------------------------------------
# Triangle solver
# --------------------------------------------------------------------------


def solve_triangle(a=None, b=None, c=None, A=None, B=None, C=None) -> list[dict]:
    """Solve a triangle from any three values (at least one side).

    Sides are a, b, c; angles A, B, C are in degrees and opposite the side
    with the same letter.  Returns a list because SSA can give two triangles.
    """
    sides = {"a": a, "b": b, "c": c}
    angles = {"A": A, "B": B, "C": C}
    known_sides = {k: v for k, v in sides.items() if v is not None}
    known_angles = {k: v for k, v in angles.items() if v is not None}
    if len(known_sides) + len(known_angles) != 3:
        raise CalculatorError("Give exactly three values")
    if not known_sides:
        raise CalculatorError("At least one side is needed (three angles only fix the shape)")
    _pos(*known_sides.values())
    if any(v <= 0 or v >= 180 for v in known_angles.values()):
        raise CalculatorError("Angles must be between 0 and 180 degrees")
    if sum(known_angles.values()) >= 180:
        raise CalculatorError("Angles add up to 180 degrees or more")

    rad = math.radians
    deg = math.degrees
    pairs = [("a", "A"), ("b", "B"), ("c", "C")]

    def finish(s, g):
        # Fill missing angle from the other two
        missing = [k for k in g if g[k] is None]
        if len(missing) == 1:
            g[missing[0]] = 180 - sum(v for v in g.values() if v is not None)
        # Fill sides with the law of sines
        ref = next((side, ang) for side, ang in pairs if s[side] is not None and g[ang] is not None)
        ratio = s[ref[0]] / math.sin(rad(g[ref[1]]))
        for side, ang in pairs:
            if s[side] is None:
                s[side] = ratio * math.sin(rad(g[ang]))
        if min(g.values()) <= 1e-12:
            raise CalculatorError("These values do not form a triangle")
        area = 0.5 * s["a"] * s["b"] * math.sin(rad(g["C"]))
        result = {**{k: round(v, 10) for k, v in s.items()}, **{k: round(v, 10) for k, v in g.items()}}
        result["area"] = round(area, 10)
        result["perimeter"] = round(s["a"] + s["b"] + s["c"], 10)
        return result

    if len(known_sides) == 3:  # SSS
        a_, b_, c_ = a, b, c
        if a_ + b_ <= c_ or a_ + c_ <= b_ or b_ + c_ <= a_:
            raise CalculatorError("These sides do not form a triangle")
        g = {
            "A": deg(math.acos((b_**2 + c_**2 - a_**2) / (2 * b_ * c_))),
            "B": deg(math.acos((a_**2 + c_**2 - b_**2) / (2 * a_ * c_))),
        }
        g["C"] = 180 - g["A"] - g["B"]
        return [finish(dict(sides), g)]

    if len(known_sides) == 2:
        (s1, v1), (s2, v2) = known_sides.items()
        missing_side = next(k for k in sides if k not in known_sides)
        included = missing_side.upper()
        if included in known_angles:  # SAS: law of cosines
            third = math.sqrt(v1**2 + v2**2 - 2 * v1 * v2 * math.cos(rad(known_angles[included])))
            return solve_triangle(**{s1: v1, s2: v2, missing_side: third})
        # SSA: ambiguous case
        angle_name, angle = next(iter(known_angles.items()))
        opposite = angle_name.lower()
        other = s2 if opposite == s1 else s1
        ratio = sides[other] * math.sin(rad(angle)) / sides[opposite]
        if ratio > 1 + 1e-12:
            raise CalculatorError("No triangle has these measurements")
        ratio = min(1.0, ratio)
        candidates = [deg(math.asin(ratio))]
        if ratio < 1 and 180 - candidates[0] + angle < 180:
            candidates.append(180 - candidates[0])
        results = []
        for cand in candidates:
            if cand + angle >= 180:
                continue
            g = {"A": None, "B": None, "C": None, angle_name: angle, other.upper(): cand}
            results.append(finish(dict(sides), g))
        if not results:
            raise CalculatorError("No triangle has these measurements")
        return results

    # One side, two angles (ASA / AAS)
    g = dict(angles)
    return [finish(dict(sides), g)]


# --------------------------------------------------------------------------
# Coordinate geometry
# --------------------------------------------------------------------------


def line_through(x1, y1, x2, y2) -> dict:
    """Distance, midpoint, slope and equation of the line through two points."""
    info = {"distance": math.hypot(x2 - x1, y2 - y1), "midpoint": [(x1 + x2) / 2, (y1 + y2) / 2]}
    if x1 == x2 and y1 == y2:
        raise CalculatorError("The points are the same")
    if x1 == x2:
        info["slope"] = "undefined (vertical)"
        info["equation"] = f"x = {x1:g}"
    else:
        m = (y2 - y1) / (x2 - x1)
        b = y1 - m * x1
        info["slope"] = m
        info["angle (deg)"] = math.degrees(math.atan(m))
        info["equation"] = f"y = {m:.6g}x + {b:.6g}".replace("+ -", "- ")
    return info


def point_line_distance(px, py, a, b, c) -> float:
    """Distance from (px, py) to the line a·x + b·y + c = 0."""
    if a == 0 and b == 0:
        raise CalculatorError("a and b cannot both be zero")
    return abs(a * px + b * py + c) / math.hypot(a, b)


def build_shell() -> Shell:
    shell = Shell("Geometry Calculator", "Shapes, solids, triangles and coordinates.", "geo> ")
    for name, func, usage in [
        ("circle", circle, "circle r"), ("rect", rectangle, "rect w h"), ("square", square, "square s"),
        ("tri", triangle_area, "tri a b c"), ("trapezoid", trapezoid, "trapezoid a b h"),
        ("ellipse", ellipse, "ellipse a b"), ("polygon", regular_polygon, "polygon n side"),
        ("sector", sector, "sector r angle_deg"), ("sphere", sphere, "sphere r"),
        ("cylinder", cylinder, "cylinder r h"), ("cone", cone, "cone r h"), ("box", cuboid, "box l w h"),
        ("cube", cube, "cube s"), ("pyramid", pyramid, "pyramid l w h"), ("torus", torus, "torus R r"),
        ("line", line_through, "line x1 y1 x2 y2"),
        ("pointline", point_line_distance, "pointline px py a b c"),
    ]:
        shell.add(name, func, usage, (func.__doc__ or name).strip().split("\n")[0])

    def cmd_solve(text):
        values = {}
        for part in text.replace(",", " ").split():
            if "=" not in part:
                raise CalculatorError("Give values like a=3 b=4 C=90")
            key, _, val = part.partition("=")
            if key not in ("a", "b", "c", "A", "B", "C"):
                raise CalculatorError("Names are a, b, c (sides) and A, B, C (angles in degrees)")
            values[key] = float(val)
        return solve_triangle(**values)

    def cmd_shoelace(text):
        nums = parse_numbers(text)
        if len(nums) % 2:
            raise CalculatorError("Give x y pairs")
        return polygon_area(list(zip(nums[0::2], nums[1::2])))

    shell.add("triangle", cmd_solve, "triangle a=3 b=4 C=90", "solve any triangle (SSS, SAS, ASA, AAS, SSA)",
              raw=True)
    shell.add("area", cmd_shoelace, "area x1 y1 x2 y2 x3 y3 ...", "area of a polygon from its corners", raw=True)
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
