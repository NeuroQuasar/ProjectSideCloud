"""Graphing calculator: plot functions, parametric curves and polar curves
in the terminal or as an SVG image, plus tables, roots, intersections and
extrema."""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field

from . import calculus
from ._shell import Shell, parse_number
from .calculus import split_args
from .expression import CalculatorError, as_function, format_number

SYMBOLS = "*o+#@%&x"
SVG_COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]


@dataclass
class Series:
    """One curve: a list of polylines (lists of (x, y) points)."""

    label: str
    segments: list[list[tuple[float, float]]] = field(default_factory=list)


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def sample_function(f, xmin, xmax, samples=600, label=None, jump_limit=None) -> Series:
    """Sample y = f(x), breaking the curve at undefined points and poles."""
    label = label or (f if isinstance(f, str) else "f(x)")
    func = as_function(f)
    series = Series(f"y = {label}")
    current: list[tuple[float, float]] = []
    previous = None
    for i in range(samples + 1):
        x = xmin + (xmax - xmin) * i / samples
        y = func(x)
        if not _finite(y):
            if current:
                series.segments.append(current)
            current, previous = [], None
            continue
        if previous is not None and jump_limit is not None and abs(y - previous) > jump_limit:
            # A huge jump between neighbouring samples is a pole, not a line.
            series.segments.append(current)
            current = []
        current.append((x, y))
        previous = y
    if current:
        series.segments.append(current)
    return series


def sample_parametric(fx, fy, tmin, tmax, samples=600, label=None) -> Series:
    """Sample the curve (x(t), y(t))."""
    gx, gy = as_function(fx, ("t",)), as_function(fy, ("t",))
    series = Series(label or f"(x, y) = ({fx}, {fy})")
    current = []
    for i in range(samples + 1):
        t = tmin + (tmax - tmin) * i / samples
        x, y = gx(t), gy(t)
        if _finite(x) and _finite(y):
            current.append((x, y))
        elif current:
            series.segments.append(current)
            current = []
    if current:
        series.segments.append(current)
    return series


def sample_polar(fr, theta_min=0.0, theta_max=2 * math.pi, samples=720, label=None) -> Series:
    """Sample the polar curve r = f(theta) (use ``t`` or ``theta`` as the variable)."""
    gr = as_function(fr, ("t", "theta"))
    series = Series(label or f"r = {fr}")
    current = []
    for i in range(samples + 1):
        t = theta_min + (theta_max - theta_min) * i / samples
        r = gr(t, t)
        if _finite(r):
            current.append((r * math.cos(t), r * math.sin(t)))
        elif current:
            series.segments.append(current)
            current = []
    if current:
        series.segments.append(current)
    return series


# --------------------------------------------------------------------------
# Window / scaling
# --------------------------------------------------------------------------


def auto_range(series_list, pad=0.05, equal=False, xrange=None, aspect=1.0):
    """Choose a y-range (and x-range for curves) that shows the interesting part,
    ignoring spikes near poles.

    With ``equal=True`` the window is widened so one unit has the same length
    on both axes; ``aspect`` is the drawing's width/height ratio in units."""
    xs = [p[0] for s in series_list for seg in s.segments for p in seg]
    ys = [p[1] for s in series_list for seg in s.segments for p in seg]
    if not ys:
        raise CalculatorError("Nothing to plot: the function is undefined everywhere in this window")
    xlo, xhi = xrange if xrange else (min(xs), max(xs))
    ylo, yhi = _robust_range(ys)
    if xhi == xlo:
        xlo, xhi = xlo - 1, xhi + 1
    if yhi == ylo:
        ylo, yhi = ylo - 1, yhi + 1
    ypad = (yhi - ylo) * pad
    ylo, yhi = ylo - ypad, yhi + ypad
    if not xrange:
        xpad = (xhi - xlo) * pad
        xlo, xhi = xlo - xpad, xhi + xpad
    if equal:
        xspan, yspan = xhi - xlo, yhi - ylo
        if xspan / yspan < aspect:
            xspan = yspan * aspect
        else:
            yspan = xspan / aspect
        xc, yc = (xlo + xhi) / 2, (ylo + yhi) / 2
        xlo, xhi, ylo, yhi = xc - xspan / 2, xc + xspan / 2, yc - yspan / 2, yc + yspan / 2
    return xlo, xhi, ylo, yhi


def _robust_range(values):
    ordered = sorted(values)
    lo, hi = ordered[0], ordered[-1]
    n = len(ordered)
    q_lo, q_hi = ordered[int(n * 0.05)], ordered[min(n - 1, int(n * 0.95))]
    spread = q_hi - q_lo
    if spread > 0 and hi - lo > 20 * spread:
        lo, hi = max(lo, q_lo - 2 * spread), min(hi, q_hi + 2 * spread)
    return lo, hi


# --------------------------------------------------------------------------
# Terminal rendering
# --------------------------------------------------------------------------


class Canvas:
    """Character grid in world coordinates."""

    def __init__(self, width, height, xmin, xmax, ymin, ymax):
        if width < 10 or height < 5:
            raise CalculatorError("Plot must be at least 10x5 characters")
        if not (xmax > xmin and ymax > ymin):
            raise CalculatorError("Window must have xmin < xmax and ymin < ymax")
        self.width, self.height = width, height
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax
        self.grid = [[" "] * width for _ in range(height)]

    def col(self, x):
        return round((x - self.xmin) / (self.xmax - self.xmin) * (self.width - 1))

    def row(self, y):
        return round((self.ymax - y) / (self.ymax - self.ymin) * (self.height - 1))

    def put(self, c, r, ch):
        if 0 <= c < self.width and 0 <= r < self.height:
            self.grid[r][c] = ch

    def draw_axes(self):
        if self.ymin <= 0 <= self.ymax:
            r = self.row(0)
            for c in range(self.width):
                self.put(c, r, "-")
        if self.xmin <= 0 <= self.xmax:
            c = self.col(0)
            for r in range(self.height):
                self.put(c, r, "+" if self.grid[r][c] == "-" else "|")

    def line(self, p, q, ch):
        """Bresenham line between world points p and q (clipped)."""
        limit = 4 * (self.width + self.height)
        c0, r0 = self.col(p[0]), self.row(p[1])
        c1, r1 = self.col(q[0]), self.row(q[1])
        if max(abs(c0), abs(c1), abs(r0), abs(r1)) > 100 * limit:
            return
        dc, dr = abs(c1 - c0), -abs(r1 - r0)
        sc, sr = (1 if c0 < c1 else -1), (1 if r0 < r1 else -1)
        err = dc + dr
        for _ in range(abs(dc) + abs(dr) + 1):
            self.put(c0, r0, ch)
            if c0 == c1 and r0 == r1:
                break
            e2 = 2 * err
            if e2 >= dr:
                err += dr
                c0 += sc
            if e2 <= dc:
                err += dc
                r0 += sr

    def draw(self, series, ch):
        for seg in series.segments:
            if len(seg) == 1:
                self.put(self.col(seg[0][0]), self.row(seg[0][1]), ch)
            for p, q in zip(seg, seg[1:]):
                self.line(p, q, ch)

    def render(self, legend=()):
        label_top = format_number(self.ymax, 4)
        label_bottom = format_number(self.ymin, 4)
        margin = max(len(label_top), len(label_bottom))
        lines = []
        for r, row in enumerate(self.grid):
            if r == 0:
                label = label_top
            elif r == self.height - 1:
                label = label_bottom
            else:
                label = ""
            lines.append(f"{label.rjust(margin)} │{''.join(row)}│")
        lines.append(" " * margin + " └" + "─" * self.width + "┘")
        left, right = format_number(self.xmin, 4), format_number(self.xmax, 4)
        gap = max(1, self.width - len(left) - len(right))
        lines.append(" " * (margin + 2) + left + " " * gap + right)
        for symbol, text in legend:
            lines.append(f"  {symbol}  {text}")
        return "\n".join(lines)


def plot(functions, xmin=-10.0, xmax=10.0, ymin=None, ymax=None, width=72, height=22) -> str:
    """Plot one or more functions of x as text.

    ``functions`` may be a single expression/callable or a list of them.
    """
    if isinstance(functions, str) or callable(functions):
        functions = [functions]
    if not functions:
        raise CalculatorError("Give at least one function")
    if len(functions) > len(SYMBOLS):
        raise CalculatorError(f"At most {len(SYMBOLS)} functions per plot")
    if xmin >= xmax:
        raise CalculatorError("xmin must be less than xmax")
    samples = max(width * 8, 200)
    series = [sample_function(f, xmin, xmax, samples) for f in functions]
    return render_series(series, xrange=(xmin, xmax), ymin=ymin, ymax=ymax, width=width, height=height)


def render_series(series, xrange=None, ymin=None, ymax=None, width=72, height=22, equal=False) -> str:
    if ymin is not None and ymax is not None:
        xlo, xhi = xrange if xrange else auto_range(series)[:2]
        ylo, yhi = ymin, ymax
    else:
        # Terminal cells are roughly twice as tall as they are wide.
        aspect = (width - 1) / (2 * (height - 1))
        xlo, xhi, ylo, yhi = auto_range(series, xrange=xrange, equal=equal, aspect=aspect)
    # Break segments at jumps far outside the window so poles are not joined.
    jump = (yhi - ylo) * 1.5
    canvas = Canvas(width, height, xlo, xhi, ylo, yhi)
    canvas.draw_axes()
    legend = []
    for symbol, s in zip(SYMBOLS, series):
        canvas.draw(_split_jumps(s, jump), symbol)
        legend.append((symbol, s.label))
    return canvas.render(legend)


def _split_jumps(series, jump):
    out = Series(series.label)
    for seg in series.segments:
        current = [seg[0]]
        for p, q in zip(seg, seg[1:]):
            if abs(q[1] - p[1]) > jump:
                out.segments.append(current)
                current = []
            current.append(q)
        out.segments.append(current)
    return out


def plot_parametric(fx, fy, tmin=0.0, tmax=2 * math.pi, width=60, height=26) -> str:
    s = sample_parametric(fx, fy, tmin, tmax)
    return render_series([s], width=width, height=height, equal=True)


def plot_polar(fr, theta_min=0.0, theta_max=2 * math.pi, width=60, height=26) -> str:
    s = sample_polar(fr, theta_min, theta_max)
    return render_series([s], width=width, height=height, equal=True)


# --------------------------------------------------------------------------
# SVG export
# --------------------------------------------------------------------------


def _nice_step(span, target=8):
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * magnitude:
            return m * magnitude
    return 10 * magnitude


def to_svg(series, xrange=None, ymin=None, ymax=None, width=800, height=500, equal=False) -> str:
    """Render curves as a standalone SVG document with grid and axes."""
    if ymin is not None and ymax is not None:
        xlo, xhi = xrange if xrange else auto_range(series)[:2]
        ylo, yhi = ymin, ymax
    else:
        xlo, xhi, ylo, yhi = auto_range(series, xrange=xrange, equal=equal, aspect=(width - 100) / (height - 100))
    pad = 50

    def sx(x):
        return pad + (x - xlo) / (xhi - xlo) * (width - 2 * pad)

    def sy(y):
        return height - pad - (y - ylo) / (yhi - ylo) * (height - 2 * pad)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<clipPath id="plot"><rect x="{pad}" y="{pad}" width="{width - 2 * pad}" '
        f'height="{height - 2 * pad}"/></clipPath>',
    ]
    for lo, hi, horizontal in ((xlo, xhi, False), (ylo, yhi, True)):
        step = _nice_step(hi - lo)
        tick = math.ceil(lo / step) * step
        while tick <= hi + step * 1e-9:
            label = format_number(round(tick, 10), 6)
            if horizontal:
                y = sy(tick)
                parts.append(f'<line x1="{pad}" y1="{y:.2f}" x2="{width - pad}" y2="{y:.2f}" stroke="#e5e5e5"/>')
                parts.append(f'<text x="{pad - 6}" y="{y + 4:.2f}" text-anchor="end" fill="#555">{label}</text>')
            else:
                x = sx(tick)
                parts.append(f'<line x1="{x:.2f}" y1="{pad}" x2="{x:.2f}" y2="{height - pad}" stroke="#e5e5e5"/>')
                parts.append(f'<text x="{x:.2f}" y="{height - pad + 16}" text-anchor="middle" fill="#555">{label}</text>')
            tick += step
    if ylo <= 0 <= yhi:
        parts.append(f'<line x1="{pad}" y1="{sy(0):.2f}" x2="{width - pad}" y2="{sy(0):.2f}" stroke="#333"/>')
    if xlo <= 0 <= xhi:
        parts.append(f'<line x1="{sx(0):.2f}" y1="{pad}" x2="{sx(0):.2f}" y2="{height - pad}" stroke="#333"/>')
    jump = (yhi - ylo) * 1.5
    for i, s in enumerate(series):
        colour = SVG_COLOURS[i % len(SVG_COLOURS)]
        for seg in _split_jumps(s, jump).segments:
            if len(seg) < 2:
                continue
            points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in seg)
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2" '
                f'clip-path="url(#plot)"/>'
            )
        parts.append(
            f'<text x="{pad + 10}" y="{pad + 18 + 18 * i}" fill="{colour}">{html.escape(s.label)}</text>'
        )
    parts.append(
        f'<rect x="{pad}" y="{pad}" width="{width - 2 * pad}" height="{height - 2 * pad}" '
        f'fill="none" stroke="#999"/>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def save_svg(path, functions, xmin=-10.0, xmax=10.0, ymin=None, ymax=None) -> str:
    """Plot functions of x into an SVG file and return the path."""
    if isinstance(functions, str) or callable(functions):
        functions = [functions]
    series = [sample_function(f, xmin, xmax, 2000) for f in functions]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(to_svg(series, xrange=(xmin, xmax), ymin=ymin, ymax=ymax))
    return path


# --------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------


def table(f, start, stop, step) -> list[dict]:
    """Table of values of f(x)."""
    func = as_function(f)
    if step == 0 or (stop - start) / step < 0:
        raise CalculatorError("Step must move from start towards stop")
    count = int(math.floor((stop - start) / step + 1e-9)) + 1
    if count > 1000:
        raise CalculatorError("Table is limited to 1000 rows")
    rows = []
    for i in range(count):
        x = start + i * step
        rows.append({"x": round(x, 12), "f(x)": func(x)})
    return rows


def intersections(f, g, xmin, xmax) -> list[dict]:
    """Points where f(x) = g(x) in [xmin, xmax]."""
    fa, ga = as_function(f), as_function(g)
    roots = calculus.find_roots(lambda x: fa(x) - ga(x), xmin, xmax)
    return [{"x": x, "y": calculus._clean(fa(x), 1e-10)} for x in roots]


# --------------------------------------------------------------------------
# Interactive shell
# --------------------------------------------------------------------------


class GraphingCalculator:
    def __init__(self):
        self.window = [-10.0, 10.0, None, None]
        self.size = [72, 22]
        self.functions: list[str] = []


def build_shell() -> Shell:
    state = GraphingCalculator()
    shell = Shell(
        "Graphing Calculator",
        "Plot functions of x, e.g.  plot sin(x), x^2/10   |   window -5 5 -2 2",
        "graph> ",
    )

    def _plot_current():
        xmin, xmax, ymin, ymax = state.window
        return plot(state.functions, xmin, xmax, ymin, ymax, *state.size)

    def cmd_plot(text):
        funcs = split_args(text)
        if not funcs:
            raise CalculatorError("Usage: plot f(x)[, g(x), ...]")
        for f in funcs:
            as_function(f)  # validate early
        state.functions = funcs
        return _plot_current()

    def cmd_add(text):
        funcs = split_args(text)
        for f in funcs:
            as_function(f)
        state.functions += funcs
        return _plot_current()

    def cmd_window(*args):
        if len(args) not in (2, 4):
            raise CalculatorError("Usage: window xmin xmax [ymin ymax]   (or 'window auto')")
        if any(not isinstance(a, (int, float)) for a in args):
            raise CalculatorError("Window values must be numbers")
        state.window = [args[0], args[1], *(args[2:] or (None, None))]
        return _plot_current() if state.functions else "Window set"

    def cmd_size(width, height):
        state.size = [int(width), int(height)]
        return _plot_current() if state.functions else "Size set"

    def cmd_param(text):
        parts = split_args(text)
        if len(parts) not in (2, 4):
            raise CalculatorError("Usage: param x(t), y(t) [, tmin, tmax]")
        tmin, tmax = (parse_number(parts[2]), parse_number(parts[3])) if len(parts) == 4 else (0, 2 * math.pi)
        return plot_parametric(parts[0], parts[1], tmin, tmax)

    def cmd_polar(text):
        parts = split_args(text)
        if len(parts) not in (1, 3):
            raise CalculatorError("Usage: polar r(t) [, tmin, tmax]")
        tmin, tmax = (parse_number(parts[1]), parse_number(parts[2])) if len(parts) == 3 else (0, 2 * math.pi)
        return plot_polar(parts[0], tmin, tmax)

    def cmd_table(text):
        parts = split_args(text)
        if len(parts) != 4:
            raise CalculatorError("Usage: table f(x), start, stop, step")
        return table(parts[0], *(parse_number(p) for p in parts[1:]))

    def cmd_roots(text):
        funcs = split_args(text) or state.functions
        xmin, xmax = state.window[:2]
        out = {}
        for f in funcs:
            out[f"y = {f}"] = calculus.find_roots(f, xmin, xmax) or "none in window"
        return out

    def cmd_intersect(text):
        parts = split_args(text)
        if len(parts) != 2:
            raise CalculatorError("Usage: intersect f(x), g(x)")
        return intersections(parts[0], parts[1], *state.window[:2]) or "No intersections in window"

    def cmd_extrema(text):
        funcs = split_args(text) or state.functions
        xmin, xmax = state.window[:2]
        out = {}
        for f in funcs:
            out[f"y = {f}"] = calculus.extrema(f, xmin, xmax) or "none in window"
        return out

    def cmd_svg(text):
        parts = text.split(None, 1)
        if not parts:
            raise CalculatorError("Usage: svg file.svg [f(x), g(x), ...]")
        path = parts[0]
        if not path.lower().endswith(".svg"):
            raise CalculatorError("File name must end in .svg")
        funcs = split_args(parts[1]) if len(parts) > 1 else state.functions
        if not funcs:
            raise CalculatorError("Nothing to save: plot something first")
        xmin, xmax, ymin, ymax = state.window
        save_svg(path, funcs, xmin, xmax, ymin, ymax)
        return f"Saved {path}"

    def cmd_eval(text):
        parts = split_args(text)
        if len(parts) != 2:
            raise CalculatorError("Usage: eval f(x), x")
        return as_function(parts[0])(parse_number(parts[1]))

    shell.add("plot", cmd_plot, "plot f(x)[, g(x), ...]", "plot one or more functions", raw=True, aliases=("y=",))
    shell.add("add", cmd_add, "add g(x)", "add a function to the current plot", raw=True)
    shell.add("window", cmd_window, "window xmin xmax [ymin ymax]", "set the viewing window")
    shell.add("size", cmd_size, "size width height", "set the plot size in characters")
    shell.add("param", cmd_param, "param x(t), y(t) [, tmin, tmax]", "parametric curve", raw=True)
    shell.add("polar", cmd_polar, "polar r(t) [, tmin, tmax]", "polar curve r = f(t)", raw=True)
    shell.add("table", cmd_table, "table f(x), start, stop, step", "table of values", raw=True)
    shell.add("eval", cmd_eval, "eval f(x), x", "value of f at x", raw=True)
    shell.add("roots", cmd_roots, "roots [f(x)]", "x-intercepts in the window", raw=True, aliases=("zeros",))
    shell.add("intersect", cmd_intersect, "intersect f(x), g(x)", "where two curves meet", raw=True)
    shell.add("extrema", cmd_extrema, "extrema [f(x)]", "local minima/maxima in the window", raw=True)
    shell.add("svg", cmd_svg, "svg file.svg [f(x), ...]", "save the plot as an SVG image", raw=True)
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
