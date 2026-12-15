"""Date and time calculator: differences between dates, adding or
subtracting days/weeks/months/years, ages, weekdays, business days and
durations."""

from __future__ import annotations

import calendar
import datetime as dt
import re

from ._shell import Shell
from .expression import CalculatorError


def parse_date(text) -> dt.date:
    """Parse ``YYYY-MM-DD`` (also ``today``, ``tomorrow``, ``yesterday``)."""
    if isinstance(text, dt.datetime):
        return text.date()
    if isinstance(text, dt.date):
        return text
    word = str(text).strip().lower()
    today = dt.date.today()
    if word == "today":
        return today
    if word == "tomorrow":
        return today + dt.timedelta(days=1)
    if word == "yesterday":
        return today - dt.timedelta(days=1)
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d.%m.%Y"):
        try:
            return dt.datetime.strptime(word, fmt).date()
        except ValueError:
            continue
    raise CalculatorError(f"Cannot read the date {text!r}; use YYYY-MM-DD")


def days_between(start, end) -> dict:
    a, b = parse_date(start), parse_date(end)
    days = (b - a).days
    years, months, rest = _ymd(min(a, b), max(a, b))
    return {
        "days": days,
        "weeks": round(days / 7, 4),
        "years, months, days": f"{years}y {months}m {rest}d",
        "business days": business_days(a, b) if days >= 0 else -business_days(b, a),
    }


def _ymd(a: dt.date, b: dt.date):
    years = b.year - a.year
    months = b.month - a.month
    days = b.day - a.day
    if days < 0:
        months -= 1
        prev_month = b.month - 1 or 12
        prev_year = b.year if b.month != 1 else b.year - 1
        days += calendar.monthrange(prev_year, prev_month)[1]
    if months < 0:
        years -= 1
        months += 12
    return years, months, days


def add_to_date(date, amount: int, unit: str = "days") -> dt.date:
    """Add (or subtract, with a negative amount) days, weeks, months or years.

    Month and year arithmetic clamps to the end of the month (Jan 31 + 1
    month = Feb 28/29)."""
    d = parse_date(date)
    unit = unit.lower().rstrip("s")
    amount = int(amount)
    try:
        if unit in ("day", "d"):
            return d + dt.timedelta(days=amount)
        if unit in ("week", "w"):
            return d + dt.timedelta(weeks=amount)
        if unit in ("month", "m"):
            total = d.year * 12 + d.month - 1 + amount
            year, month = divmod(total, 12)
            month += 1
            day = min(d.day, calendar.monthrange(year, month)[1])
            return dt.date(year, month, day)
        if unit in ("year", "y"):
            year = d.year + amount
            day = min(d.day, calendar.monthrange(year, d.month)[1])
            return dt.date(year, d.month, day)
        if unit in ("businessday", "bday", "workday"):
            return add_business_days(d, amount)
    except (ValueError, OverflowError):
        raise CalculatorError("Resulting date is out of range") from None
    raise CalculatorError("Unit must be days, weeks, months, years or businessdays")


def business_days(start, end) -> int:
    """Weekdays (Mon-Fri) from start up to but not including end."""
    a, b = parse_date(start), parse_date(end)
    if b < a:
        raise CalculatorError("End date is before start date")
    days = (b - a).days
    weeks, extra = divmod(days, 7)
    count = weeks * 5
    for i in range(extra):
        if (a.weekday() + i) % 7 < 5:
            count += 1
    return count


def add_business_days(date, amount: int) -> dt.date:
    d = parse_date(date)
    step = 1 if amount >= 0 else -1
    remaining = abs(int(amount))
    while remaining:
        d += dt.timedelta(days=step)
        if d.weekday() < 5:
            remaining -= 1
    return d


def age(birth_date, on=None) -> dict:
    born = parse_date(birth_date)
    on_date = parse_date(on) if on else dt.date.today()
    if on_date < born:
        raise CalculatorError("Birth date is in the future")
    years, months, days = _ymd(born, on_date)
    next_birthday = add_to_date(born, years + 1, "years")
    return {
        "age": f"{years} years, {months} months, {days} days",
        "total days": (on_date - born).days,
        "next birthday": next_birthday.isoformat(),
        "days until next birthday": (next_birthday - on_date).days,
        "born on a": born.strftime("%A"),
    }


def date_info(date) -> dict:
    d = parse_date(date)
    iso_year, iso_week, _ = d.isocalendar()
    start_of_year = dt.date(d.year, 1, 1)
    return {
        "weekday": d.strftime("%A"),
        "day of year": (d - start_of_year).days + 1,
        "ISO week": f"{iso_year}-W{iso_week:02d}",
        "quarter": (d.month - 1) // 3 + 1,
        "leap year": calendar.isleap(d.year),
        "days in month": calendar.monthrange(d.year, d.month)[1],
        "days left in year": (dt.date(d.year, 12, 31) - d).days,
    }


_DURATION = re.compile(r"(-?\d+(?:\.\d+)?)\s*(w|d|h|m|s)", re.IGNORECASE)
_SECONDS = {"w": 604800, "d": 86400, "h": 3600, "m": 60, "s": 1}


def parse_duration(text: str) -> float:
    """Parse ``"2h 30m"``, ``"1d 4h"``, ``"90s"`` or ``"1:30:00"`` into seconds."""
    text = text.strip()
    if re.fullmatch(r"-?\d+(:\d{1,2}){1,2}(\.\d+)?", text):
        sign = -1 if text.startswith("-") else 1
        parts = [float(p) for p in text.lstrip("-").split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        h, m, s = parts
        return sign * (h * 3600 + m * 60 + s)
    matches = _DURATION.findall(text)
    if not matches or _DURATION.sub("", text).strip(" +,"):
        raise CalculatorError("Durations look like 2h 30m, 1d 4h, 45s or 1:30:00")
    return sum(float(n) * _SECONDS[u.lower()] for n, u in matches)


def format_duration(seconds: float) -> str:
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{int(days)}d")
    if hours:
        parts.append(f"{int(hours)}h")
    if minutes:
        parts.append(f"{int(minutes)}m")
    if secs or not parts:
        parts.append(f"{secs:g}s")
    return sign + " ".join(parts)


def duration_math(expression: str) -> dict:
    """Add and subtract durations: ``"2h 30m + 45m - 10m"``."""
    tokens = re.split(r"\s+([+-])\s+", expression.strip())
    total = parse_duration(tokens[0])
    for op, part in zip(tokens[1::2], tokens[2::2]):
        total += parse_duration(part) if op == "+" else -parse_duration(part)
    return {"total": format_duration(total), "hours": round(total / 3600, 6), "minutes": round(total / 60, 4),
            "seconds": total}


def build_shell() -> Shell:
    shell = Shell("Date & Time Calculator", "Dates are YYYY-MM-DD (or today/tomorrow/yesterday).", "date> ")
    shell.add("between", days_between, "between DATE1 DATE2", "time between two dates", aliases=("diff",))
    shell.add("add", lambda d, n, unit="days": add_to_date(d, n, unit).isoformat(),
              "add DATE N [days|weeks|months|years|businessdays]", "add to a date")
    shell.add("sub", lambda d, n, unit="days": add_to_date(d, -n, unit).isoformat(),
              "sub DATE N [unit]", "subtract from a date")
    shell.add("age", age, "age BIRTHDATE [ON_DATE]", "exact age")
    shell.add("info", date_info, "info DATE", "weekday, week number, leap year...", aliases=("day",))
    shell.add("workdays", business_days, "workdays DATE1 DATE2", "business days between dates")
    shell.add("duration", duration_math, "duration 2h 30m + 45m", "add/subtract durations", raw=True,
              aliases=("time",))
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
