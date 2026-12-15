"""Health and fitness calculator: BMI, BMR, daily calories, body fat,
ideal weight, heart-rate zones, water intake and pace.

These are standard population formulas for general information only;
they are not medical advice.
"""

from __future__ import annotations

from ._shell import Shell
from .expression import CalculatorError

ACTIVITY = {
    "sedentary": 1.2,
    "light": 1.375,
    "moderate": 1.55,
    "active": 1.725,
    "athlete": 1.9,
}


def _positive(**values):
    for name, v in values.items():
        if not isinstance(v, (int, float)) or v <= 0:
            raise CalculatorError(f"{name} must be a positive number")


def _sex(sex: str) -> str:
    s = str(sex).lower()
    if s in ("m", "male", "man"):
        return "male"
    if s in ("f", "female", "woman"):
        return "female"
    raise CalculatorError("Sex must be male or female (m/f) for these formulas")


def bmi(weight_kg, height_cm) -> dict:
    _positive(weight=weight_kg, height=height_cm)
    value = weight_kg / (height_cm / 100) ** 2
    if value < 18.5:
        category = "underweight"
    elif value < 25:
        category = "healthy weight"
    elif value < 30:
        category = "overweight"
    else:
        category = "obese"
    low, high = 18.5 * (height_cm / 100) ** 2, 24.9 * (height_cm / 100) ** 2
    return {"BMI": round(value, 1), "category": category, "healthy weight range (kg)": f"{low:.1f} - {high:.1f}"}


def bmi_imperial(weight_lb, height_in) -> dict:
    return bmi(weight_lb * 0.45359237, height_in * 2.54)


def bmr(weight_kg, height_cm, age_years, sex) -> float:
    """Basal metabolic rate (kcal/day), Mifflin-St Jeor equation."""
    _positive(weight=weight_kg, height=height_cm, age=age_years)
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age_years
    return round(base + (5 if _sex(sex) == "male" else -161))


def daily_calories(weight_kg, height_cm, age_years, sex, activity="moderate") -> dict:
    """Total daily energy expenditure and targets to lose/gain weight."""
    level = str(activity).lower()
    if level not in ACTIVITY:
        raise CalculatorError(f"Activity must be one of: {', '.join(ACTIVITY)}")
    base = bmr(weight_kg, height_cm, age_years, sex)
    tdee = round(base * ACTIVITY[level])
    return {"BMR": base, "maintain": tdee, "lose ~0.5 kg/week": tdee - 500, "gain ~0.5 kg/week": tdee + 500}


def body_fat_navy(sex, height_cm, waist_cm, neck_cm, hip_cm=None) -> float:
    """Body-fat percentage with the U.S. Navy tape method."""
    import math

    _positive(height=height_cm, waist=waist_cm, neck=neck_cm)
    if _sex(sex) == "male":
        if waist_cm <= neck_cm:
            raise CalculatorError("Waist must be larger than neck")
        value = 495 / (1.0324 - 0.19077 * math.log10(waist_cm - neck_cm) + 0.15456 * math.log10(height_cm)) - 450
    else:
        if hip_cm is None:
            raise CalculatorError("Women's formula also needs hip measurement")
        if waist_cm + hip_cm <= neck_cm:
            raise CalculatorError("Waist + hip must be larger than neck")
        value = 495 / (1.29579 - 0.35004 * math.log10(waist_cm + hip_cm - neck_cm)
                       + 0.22100 * math.log10(height_cm)) - 450
    return round(value, 1)


def ideal_weight(height_cm, sex) -> dict:
    """Ideal body weight by the Devine, Robinson and Miller formulas (kg)."""
    _positive(height=height_cm)
    inches_over_5ft = max(0.0, height_cm / 2.54 - 60)
    male = _sex(sex) == "male"
    return {
        "Devine": round((50 if male else 45.5) + 2.3 * inches_over_5ft, 1),
        "Robinson": round((52 if male else 49) + (1.9 if male else 1.7) * inches_over_5ft, 1),
        "Miller": round((56.2 if male else 53.1) + (1.41 if male else 1.36) * inches_over_5ft, 1),
    }


def heart_rate_zones(age_years, resting_bpm=None) -> dict:
    """Training zones from max heart rate (220 - age), Karvonen if resting given."""
    _positive(age=age_years)
    max_hr = 220 - age_years
    zones = {"max heart rate": max_hr}
    names = [("zone 1 (very light)", 0.5, 0.6), ("zone 2 (light)", 0.6, 0.7), ("zone 3 (moderate)", 0.7, 0.8),
             ("zone 4 (hard)", 0.8, 0.9), ("zone 5 (maximum)", 0.9, 1.0)]
    for name, lo, hi in names:
        if resting_bpm:
            reserve = max_hr - resting_bpm
            zones[name] = f"{round(resting_bpm + lo * reserve)}-{round(resting_bpm + hi * reserve)} bpm"
        else:
            zones[name] = f"{round(lo * max_hr)}-{round(hi * max_hr)} bpm"
    return zones


def water_intake(weight_kg, exercise_minutes=0) -> dict:
    _positive(weight=weight_kg)
    litres = weight_kg * 0.033 + exercise_minutes / 30 * 0.35
    return {"litres per day": round(litres, 2), "cups (250 ml)": round(litres * 4, 1)}


def pace(distance_km, minutes) -> dict:
    """Running/cycling pace and speed."""
    _positive(distance=distance_km, time=minutes)
    per_km = minutes / distance_km
    per_mile = per_km * 1.609344

    def mmss(m):
        whole = int(m)
        secs = round((m - whole) * 60)
        if secs == 60:
            whole, secs = whole + 1, 0
        return f"{whole}:{secs:02d}"

    return {"pace per km": mmss(per_km), "pace per mile": mmss(per_mile),
            "speed km/h": round(distance_km / minutes * 60, 2), "speed mph": round(distance_km / minutes * 60 / 1.609344, 2)}


def build_shell() -> Shell:
    shell = Shell("Health & Fitness Calculator",
                  "Metric units (kg, cm). General information only, not medical advice.", "health> ")
    shell.add("bmi", bmi, "bmi weight_kg height_cm", "body-mass index")
    shell.add("bmi-us", bmi_imperial, "bmi-us weight_lb height_in", "BMI with pounds and inches")
    shell.add("bmr", bmr, "bmr kg cm age m|f", "basal metabolic rate")
    shell.add("calories", daily_calories, "calories kg cm age m|f [sedentary|light|moderate|active|athlete]",
              "daily calorie needs", aliases=("tdee",))
    shell.add("bodyfat", body_fat_navy, "bodyfat m|f height waist neck [hip]", "body fat % (Navy method)")
    shell.add("ideal", ideal_weight, "ideal height_cm m|f", "ideal body weight")
    shell.add("hr", heart_rate_zones, "hr age [resting_bpm]", "heart-rate training zones")
    shell.add("water", water_intake, "water weight_kg [exercise_min]", "daily water intake")
    shell.add("pace", pace, "pace distance_km minutes", "pace and speed")
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
