"""Financial calculator: interest, loans and mortgages, amortisation,
savings, NPV/IRR, ROI, CAGR, inflation, break-even, and everyday
percentages (tip, discount, tax, markup, percent change)."""

from __future__ import annotations

import math

from ._shell import Shell, format_table
from .expression import CalculatorError


def _rate(percent):
    if percent <= -100:
        raise CalculatorError("Rate must be greater than -100%")
    return percent / 100


def _positive(name, value, allow_zero=False):
    if value < 0 or (value == 0 and not allow_zero):
        raise CalculatorError(f"{name} must be {'zero or more' if allow_zero else 'positive'}")


def _money(x):
    return round(x + 0.0, 2)


def simple_interest(principal, rate_percent, years) -> dict:
    interest = principal * _rate(rate_percent) * years
    return {"interest": _money(interest), "total": _money(principal + interest)}


def compound_interest(principal, rate_percent, years, times_per_year=12, contribution=0.0) -> dict:
    """Future value with compounding and optional regular contributions
    (made at the end of each compounding period)."""
    _positive("Compounding frequency", times_per_year)
    _positive("Years", years, allow_zero=True)
    r = _rate(rate_percent) / times_per_year
    n = years * times_per_year
    growth = (1 + r) ** n
    fv_principal = principal * growth
    fv_contrib = contribution * ((growth - 1) / r if r else n)
    total = fv_principal + fv_contrib
    paid_in = principal + contribution * n
    return {
        "future value": _money(total),
        "total contributed": _money(paid_in),
        "interest earned": _money(total - paid_in),
        "effective annual rate %": round(((1 + r) ** times_per_year - 1) * 100, 6),
    }


def continuous_interest(principal, rate_percent, years) -> float:
    return _money(principal * math.exp(_rate(rate_percent) * years))


def loan_payment(principal, annual_rate_percent, years, payments_per_year=12) -> dict:
    """Fixed payment for an amortising loan or mortgage."""
    _positive("Loan amount", principal)
    _positive("Term", years)
    n = round(years * payments_per_year)
    r = _rate(annual_rate_percent) / payments_per_year
    payment = principal / n if r == 0 else principal * r / (1 - (1 + r) ** -n)
    return {
        "payment": _money(payment),
        "number of payments": n,
        "total paid": _money(payment * n),
        "total interest": _money(payment * n - principal),
    }


def amortization(principal, annual_rate_percent, years, payments_per_year=12) -> list[dict]:
    """Payment-by-payment schedule (summarised per year for long loans)."""
    info = loan_payment(principal, annual_rate_percent, years, payments_per_year)
    r = _rate(annual_rate_percent) / payments_per_year
    payment = principal * r / (1 - (1 + r) ** -info["number of payments"]) if r else principal / info[
        "number of payments"]
    balance = principal
    rows = []
    year_interest = year_principal = 0.0
    for k in range(1, info["number of payments"] + 1):
        interest = balance * r
        principal_part = min(payment - interest, balance)
        balance -= principal_part
        year_interest += interest
        year_principal += principal_part
        if info["number of payments"] <= 36:
            rows.append({"#": k, "interest": _money(interest), "principal": _money(principal_part),
                         "balance": _money(max(balance, 0))})
        elif k % payments_per_year == 0 or k == info["number of payments"]:
            rows.append({"year": math.ceil(k / payments_per_year), "interest": _money(year_interest),
                         "principal": _money(year_principal), "balance": _money(max(balance, 0))})
            year_interest = year_principal = 0.0
    return rows


def payoff_time(balance, annual_rate_percent, payment, payments_per_year=12) -> dict:
    """How long a debt takes to pay off with a fixed payment."""
    r = _rate(annual_rate_percent) / payments_per_year
    if r and payment <= balance * r:
        raise CalculatorError("Payment does not cover the interest: the debt never shrinks")
    n = balance / payment if r == 0 else -math.log(1 - balance * r / payment) / math.log(1 + r)
    n_whole = math.ceil(n - 1e-9)
    return {"payments": n_whole, "years": round(n / payments_per_year, 2),
            "total interest": _money(payment * n - balance)}


def savings_goal(target, annual_rate_percent, years, current=0.0, payments_per_year=12) -> float:
    """Regular deposit needed to reach ``target``."""
    r = _rate(annual_rate_percent) / payments_per_year
    n = years * payments_per_year
    growth = (1 + r) ** n
    remaining = target - current * growth
    if remaining <= 0:
        return 0.0
    return _money(remaining / ((growth - 1) / r if r else n))


def present_value(future, rate_percent, years) -> float:
    return _money(future / (1 + _rate(rate_percent)) ** years)


def npv(rate_percent, cash_flows) -> float:
    """Net present value; the first cash flow happens now (t = 0)."""
    r = _rate(rate_percent)
    return _money(sum(cf / (1 + r) ** t for t, cf in enumerate(cash_flows)))


def irr(cash_flows) -> float:
    """Internal rate of return in percent."""
    flows = list(cash_flows)
    if not (any(cf < 0 for cf in flows) and any(cf > 0 for cf in flows)):
        raise CalculatorError("Cash flows need both a negative and a positive value")

    def f(rate):
        return sum(cf / (1 + rate) ** t for t, cf in enumerate(flows))

    lo, hi = -0.9999, 1.0
    while f(lo) * f(hi) > 0 and hi < 1e6:
        hi *= 2
    if f(lo) * f(hi) > 0:
        raise CalculatorError("Could not find an IRR for these cash flows")
    for _ in range(300):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return round(mid * 100, 6)


def roi(gain, cost) -> float:
    _positive("Cost", cost)
    return round((gain - cost) / cost * 100, 6)


def cagr(start_value, end_value, years) -> float:
    _positive("Start value", start_value)
    _positive("Years", years)
    return round(((end_value / start_value) ** (1 / years) - 1) * 100, 6)


def inflation_adjust(amount, inflation_percent, years) -> dict:
    factor = (1 + _rate(inflation_percent)) ** years
    return {"future cost of the same goods": _money(amount * factor),
            "today's value of that amount in the future": _money(amount / factor)}


def rule_of_72(rate_percent) -> dict:
    _positive("Rate", rate_percent)
    return {"rule of 72 (years)": round(72 / rate_percent, 2),
            "exact (years)": round(math.log(2) / math.log(1 + rate_percent / 100), 2)}


def break_even(fixed_costs, price_per_unit, variable_cost_per_unit) -> dict:
    margin = price_per_unit - variable_cost_per_unit
    if margin <= 0:
        raise CalculatorError("Price must exceed the variable cost per unit")
    units = fixed_costs / margin
    return {"units": math.ceil(units - 1e-9), "revenue": _money(math.ceil(units - 1e-9) * price_per_unit),
            "contribution margin per unit": _money(margin)}


# --------------------------------------------------------------------------
# Everyday percentages
# --------------------------------------------------------------------------


def percent_of(percent, value) -> float:
    return percent / 100 * value


def what_percent(part, whole) -> float:
    if whole == 0:
        raise CalculatorError("Whole cannot be zero")
    return part / whole * 100


def percent_change(old, new) -> float:
    if old == 0:
        raise CalculatorError("Old value cannot be zero")
    return (new - old) / abs(old) * 100


def tip(bill, tip_percent=18, people=1) -> dict:
    _positive("People", people)
    tip_amount = bill * tip_percent / 100
    total = bill + tip_amount
    return {"tip": _money(tip_amount), "total": _money(total), "per person": _money(total / people)}


def discount(price, discount_percent, tax_percent=0) -> dict:
    sale = price * (1 - discount_percent / 100)
    return {"you save": _money(price - sale), "sale price": _money(sale),
            "with tax": _money(sale * (1 + tax_percent / 100))}


def sales_tax(price, tax_percent) -> dict:
    tax = price * tax_percent / 100
    return {"tax": _money(tax), "total": _money(price + tax), "price before tax if total": _money(
        price / (1 + tax_percent / 100))}


def markup(cost, markup_percent) -> dict:
    price = cost * (1 + markup_percent / 100)
    return {"price": _money(price), "profit": _money(price - cost), "margin %": round((price - cost) / price * 100, 4)}


def build_shell() -> Shell:
    shell = Shell("Financial Calculator", "Money, interest, loans and percentages. Rates are in percent.", "fin> ")
    shell.add("loan", loan_payment, "loan amount rate% years [payments/yr]", "loan or mortgage payment",
              aliases=("mortgage",))
    shell.add("amort", lambda *a: format_table(amortization(*a)), "amort amount rate% years [payments/yr]",
              "amortisation schedule")
    shell.add("payoff", payoff_time, "payoff balance rate% payment [payments/yr]", "time to pay off a debt")
    shell.add("compound", compound_interest, "compound principal rate% years [n/yr] [deposit]",
              "compound interest with deposits")
    shell.add("simple", simple_interest, "simple principal rate% years", "simple interest")
    shell.add("continuous", continuous_interest, "continuous principal rate% years", "continuous compounding")
    shell.add("goal", savings_goal, "goal target rate% years [current]", "monthly saving needed for a goal")
    shell.add("pv", present_value, "pv future rate% years", "present value")
    shell.add("npv", lambda rate, *flows: npv(rate, flows), "npv rate% cf0 cf1 ...", "net present value")
    shell.add("irr", lambda *flows: irr(flows), "irr cf0 cf1 ...", "internal rate of return (%)")
    shell.add("roi", roi, "roi final_value cost", "return on investment (%)")
    shell.add("cagr", cagr, "cagr start end years", "compound annual growth rate (%)")
    shell.add("inflation", inflation_adjust, "inflation amount rate% years", "inflation adjustment")
    shell.add("double", rule_of_72, "double rate%", "years for money to double")
    shell.add("breakeven", break_even, "breakeven fixed price unit_cost", "break-even point")
    shell.add("pct", percent_of, "pct percent value", "percent of a value")
    shell.add("whatpct", what_percent, "whatpct part whole", "part as a percent of whole")
    shell.add("change", percent_change, "change old new", "percent change")
    shell.add("tip", tip, "tip bill [percent] [people]", "tip and bill split")
    shell.add("discount", discount, "discount price percent [tax%]", "sale price")
    shell.add("tax", sales_tax, "tax price percent", "sales tax")
    shell.add("markup", markup, "markup cost percent", "price from markup")
    return shell


def main():
    build_shell().run()


if __name__ == "__main__":
    main()
