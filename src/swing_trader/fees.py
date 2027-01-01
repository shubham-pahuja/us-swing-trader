"""INDmoney US Stocks brokerage & regulatory fee calculator.

Matches INDmoney's published US Equities fee schedule (https://www.indmoney.com/pricing):
- Plan B (Lower Brokerage): 0.10% per trade (min $0.60, max $10.00) + 18% GST on brokerage
- Plan A (Standard):        0.25% per trade (max $25.00) + 18% GST on brokerage
- Regulatory charges:
  - IFSCA turnover fee: 0.005% of order value on both buys and sells
  - SEC fee:            0.00206% of order value on sell orders only
"""

from __future__ import annotations

GST_RATE = 0.18
IFSCA_TURNOVER_RATE = 0.00005  # 0.005%
SEC_SELL_RATE = 0.0000206  # 0.00206% (sell orders only)


def indmoney_us_fee(
    notional: float,
    side: str = "buy",
    plan: str = "plan_b",
) -> float:
    """Compute exact INDmoney US Stocks fee (brokerage + GST + IFSCA + SEC) in USD."""
    if notional <= 0.0:
        return 0.0

    norm_plan = (plan or "plan_b").strip().lower()
    if norm_plan in ("none", "zero", "free"):
        return 0.0

    if norm_plan in ("plan_b", "indmoney_plan_b", "b"):
        brokerage = min(10.0, max(0.60, notional * 0.0010))
    elif norm_plan in ("plan_a", "indmoney_plan_a", "a"):
        brokerage = min(25.0, notional * 0.0025)
    else:
        raise ValueError(f"Unknown INDmoney fee plan: {plan!r}")

    gst = brokerage * GST_RATE
    ifsca = notional * IFSCA_TURNOVER_RATE
    sec = notional * SEC_SELL_RATE if side.strip().lower() == "sell" else 0.0
    return round(brokerage + gst + ifsca + sec, 4)


def fee_plan_label(plan: str) -> str:
    """Human-readable label for reports and markdown summaries."""
    norm = (plan or "plan_b").strip().lower()
    if norm in ("plan_b", "indmoney_plan_b", "b"):
        return "INDmoney Plan B (0.10% + GST)"
    if norm in ("plan_a", "indmoney_plan_a", "a"):
        return "INDmoney Plan A (0.25% + GST)"
    return "No Brokerage"
