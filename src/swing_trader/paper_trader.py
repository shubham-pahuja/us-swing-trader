"""Automated $1,000 Paper Trading Portfolio Engine for US Swing Trading Agent.

Persists state in `state/`:
  - `state/paper_portfolio.json`    : cash, open positions, SPY benchmark anchor, stats
  - `state/paper_trades.jsonl`      : append-only closed / partial-exit trade blotter
  - `state/paper_equity_curve.jsonl`: daily equity vs $1,000 SPY Buy & Hold

Execution rules:
  - Fractional shares supported (realistic for INDmoney US stocks on a $1,000 account)
  - 5 bps one-way slippage on entries and exits
  - Base 2.0% equity risk per trade scaled by Macro Regime sizing multiplier
  - Max 5 concurrent open positions (up to 3 Uptrend + up to 2 Mixed), max 25% notional per slot
  - Partial profit-taking: sell 50% at T1 (+2R) and move protective stop to breakeven
  - Trailing stop ratchets upward daily (Supertrend / 10-day Donchian / 2.5x ATR)
  - Skips picks flagged with 7-day Earnings blackout or >=4% pre-market blow-off gap
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from swing_trader.fees import fee_plan_label, indmoney_us_fee
from swing_trader.indicators import atr, donchian_channel, supertrend
from swing_trader.scanner import fetch_live_history

DEFAULT_STATE_DIR = Path("state")
DEFAULT_PICKS_JSON = Path("reports/agent_picks.json")
SLIPPAGE_BPS = 5.0
DEFAULT_FEE_PLAN = "plan_b"


@dataclass
class PaperPosition:
    symbol: str
    category: str
    strategy: str
    entry_date: str
    entry_price: float
    shares: float
    initial_shares: float
    initial_stop: float
    current_stop: float
    target_2r: float
    partial_taken: bool = False
    highest_close: float = 0.0
    last_price: float = 0.0
    last_eval_date: str = ""
    bars_held: int = 0
    entry_fee: float = 0.0


@dataclass
class PaperPortfolio:
    started_at: str = ""
    initial_capital: float = 1000.0
    cash: float = 1000.0
    realized_pnl: float = 0.0
    spy_start_price: float = 0.0
    spy_last_price: float = 0.0
    peak_equity: float = 1000.0
    max_drawdown_pct: float = 0.0
    last_updated: str = ""
    fee_plan: str = DEFAULT_FEE_PLAN
    total_fees_paid: float = 0.0
    positions: List[PaperPosition] = field(default_factory=list)

    def invested_value(self) -> float:
        return sum(p.shares * (p.last_price or p.entry_price) for p in self.positions)

    def total_equity(self) -> float:
        return self.cash + self.invested_value()

    def unrealized_pnl(self) -> float:
        return sum((p.last_price - p.entry_price) * p.shares for p in self.positions)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["positions"] = [asdict(p) for p in self.positions]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PaperPortfolio":
        positions = [PaperPosition(**p) for p in data.get("positions", [])]
        return cls(
            started_at=data.get("started_at", ""),
            initial_capital=float(data.get("initial_capital", 1000.0)),
            cash=float(data.get("cash", 1000.0)),
            realized_pnl=float(data.get("realized_pnl", 0.0)),
            spy_start_price=float(data.get("spy_start_price", 0.0)),
            spy_last_price=float(data.get("spy_last_price", 0.0)),
            peak_equity=float(data.get("peak_equity", 1000.0)),
            max_drawdown_pct=float(data.get("max_drawdown_pct", 0.0)),
            last_updated=data.get("last_updated", ""),
            fee_plan=str(data.get("fee_plan", DEFAULT_FEE_PLAN)),
            total_fees_paid=float(data.get("total_fees_paid", 0.0)),
            positions=positions,
        )


def load_portfolio(
    state_dir: Path = DEFAULT_STATE_DIR,
    initial_capital: float = 1000.0,
) -> PaperPortfolio:
    path = state_dir / "paper_portfolio.json"
    if not path.exists():
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return PaperPortfolio(
            started_at=now,
            initial_capital=initial_capital,
            cash=initial_capital,
            peak_equity=initial_capital,
        )
    return PaperPortfolio.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_portfolio(portfolio: PaperPortfolio, state_dir: Path = DEFAULT_STATE_DIR) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    portfolio.last_updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    path = state_dir / "paper_portfolio.json"
    path.write_text(json.dumps(portfolio.to_dict(), indent=2), encoding="utf-8")
    return path


def load_trade_blotter(state_dir: Path = DEFAULT_STATE_DIR) -> List[Dict[str, Any]]:
    path = state_dir / "paper_trades.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def append_trades(trades: List[Dict[str, Any]], state_dir: Path = DEFAULT_STATE_DIR) -> None:
    if not trades:
        return
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "paper_trades.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        for t in trades:
            fh.write(json.dumps(t) + "\n")


def append_equity_point(point: Dict[str, Any], state_dir: Path = DEFAULT_STATE_DIR) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "paper_equity_curve.jsonl"
    existing: List[Dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    existing.append(json.loads(line))
                except Exception:
                    continue
    # Deduplicate same calendar date (overwrite latest mark of day)
    existing = [r for r in existing if r.get("date") != point.get("date")]
    existing.append(point)
    path.write_text(
        "\n".join(json.dumps(r) for r in existing[-500:]) + "\n", encoding="utf-8"
    )


def update_open_positions(
    portfolio: PaperPortfolio,
    history: Dict[str, pd.DataFrame],
    downtrend_symbols: Optional[set[str]] = None,
    slippage_bps: float = SLIPPAGE_BPS,
) -> List[Dict[str, Any]]:
    """Mark open positions to latest OHLCV, process stops, T1 (+2R) partial exits, and trails."""
    slip = slippage_bps / 10_000.0
    dt_set = downtrend_symbols or set()
    closed_events: List[Dict[str, Any]] = []
    remaining: List[PaperPosition] = []

    for pos in portfolio.positions:
        df = history.get(pos.symbol)
        if df is None or df.empty:
            remaining.append(pos)
            continue

        # Compute trailing indicators on full history
        atr_s = atr(df, 14)
        st_df = supertrend(df, 10, 3.0)
        dc10 = donchian_channel(df, 10)

        # Only process bars strictly after last_eval_date (or entry_date)
        anchor = pd.Timestamp(pos.last_eval_date or pos.entry_date)
        new_bars = df[df.index > anchor]

        closed = False
        for bar_dt, row in new_bars.iterrows():
            pos.bars_held += 1
            o_px = float(row["Open"])
            h_px = float(row["High"])
            l_px = float(row["Low"])
            c_px = float(row["Close"])
            pos.last_price = round(c_px, 2)
            pos.last_eval_date = bar_dt.strftime("%Y-%m-%d")

            # 1. Conservative priority: check protective stop first
            if o_px <= pos.current_stop or l_px <= pos.current_stop:
                raw_exit = o_px if o_px <= pos.current_stop else pos.current_stop
                exit_px = raw_exit * (1.0 - slip)
                gross_proceeds = pos.shares * exit_px
                exit_fee = indmoney_us_fee(gross_proceeds, side="sell", plan=portfolio.fee_plan)
                proceeds = gross_proceeds - exit_fee
                pnl = (exit_px - pos.entry_price) * pos.shares - exit_fee - pos.entry_fee
                portfolio.cash = round(portfolio.cash + proceeds, 4)
                portfolio.realized_pnl = round(portfolio.realized_pnl + pnl, 4)
                portfolio.total_fees_paid = round(portfolio.total_fees_paid + exit_fee, 4)
                reason = "stop_loss_gap" if o_px <= pos.current_stop else (
                    "breakeven_stop" if pos.partial_taken and pos.current_stop >= pos.entry_price * 0.999 else "stop_loss"
                )
                closed_events.append(
                    {
                        "date": bar_dt.strftime("%Y-%m-%d"),
                        "symbol": pos.symbol,
                        "strategy": pos.strategy,
                        "action": "CLOSE",
                        "reason": reason,
                        "shares": round(pos.shares, 4),
                        "entry_price": round(pos.entry_price, 2),
                        "exit_price": round(exit_px, 2),
                        "fee": round(exit_fee + pos.entry_fee, 2),
                        "pnl": round(pnl, 2),
                        "return_pct": round((exit_px / pos.entry_price - 1.0) * 100.0, 2),
                    }
                )
                closed = True
                break

            # 2. Check T1 (+2R) partial profit target: sell 50% & move stop to breakeven
            if not pos.partial_taken and pos.target_2r > 0 and h_px >= pos.target_2r:
                raw_t1 = max(o_px, pos.target_2r) if o_px >= pos.target_2r else pos.target_2r
                exit_px = raw_t1 * (1.0 - slip)
                sell_shares = pos.shares * 0.5
                gross_proceeds = sell_shares * exit_px
                exit_fee = indmoney_us_fee(gross_proceeds, side="sell", plan=portfolio.fee_plan)
                alloc_entry_fee = round(pos.entry_fee * 0.5, 4)
                proceeds = gross_proceeds - exit_fee
                pnl = (exit_px - pos.entry_price) * sell_shares - exit_fee - alloc_entry_fee
                portfolio.cash = round(portfolio.cash + proceeds, 4)
                portfolio.realized_pnl = round(portfolio.realized_pnl + pnl, 4)
                portfolio.total_fees_paid = round(portfolio.total_fees_paid + exit_fee, 4)
                pos.entry_fee = round(pos.entry_fee - alloc_entry_fee, 4)
                pos.shares -= sell_shares
                pos.partial_taken = True
                pos.current_stop = max(pos.current_stop, pos.entry_price)  # Breakeven lock!
                closed_events.append(
                    {
                        "date": bar_dt.strftime("%Y-%m-%d"),
                        "symbol": pos.symbol,
                        "strategy": pos.strategy,
                        "action": "PARTIAL_50_T1",
                        "reason": "target_2r_scale_out",
                        "shares": round(sell_shares, 4),
                        "entry_price": round(pos.entry_price, 2),
                        "exit_price": round(exit_px, 2),
                        "fee": round(exit_fee + alloc_entry_fee, 2),
                        "pnl": round(pnl, 2),
                        "return_pct": round((exit_px / pos.entry_price - 1.0) * 100.0, 2),
                    }
                )

            # 3. Ratchet trailing stop upward at bar close
            pos.highest_close = max(pos.highest_close or pos.entry_price, c_px)
            atr_val = float(atr_s.loc[bar_dt]) if pd.notna(atr_s.loc[bar_dt]) else np.nan
            if np.isfinite(atr_val):
                pos.current_stop = max(pos.current_stop, pos.highest_close - 2.5 * atr_val)
            if int(st_df.loc[bar_dt, "st_direction"]) == 1 and pd.notna(st_df.loc[bar_dt, "supertrend"]):
                st_l = float(st_df.loc[bar_dt, "supertrend"])
                if st_l < c_px:
                    pos.current_stop = max(pos.current_stop, st_l)
            if pd.notna(dc10.loc[bar_dt, "dc_lower"]):
                dc_l = float(dc10.loc[bar_dt, "dc_lower"])
                if dc_l < c_px:
                    pos.current_stop = max(pos.current_stop, dc_l)

            # 4. Mean Reversion 10-day time stop
            if pos.strategy == "Mean Reversion" and pos.bars_held >= 10:
                exit_px = c_px * (1.0 - slip)
                gross_proceeds = pos.shares * exit_px
                exit_fee = indmoney_us_fee(gross_proceeds, side="sell", plan=portfolio.fee_plan)
                proceeds = gross_proceeds - exit_fee
                pnl = (exit_px - pos.entry_price) * pos.shares - exit_fee - pos.entry_fee
                portfolio.cash = round(portfolio.cash + proceeds, 4)
                portfolio.realized_pnl = round(portfolio.realized_pnl + pnl, 4)
                portfolio.total_fees_paid = round(portfolio.total_fees_paid + exit_fee, 4)
                closed_events.append(
                    {
                        "date": bar_dt.strftime("%Y-%m-%d"),
                        "symbol": pos.symbol,
                        "strategy": pos.strategy,
                        "action": "CLOSE",
                        "reason": "mean_rev_time_exit",
                        "shares": round(pos.shares, 4),
                        "entry_price": round(pos.entry_price, 2),
                        "exit_price": round(exit_px, 2),
                        "fee": round(exit_fee + pos.entry_fee, 2),
                        "pnl": round(pnl, 2),
                        "return_pct": round((exit_px / pos.entry_price - 1.0) * 100.0, 2),
                    }
                )
                closed = True
                break

        if not closed:
            # Refresh last price even if entered today
            last_c = float(df["Close"].iloc[-1])
            pos.last_price = round(last_c, 2)
            pos.current_stop = round(pos.current_stop, 2)
            # Exit immediately if stock collapsed into Downtrend regime
            if pos.symbol in dt_set and pos.bars_held >= 1:
                exit_px = last_c * (1.0 - slip)
                gross_proceeds = pos.shares * exit_px
                exit_fee = indmoney_us_fee(gross_proceeds, side="sell", plan=portfolio.fee_plan)
                proceeds = gross_proceeds - exit_fee
                pnl = (exit_px - pos.entry_price) * pos.shares - exit_fee - pos.entry_fee
                portfolio.cash = round(portfolio.cash + proceeds, 4)
                portfolio.realized_pnl = round(portfolio.realized_pnl + pnl, 4)
                portfolio.total_fees_paid = round(portfolio.total_fees_paid + exit_fee, 4)
                closed_events.append(
                    {
                        "date": df.index[-1].strftime("%Y-%m-%d"),
                        "symbol": pos.symbol,
                        "strategy": pos.strategy,
                        "action": "CLOSE",
                        "reason": "downtrend_regime_exit",
                        "shares": round(pos.shares, 4),
                        "entry_price": round(pos.entry_price, 2),
                        "exit_price": round(exit_px, 2),
                        "fee": round(exit_fee + pos.entry_fee, 2),
                        "pnl": round(pnl, 2),
                        "return_pct": round((exit_px / pos.entry_price - 1.0) * 100.0, 2),
                    }
                )
            else:
                remaining.append(pos)

    portfolio.positions = remaining
    return closed_events


def deploy_new_positions(
    portfolio: PaperPortfolio,
    picks_payload: Dict[str, Any],
    base_risk_pct: float = 0.02,
    max_open_positions: int = 5,
    max_uptrend_slots: int = 3,
    max_mixed_slots: int = 2,
    max_position_pct: float = 0.25,
    slippage_bps: float = SLIPPAGE_BPS,
) -> List[PaperPosition]:
    """Deploy available paper cash into top Uptrend & Mixed setups obeying all guards."""
    slip = slippage_bps / 10_000.0
    macro = picks_payload.get("macro_brief") or {}
    sizing_mult = float(macro.get("sizing_multiplier", 1.0))
    effective_risk_pct = base_risk_pct * sizing_mult

    # Scale max concurrent notional cap gently in CAUTIOUS / RISK-OFF regimes
    max_deployed_ratio = 0.95 if sizing_mult >= 0.95 else (0.75 if sizing_mult >= 0.60 else 0.45)

    open_syms = {p.symbol for p in portfolio.positions}
    cur_up = sum(1 for p in portfolio.positions if p.category == "Uptrend")
    cur_mix = sum(1 for p in portfolio.positions if p.category == "Mixed")

    def _eligible(cand: Dict[str, Any], cat: str) -> bool:
        sym = str(cand.get("symbol", "")).upper()
        if not sym or sym in open_syms:
            return False
        sig = str(cand.get("signal_status", ""))
        if "EARNINGS" in sig or "NO CHASE" in sig or "ALERT" in sig:
            return False
        days_e = cand.get("days_to_earnings")
        if days_e is not None and 0 <= int(days_e) <= 7:
            return False
        # Avoid catching Weekly-bearish knives in Mixed bucket
        if cat == "Mixed" and str(cand.get("weekly_trend", "")) == "BEAR":
            return False
        # Require sensible close vs stop
        close = float(cand.get("close", 0.0))
        stop = float(cand.get("stop_or_invalidation", 0.0))
        if close <= 0 or stop <= 0 or stop >= close:
            return False
        return True

    # Interleave candidates: up to 3 Uptrend + up to 2 Mixed
    up_cands = [c for c in picks_payload.get("Uptrend", []) if _eligible(c, "Uptrend")]
    mix_cands = [c for c in picks_payload.get("Mixed", []) if _eligible(c, "Mixed")]

    queue: List[tuple[str, Dict[str, Any]]] = []
    need_up = max(0, max_uptrend_slots - cur_up)
    need_mix = max(0, max_mixed_slots - cur_mix)
    for c in up_cands[:need_up]:
        queue.append(("Uptrend", c))
    for c in mix_cands[:need_mix]:
        queue.append(("Mixed", c))

    opened: List[PaperPosition] = []
    total_eq = portfolio.total_equity()

    for cat, cand in queue:
        if len(portfolio.positions) >= max_open_positions:
            break
        deployed_ratio = portfolio.invested_value() / total_eq if total_eq > 0 else 1.0
        if deployed_ratio >= max_deployed_ratio:
            break

        sym = str(cand["symbol"]).upper()
        close_px = float(cand["close"])
        entry_px = round(close_px * (1.0 + slip), 4)
        stop_px = float(cand["stop_or_invalidation"])
        if stop_px >= entry_px:
            continue

        # Target T1 (+2R from actual entry_px)
        risk_per_share = max(entry_px - stop_px, entry_px * 0.02)
        target_2r = round(entry_px + 2.0 * risk_per_share, 2)

        # Position size: min(risk-based size, 25% cap, remaining deployment budget, available cash)
        risk_dollars = total_eq * effective_risk_pct
        notional_by_risk = (risk_dollars / risk_per_share) * entry_px
        budget_left = max(0.0, total_eq * max_deployed_ratio - portfolio.invested_value())
        notional = min(
            notional_by_risk,
            total_eq * max_position_pct,
            budget_left,
            portfolio.cash * 0.995,
        )
        if notional < 25.0:  # Minimum $25 ticket
            continue

        shares = round(notional / entry_px, 6)
        cost = shares * entry_px
        entry_fee = indmoney_us_fee(cost, side="buy", plan=portfolio.fee_plan)
        if cost + entry_fee > portfolio.cash:
            adj_notional = max(0.0, portfolio.cash - entry_fee)
            if adj_notional < 25.0:
                continue
            shares = round(adj_notional / entry_px, 6)
            cost = shares * entry_px
            entry_fee = indmoney_us_fee(cost, side="buy", plan=portfolio.fee_plan)
        portfolio.cash = round(portfolio.cash - cost - entry_fee, 4)
        portfolio.total_fees_paid = round(portfolio.total_fees_paid + entry_fee, 4)

        sig_date = str(cand.get("last_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        pos = PaperPosition(
            symbol=sym,
            category=cat,
            strategy=str(cand.get("best_strategy", "Swing")),
            entry_date=sig_date,
            entry_price=round(entry_px, 2),
            shares=shares,
            initial_shares=shares,
            initial_stop=round(stop_px, 2),
            current_stop=round(stop_px, 2),
            target_2r=target_2r,
            partial_taken=False,
            highest_close=round(close_px, 2),
            last_price=round(close_px, 2),
            last_eval_date=sig_date,
            bars_held=0,
            entry_fee=round(entry_fee, 4),
        )
        portfolio.positions.append(pos)
        open_syms.add(sym)
        opened.append(pos)

    return opened


def format_paper_markdown(
    portfolio: PaperPortfolio,
    blotter: List[Dict[str, Any]],
) -> str:
    """Format the live $1,000 Paper Trading Portfolio section for GitHub Issue #1."""
    eq = portfolio.total_equity()
    ret_pct = (eq / portfolio.initial_capital - 1.0) * 100.0 if portfolio.initial_capital > 0 else 0.0
    spy_ret = (
        (portfolio.spy_last_price / portfolio.spy_start_price - 1.0) * 100.0
        if portfolio.spy_start_price > 0 and portfolio.spy_last_price > 0
        else 0.0
    )
    spy_val = portfolio.initial_capital * (1.0 + spy_ret / 100.0)
    alpha = ret_pct - spy_ret

    closed_cnt = len(blotter)
    wins = sum(1 for t in blotter if float(t.get("pnl", 0.0)) > 0)
    win_str = f"{wins}/{closed_cnt} ({wins / closed_cnt * 100:.0f}%)" if closed_cnt > 0 else "0 (active pilot)"

    lines = [
        f"## Paper Trading Portfolio (Live ${portfolio.initial_capital:,.0f} Tracker — Started {portfolio.started_at})",
        f"- **Total Equity (Net of Fees):** **${eq:,.2f}** (`{ret_pct:+.2f}%`) vs. **SPY Benchmark:** `${spy_val:,.2f}` (`{spy_ret:+.2f}%`) | **Alpha:** `{alpha:+.2f}%`",
        f"- **Cash:** `${portfolio.cash:,.2f}` | **Invested:** `${portfolio.invested_value():,.2f}` ({portfolio.invested_value() / eq * 100 if eq > 0 else 0:.1f}%) | "
        f"**Realized P&L:** `${portfolio.realized_pnl:+,.2f}` | **Unrealized P&L:** `${portfolio.unrealized_pnl():+,.2f}`",
        f"- **Max Drawdown:** `{portfolio.max_drawdown_pct:.2f}%` | **Closed/Partial Exits:** {win_str} | **Fees Paid ({fee_plan_label(portfolio.fee_plan)}):** `${portfolio.total_fees_paid:.2f}`",
        "",
    ]

    if portfolio.positions:
        lines.append("### Open Paper Positions")
        lines.append("| Symbol | Regime | Strategy | Entry Date | Entry | Last | Value ($) | P&L ($) | P&L (%) | Stop | T1 (+2R) | Partial |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for p in portfolio.positions:
            val = p.shares * p.last_price
            pnl = (p.last_price - p.entry_price) * p.shares
            pnl_pct = (p.last_price / p.entry_price - 1.0) * 100.0 if p.entry_price > 0 else 0.0
            part = "50% Booked (BE)" if p.partial_taken else "Pending"
            lines.append(
                f"| **{p.symbol}** | {p.category} | {p.strategy} | {p.entry_date} | "
                f"${p.entry_price:.2f} | ${p.last_price:.2f} | ${val:.2f} | ${pnl:+.2f} | "
                f"{pnl_pct:+.1f}% | ${p.current_stop:.2f} | ${p.target_2r:.2f} | {part} |"
            )
        lines.append("")
    else:
        lines.append("_No open paper positions currently — 100% in cash._\n")

    if blotter:
        lines.append("### Recent Paper Trade Exits")
        lines.append("| Date | Symbol | Action | Reason | Entry | Exit | P&L ($) | Return (%) |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
        for t in blotter[-6:][::-1]:
            lines.append(
                f"| {t['date']} | **{t['symbol']}** | {t['action']} | {t['reason']} | "
                f"${t['entry_price']:.2f} | ${t['exit_price']:.2f} | ${t['pnl']:+.2f} | {t['return_pct']:+.1f}% |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run daily $1,000 paper trading portfolio mark-to-market & deployment."
    )
    parser.add_argument("--capital", type=float, default=1000.0, help="Initial paper capital ($)")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR, help="State directory")
    parser.add_argument("--picks-json", type=Path, default=DEFAULT_PICKS_JSON, help="Agent picks JSON")
    parser.add_argument(
        "--append-brief",
        type=Path,
        default=None,
        help="Optional Markdown brief file to append the Paper Portfolio section to",
    )
    args = parser.parse_args(argv)

    portfolio = load_portfolio(args.state_dir, initial_capital=args.capital)
    picks_payload: Dict[str, Any] = {}
    if args.picks_json.exists():
        picks_payload = json.loads(args.picks_json.read_text(encoding="utf-8"))

    # Fetch live OHLCV for SPY + all open positions
    needed_syms = sorted({p.symbol for p in portfolio.positions} | {"SPY"})
    history = fetch_live_history(needed_syms, lookback_days=120)

    if "SPY" in history and not history["SPY"].empty:
        spy_last = float(history["SPY"]["Close"].iloc[-1])
        if portfolio.spy_start_price <= 0:
            portfolio.spy_start_price = round(spy_last, 2)
        portfolio.spy_last_price = round(spy_last, 2)

    downtrend_syms = {str(c.get("symbol", "")).upper() for c in picks_payload.get("Downtrend", [])}
    closed_events = update_open_positions(portfolio, history, downtrend_symbols=downtrend_syms)
    append_trades(closed_events, args.state_dir)

    opened = deploy_new_positions(portfolio, picks_payload)

    # Update peak equity & max drawdown
    eq = portfolio.total_equity()
    portfolio.peak_equity = round(max(portfolio.peak_equity, eq), 2)
    cur_dd = ((eq / portfolio.peak_equity) - 1.0) * 100.0 if portfolio.peak_equity > 0 else 0.0
    portfolio.max_drawdown_pct = round(min(portfolio.max_drawdown_pct, cur_dd), 2)

    save_portfolio(portfolio, args.state_dir)
    append_equity_point(
        {
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "equity": round(eq, 2),
            "cash": round(portfolio.cash, 2),
            "invested": round(portfolio.invested_value(), 2),
            "open_positions": len(portfolio.positions),
            "spy_price": portfolio.spy_last_price,
        },
        args.state_dir,
    )

    blotter = load_trade_blotter(args.state_dir)
    md = format_paper_markdown(portfolio, blotter)
    print(md)
    if opened:
        print(f"Newly deployed {len(opened)} position(s): {', '.join(p.symbol for p in opened)}")
    if closed_events:
        print(f"Processed {len(closed_events)} exit/partial event(s).")

    if args.append_brief and args.append_brief.exists():
        existing_md = args.append_brief.read_text(encoding="utf-8")
        args.append_brief.write_text(existing_md.rstrip() + "\n\n" + md, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
