"""Event-driven swing trading backtesting engine with no lookahead bias."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from swing_trader.fees import indmoney_us_fee
from swing_trader.metrics import BacktestMetrics, Trade, compute_drawdown, compute_metrics
from swing_trader.strategies.base import BaseStrategy


@dataclass
class BacktestConfig:
    """Execution, risk management, and cost configuration."""

    initial_capital: float = 100_000.0
    risk_per_trade_pct: float = 0.01  # Risk 1% of equity per trade to initial stop
    max_position_pct: float = 0.25  # Cap single position at 25% of equity
    max_open_positions: int = 5  # Portfolio concurrency limit
    slippage_bps: float = 5.0  # 5 bps (0.05%) slippage per side
    fee_model: str = "indmoney_plan_b"  # "indmoney_plan_b", "indmoney_plan_a", "per_share", "none"
    commission_per_share: float = 0.005  # Used when fee_model == "per_share"
    min_commission: float = 1.0  # Used when fee_model == "per_share"
    risk_free_rate: float = 0.04


@dataclass
class _Position:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    initial_stop: float
    current_stop: float
    target_price: Optional[float]
    trailing_atr_mult: Optional[float]
    max_holding_days: Optional[int]
    highest_close: float
    entry_commission: float
    bars_held: int = 0


@dataclass
class BacktestResult:
    """Complete output of a single-ticker or multi-ticker portfolio backtest."""

    strategy_name: str
    universe_label: str
    config: BacktestConfig
    equity_curve: pd.Series
    drawdown_curve: pd.Series
    benchmark_curve: pd.Series
    exposure_series: pd.Series
    trades: List[Trade]
    metrics: BacktestMetrics
    enriched_data: Dict[str, pd.DataFrame] = field(default_factory=dict)

    def trades_dataframe(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame(
                columns=[
                    "ticker",
                    "strategy",
                    "entry_date",
                    "exit_date",
                    "entry_price",
                    "exit_price",
                    "shares",
                    "initial_stop",
                    "pnl",
                    "return_pct",
                    "r_multiple",
                    "holding_days",
                    "exit_reason",
                ]
            )
        return pd.DataFrame([t.__dict__ for t in self.trades])


class BacktestEngine:
    """Bar-by-bar backtester with next-bar open execution and ATR risk sizing."""

    def __init__(self, config: Optional[BacktestConfig] = None) -> None:
        self.config = config or BacktestConfig()

    def _apply_slippage(self, price: float, side: str) -> float:
        slip = self.config.slippage_bps / 10_000.0
        return price * (1.0 + slip) if side == "buy" else price * (1.0 - slip)

    def _commission(self, shares: int, price: float = 0.0, side: str = "buy") -> float:
        if shares <= 0:
            return 0.0
        model = (self.config.fee_model or "indmoney_plan_b").strip().lower()
        if model in ("indmoney_plan_b", "plan_b"):
            return indmoney_us_fee(shares * price, side=side, plan="plan_b")
        if model in ("indmoney_plan_a", "plan_a"):
            return indmoney_us_fee(shares * price, side=side, plan="plan_a")
        if model in ("none", "zero"):
            return 0.0
        return max(self.config.min_commission, shares * self.config.commission_per_share)

    def _size_position(
        self,
        equity: float,
        available_cash: float,
        entry_price: float,
        stop_price: float,
    ) -> int:
        if entry_price <= 0 or stop_price >= entry_price:
            return 0
        risk_dollars = equity * self.config.risk_per_trade_pct
        risk_per_share = entry_price - stop_price
        shares_by_risk = int(risk_dollars // risk_per_share)

        max_notional = min(equity * self.config.max_position_pct, available_cash * 0.995)
        shares_by_cap = int(max_notional // entry_price)
        return max(0, min(shares_by_risk, shares_by_cap))

    def run_single(
        self,
        ticker: str,
        df: pd.DataFrame,
        strategy: BaseStrategy,
    ) -> BacktestResult:
        """Run a backtest on a single US equity ticker."""
        single_cfg = BacktestConfig(
            initial_capital=self.config.initial_capital,
            risk_per_trade_pct=self.config.risk_per_trade_pct,
            max_position_pct=min(1.0, max(self.config.max_position_pct, 0.95)),
            max_open_positions=1,
            slippage_bps=self.config.slippage_bps,
            fee_model=self.config.fee_model,
            commission_per_share=self.config.commission_per_share,
            min_commission=self.config.min_commission,
            risk_free_rate=self.config.risk_free_rate,
        )
        engine = BacktestEngine(single_cfg)
        return engine.run_portfolio({ticker: df}, strategy, universe_label=ticker)

    def run_portfolio(
        self,
        data: Dict[str, pd.DataFrame],
        strategy: BaseStrategy,
        universe_label: Optional[str] = None,
    ) -> BacktestResult:
        """Run a multi-stock portfolio backtest with shared capital and position limits.

        Execution rules (zero lookahead bias):
        - Signals generated on bar `t` close are executed at bar `t+1` open.
        - Active stops and targets are checked intrabar on bar `t` using Open/High/Low.
        - Trailing stops update at bar `t` close for bar `t+1`.
        """
        if not data:
            raise ValueError("data dictionary must contain at least one ticker.")

        prepared: Dict[str, pd.DataFrame] = {}
        all_dates_set = set()
        for ticker, raw_df in data.items():
            enriched = strategy.generate_signals(raw_df.copy())
            prepared[ticker] = enriched
            all_dates_set.update(enriched.index)

        all_dates = sorted(all_dates_set)
        if len(all_dates) < 2:
            raise ValueError("Not enough bars to run backtest.")

        cash = float(self.config.initial_capital)
        positions: Dict[str, _Position] = {}
        pending_entries: Dict[str, dict] = {}
        pending_exits: Dict[str, str] = {}

        trades: List[Trade] = []
        equity_vals: List[float] = []
        exposure_vals: List[float] = []

        # Equal-weight Buy & Hold benchmark across the universe
        close_panel = pd.DataFrame(
            {t: df["Close"] for t, df in prepared.items()}, index=all_dates
        ).ffill().bfill()
        norm_prices = close_panel / close_panel.iloc[0]
        benchmark_curve = norm_prices.mean(axis=1) * self.config.initial_capital

        for dt in all_dates:
            # 1. Execute pending signal exits at today's Open
            for ticker in list(pending_exits.keys()):
                reason = pending_exits.pop(ticker)
                if ticker not in positions or dt not in prepared[ticker].index:
                    continue
                row = prepared[ticker].loc[dt]
                pos = positions.pop(ticker)
                fill_price = self._apply_slippage(float(row["Open"]), "sell")
                comm = self._commission(pos.shares, fill_price, "sell")
                cash += pos.shares * fill_price - comm
                trades.append(self._build_trade(pos, strategy.name, dt, fill_price, reason, comm))

            # 2. Execute pending entries at today's Open (sorted by signal strength descending)
            if pending_entries:
                ranked = sorted(
                    pending_entries.items(),
                    key=lambda kv: kv[1].get("score", 0.0),
                    reverse=True,
                )
                pending_entries.clear()

                # Compute current equity at open for sizing
                open_equity = cash
                for t_open, p_open in positions.items():
                    if dt in prepared[t_open].index:
                        open_equity += p_open.shares * float(prepared[t_open].loc[dt, "Open"])
                    else:
                        open_equity += p_open.shares * p_open.highest_close

                for ticker, sig in ranked:
                    if len(positions) >= self.config.max_open_positions:
                        break
                    if ticker in positions or dt not in prepared[ticker].index:
                        continue
                    row = prepared[ticker].loc[dt]
                    open_px = float(row["Open"])
                    entry_px = self._apply_slippage(open_px, "buy")
                    stop_px = float(sig["stop_price"])

                    # Re-anchor stop if overnight gap moved price below stop
                    if stop_px >= entry_px:
                        continue

                    shares = self._size_position(open_equity, cash, entry_px, stop_px)
                    if shares <= 0:
                        continue

                    comm = self._commission(shares, entry_px, "buy")
                    cost = shares * entry_px + comm
                    if cost > cash:
                        shares = int((cash - comm) // entry_px)
                        if shares <= 0:
                            continue
                        comm = self._commission(shares, entry_px, "buy")
                        cost = shares * entry_px + comm

                    cash -= cost
                    positions[ticker] = _Position(
                        ticker=ticker,
                        entry_date=dt,
                        entry_price=entry_px,
                        shares=shares,
                        initial_stop=stop_px,
                        current_stop=stop_px,
                        target_price=sig.get("target_price"),
                        trailing_atr_mult=sig.get("trailing_atr_mult"),
                        max_holding_days=sig.get("max_holding_days"),
                        highest_close=float(row["Close"]),
                        entry_commission=comm,
                        bars_held=0,
                    )

            # 3. Intrabar stop-loss & take-profit management on active positions
            for ticker in list(positions.keys()):
                if dt not in prepared[ticker].index:
                    continue
                row = prepared[ticker].loc[dt]
                pos = positions[ticker]
                pos.bars_held += 1

                o_px = float(row["Open"])
                h_px = float(row["High"])
                l_px = float(row["Low"])
                c_px = float(row["Close"])

                exit_price: Optional[float] = None
                exit_reason: Optional[str] = None

                # Conservative priority: check stop-loss before take-profit
                if o_px <= pos.current_stop:
                    exit_price = self._apply_slippage(o_px, "sell")
                    exit_reason = "stop_loss_gap"
                elif l_px <= pos.current_stop:
                    exit_price = self._apply_slippage(pos.current_stop, "sell")
                    exit_reason = "stop_loss"
                elif pos.target_price is not None and o_px >= pos.target_price:
                    exit_price = self._apply_slippage(o_px, "sell")
                    exit_reason = "take_profit_gap"
                elif pos.target_price is not None and h_px >= pos.target_price:
                    exit_price = self._apply_slippage(pos.target_price, "sell")
                    exit_reason = "take_profit"

                if exit_price is not None and exit_reason is not None:
                    positions.pop(ticker)
                    comm = self._commission(pos.shares, exit_price, "sell")
                    cash += pos.shares * exit_price - comm
                    trades.append(
                        self._build_trade(pos, strategy.name, dt, exit_price, exit_reason, comm)
                    )
                    continue

                # Update trailing stop at bar close for next session
                pos.highest_close = max(pos.highest_close, c_px)
                atr_val = float(row["atr"]) if "atr" in row and pd.notna(row["atr"]) else np.nan
                if pos.trailing_atr_mult is not None and np.isfinite(atr_val):
                    candidate_stop = pos.highest_close - pos.trailing_atr_mult * atr_val
                    pos.current_stop = max(pos.current_stop, candidate_stop)

                if "trailing_stop_level" in row and pd.notna(row["trailing_stop_level"]):
                    pos.current_stop = max(pos.current_stop, float(row["trailing_stop_level"]))

                # Check end-of-day strategy exit or max holding days -> execute next open
                if bool(row.get("exit_signal", False)):
                    pending_exits[ticker] = "signal_exit"
                elif pos.max_holding_days is not None and pos.bars_held >= pos.max_holding_days:
                    pending_exits[ticker] = "time_exit"

            # 4. Scan for new entry signals at bar close -> execute next open
            for ticker, df_t in prepared.items():
                if ticker in positions or dt not in df_t.index:
                    continue
                row = df_t.loc[dt]
                if bool(row.get("entry_signal", False)):
                    stop_px = row.get("stop_price", np.nan)
                    if pd.isna(stop_px) or float(stop_px) <= 0:
                        continue
                    target_raw = row.get("target_price", np.nan)
                    pending_entries[ticker] = {
                        "stop_price": float(stop_px),
                        "target_price": float(target_raw) if pd.notna(target_raw) else None,
                        "trailing_atr_mult": strategy.trailing_atr_mult,
                        "max_holding_days": strategy.max_holding_days,
                        "score": float(row.get("signal_score", 1.0))
                        if pd.notna(row.get("signal_score", 1.0))
                        else 1.0,
                    }

            # 5. Mark-to-market daily equity and exposure
            invested = 0.0
            for ticker, pos in positions.items():
                if dt in prepared[ticker].index:
                    invested += pos.shares * float(prepared[ticker].loc[dt, "Close"])
                else:
                    invested += pos.shares * pos.highest_close
            total_equity = cash + invested
            equity_vals.append(total_equity)
            exposure_vals.append(invested / total_equity if total_equity > 0 else 0.0)

        # Close any remaining open positions on the final bar for clean accounting
        final_dt = all_dates[-1]
        for ticker in list(positions.keys()):
            pos = positions.pop(ticker)
            final_px = float(prepared[ticker].loc[prepared[ticker].index[-1], "Close"])
            fill_price = self._apply_slippage(final_px, "sell")
            comm = self._commission(pos.shares, fill_price, "sell")
            cash += pos.shares * fill_price - comm
            trades.append(
                self._build_trade(pos, strategy.name, final_dt, fill_price, "end_of_test", comm)
            )

        equity_curve = pd.Series(equity_vals, index=pd.DatetimeIndex(all_dates), name="equity")
        drawdown_curve = compute_drawdown(equity_curve)
        exposure_series = pd.Series(
            exposure_vals, index=pd.DatetimeIndex(all_dates), name="exposure"
        )

        label = universe_label or (
            next(iter(data.keys())) if len(data) == 1 else f"Portfolio ({len(data)} US Stocks)"
        )
        metrics = compute_metrics(
            strategy_name=strategy.name,
            universe_label=label,
            equity_curve=equity_curve,
            trades=trades,
            exposure_series=exposure_series,
            benchmark_curve=benchmark_curve,
            risk_free_rate=self.config.risk_free_rate,
        )

        return BacktestResult(
            strategy_name=strategy.name,
            universe_label=label,
            config=self.config,
            equity_curve=equity_curve,
            drawdown_curve=drawdown_curve,
            benchmark_curve=benchmark_curve,
            exposure_series=exposure_series,
            trades=trades,
            metrics=metrics,
            enriched_data=prepared,
        )

    @staticmethod
    def _build_trade(
        pos: _Position,
        strategy_name: str,
        exit_date: pd.Timestamp,
        exit_price: float,
        exit_reason: str,
        exit_commission: float,
    ) -> Trade:
        total_comm = pos.entry_commission + exit_commission
        gross_pnl = (exit_price - pos.entry_price) * pos.shares
        net_pnl = gross_pnl - total_comm
        cost_basis = pos.entry_price * pos.shares
        return_pct = (net_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0
        initial_risk = max((pos.entry_price - pos.initial_stop) * pos.shares, 1e-6)
        r_mult = net_pnl / initial_risk
        holding_days = max(1, int((exit_date - pos.entry_date).days))
        return Trade(
            ticker=pos.ticker,
            strategy=strategy_name,
            entry_date=pos.entry_date,
            exit_date=exit_date,
            entry_price=round(pos.entry_price, 4),
            exit_price=round(exit_price, 4),
            shares=pos.shares,
            initial_stop=round(pos.initial_stop, 4),
            pnl=round(net_pnl, 2),
            return_pct=round(return_pct, 2),
            r_multiple=round(r_mult, 2),
            holding_days=holding_days,
            exit_reason=exit_reason,
            commission_paid=round(total_comm, 2),
        )
