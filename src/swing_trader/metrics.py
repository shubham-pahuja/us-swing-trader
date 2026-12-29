"""Performance metrics and trade analytics for swing trading backtests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class Trade:
    """Completed round-trip swing trade."""

    ticker: str
    strategy: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: int
    initial_stop: float
    pnl: float
    return_pct: float
    r_multiple: float
    holding_days: int
    exit_reason: str
    commission_paid: float = 0.0


@dataclass
class BacktestMetrics:
    """Summary performance metrics for a backtest run."""

    strategy: str
    universe: str
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    benchmark_return_pct: float
    alpha_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_pct: float
    max_drawdown_days: int
    total_trades: int
    win_rate_pct: float
    profit_factor: float
    expectancy_r: float
    avg_win_pct: float
    avg_loss_pct: float
    avg_holding_days: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    exposure_pct: float

    def to_dict(self) -> dict:
        return {
            "Strategy": self.strategy,
            "Universe": self.universe,
            "Final Equity ($)": round(self.final_equity, 2),
            "Total Return (%)": round(self.total_return_pct, 2),
            "CAGR (%)": round(self.cagr_pct, 2),
            "Benchmark (%)": round(self.benchmark_return_pct, 2),
            "Sharpe": round(self.sharpe_ratio, 2),
            "Sortino": round(self.sortino_ratio, 2),
            "Calmar": round(self.calmar_ratio, 2),
            "Max DD (%)": round(self.max_drawdown_pct, 2),
            "Trades": self.total_trades,
            "Win Rate (%)": round(self.win_rate_pct, 1),
            "Profit Factor": round(self.profit_factor, 2),
            "Expectancy (R)": round(self.expectancy_r, 2),
            "Avg Hold (d)": round(self.avg_holding_days, 1),
            "Exposure (%)": round(self.exposure_pct, 1),
        }


def compute_drawdown(equity: pd.Series) -> pd.Series:
    """Compute percentage drawdown series (0.0 at peaks, negative below)."""
    running_max = equity.cummax()
    return (equity / running_max.replace(0.0, np.nan)) - 1.0


def _max_drawdown_duration(drawdown: pd.Series) -> int:
    """Longest consecutive number of trading days spent below prior peak."""
    underwater = drawdown < 0
    max_run = 0
    current = 0
    for flag in underwater:
        if flag:
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 0
    return max_run


def _max_streaks(pnls: List[float]) -> tuple[int, int]:
    max_w = max_l = cur_w = cur_l = 0
    for pnl in pnls:
        if pnl > 0:
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
        elif pnl < 0:
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)
        else:
            cur_w = cur_l = 0
    return max_w, max_l


def compute_metrics(
    strategy_name: str,
    universe_label: str,
    equity_curve: pd.Series,
    trades: List[Trade],
    exposure_series: pd.Series,
    benchmark_curve: Optional[pd.Series] = None,
    risk_free_rate: float = 0.04,
) -> BacktestMetrics:
    """Calculate comprehensive portfolio and trade-level performance metrics."""
    initial_capital = float(equity_curve.iloc[0])
    final_equity = float(equity_curve.iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0

    n_days = max(len(equity_curve) - 1, 1)
    years = n_days / 252.0
    if final_equity > 0 and years > 0:
        cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr_pct = -100.0

    if benchmark_curve is not None and len(benchmark_curve) >= 2:
        benchmark_return_pct = (
            float(benchmark_curve.iloc[-1]) / float(benchmark_curve.iloc[0]) - 1.0
        ) * 100.0
    else:
        benchmark_return_pct = 0.0
    alpha_pct = total_return_pct - benchmark_return_pct

    daily_returns = equity_curve.pct_change().dropna()
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        ann_vol = float(daily_returns.std() * np.sqrt(252))
        excess_daily = daily_returns - (risk_free_rate / 252.0)
        sharpe = float((excess_daily.mean() / daily_returns.std()) * np.sqrt(252))

        downside = excess_daily[excess_daily < 0]
        downside_std = float(np.sqrt(np.mean(downside**2))) if len(downside) > 0 else 0.0
        sortino = (
            float((excess_daily.mean() / downside_std) * np.sqrt(252))
            if downside_std > 0
            else 0.0
        )
    else:
        ann_vol = 0.0
        sharpe = 0.0
        sortino = 0.0

    dd = compute_drawdown(equity_curve)
    max_dd_pct = float(dd.min() * 100.0) if len(dd) > 0 else 0.0
    max_dd_days = _max_drawdown_duration(dd)
    calmar = (cagr_pct / abs(max_dd_pct)) if max_dd_pct < 0 else 0.0

    total_trades = len(trades)
    if total_trades > 0:
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]
        win_rate_pct = (len(wins) / total_trades) * 100.0
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else (float("inf") if gross_profit > 0 else 0.0)
        )
        expectancy_r = float(np.mean([t.r_multiple for t in trades]))
        avg_win_pct = float(np.mean([t.return_pct for t in wins])) if wins else 0.0
        avg_loss_pct = float(np.mean([t.return_pct for t in losses])) if losses else 0.0
        avg_holding_days = float(np.mean([t.holding_days for t in trades]))
        max_cw, max_cl = _max_streaks([t.pnl for t in trades])
    else:
        win_rate_pct = 0.0
        profit_factor = 0.0
        expectancy_r = 0.0
        avg_win_pct = 0.0
        avg_loss_pct = 0.0
        avg_holding_days = 0.0
        max_cw = max_cl = 0

    exposure_pct = (
        float((exposure_series > 0).mean() * 100.0) if len(exposure_series) > 0 else 0.0
    )

    return BacktestMetrics(
        strategy=strategy_name,
        universe=universe_label,
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_return_pct=total_return_pct,
        cagr_pct=cagr_pct,
        benchmark_return_pct=benchmark_return_pct,
        alpha_pct=alpha_pct,
        annualized_vol_pct=ann_vol * 100.0,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown_pct=max_dd_pct,
        max_drawdown_days=max_dd_days,
        total_trades=total_trades,
        win_rate_pct=win_rate_pct,
        profit_factor=profit_factor,
        expectancy_r=expectancy_r,
        avg_win_pct=avg_win_pct,
        avg_loss_pct=avg_loss_pct,
        avg_holding_days=avg_holding_days,
        max_consecutive_wins=max_cw,
        max_consecutive_losses=max_cl,
        exposure_pct=exposure_pct,
    )
