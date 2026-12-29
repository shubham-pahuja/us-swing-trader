"""Publication-quality matplotlib charts for swing trading backtests."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swing_trader.engine import BacktestResult

PALETTE = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899"]


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.28, color="#64748B")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_strategy_comparison(
    results: List[BacktestResult],
    output_path: Path,
    title: Optional[str] = None,
) -> Path:
    """Plot equity curves, drawdowns, and key metric bars for all strategies."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 10), dpi=140)
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1.1, 1.3], hspace=0.38, wspace=0.25)

    ax_eq = fig.add_subplot(gs[0, :])
    ax_dd = fig.add_subplot(gs[1, :], sharex=ax_eq)
    ax_ret = fig.add_subplot(gs[2, 0])
    ax_risk = fig.add_subplot(gs[2, 1])

    # Benchmark from first result
    if results:
        bench = results[0].benchmark_curve
        ax_eq.plot(
            bench.index,
            bench.values,
            label="Buy & Hold Benchmark",
            color="#64748B",
            linestyle="--",
            linewidth=1.6,
            alpha=0.85,
        )

    for idx, res in enumerate(results):
        color = PALETTE[idx % len(PALETTE)]
        ax_eq.plot(
            res.equity_curve.index,
            res.equity_curve.values,
            label=f"{res.strategy_name} ({res.metrics.total_return_pct:+.1f}%)",
            color=color,
            linewidth=2.0,
        )
        ax_dd.fill_between(
            res.drawdown_curve.index,
            res.drawdown_curve.values * 100.0,
            0.0,
            color=color,
            alpha=0.18,
        )
        ax_dd.plot(
            res.drawdown_curve.index,
            res.drawdown_curve.values * 100.0,
            color=color,
            linewidth=1.3,
            label=f"{res.strategy_name} (Max {res.metrics.max_drawdown_pct:.1f}%)",
        )

    chart_title = title or f"US Equities Swing Strategy Suite — {results[0].universe_label}"
    ax_eq.set_title(chart_title, fontsize=13, fontweight="bold", pad=10)
    ax_eq.set_ylabel("Portfolio Equity ($)")
    ax_eq.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax_eq.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=9)
    _style_ax(ax_eq)

    ax_dd.set_title("Underwater Drawdown (%)", fontsize=11, fontweight="bold")
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_dd.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8.5)
    _style_ax(ax_dd)

    # Bar chart 1: CAGR & Win Rate
    labels = [r.strategy_name.split(" (")[0] for r in results]
    x = np.arange(len(labels))
    width = 0.36
    cagrs = [r.metrics.cagr_pct for r in results]
    sharpes = [r.metrics.sharpe_ratio for r in results]
    pfs = [min(r.metrics.profit_factor, 5.0) for r in results]
    win_rates = [r.metrics.win_rate_pct for r in results]

    bars1 = ax_ret.bar(x - width / 2, cagrs, width, label="CAGR (%)", color="#2563EB")
    bars2 = ax_ret.bar(x + width / 2, win_rates, width, label="Win Rate (%)", color="#10B981")
    ax_ret.set_xticks(x)
    ax_ret.set_xticklabels(labels, fontsize=9)
    ax_ret.set_title("CAGR vs. Win Rate (%)", fontsize=10.5, fontweight="bold")
    ax_ret.legend(fontsize=8.5)
    _style_ax(ax_ret)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax_ret.annotate(
            f"{h:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3 if h >= 0 else -10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    # Bar chart 2: Sharpe & Profit Factor
    bars3 = ax_risk.bar(x - width / 2, sharpes, width, label="Sharpe Ratio", color="#F59E0B")
    bars4 = ax_risk.bar(x + width / 2, pfs, width, label="Profit Factor", color="#8B5CF6")
    ax_risk.set_xticks(x)
    ax_risk.set_xticklabels(labels, fontsize=9)
    ax_risk.set_title("Risk-Adjusted Quality (Sharpe & Profit Factor)", fontsize=10.5, fontweight="bold")
    ax_risk.legend(fontsize=8.5)
    _style_ax(ax_risk)
    for bar in list(bars3) + list(bars4):
        h = bar.get_height()
        ax_risk.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3 if h >= 0 else -10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_ticker_trades(
    result: BacktestResult,
    ticker: str,
    output_path: Path,
    lookback_bars: int = 260,
) -> Optional[Path]:
    """Plot price action, strategy overlays, and entry/exit markers for one ticker."""
    if ticker not in result.enriched_data:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = result.enriched_data[ticker].tail(lookback_bars)
    start_dt, end_dt = df.index[0], df.index[-1]
    t_trades = [
        t
        for t in result.trades
        if t.ticker == ticker and t.entry_date >= start_dt and t.entry_date <= end_dt
    ]

    fig, (ax_px, ax_sub) = plt.subplots(
        2, 1, figsize=(13, 7.5), dpi=130, sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax_px.plot(df.index, df["Close"], label="Close", color="#0F172A", linewidth=1.5)

    # Strategy-specific overlays
    if "ema_fast" in df.columns:
        ax_px.plot(df.index, df["ema_fast"], label="EMA 20", color="#2563EB", linewidth=1.1)
    if "ema_med" in df.columns:
        ax_px.plot(df.index, df["ema_med"], label="EMA 50", color="#F59E0B", linewidth=1.1)
    if "supertrend" in df.columns:
        ax_px.plot(
            df.index, df["supertrend"], label="Supertrend", color="#10B981", linestyle=":", linewidth=1.2
        )
    if "dc_upper" in df.columns:
        ax_px.plot(df.index, df["dc_upper"], label="Donchian 20H", color="#10B981", linestyle="--", linewidth=1.0)
        ax_px.plot(df.index, df["dc_exit_lower"], label="Donchian 10L", color="#EF4444", linestyle="--", linewidth=1.0)
    if "bb_upper" in df.columns:
        ax_px.plot(df.index, df["bb_mid"], label="BB Mid (20 SMA)", color="#2563EB", linewidth=1.0)
        ax_px.fill_between(
            df.index, df["bb_lower"], df["bb_upper"], color="#93C5FD", alpha=0.22, label="Bollinger Bands"
        )

    # Plot trades
    for idx, tr in enumerate(t_trades):
        ax_px.scatter(
            tr.entry_date,
            tr.entry_price,
            marker="^",
            s=80,
            color="#16A34A",
            zorder=5,
            label="Entry" if idx == 0 else None,
        )
        exit_color = "#059669" if tr.pnl > 0 else "#DC2626"
        ax_px.scatter(
            tr.exit_date,
            tr.exit_price,
            marker="v",
            s=80,
            color=exit_color,
            zorder=5,
            label="Exit" if idx == 0 else None,
        )

    ax_px.set_title(
        f"{ticker} — {result.strategy_name} (Last {len(df)} Trading Days)",
        fontsize=12,
        fontweight="bold",
    )
    ax_px.set_ylabel("Price ($)")
    ax_px.legend(loc="upper left", ncol=3, fontsize=8.5)
    _style_ax(ax_px)

    # Lower panel: ADX, Relative Volume, or RSI(2)/RSI(14)
    if "adx" in df.columns:
        ax_sub.plot(df.index, df["adx"], color="#7C3AED", label="ADX(14)")
        ax_sub.axhline(18, color="#64748B", linestyle="--", linewidth=0.9)
        ax_sub.set_ylabel("ADX")
    elif "rel_vol" in df.columns:
        ax_sub.bar(df.index, df["rel_vol"], color="#3B82F6", alpha=0.7, label="Rel Vol")
        ax_sub.axhline(1.35, color="#EF4444", linestyle="--", linewidth=0.9)
        ax_sub.set_ylabel("Rel Vol (x)")
    elif "rsi_2" in df.columns:
        ax_sub.plot(df.index, df["rsi_2"], color="#EC4899", linewidth=1.1, label="RSI(2)")
        ax_sub.axhline(15, color="#16A34A", linestyle="--", linewidth=0.9)
        ax_sub.axhline(75, color="#EF4444", linestyle="--", linewidth=0.9)
        ax_sub.set_ylabel("RSI(2)")
    else:
        ax_sub.bar(df.index, df["Volume"], color="#94A3B8", alpha=0.6, label="Volume")
        ax_sub.set_ylabel("Volume")

    ax_sub.legend(loc="upper left", fontsize=8.5)
    ax_sub.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    _style_ax(ax_sub)

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
