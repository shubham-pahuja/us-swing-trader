"""Live swing trading signal scanner for US equity portfolios (including INDmoney)."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swing_trader.indmoney import INDmoneyClient
from swing_trader.strategies import (
    BreakoutMomentumStrategy,
    MeanReversionStrategy,
    TrendPullbackStrategy,
)


def fetch_live_history(
    tickers: List[str],
    lookback_days: int = 420,
) -> Dict[str, pd.DataFrame]:
    """Batch-download recent daily OHLCV from yfinance (no synthetic fallback)."""
    import yfinance as yf

    end_dt = date.today() + timedelta(days=1)
    start_dt = date.today() - timedelta(days=lookback_days)

    result: Dict[str, pd.DataFrame] = {}
    unique_tickers = sorted(set(t.upper().strip() for t in tickers))

    # Batch download first for speed and reliability
    try:
        raw = yf.download(
            unique_tickers,
            start=start_dt.isoformat(),
            end=end_dt.isoformat(),
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        if raw is not None and not raw.empty:
            if len(unique_tickers) == 1:
                t = unique_tickers[0]
                df_t = raw.copy()
                if isinstance(df_t.columns, pd.MultiIndex):
                    df_t = df_t.droplevel(0, axis=1)
                df_t = df_t[["Open", "High", "Low", "Close", "Volume"]].dropna(
                    subset=["Open", "High", "Low", "Close"]
                )
                if len(df_t) >= 20:
                    df_t.index = pd.to_datetime(df_t.index).tz_localize(None)
                    result[t] = df_t.sort_index()
            else:
                top_cols = set(raw.columns.get_level_values(0))
                for t in unique_tickers:
                    if t not in top_cols:
                        continue
                    df_t = raw[t].copy()
                    needed = ["Open", "High", "Low", "Close", "Volume"]
                    if not all(c in df_t.columns for c in needed):
                        continue
                    df_t = df_t[needed].dropna(subset=["Open", "High", "Low", "Close"])
                    if len(df_t) >= 20:
                        df_t.index = pd.to_datetime(df_t.index).tz_localize(None)
                        result[t] = df_t.sort_index()
    except Exception:
        pass

    # Individual retry for any missed tickers
    for t in unique_tickers:
        if t in result:
            continue
        try:
            raw_one = yf.download(
                t,
                start=start_dt.isoformat(),
                end=end_dt.isoformat(),
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if raw_one is not None and len(raw_one) >= 20:
                if isinstance(raw_one.columns, pd.MultiIndex):
                    raw_one = raw_one.droplevel(1, axis=1)
                df_t = raw_one[["Open", "High", "Low", "Close", "Volume"]].dropna(
                    subset=["Open", "High", "Low", "Close"]
                )
                if len(df_t) >= 20:
                    df_t.index = pd.to_datetime(df_t.index).tz_localize(None)
                    result[t] = df_t.sort_index()
        except Exception:
            continue

    return result


def scan_portfolio(
    holdings_df: pd.DataFrame,
    history: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Evaluate all 3 swing strategies and risk indicators on each holding."""
    tp_strat = TrendPullbackStrategy()
    bo_strat = BreakoutMomentumStrategy()
    mr_strat = MeanReversionStrategy()

    rows: List[dict] = []
    for _, h in holdings_df.iterrows():
        sym = str(h["symbol"]).upper().strip()
        qty = float(h.get("quantity", 0.0) or 0.0)
        avg_px = float(h.get("avg_price", np.nan))
        invested = float(h.get("invested_amount", qty * avg_px) or 0.0)

        df = history.get(sym)
        if df is None or len(df) < 25:
            rows.append(
                {
                    "Symbol": sym,
                    "Last Date": "N/A",
                    "Close": np.nan,
                    "Avg Cost": round(avg_px, 2) if np.isfinite(avg_px) else np.nan,
                    "Qty": round(qty, 4),
                    "Value ($)": np.nan,
                    "PnL ($)": np.nan,
                    "PnL (%)": np.nan,
                    "Trend": "NO DATA",
                    "RSI(14)": np.nan,
                    "RSI(2)": np.nan,
                    "ADX(14)": np.nan,
                    "vs EMA20 (%)": np.nan,
                    "vs 52W Hi (%)": np.nan,
                    "Rel Vol": np.nan,
                    "ATR(14)": np.nan,
                    "Trail Stop": np.nan,
                    "Stop Dist (%)": np.nan,
                    "Active Signals": "Data unavailable",
                    "Action / Flag": "CHECK DATA",
                }
            )
            continue

        tp = tp_strat.generate_signals(df)
        bo = bo_strat.generate_signals(df)
        mr = mr_strat.generate_signals(df)

        last_dt = df.index[-1]
        close = float(df["Close"].iloc[-1])
        atr_val = float(tp["atr"].iloc[-1]) if pd.notna(tp["atr"].iloc[-1]) else np.nan
        ema20 = float(tp["ema_fast"].iloc[-1]) if pd.notna(tp["ema_fast"].iloc[-1]) else np.nan
        ema50 = float(tp["ema_med"].iloc[-1]) if pd.notna(tp["ema_med"].iloc[-1]) else np.nan
        ema200 = float(tp["ema_slow"].iloc[-1]) if pd.notna(tp["ema_slow"].iloc[-1]) else np.nan
        st_dir = int(tp["st_direction"].iloc[-1])
        st_line = float(tp["supertrend"].iloc[-1]) if pd.notna(tp["supertrend"].iloc[-1]) else np.nan
        adx_val = float(tp["adx"].iloc[-1]) if pd.notna(tp["adx"].iloc[-1]) else np.nan
        rsi14 = float(tp["rsi_14"].iloc[-1]) if pd.notna(tp["rsi_14"].iloc[-1]) else np.nan
        rsi2 = float(mr["rsi_2"].iloc[-1]) if pd.notna(mr["rsi_2"].iloc[-1]) else np.nan
        pct_52w = (
            float(bo["pct_from_52w_high"].iloc[-1]) * 100.0
            if pd.notna(bo["pct_from_52w_high"].iloc[-1])
            else np.nan
        )
        rel_vol = float(bo["rel_vol"].iloc[-1]) if pd.notna(bo["rel_vol"].iloc[-1]) else np.nan
        dc10_low = (
            float(bo["dc_exit_lower"].iloc[-1])
            if pd.notna(bo["dc_exit_lower"].iloc[-1])
            else np.nan
        )

        # Trend classification
        if pd.notna(ema200) and close > ema200 and pd.notna(ema50) and ema50 > ema200 and st_dir == 1:
            trend = "STRONG UP"
        elif st_dir == 1 and (pd.isna(ema50) or close >= ema50):
            trend = "UPTREND"
        elif st_dir == -1 and (pd.notna(ema50) and close < ema50):
            trend = "DOWNTREND"
        else:
            trend = "MIXED / CHOP"

        vs_ema20_pct = ((close / ema20) - 1.0) * 100.0 if pd.notna(ema20) and ema20 > 0 else np.nan

        # Suggested swing trailing stop
        stop_candidates = [close - 2.0 * atr_val] if pd.notna(atr_val) else []
        if st_dir == 1 and pd.notna(st_line) and st_line < close:
            stop_candidates.append(st_line)
        if pd.notna(dc10_low) and dc10_low < close:
            stop_candidates.append(dc10_low)
        trail_stop = max(stop_candidates) if stop_candidates else np.nan
        stop_dist_pct = ((close - trail_stop) / close * 100.0) if pd.notna(trail_stop) else np.nan

        # Check signals on latest bar (and recent 3 bars)
        signals: List[str] = []
        if bool(tp["entry_signal"].iloc[-1]):
            signals.append("BUY:Pullback")
        elif tp["entry_signal"].tail(3).any():
            signals.append("Recent:Pullback")

        if bool(bo["entry_signal"].iloc[-1]):
            signals.append("BUY:Breakout")
        elif bo["entry_signal"].tail(3).any():
            signals.append("Recent:Breakout")

        if bool(mr["entry_signal"].iloc[-1]):
            signals.append("BUY:MeanRev")
        elif mr["entry_signal"].tail(3).any():
            signals.append("Recent:MeanRev")

        exit_flags: List[str] = []
        if bool(tp["exit_signal"].iloc[-1]):
            exit_flags.append("TrendExit")
        if bool(bo["exit_signal"].iloc[-1]):
            exit_flags.append("Donchian10Break")

        # Determine primary action/risk flag
        if any(s.startswith("BUY:") for s in signals):
            action = "ADD / ENTRY SETUP"
        elif trend == "DOWNTREND" or len(exit_flags) == 2:
            action = "EXIT / TRIM RISK"
        elif (pd.notna(rsi14) and rsi14 >= 74.0) or (pd.notna(vs_ema20_pct) and vs_ema20_pct >= 15.0):
            action = "EXTENDED (TIGHTEN STOP)"
        elif pd.notna(rsi14) and rsi14 <= 35.0:
            action = "OVERSOLD WATCH"
        elif exit_flags:
            action = "CAUTION (" + "/".join(exit_flags) + ")"
        else:
            action = "HOLD (HEALTHY)"

        mkt_val = qty * close
        pnl = mkt_val - invested if invested > 0 else np.nan
        pnl_pct = (pnl / invested * 100.0) if invested > 0 else np.nan

        rows.append(
            {
                "Symbol": sym,
                "Last Date": last_dt.strftime("%Y-%m-%d"),
                "Close": round(close, 2),
                "Avg Cost": round(avg_px, 2) if np.isfinite(avg_px) else np.nan,
                "Qty": round(qty, 4),
                "Value ($)": round(mkt_val, 2),
                "PnL ($)": round(pnl, 2) if pd.notna(pnl) else np.nan,
                "PnL (%)": round(pnl_pct, 2) if pd.notna(pnl_pct) else np.nan,
                "Trend": trend,
                "RSI(14)": round(rsi14, 1) if pd.notna(rsi14) else np.nan,
                "RSI(2)": round(rsi2, 1) if pd.notna(rsi2) else np.nan,
                "ADX(14)": round(adx_val, 1) if pd.notna(adx_val) else np.nan,
                "vs EMA20 (%)": round(vs_ema20_pct, 1) if pd.notna(vs_ema20_pct) else np.nan,
                "vs 52W Hi (%)": round(pct_52w, 1) if pd.notna(pct_52w) else np.nan,
                "Rel Vol": round(rel_vol, 2) if pd.notna(rel_vol) else np.nan,
                "ATR(14)": round(atr_val, 2) if pd.notna(atr_val) else np.nan,
                "Trail Stop": round(trail_stop, 2) if pd.notna(trail_stop) else np.nan,
                "Stop Dist (%)": round(stop_dist_pct, 1) if pd.notna(stop_dist_pct) else np.nan,
                "Active Signals": ", ".join(signals) if signals else "-",
                "Action / Flag": action,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty and "Value ($)" in out.columns:
        out = out.sort_values("Value ($)", ascending=False, na_position="last").reset_index(
            drop=True
        )
    return out


def plot_scan_dashboard(scan_df: pd.DataFrame, output_path: Path) -> Path:
    """Create a 2-panel visual dashboard of portfolio P&L and swing technical health."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid = scan_df.dropna(subset=["Close"]).copy()
    if valid.empty:
        return output_path

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.5), dpi=140)

    # Panel 1: Unrealized P&L (%) sorted
    pnl_df = valid.dropna(subset=["PnL (%)"]).sort_values("PnL (%)", ascending=True)
    colors1 = ["#10B981" if v >= 0 else "#EF4444" for v in pnl_df["PnL (%)"]]
    ax1.barh(pnl_df["Symbol"], pnl_df["PnL (%)"], color=colors1, alpha=0.88)
    ax1.axvline(0, color="#334155", linewidth=1.0)
    ax1.set_title("Unrealized P&L (%) vs. INDmoney Avg Cost", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Unrealized P&L (%)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for idx, (_, r) in enumerate(pnl_df.iterrows()):
        val = r["PnL (%)"]
        offset = 1.0 if val >= 0 else -1.0
        ha = "left" if val >= 0 else "right"
        ax1.text(val + offset, idx, f"{val:+.1f}%", va="center", ha=ha, fontsize=8)

    # Panel 2: Swing positioning scatter (Distance from EMA20 vs RSI(14))
    sc_df = valid.dropna(subset=["vs EMA20 (%)", "RSI(14)"])
    trend_colors = {
        "STRONG UP": "#10B981",
        "UPTREND": "#3B82F6",
        "MIXED / CHOP": "#F59E0B",
        "DOWNTREND": "#EF4444",
    }
    sizes = np.clip(sc_df["Value ($)"].fillna(500) / 8.0, 50, 380)
    c_list = [trend_colors.get(t, "#64748B") for t in sc_df["Trend"]]

    ax2.scatter(
        sc_df["vs EMA20 (%)"],
        sc_df["RSI(14)"],
        s=sizes,
        c=c_list,
        alpha=0.82,
        edgecolors="#0F172A",
        linewidths=0.7,
    )
    ax2.axhline(70, color="#EF4444", linestyle="--", linewidth=0.9, alpha=0.7, label="Overbought (RSI 70)")
    ax2.axhline(35, color="#10B981", linestyle="--", linewidth=0.9, alpha=0.7, label="Oversold (RSI 35)")
    ax2.axvline(0, color="#64748B", linestyle=":", linewidth=1.0, label="EMA(20)")

    for _, r in sc_df.iterrows():
        ax2.annotate(
            r["Symbol"],
            (r["vs EMA20 (%)"], r["RSI(14)"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
        )

    ax2.set_title("Swing Health Map (Bubble Size = Position Value)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Distance from EMA(20) (%)")
    ax2.set_ylabel("RSI(14)")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Custom legend for trend colors
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=8, label=lbl)
        for lbl, col in trend_colors.items()
    ]
    ax2.legend(handles=handles, loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle("INDmoney US Portfolio — Live Swing Signal Scanner", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run live swing trading signal scan on INDmoney US portfolio."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("reports/indmoney_us_holdings.csv"),
        help="Path to INDmoney US holdings CSV (used if --refresh-indmoney is not set)",
    )
    parser.add_argument(
        "--refresh-indmoney",
        action="store_true",
        help="Fetch fresh holdings directly from INDmoney API before scanning",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Output directory for live_swing_scan.csv and live_swing_scan.png",
    )
    args = parser.parse_args(argv)

    if args.refresh_indmoney or not args.csv.exists():
        client = INDmoneyClient()
        holdings_df = client.get_us_holdings(is_active=True)
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        holdings_df.to_csv(args.csv, index=False)
    else:
        holdings_df = pd.read_csv(args.csv)

    tickers = holdings_df["symbol"].astype(str).tolist()
    print(f"Scanning {len(tickers)} US holdings via live yfinance OHLCV...")
    history = fetch_live_history(tickers)
    print(f"Fetched live history for {len(history)}/{len(tickers)} tickers.\n")

    scan_df = scan_portfolio(holdings_df, history)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.output_dir / "live_swing_scan.csv"
    png_out = args.output_dir / "live_swing_scan.png"
    scan_df.to_csv(csv_out, index=False)
    plot_scan_dashboard(scan_df, png_out)

    display_cols = [
        "Symbol",
        "Last Date",
        "Close",
        "Avg Cost",
        "PnL (%)",
        "Trend",
        "RSI(14)",
        "ADX(14)",
        "vs EMA20 (%)",
        "Trail Stop",
        "Stop Dist (%)",
        "Active Signals",
        "Action / Flag",
    ]
    print(scan_df[display_cols].to_string(index=False))

    tot_inv = holdings_df["invested_amount"].sum()
    tot_val = scan_df["Value ($)"].sum()
    priced_inv = holdings_df.loc[
        holdings_df["symbol"].isin(scan_df.dropna(subset=["Close"])["Symbol"]),
        "invested_amount",
    ].sum()
    if priced_inv > 0:
        tot_pnl = tot_val - priced_inv
        tot_pnl_pct = (tot_pnl / priced_inv) * 100.0
        print(
            f"\nPriced Holdings Value: ${tot_val:,.2f} vs Cost ${priced_inv:,.2f} "
            f"(Unrealized P&L: ${tot_pnl:+,.2f} / {tot_pnl_pct:+.2f}%)"
        )
    print(f"Saved scan CSV:   {csv_out}")
    print(f"Saved dashboard:  {png_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
