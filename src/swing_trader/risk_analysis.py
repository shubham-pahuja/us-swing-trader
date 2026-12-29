"""Portfolio correlation, beta, and sector concentration risk analyzer."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swing_trader.scanner import fetch_live_history

THEME_MAP: Dict[str, str] = {
    "NVDA": "AI / Semiconductors",
    "MU": "AI / Semiconductors",
    "AVGO": "AI / Semiconductors",
    "TSM": "AI / Semiconductors",
    "AMD": "AI / Semiconductors",
    "QCOM": "AI / Semiconductors",
    "DRAM": "AI / Semiconductors",
    "SNDK": "AI / Semiconductors",
    "ANET": "AI Infra / Optics / Power",
    "VRT": "AI Infra / Optics / Power",
    "COHR": "AI Infra / Optics / Power",
    "LITE": "AI Infra / Optics / Power",
    "STRL": "AI Infra / Optics / Power",
    "NBIS": "AI Infra / Optics / Power",
    "AIPO": "AI Infra / Optics / Power",
    "AMZN": "Mega-Cap Tech / Internet",
    "META": "Mega-Cap Tech / Internet",
    "TSLA": "Mega-Cap Tech / Internet",
    "RDDT": "Mega-Cap Tech / Internet",
    "ASTS": "Space & Satellite",
    "SPCX": "Space & Satellite",
    "IYW": "Tech / Cyber ETFs",
    "CIBR": "Tech / Cyber ETFs",
}


def compute_portfolio_risk(
    holdings_df: pd.DataFrame,
    history: Dict[str, pd.DataFrame],
    lookback_bars: int = 252,
) -> dict:
    """Compute weighted portfolio volatility, SPY/QQQ beta, theme exposure, and correlations."""
    # Build aligned daily returns matrix
    close_cols: Dict[str, pd.Series] = {}
    for sym, df in history.items():
        if len(df) >= 30:
            close_cols[sym] = df["Close"].tail(lookback_bars)

    prices = pd.DataFrame(close_cols).sort_index()
    returns = prices.pct_change().dropna(how="all")

    # Compute current market weights for holdings present in prices
    weights_map: Dict[str, float] = {}
    theme_weights: Dict[str, float] = {}
    total_val = 0.0
    for _, row in holdings_df.iterrows():
        sym = str(row["symbol"]).upper().strip()
        if sym not in prices.columns:
            continue
        last_px = float(prices[sym].dropna().iloc[-1])
        qty = float(row.get("quantity", 0.0) or 0.0)
        val = qty * last_px
        weights_map[sym] = val
        total_val += val

    for sym in list(weights_map.keys()):
        weights_map[sym] = weights_map[sym] / total_val if total_val > 0 else 0.0
        theme = THEME_MAP.get(sym, "Other")
        theme_weights[theme] = theme_weights.get(theme, 0.0) + weights_map[sym]

    holding_syms = [s for s in weights_map.keys() if s in returns.columns]
    h_ret = returns[holding_syms].fillna(0.0)
    w_vec = np.array([weights_map[s] for s in holding_syms])

    port_ret = h_ret.to_numpy() @ w_vec
    port_series = pd.Series(port_ret, index=h_ret.index, name="Portfolio")

    ann_vol = float(port_series.std() * np.sqrt(252) * 100.0)
    cum = (1.0 + port_series).cumprod()
    max_dd = float(((cum / cum.cummax()) - 1.0).min() * 100.0)

    # Beta vs SPY and QQQ
    betas: Dict[str, float] = {}
    bench_vols: Dict[str, float] = {}
    for bench in ("SPY", "QQQ"):
        if bench in returns.columns:
            aligned = pd.concat([port_series, returns[bench]], axis=1).dropna()
            if len(aligned) > 20 and aligned[bench].var() > 0:
                cov = aligned["Portfolio"].cov(aligned[bench])
                betas[bench] = float(cov / aligned[bench].var())
                bench_vols[bench] = float(aligned[bench].std() * np.sqrt(252) * 100.0)

    # Pairwise correlation matrix across holdings
    corr = returns[holding_syms].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    upper_vals = corr.where(mask).stack().dropna()
    avg_corr = float(upper_vals.mean()) if len(upper_vals) > 0 else 0.0

    # Top correlated pairs
    top_pairs = (
        upper_vals.sort_values(ascending=False)
        .head(10)
        .reset_index()
        .rename(columns={"level_0": "Ticker A", "level_1": "Ticker B", 0: "Correlation"})
    )

    # Herfindahl-Hirschman Index (HHI) and effective number of positions
    hhi = float(np.sum(w_vec**2))
    eff_n = 1.0 / hhi if hhi > 0 else 0.0

    return {
        "total_value": total_val,
        "ann_vol_pct": ann_vol,
        "max_dd_1y_pct": max_dd,
        "betas": betas,
        "bench_vols": bench_vols,
        "avg_pairwise_corr": avg_corr,
        "effective_positions": eff_n,
        "theme_weights": dict(sorted(theme_weights.items(), key=lambda kv: kv[1], reverse=True)),
        "corr_matrix": corr,
        "top_pairs": top_pairs,
    }


def plot_risk_dashboard(risk: dict, output_path: Path) -> Path:
    """Plot correlation heatmap + theme concentration bar chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    corr: pd.DataFrame = risk["corr_matrix"]
    themes: Dict[str, float] = risk["theme_weights"]

    fig = plt.figure(figsize=(17, 7.5), dpi=140)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.52)

    ax_hm = fig.add_subplot(gs[0, 0])
    im = ax_hm.imshow(corr.values, cmap="RdYlBu_r", vmin=-0.2, vmax=1.0, aspect="auto")
    ticks = np.arange(len(corr.columns))
    ax_hm.set_xticks(ticks)
    ax_hm.set_yticks(ticks)
    ax_hm.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax_hm.set_yticklabels(corr.index, fontsize=8)
    ax_hm.set_title(
        f"1-Year Return Correlation Matrix (Avg Pairwise Corr: {risk['avg_pairwise_corr']:.2f})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.03)
    cbar.set_label("Correlation", fontsize=9)

    ax_th = fig.add_subplot(gs[0, 1])
    labels = list(themes.keys())[::-1]
    vals = [themes[k] * 100.0 for k in labels]
    colors = ["#2563EB", "#7C3AED", "#10B981", "#F59E0B", "#EC4899", "#64748B"][: len(labels)]
    bars = ax_th.barh(labels, vals, color=colors[::-1], alpha=0.88)
    ax_th.set_title("Portfolio Theme Concentration (% of Market Value)", fontsize=11.5, fontweight="bold")
    ax_th.set_xlabel("Portfolio Weight (%)")
    ax_th.set_xlim(0, max(vals) * 1.22 if vals else 100)
    ax_th.grid(True, axis="x", linestyle="--", alpha=0.3)
    ax_th.spines["top"].set_visible(False)
    ax_th.spines["right"].set_visible(False)
    for bar, v in zip(bars, vals):
        ax_th.text(
            v + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    spy_beta = risk["betas"].get("SPY", np.nan)
    qqq_beta = risk["betas"].get("QQQ", np.nan)
    fig.suptitle(
        f"INDmoney US Portfolio Risk Profile — Ann. Vol: {risk['ann_vol_pct']:.1f}% | "
        f"Beta vs SPY: {spy_beta:.2f} | Beta vs QQQ: {qqq_beta:.2f} | "
        f"1Y Max DD: {risk['max_dd_1y_pct']:.1f}%",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute portfolio correlation, beta, and theme concentration."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("reports/indmoney_us_holdings.csv"),
        help="Path to INDmoney US holdings CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Output directory for correlation heatmap and risk CSVs",
    )
    args = parser.parse_args(argv)

    holdings_df = pd.read_csv(args.csv)
    tickers = holdings_df["symbol"].astype(str).tolist() + ["SPY", "QQQ"]
    history = fetch_live_history(tickers, lookback_days=420)
    risk = compute_portfolio_risk(holdings_df, history)

    print("=== INDmoney US Portfolio Risk & Concentration Summary (1Y) ===")
    print(f"Portfolio Market Value:      ${risk['total_value']:,.2f}")
    print(f"Annualized Volatility:       {risk['ann_vol_pct']:.1f}%")
    if "SPY" in risk["betas"]:
        print(
            f"Beta vs SPY:                 {risk['betas']['SPY']:.2f} "
            f"(SPY Vol: {risk['bench_vols']['SPY']:.1f}%)"
        )
    if "QQQ" in risk["betas"]:
        print(
            f"Beta vs QQQ:                 {risk['betas']['QQQ']:.2f} "
            f"(QQQ Vol: {risk['bench_vols']['QQQ']:.1f}%)"
        )
    print(f"1-Year Portfolio Max DD:     {risk['max_dd_1y_pct']:.1f}%")
    print(f"Avg Pairwise Correlation:    {risk['avg_pairwise_corr']:.2f}")
    print(f"Effective # of Positions:    {risk['effective_positions']:.1f} (out of {len(holdings_df)})")

    print("\n=== Theme Concentration ===")
    for theme, w in risk["theme_weights"].items():
        print(f"  {theme:<28} {w * 100:5.1f}%")

    print("\n=== Top 10 Most Correlated Pairs ===")
    print(risk["top_pairs"].to_string(index=False))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    risk["corr_matrix"].to_csv(args.output_dir / "portfolio_correlation.csv")
    chart_path = plot_risk_dashboard(risk, args.output_dir / "portfolio_risk_dashboard.png")
    print(f"\nSaved risk dashboard: {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
