"""Self-learning feedback loop for the US Equities Swing Trading Agent.

Tracks daily Top-N agent picks in `state/predictions_log.jsonl`, grades matured
predictions against actual 5-trading-day forward market outcomes, diagnoses
mistake patterns (overbought chases, weak-ADX chop, low-volume breakouts,
repeat-offender tickers), and updates bounded adaptive weights in
`state/weights.json` for future scans.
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

from swing_trader.scanner import fetch_live_history

DEFAULT_STATE_DIR = Path("state")
EVAL_HORIZON_BARS = 5  # Evaluate swing picks after 5 trading days
LEARNING_RATE = 0.08


@dataclass
class LearnedWeights:
    """Bounded adaptive weights learned from historical pick outcomes."""

    version: int = 1
    updated_at: str = ""
    total_evaluated: int = 0
    total_wins: int = 0
    total_mistakes: int = 0
    rolling_hit_rate_pct: float = 0.0
    rolling_avg_r: float = 0.0
    strategy_multipliers: Dict[str, float] = field(
        default_factory=lambda: {
            "Breakout Momentum": 1.0,
            "Trend Pullback": 1.0,
            "Mean Reversion": 1.0,
            "Breakout Watch": 1.0,
            "Avoid / Short Breakdown": 1.0,
            "Deep Oversold Bounce Watch": 1.0,
        }
    )
    feature_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "adx_scale": 0.45,
            "proximity_52w_scale": 0.60,
            "rel_vol_scale": 6.0,
            "overbought_penalty": 10.0,
            "above_200_bonus": 12.0,
        }
    )
    ticker_adjustments: Dict[str, float] = field(default_factory=dict)
    recent_lessons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LearnedWeights":
        base = cls()
        for k in (
            "version",
            "updated_at",
            "total_evaluated",
            "total_wins",
            "total_mistakes",
            "rolling_hit_rate_pct",
            "rolling_avg_r",
        ):
            if k in data:
                setattr(base, k, data[k])
        if "strategy_multipliers" in data:
            base.strategy_multipliers.update(data["strategy_multipliers"])
        if "feature_weights" in data:
            base.feature_weights.update(data["feature_weights"])
        if "ticker_adjustments" in data:
            base.ticker_adjustments = dict(data["ticker_adjustments"])
        if "recent_lessons" in data:
            base.recent_lessons = list(data["recent_lessons"])[-10:]
        return base


def _clamp(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


def load_weights(state_dir: Path = DEFAULT_STATE_DIR) -> LearnedWeights:
    """Load persisted adaptive weights, or return clean defaults."""
    path = state_dir / "weights.json"
    if not path.exists():
        return LearnedWeights()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return LearnedWeights.from_dict(raw)
    except Exception:
        return LearnedWeights()


def save_weights(weights: LearnedWeights, state_dir: Path = DEFAULT_STATE_DIR) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "weights.json"
    weights.updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    path.write_text(json.dumps(weights.to_dict(), indent=2), encoding="utf-8")
    return path


def load_predictions_log(state_dir: Path = DEFAULT_STATE_DIR) -> List[Dict[str, Any]]:
    path = state_dir / "predictions_log.jsonl"
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            continue
    return records


def save_predictions_log(
    records: List[Dict[str, Any]], state_dir: Path = DEFAULT_STATE_DIR
) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "predictions_log.jsonl"
    content = "\n".join(json.dumps(r) for r in records) + ("\n" if records else "")
    path.write_text(content, encoding="utf-8")
    return path


def log_daily_picks(
    picks: Dict[str, List[Any]],
    state_dir: Path = DEFAULT_STATE_DIR,
) -> int:
    """Append today's Top-N picks to predictions_log.jsonl (deduplicated by date+symbol)."""
    existing = load_predictions_log(state_dir)
    seen = {(r.get("signal_date"), r.get("symbol")) for r in existing}
    added = 0

    for cat, items in picks.items():
        for c in items:
            row = asdict(c) if hasattr(c, "__dataclass_fields__") else dict(c)
            sig_date = row.get("last_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d")
            sym = str(row["symbol"]).upper()
            if (sig_date, sym) in seen:
                continue
            existing.append(
                {
                    "signal_date": sig_date,
                    "symbol": sym,
                    "category": cat,
                    "best_strategy": row.get("best_strategy", ""),
                    "signal_status": row.get("signal_status", ""),
                    "score": float(row.get("score", 50.0)),
                    "entry_close": float(row.get("close", 0.0)),
                    "stop_or_invalidation": float(row.get("stop_or_invalidation", 0.0)),
                    "rsi_14": float(row.get("rsi_14", 50.0)),
                    "adx_14": float(row.get("adx_14", 20.0)),
                    "rel_vol": float(row.get("rel_vol", 1.0)),
                    "vs_52w_high_pct": float(row.get("vs_52w_high_pct", 0.0)),
                    "evaluated": False,
                    "outcome": None,
                    "forward_return_pct": None,
                    "r_multiple": None,
                    "mistake_reason": None,
                }
            )
            seen.add((sig_date, sym))
            added += 1

    # Keep rolling last 2000 prediction rows so repo stays compact
    save_predictions_log(existing[-2000:], state_dir)
    return added


def _grade_single_prediction(
    rec: Dict[str, Any],
    df: pd.DataFrame,
    horizon_bars: int = EVAL_HORIZON_BARS,
) -> Optional[Dict[str, Any]]:
    """Grade one prediction using actual bars strictly after signal_date."""
    sig_ts = pd.Timestamp(rec["signal_date"])
    future = df[df.index > sig_ts]
    if len(future) < horizon_bars:
        return None  # Not matured yet

    window = future.iloc[:horizon_bars]
    entry_px = float(window["Open"].iloc[0])  # Next-bar open fill (no lookahead)
    exit_px = float(window["Close"].iloc[-1])
    stop_px = float(rec.get("stop_or_invalidation", 0.0))
    cat = rec.get("category", "Uptrend")

    if entry_px <= 0:
        return None

    if cat in ("Uptrend", "Mixed"):
        risk = max(entry_px - stop_px, entry_px * 0.02)
        stopped_out = bool((window["Low"] <= stop_px).any()) if stop_px > 0 and stop_px < entry_px else False
        if stopped_out:
            fwd_ret = ((stop_px / entry_px) - 1.0) * 100.0
            r_mult = -1.0
            outcome = "MISTAKE"
        else:
            fwd_ret = ((exit_px / entry_px) - 1.0) * 100.0
            r_mult = (exit_px - entry_px) / risk
            if r_mult >= 0.30 or fwd_ret >= 1.5:
                outcome = "WIN"
            elif r_mult <= -0.35 or fwd_ret <= -2.0:
                outcome = "MISTAKE"
            else:
                outcome = "FLAT"
    else:  # Downtrend alert: WIN if stock dropped or stayed below invalidation
        inval = stop_px if stop_px > entry_px else entry_px * 1.05
        risk = max(inval - entry_px, entry_px * 0.03)
        fwd_ret = ((exit_px / entry_px) - 1.0) * 100.0
        reclaimed = bool(exit_px >= inval) or fwd_ret >= 4.0
        if reclaimed:
            r_mult = -(exit_px - entry_px) / risk
            outcome = "MISTAKE"
        elif fwd_ret <= -1.0:
            r_mult = (entry_px - exit_px) / risk
            outcome = "WIN"
        else:
            r_mult = (entry_px - exit_px) / risk
            outcome = "FLAT"

    # Diagnose root cause of mistakes
    mistake_reason: Optional[str] = None
    if outcome == "MISTAKE":
        reasons: List[str] = []
        if cat in ("Uptrend", "Mixed"):
            if float(rec.get("rsi_14", 50.0)) >= 68.0:
                reasons.append("chased_overbought_rsi")
            if float(rec.get("adx_14", 20.0)) < 18.0:
                reasons.append("weak_adx_chop")
            if float(rec.get("rel_vol", 1.0)) < 1.15 and "Breakout" in rec.get("best_strategy", ""):
                reasons.append("low_volume_breakout")
            if not reasons:
                reasons.append("stop_out_or_reversal")
        else:
            reasons.append("false_bearish_reversal")
        mistake_reason = ",".join(reasons)

    return {
        "outcome": outcome,
        "forward_return_pct": round(fwd_ret, 2),
        "r_multiple": round(float(r_mult), 2),
        "mistake_reason": mistake_reason,
    }


def run_learning_cycle(
    history: Dict[str, pd.DataFrame],
    state_dir: Path = DEFAULT_STATE_DIR,
    horizon_bars: int = EVAL_HORIZON_BARS,
) -> Dict[str, Any]:
    """Evaluate matured predictions, diagnose mistakes, and update adaptive weights."""
    records = load_predictions_log(state_dir)
    weights = load_weights(state_dir)

    newly_evaluated: List[Dict[str, Any]] = []
    for rec in records:
        if rec.get("evaluated"):
            continue
        sym = rec.get("symbol", "")
        df = history.get(sym)
        if df is None or df.empty:
            continue
        graded = _grade_single_prediction(rec, df, horizon_bars=horizon_bars)
        if graded is None:
            continue
        rec["evaluated"] = True
        rec.update(graded)
        newly_evaluated.append(rec)

    lessons: List[str] = []

    # Gentle mean-reversion decay on old ticker penalties each cycle
    for sym in list(weights.ticker_adjustments.keys()):
        decayed = round(weights.ticker_adjustments[sym] * 0.85, 2)
        if abs(decayed) < 0.5:
            del weights.ticker_adjustments[sym]
        else:
            weights.ticker_adjustments[sym] = decayed

    # Apply online updates from newly evaluated picks
    for rec in newly_evaluated:
        strat = rec.get("best_strategy", "")
        sym = rec.get("symbol", "")
        outcome = rec["outcome"]
        r_mult = float(rec["r_multiple"])
        reason = rec.get("mistake_reason") or ""

        if strat in weights.strategy_multipliers:
            cur = weights.strategy_multipliers[strat]
            target = 1.0 + _clamp(r_mult * 0.15, -0.35, 0.35)
            weights.strategy_multipliers[strat] = round(
                _clamp(cur * (1.0 - LEARNING_RATE) + target * LEARNING_RATE, 0.55, 1.45),
                3,
            )

        if outcome == "MISTAKE":
            # Penalize repeat false-signal tickers temporarily
            cur_adj = weights.ticker_adjustments.get(sym, 0.0)
            weights.ticker_adjustments[sym] = round(_clamp(cur_adj - 4.0, -12.0, 6.0), 2)

            if "chased_overbought_rsi" in reason:
                weights.feature_weights["overbought_penalty"] = round(
                    _clamp(weights.feature_weights["overbought_penalty"] + 0.8, 6.0, 20.0), 2
                )
            if "weak_adx_chop" in reason:
                weights.feature_weights["adx_scale"] = round(
                    _clamp(weights.feature_weights["adx_scale"] + 0.03, 0.25, 0.85), 3
                )
            if "low_volume_breakout" in reason:
                weights.feature_weights["rel_vol_scale"] = round(
                    _clamp(weights.feature_weights["rel_vol_scale"] + 0.4, 3.0, 12.0), 2
                )

            lessons.append(
                f"{rec['signal_date']} {sym} ({strat}): {r_mult:+.2f}R ({rec['forward_return_pct']:+.1f}%) — "
                f"mistake [{reason}]; adjusted strategy mult & penalty."
            )
        elif outcome == "WIN":
            cur_adj = weights.ticker_adjustments.get(sym, 0.0)
            if cur_adj < 0:
                weights.ticker_adjustments[sym] = round(_clamp(cur_adj + 2.5, -12.0, 6.0), 2)

    # Recompute rolling stats across all evaluated records (last 100)
    all_eval = [r for r in records if r.get("evaluated")]
    recent_eval = all_eval[-100:]
    weights.total_evaluated = len(all_eval)
    weights.total_wins = sum(1 for r in all_eval if r.get("outcome") == "WIN")
    weights.total_mistakes = sum(1 for r in all_eval if r.get("outcome") == "MISTAKE")
    if recent_eval:
        wins_rec = sum(1 for r in recent_eval if r.get("outcome") == "WIN")
        decisive = sum(1 for r in recent_eval if r.get("outcome") in ("WIN", "MISTAKE"))
        weights.rolling_hit_rate_pct = round(
            (wins_rec / decisive * 100.0) if decisive > 0 else 0.0, 1
        )
        weights.rolling_avg_r = round(
            float(np.mean([float(r.get("r_multiple", 0.0)) for r in recent_eval])), 2
        )

    if lessons:
        weights.recent_lessons = (weights.recent_lessons + lessons)[-8:]

    save_predictions_log(records, state_dir)
    save_weights(weights, state_dir)

    # Append summary row to learning_history.jsonl when new evaluations occur
    if newly_evaluated:
        hist_path = state_dir / "learning_history.jsonl"
        hist_row = {
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "newly_evaluated": len(newly_evaluated),
            "new_wins": sum(1 for r in newly_evaluated if r["outcome"] == "WIN"),
            "new_mistakes": sum(1 for r in newly_evaluated if r["outcome"] == "MISTAKE"),
            "rolling_hit_rate_pct": weights.rolling_hit_rate_pct,
            "rolling_avg_r": weights.rolling_avg_r,
            "strategy_multipliers": weights.strategy_multipliers,
        }
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(hist_row) + "\n")

    return {
        "newly_evaluated": len(newly_evaluated),
        "total_evaluated": weights.total_evaluated,
        "rolling_hit_rate_pct": weights.rolling_hit_rate_pct,
        "rolling_avg_r": weights.rolling_avg_r,
        "new_lessons": lessons,
        "weights": weights,
    }


def format_learning_markdown(weights: LearnedWeights) -> str:
    """Format a concise Markdown feedback-loop summary for the daily brief."""
    lines = [
        "## Self-Learning Feedback Loop Status",
        f"- **Evaluated Picks (5-Day Horizon):** {weights.total_evaluated} "
        f"(Wins: {weights.total_wins} | Mistakes: {weights.total_mistakes})",
        f"- **Rolling Decisive Hit Rate:** {weights.rolling_hit_rate_pct:.1f}% | "
        f"**Rolling Avg Expectancy:** {weights.rolling_avg_r:+.2f}R",
        "- **Learned Strategy Multipliers:** "
        + ", ".join(f"`{k}`: {v:.2f}x" for k, v in weights.strategy_multipliers.items()),
    ]
    if weights.ticker_adjustments:
        penalties = sorted(weights.ticker_adjustments.items(), key=lambda kv: kv[1])[:6]
        lines.append(
            "- **Active Ticker Cooldown Adjustments:** "
            + ", ".join(f"`{s}` ({v:+.1f} pts)" for s, v in penalties)
        )
    if weights.recent_lessons:
        lines.append("\n### Recent Mistake Audits & Adjustments")
        for lesson in weights.recent_lessons[-5:]:
            lines.append(f"- {lesson}")
    else:
        lines.append(
            "- *Collecting initial 5-trading-day forward outcomes; automatic weight updates begin as soon as logged picks mature.*"
        )
    lines.append("")
    return "\n".join(lines)


def calibrate_weights_walkforward(
    history: Dict[str, pd.DataFrame],
    state_dir: Path = DEFAULT_STATE_DIR,
    horizon_bars: int = EVAL_HORIZON_BARS,
) -> Dict[str, Any]:
    """Seed state/weights.json via 2-year walk-forward out-of-sample signal grading.

    Evaluates non-overlapping historical triggers across Trend Pullback,
    Breakout Momentum, and Mean Reversion using strict next-bar open execution
    and 5-bar forward outcomes (no lookahead bias).
    """
    from swing_trader.strategies import (
        BreakoutMomentumStrategy,
        MeanReversionStrategy,
        TrendPullbackStrategy,
    )

    strat_objs = [
        ("Trend Pullback", TrendPullbackStrategy()),
        ("Breakout Momentum", BreakoutMomentumStrategy()),
        ("Mean Reversion", MeanReversionStrategy()),
    ]

    strat_r: Dict[str, List[float]] = {name: [] for name, _ in strat_objs}
    strat_wins: Dict[str, int] = {name: 0 for name, _ in strat_objs}
    strat_decisive: Dict[str, int] = {name: 0 for name, _ in strat_objs}
    overbought_mistakes = 0
    low_adx_mistakes = 0
    low_vol_bo_mistakes = 0
    total_mistakes = 0

    for sym, df in history.items():
        if df is None or len(df) < 230:
            continue

        for strat_name, strat in strat_objs:
            sig_df = strat.generate_signals(df)
            entry_mask = sig_df["entry_signal"].fillna(False).to_numpy()
            opens = df["Open"].to_numpy()
            lows = df["Low"].to_numpy()
            closes = df["Close"].to_numpy()
            stops = sig_df["stop_price"].to_numpy()
            rsi14s = sig_df["rsi_14"].to_numpy() if "rsi_14" in sig_df.columns else np.full(len(df), 50.0)
            adxs = sig_df["adx"].to_numpy() if "adx" in sig_df.columns else np.full(len(df), 22.0)
            rvols = sig_df["rel_vol"].to_numpy() if "rel_vol" in sig_df.columns else np.full(len(df), 1.3)

            i = 200
            limit = len(df) - horizon_bars - 1
            while i < limit:
                if not entry_mask[i]:
                    i += 1
                    continue

                entry_px = float(opens[i + 1])
                stop_px = float(stops[i]) if np.isfinite(stops[i]) else entry_px * 0.94
                if entry_px <= 0 or stop_px >= entry_px:
                    i += 1
                    continue

                win_lows = lows[i + 1 : i + 1 + horizon_bars]
                exit_px = float(closes[i + horizon_bars])
                risk = max(entry_px - stop_px, entry_px * 0.02)

                if bool(np.any(win_lows <= stop_px)):
                    r_mult = -1.0
                    fwd_ret = ((stop_px / entry_px) - 1.0) * 100.0
                else:
                    r_mult = (exit_px - entry_px) / risk
                    fwd_ret = ((exit_px / entry_px) - 1.0) * 100.0

                strat_r[strat_name].append(float(r_mult))
                if r_mult >= 0.30 or fwd_ret >= 1.5:
                    strat_wins[strat_name] += 1
                    strat_decisive[strat_name] += 1
                elif r_mult <= -0.35 or fwd_ret <= -2.0:
                    strat_decisive[strat_name] += 1
                    total_mistakes += 1
                    if np.isfinite(rsi14s[i]) and rsi14s[i] >= 68.0:
                        overbought_mistakes += 1
                    if np.isfinite(adxs[i]) and adxs[i] < 18.0:
                        low_adx_mistakes += 1
                    if strat_name == "Breakout Momentum" and np.isfinite(rvols[i]) and rvols[i] < 1.35:
                        low_vol_bo_mistakes += 1

                # Non-overlapping step forward
                i += horizon_bars

    weights = load_weights(state_dir)
    cal_stats: Dict[str, Dict[str, float]] = {}
    total_samples = 0

    for strat_name, r_list in strat_r.items():
        n = len(r_list)
        total_samples += n
        if n < 5:
            continue
        avg_r = float(np.mean(r_list))
        dec = strat_decisive[strat_name]
        hit = (strat_wins[strat_name] / dec * 100.0) if dec > 0 else 50.0
        # Map empirical avg_r & hit rate to bounded multiplier [0.75, 1.30]
        mult = _clamp(1.0 + avg_r * 0.45 + (hit - 50.0) * 0.004, 0.75, 1.30)
        weights.strategy_multipliers[strat_name] = round(mult, 3)
        cal_stats[strat_name] = {
            "samples": n,
            "hit_rate_pct": round(hit, 1),
            "avg_r": round(avg_r, 3),
            "multiplier": round(mult, 3),
        }

    # Tune feature weights from historical mistake ratios
    if total_mistakes > 0:
        ob_rate = overbought_mistakes / total_mistakes
        adx_rate = low_adx_mistakes / total_mistakes
        vol_rate = low_vol_bo_mistakes / total_mistakes
        weights.feature_weights["overbought_penalty"] = round(
            _clamp(10.0 + ob_rate * 8.0, 8.0, 18.0), 2
        )
        weights.feature_weights["adx_scale"] = round(
            _clamp(0.45 + adx_rate * 0.25, 0.35, 0.75), 3
        )
        weights.feature_weights["rel_vol_scale"] = round(
            _clamp(6.0 + vol_rate * 4.0, 4.5, 10.5), 2
        )

    # Record calibration baseline summary without polluting live daily prediction count
    stat_parts = [
        f"{k}: {v['multiplier']:.2f}x ({v['hit_rate_pct']:.0f}% hit, {v['avg_r']:+.2f}R, n={v['samples']})"
        for k, v in cal_stats.items()
    ]
    lesson = (
        f"Walk-forward 2Y calibration ({total_samples} out-of-sample setups): "
        + "; ".join(stat_parts)
    )
    weights.recent_lessons = [
        l for l in weights.recent_lessons if not l.startswith("Walk-forward 2Y calibration")
    ]
    weights.recent_lessons.append(lesson)
    weights.recent_lessons = weights.recent_lessons[-8:]

    save_weights(weights, state_dir)
    return {
        "total_samples": total_samples,
        "cal_stats": cal_stats,
        "weights": weights,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Grade matured swing agent picks and update adaptive learning weights."
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=DEFAULT_STATE_DIR,
        help="Directory holding predictions_log.jsonl and weights.json (default: state/)",
    )
    parser.add_argument(
        "--horizon-bars",
        type=int,
        default=EVAL_HORIZON_BARS,
        help="Trading days before grading a logged pick (default: 5)",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Seed weights.json with a 2-year walk-forward historical calibration over the US universe",
    )
    args = parser.parse_args(argv)

    if args.calibrate:
        from swing_trader.agent import DEFAULT_AGENT_UNIVERSE, load_held_symbols

        held = load_held_symbols(
            Path("reports/indmoney_us_holdings.csv"),
            Path("config/holdings_tickers.json"),
        )
        universe = sorted(set(DEFAULT_AGENT_UNIVERSE) | held)
        print(f"Fetching 2-year history for {len(universe)} stocks for walk-forward calibration...")
        history = fetch_live_history(universe, lookback_days=780)
        res = calibrate_weights_walkforward(
            history, state_dir=args.state_dir, horizon_bars=args.horizon_bars
        )
        print(f"Walk-forward calibration complete across {res['total_samples']} out-of-sample setups:")
        for k, v in res["cal_stats"].items():
            print(
                f"  - {k:<20} mult={v['multiplier']:.3f}x | "
                f"hit={v['hit_rate_pct']:.1f}% | avg_R={v['avg_r']:+.3f}R (n={v['samples']})"
            )
        print(f"Saved calibrated weights to {args.state_dir / 'weights.json'}")
        return 0

    records = load_predictions_log(args.state_dir)
    pending_syms = sorted(
        {r["symbol"] for r in records if not r.get("evaluated") and r.get("symbol")}
    )
    if not pending_syms:
        weights = load_weights(args.state_dir)
        save_weights(weights, args.state_dir)
        print(
            f"No unevaluated predictions pending. Total evaluated so far: {weights.total_evaluated}."
        )
        return 0

    print(f"Fetching live OHLCV for {len(pending_syms)} pending tickers to grade outcomes...")
    history = fetch_live_history(pending_syms, lookback_days=90)
    summary = run_learning_cycle(history, state_dir=args.state_dir, horizon_bars=args.horizon_bars)
    print(
        f"Graded {summary['newly_evaluated']} matured picks "
        f"(Total evaluated: {summary['total_evaluated']} | "
        f"Hit Rate: {summary['rolling_hit_rate_pct']:.1f}% | "
        f"Avg R: {summary['rolling_avg_r']:+.2f}R)"
    )
    for lesson in summary["new_lessons"]:
        print(f"  - Lesson: {lesson}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
