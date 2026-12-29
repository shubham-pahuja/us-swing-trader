"""Vectorized technical indicators for US equity swing trading strategies."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range using High, Low, and previous Close."""
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range using Wilder's smoothing."""
    tr = true_range(df)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi_val = 100.0 - (100.0 / (1.0 + rs))
    return rsi_val.fillna(100.0).where(avg_gain.notna(), np.nan)


def bollinger_bands(
    series: pd.Series, period: int = 20, std_dev: float = 2.0
) -> pd.DataFrame:
    """Bollinger Bands (middle, upper, lower, bandwidth, pct_b)."""
    middle = sma(series, period)
    std = series.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    bandwidth = (upper - lower) / middle.replace(0.0, np.nan)
    pct_b = (series - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame(
        {
            "bb_mid": middle,
            "bb_upper": upper,
            "bb_lower": lower,
            "bb_bandwidth": bandwidth,
            "bb_pct_b": pct_b,
        },
        index=series.index,
    )


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average Directional Index (ADX, +DI, -DI) with Wilder's smoothing."""
    high_diff = df["High"].diff()
    low_diff = -df["Low"].diff()

    plus_dm = pd.Series(
        np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0.0),
        index=df.index,
    )

    tr = true_range(df)
    smoothed_tr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    smoothed_plus_dm = plus_dm.ewm(
        alpha=1.0 / period, adjust=False, min_periods=period
    ).mean()
    smoothed_minus_dm = minus_dm.ewm(
        alpha=1.0 / period, adjust=False, min_periods=period
    ).mean()

    plus_di = 100.0 * (smoothed_plus_dm / smoothed_tr.replace(0.0, np.nan))
    minus_di = 100.0 * (smoothed_minus_dm / smoothed_tr.replace(0.0, np.nan))

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx_val = dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    return pd.DataFrame(
        {"adx": adx_val, "plus_di": plus_di, "minus_di": minus_di},
        index=df.index,
    )


def supertrend(
    df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
) -> pd.DataFrame:
    """Supertrend indicator returning trend line and direction (+1 bullish, -1 bearish)."""
    hl2 = (df["High"] + df["Low"]) / 2.0
    atr_val = atr(df, period)

    basic_upper = (hl2 + multiplier * atr_val).to_numpy()
    basic_lower = (hl2 - multiplier * atr_val).to_numpy()
    close = df["Close"].to_numpy()

    n = len(df)
    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    st_line = np.full(n, np.nan)
    direction = np.zeros(n, dtype=int)

    first_valid = int(np.argmax(~np.isnan(basic_upper))) if np.any(~np.isnan(basic_upper)) else n
    if first_valid >= n:
        return pd.DataFrame(
            {"supertrend": st_line, "st_direction": direction}, index=df.index
        )

    final_upper[first_valid] = basic_upper[first_valid]
    final_lower[first_valid] = basic_lower[first_valid]
    direction[first_valid] = 1
    st_line[first_valid] = final_lower[first_valid]

    for i in range(first_valid + 1, n):
        if np.isnan(basic_upper[i]):
            continue

        if basic_upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if basic_lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if close[i] < final_lower[i]:
                direction[i] = -1
                st_line[i] = final_upper[i]
            else:
                direction[i] = 1
                st_line[i] = final_lower[i]
        else:
            if close[i] > final_upper[i]:
                direction[i] = 1
                st_line[i] = final_lower[i]
            else:
                direction[i] = -1
                st_line[i] = final_upper[i]

    return pd.DataFrame(
        {"supertrend": st_line, "st_direction": direction}, index=df.index
    )


def donchian_channel(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Donchian Channel shifted by 1 bar so breakouts compare against prior N highs/lows."""
    upper = df["High"].shift(1).rolling(window=period, min_periods=period).max()
    lower = df["Low"].shift(1).rolling(window=period, min_periods=period).min()
    middle = (upper + lower) / 2.0
    return pd.DataFrame(
        {"dc_upper": upper, "dc_lower": lower, "dc_mid": middle}, index=df.index
    )


def relative_volume(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Current volume divided by its trailing N-day average."""
    avg_vol = df["Volume"].rolling(window=period, min_periods=period).mean()
    return df["Volume"] / avg_vol.replace(0.0, np.nan)


def pct_from_rolling_high(series: pd.Series, period: int = 252) -> pd.Series:
    """Percentage distance below the trailing N-bar high (0.0 at new highs, -0.10 at 10% below)."""
    rolling_hi = series.rolling(window=period, min_periods=min(period, 60)).max()
    return (series / rolling_hi.replace(0.0, np.nan)) - 1.0


def vcp_contraction_ratio(df: pd.DataFrame, short_atr: int = 10, long_atr: int = 50) -> pd.Series:
    """Volatility Contraction Pattern (VCP) ratio: ATR(short) / ATR(long).

    Values < 0.80 indicate tight volatility dry-up (classic Minervini VCP coil).
    """
    short_a = atr(df, short_atr)
    long_a = atr(df, long_atr)
    return short_a / long_a.replace(0.0, np.nan)


def weekly_trend_state(df: pd.DataFrame) -> str:
    """Multi-timeframe Weekly trend check (Weekly Close vs 10W and 30W EMA).

    Returns 'BULL', 'BEAR', or 'NEUTRAL'.
    """
    if len(df) < 50:
        return "NEUTRAL"
    weekly_close = df["Close"].resample("W-FRI").last().dropna()
    if len(weekly_close) < 12:
        return "NEUTRAL"
    w_ema10 = weekly_close.ewm(span=10, adjust=False).mean().iloc[-1]
    w_ema30 = weekly_close.ewm(span=min(30, len(weekly_close)), adjust=False).mean().iloc[-1]
    last_w = float(weekly_close.iloc[-1])
    if last_w > w_ema10 and last_w > w_ema30 and w_ema10 >= w_ema30 * 0.99:
        return "BULL"
    if last_w < w_ema10 and last_w < w_ema30:
        return "BEAR"
    return "NEUTRAL"


def relative_strength_vs_benchmark(
    stock_close: pd.Series,
    bench_close: Optional[pd.Series],
) -> float:
    """Composite 3M (60%) + 6M (40%) excess return vs benchmark (e.g., SPY) in %."""
    if bench_close is None or len(stock_close) < 65 or len(bench_close) < 65:
        return 0.0
    aligned = pd.concat([stock_close.rename("s"), bench_close.rename("b")], axis=1).dropna()
    if len(aligned) < 65:
        return 0.0

    r3_s = (aligned["s"].iloc[-1] / aligned["s"].iloc[-63] - 1.0) * 100.0
    r3_b = (aligned["b"].iloc[-1] / aligned["b"].iloc[-63] - 1.0) * 100.0
    rs_3m = r3_s - r3_b

    if len(aligned) >= 127:
        r6_s = (aligned["s"].iloc[-1] / aligned["s"].iloc[-126] - 1.0) * 100.0
        r6_b = (aligned["b"].iloc[-1] / aligned["b"].iloc[-126] - 1.0) * 100.0
        rs_6m = r6_s - r6_b
        return float(round(0.6 * rs_3m + 0.4 * rs_6m, 1))
    return float(round(rs_3m, 1))

