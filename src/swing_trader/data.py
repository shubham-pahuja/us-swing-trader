"""Market data loading with yfinance, local CSV caching, and synthetic fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd


DEFAULT_US_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "JPM", "AVGO"]

# Realistic annualized drift & volatility profiles for synthetic fallback
_SYNTHETIC_PROFILES: Dict[str, tuple[float, float, float]] = {
    "AAPL": (150.0, 0.16, 0.26),
    "MSFT": (280.0, 0.18, 0.25),
    "NVDA": (45.0, 0.35, 0.48),
    "AMZN": (120.0, 0.17, 0.32),
    "META": (210.0, 0.22, 0.38),
    "GOOGL": (115.0, 0.15, 0.28),
    "JPM": (140.0, 0.12, 0.22),
    "AVGO": (80.0, 0.24, 0.34),
    "SPY": (420.0, 0.11, 0.16),
}


def generate_synthetic_ohlcv(
    ticker: str,
    start: str = "2021-01-01",
    end: str = "2025-12-31",
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate realistic multi-regime US equity OHLCV bars for offline testing."""
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    if seed is None:
        seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(ticker.upper())) % (2**31 - 1)
    rng = np.random.default_rng(seed)

    base_price, ann_drift, ann_vol = _SYNTHETIC_PROFILES.get(
        ticker.upper(), (100.0, 0.14, 0.28)
    )
    dt = 1.0 / 252.0
    daily_vol = ann_vol * np.sqrt(dt)
    daily_drift = ann_drift * dt

    # Alternate between bull trend, consolidation, and pullback regimes
    regimes = np.zeros(n, dtype=int)
    regime = 0  # 0=uptrend, 1=chop, 2=pullback
    for i in range(n):
        if i > 0 and rng.random() < 0.025:
            regime = int(rng.choice([0, 1, 2], p=[0.55, 0.25, 0.20]))
        regimes[i] = regime

    close = np.empty(n, dtype=float)
    open_p = np.empty(n, dtype=float)
    high = np.empty(n, dtype=float)
    low = np.empty(n, dtype=float)
    volume = np.empty(n, dtype=float)

    price = base_price
    base_vol = 20_000_000.0
    prev_ret = 0.0

    for i in range(n):
        reg = regimes[i]
        if reg == 0:  # Trending up with mild momentum
            mu = daily_drift * 1.4 + 0.06 * prev_ret
            sigma = daily_vol * 0.90
        elif reg == 1:  # Sideways / mean-reverting chop
            mu = -0.10 * prev_ret
            sigma = daily_vol * 0.85
        else:  # Sharp pullback / elevated vol
            mu = -daily_drift * 1.8
            sigma = daily_vol * 1.35

        gap = rng.normal(0.0, sigma * 0.30)
        intraday_ret = rng.normal(mu, sigma)
        o = price * np.exp(gap)
        c = o * np.exp(intraday_ret)

        spread = abs(rng.normal(0.0, sigma * 0.75))
        h = max(o, c) * (1.0 + spread * rng.uniform(0.3, 1.0))
        l = min(o, c) * (1.0 - spread * rng.uniform(0.3, 1.0))

        # Volume spikes on breakouts and big moves
        vol_mult = 1.0 + 2.5 * min(abs(intraday_ret) / max(daily_vol, 1e-6), 3.0)
        v = base_vol * vol_mult * rng.uniform(0.6, 1.5)

        open_p[i] = round(o, 2)
        high[i] = round(max(h, o, c), 2)
        low[i] = round(max(0.01, min(l, o, c)), 2)
        close[i] = round(max(0.01, c), 2)
        volume[i] = round(v)

        prev_ret = intraday_ret
        price = close[i]

    df = pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure clean OHLCV columns with a timezone-naive DatetimeIndex."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(1, axis=1)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"OHLCV DataFrame missing columns: {missing}")

    out = df[required].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.sort_index()
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0)
    return out


def fetch_ohlcv(
    ticker: str,
    start: str = "2021-01-01",
    end: str = "2025-12-31",
    cache_dir: Optional[Path] = None,
    use_synthetic: bool = False,
    allow_synthetic_fallback: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load daily OHLCV for a US equity ticker.

    Returns (dataframe, source) where source is 'yfinance', 'cache', or 'synthetic'.
    """
    ticker = ticker.upper().strip()
    if use_synthetic:
        return generate_synthetic_ohlcv(ticker, start=start, end=end), "synthetic"

    cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{ticker}_{start}_{end}.csv"
        if cache_path.exists():
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if len(cached) > 0:
                return _normalize_ohlcv(cached), "cache"

    try:
        import yfinance as yf

        raw = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if raw is not None and len(raw) >= 30:
            cleaned = _normalize_ohlcv(raw)
            if cache_path is not None:
                cleaned.to_csv(cache_path)
            return cleaned, "yfinance"
    except Exception:
        pass

    if allow_synthetic_fallback:
        return generate_synthetic_ohlcv(ticker, start=start, end=end), "synthetic"

    raise RuntimeError(f"Failed to download OHLCV data for {ticker} from yfinance.")


def load_universe(
    tickers: Iterable[str],
    start: str = "2021-01-01",
    end: str = "2025-12-31",
    cache_dir: Optional[Path] = None,
    use_synthetic: bool = False,
) -> tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Load OHLCV data for multiple tickers using batch yfinance download + CSV cache."""
    ticker_list = [t.upper().strip() for t in tickers]
    data: Dict[str, pd.DataFrame] = {}
    sources: Dict[str, str] = {}

    if use_synthetic:
        for t in ticker_list:
            data[t] = generate_synthetic_ohlcv(t, start=start, end=end)
            sources[t] = "synthetic"
        return data, sources

    uncached: list[str] = []
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for t in ticker_list:
            cache_path = cache_dir / f"{t}_{start}_{end}.csv"
            if cache_path.exists():
                cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                if len(cached) >= 30:
                    data[t] = _normalize_ohlcv(cached)
                    sources[t] = "cache"
                    continue
            uncached.append(t)
    else:
        uncached = list(ticker_list)

    if uncached:
        try:
            import yfinance as yf

            raw = yf.download(
                uncached,
                start=start,
                end=end,
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=True,
            )
            if raw is not None and not raw.empty:
                if len(uncached) == 1:
                    t = uncached[0]
                    cleaned = _normalize_ohlcv(raw)
                    if len(cleaned) >= 30:
                        data[t] = cleaned
                        sources[t] = "yfinance"
                        if cache_dir is not None:
                            cleaned.to_csv(cache_dir / f"{t}_{start}_{end}.csv")
                else:
                    top_cols = set(raw.columns.get_level_values(0))
                    for t in uncached:
                        if t not in top_cols:
                            continue
                        try:
                            cleaned = _normalize_ohlcv(raw[t])
                            if len(cleaned) >= 30:
                                data[t] = cleaned
                                sources[t] = "yfinance"
                                if cache_dir is not None:
                                    cleaned.to_csv(cache_dir / f"{t}_{start}_{end}.csv")
                        except Exception:
                            continue
        except Exception:
            pass

    for t in ticker_list:
        if t not in data:
            df, src = fetch_ohlcv(
                t,
                start=start,
                end=end,
                cache_dir=cache_dir,
                use_synthetic=False,
            )
            data[t] = df
            sources[t] = src

    return data, sources
