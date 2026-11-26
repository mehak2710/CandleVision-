from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["open", "high", "low", "close", "volume"]
CACHE = Path(__file__).resolve().parents[1] / "data_cache"


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    df = df[COLS].astype(float)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "timestamp"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna()
    # drop structurally invalid bars
    ok = (df.high >= df[["open", "close"]].max(axis=1)) & (df.low <= df[["open", "close"]].min(axis=1))
    return df[ok & (df.close > 0)]


def fetch_yfinance(symbol: str, interval: str = "1d", period: str = "10y") -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return _clean(raw)


def fetch_ccxt(symbol: str = "BTC/USDT", interval: str = "1h", exchange: str = "binance",
               limit_total: int = 5000) -> pd.DataFrame:
    import ccxt
    ex = getattr(ccxt, exchange)({"enableRateLimit": True})
    step = ex.parse_timeframe(interval) * 1000
    since = ex.milliseconds() - limit_total * step
    rows = []
    while len(rows) < limit_total:
        batch = ex.fetch_ohlcv(symbol, interval, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + step
    df = pd.DataFrame(rows, columns=["timestamp", *COLS]).set_index("timestamp")
    df.index = pd.to_datetime(df.index, unit="ms")
    return _clean(df)


def synthetic(n: int = 2500, seed: int = 7, freq: str = "D", start_price: float = 100.0) -> pd.DataFrame:
    """Regime-switching GBM with volatility clustering. Offline demo / unit-test data only."""
    rng = np.random.default_rng(seed)
    regime = np.zeros(n, dtype=int)
    for i in range(1, n):
        regime[i] = regime[i - 1] if rng.random() > 0.02 else rng.integers(0, 3)
    mu = np.array([0.0006, -0.0004, 0.0000])[regime]
    vol = np.array([0.009, 0.016, 0.006])[regime] * (1 + 0.3 * np.sin(np.arange(n) / 40))
    ret = mu + vol * rng.standard_normal(n)
    close = start_price * np.exp(np.cumsum(ret))
    open_ = np.r_[start_price, close[:-1]] * np.exp(rng.normal(0, vol / 3))
    span = np.abs(rng.normal(0, vol, n)) * close
    high = np.maximum(open_, close) + span * rng.random(n)
    low = np.minimum(open_, close) - span * rng.random(n)
    volume = rng.lognormal(14, 0.4, n) * (1 + 6 * np.abs(ret))
    idx = pd.date_range("2015-01-01", periods=n, freq=freq if freq != "D" else "B")
    return _clean(pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx))


def load(symbol: str, source: str = "yfinance", interval: str = "1d", period: str = "10y",
         refresh: bool = False) -> pd.DataFrame:
    """Load OHLCV for one instrument/timeframe, cached under data_cache/."""
    if source == "synthetic":
        return synthetic()
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{source}_{symbol.replace('/', '-')}_{interval}.csv"
    if f.exists() and not refresh:
        return _clean(pd.read_csv(f, index_col=0, parse_dates=True))
    df = fetch_yfinance(symbol, interval, period) if source == "yfinance" else fetch_ccxt(symbol, interval)
    if df.empty:
        raise RuntimeError(f"No data returned for {symbol} ({source}, {interval})")
    df.to_csv(f)
    return df