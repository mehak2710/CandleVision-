from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

CLASSES = ["down", "flat", "up"]  # 0, 1, 2


@dataclass
class Samples:
    end_pos: np.ndarray      # integer position of the LAST candle in each window (signal bar)
    ts: pd.DatetimeIndex     # timestamp of signal bar
    y: np.ndarray            # 0/1/2
    fwd_ret: np.ndarray      # realised return entry(open t+1) -> close t+H
    seq: np.ndarray          # (N, W, 5) normalised raw-OHLCV features


def make_samples(df: pd.DataFrame, window: int = 30, horizon: int = 5, flat_k: float = 0.5,
                 vol_lookback: int = 20) -> Samples:
    """Label = direction of forward return, never a named pattern.
    Entry is the NEXT bar's open (the earliest price actually tradable after seeing bar t's close);
    exit is close of bar t+horizon.  The 'flat' band is k * trailing volatility * sqrt(h), computed
    from past returns only, so the threshold itself cannot leak the future."""
    o, h, l, c, v = (df[k].to_numpy() for k in ["open", "high", "low", "close", "volume"])
    n = len(df)
    rets = pd.Series(c).pct_change()
    trail_vol = rets.rolling(vol_lookback).std().to_numpy()
    pos = np.arange(max(window - 1, vol_lookback), n - horizon - 1)
    entry = o[pos + 1]
    exit_ = c[pos + horizon]
    fwd = exit_ / entry - 1.0
    band = flat_k * trail_vol[pos] * np.sqrt(horizon)
    y = np.where(fwd > band, 2, np.where(fwd < -band, 0, 1))

    # sequence features: strictly from the window itself (no global stats)
    seq = np.empty((len(pos), window, 5), dtype=np.float32)
    for k, e in enumerate(pos):
        s = slice(e - window + 1, e + 1)
        ref = c[e - window] if e - window >= 0 else o[s][0]
        seq[k, :, 0] = np.log(o[s] / ref)
        seq[k, :, 1] = np.log(h[s] / ref)
        seq[k, :, 2] = np.log(l[s] / ref)
        seq[k, :, 3] = np.log(c[s] / ref)
        vv = np.log1p(v[s])
        seq[k, :, 4] = (vv - vv.mean()) / (vv.std() + 1e-8)
    return Samples(pos, df.index[pos], y.astype(np.int64), fwd.astype(np.float32), seq)


def chrono_split(n: int, horizon: int, train=0.6, val=0.2):
    """Chronological split with a purge gap of `horizon+1` samples between segments:
    labels look `horizon` bars ahead, so adjacent samples share future prices; without
    the gap the last training labels overlap the first validation windows."""
    gap = horizon + 1
    a, b = int(n * train), int(n * (train + val))
    return (np.arange(0, a - gap), np.arange(a, b - gap), np.arange(b, n))