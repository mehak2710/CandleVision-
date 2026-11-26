from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_BARS = {"1d": 252, "1h": 24 * 365, "4h": 6 * 365, "15m": 96 * 365, "1wk": 52}


def run(df: pd.DataFrame, end_pos: np.ndarray, probs: np.ndarray, horizon: int, *, conf: float = 0.0,
        long_only: bool = False, cost_bps: float = 5.0, slip_bps: float = 2.0) -> dict:
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    cost = (cost_bps + slip_bps) / 1e4
    cls, p = probs.argmax(1), probs.max(1)
    sig = np.where((cls == 2) & (p >= conf), 1, np.where((cls == 0) & (p >= conf) & (not long_only), -1, 0))

    first, last = int(end_pos.min()) + 1, int(end_pos.max()) + horizon
    bar_ret = np.zeros(len(df))
    pos_arr = np.zeros(len(df))
    trades, busy_until = [], -1
    for t, s in zip(end_pos, sig):
        if s == 0 or t <= busy_until:
            continue
        e, x = t + 1, t + horizon
        if x >= len(df):
            continue
        for b in range(e, x + 1):
            prev = o[e] if b == e else c[b - 1]
            bar_ret[b] = s * (c[b] / prev - 1)
            pos_arr[b] = s
        bar_ret[e] -= cost
        bar_ret[x] -= cost
        gross = s * (c[x] / o[e] - 1)
        trades.append({"signal_ts": df.index[t], "entry_ts": df.index[e], "exit_ts": df.index[x], "side": int(s),
                       "entry": o[e], "exit": c[x], "gross_ret": gross, "net_ret": gross - 2 * cost,
                       "confidence": float(p[list(end_pos).index(t)])})
        busy_until = x
    idx = df.index[first: last + 1]
    strat = pd.Series(bar_ret[first: last + 1], index=idx)
    bh = pd.Series(c[first: last + 1] / np.r_[o[first], c[first: last]] - 1, index=idx)
    return {"strategy": strat, "buy_hold": bh, "trades": pd.DataFrame(trades), "exposure": float((pos_arr[first:last + 1] != 0).mean())}


def metrics(r: pd.Series, bars_per_year: int, trades: pd.DataFrame | None = None, exposure: float | None = None) -> dict:
    eq = (1 + r).cumprod()
    n_years = max(len(r) / bars_per_year, 1e-9)
    dd = eq / eq.cummax() - 1
    sd = r.std()
    m = {"total_return": float(eq.iloc[-1] - 1), "cagr": float(eq.iloc[-1] ** (1 / n_years) - 1),
         "ann_vol": float(sd * np.sqrt(bars_per_year)),
         "sharpe": float(r.mean() / sd * np.sqrt(bars_per_year)) if sd > 0 else 0.0,
         "max_drawdown": float(dd.min())}
    m["calmar"] = float(m["cagr"] / abs(m["max_drawdown"])) if m["max_drawdown"] < 0 else 0.0
    if trades is not None:
        m["n_trades"] = int(len(trades))
        if len(trades):
            w, l = trades.net_ret[trades.net_ret > 0].sum(), -trades.net_ret[trades.net_ret < 0].sum()
            m.update(win_rate=float((trades.net_ret > 0).mean()), profit_factor=float(w / l) if l > 0 else float("inf"),
                     avg_trade=float(trades.net_ret.mean()))
        else:
            m.update(win_rate=0.0, profit_factor=0.0, avg_trade=0.0)
    if exposure is not None:
        m["exposure"] = exposure
    return m


def permutation_test(df, end_pos, probs, horizon, observed_total, n=200, seed=0, **kw) -> dict:
    """Null distribution: shuffle the model's predictions in time (same class mix, same confidence mix) and
    re-run the backtest. p-value = share of random timings that did at least as well as the real model."""
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n):
        res = run(df, end_pos, probs[rng.permutation(len(probs))], horizon, **kw)
        null.append(float((1 + res["strategy"]).prod() - 1))
    null = np.array(null)
    return {"null_returns": null.tolist(), "p_value": float((null >= observed_total).mean()), "null_mean": float(null.mean())}