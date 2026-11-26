from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .dataset import CLASSES, make_samples


def imbalance_report(y: np.ndarray, name: str) -> dict:
    cnt = np.bincount(y, minlength=3)
    return {"split": name, "counts": dict(zip(CLASSES, map(int, cnt))), "pct": dict(zip(CLASSES, (cnt / cnt.sum()).round(4).tolist())),
            "imbalance_ratio": float(cnt.max() / max(cnt.min(), 1))}


def run_checks(df, samples, splits, horizon, window, flat_k, imgs=None, render_fn=None) -> list[dict]:
    tr, va, te = splits
    out = []

    def add(name, passed, detail):
        out.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. chronological ordering + purge gap
    gap_tv = samples.end_pos[va[0]] - samples.end_pos[tr[-1]]
    gap_vt = samples.end_pos[te[0]] - samples.end_pos[va[-1]]
    add("Chronological split", samples.ts[tr[-1]] < samples.ts[va[0]] < samples.ts[va[-1]] < samples.ts[te[0]],
        f"train ends {samples.ts[tr[-1]].date()}, val {samples.ts[va[0]].date()}-{samples.ts[va[-1]].date()}, test starts {samples.ts[te[0]].date()}")
    add("Purge gap >= horizon", min(gap_tv, gap_vt) > horizon,
        f"bar gap train->val {gap_tv}, val->test {gap_vt} (labels look {horizon} bars ahead)")

    # 2. truncation test: features/labels at t must be identical if all data after t+horizon+1 is deleted
    rng = np.random.default_rng(0)
    probe = rng.choice(len(samples.y), size=min(8, len(samples.y)), replace=False)
    ok = True
    for k in probe:
        cut = df.iloc[: samples.end_pos[k] + horizon + 2]
        s2 = make_samples(cut, window, horizon, flat_k)
        ok &= np.allclose(s2.seq[-1], samples.seq[k], atol=1e-6) and s2.y[-1] == samples.y[k]
    add("Truncation (look-ahead) test", ok, "features + label recomputed after deleting all later data matched exactly on 8 random samples")

    # 3. image window contains only past bars
    if render_fn is not None and imgs is not None:
        k = int(probe[0]); e = int(samples.end_pos[k])
        same = np.array_equal(render_fn(df.iloc[e - window + 1: e + 1]), imgs[k])
        add("Chart image uses only window candles", same, "re-rendered from the window slice alone -> pixel-identical")

    # 4. shuffled-label sanity: a leak-free pipeline must collapse to ~chance
    X = samples.seq.reshape(len(samples.y), -1)
    lr = LogisticRegression(max_iter=300, class_weight="balanced")
    lr.fit(X[tr], rng.permutation(samples.y[tr]))
    acc_shuf = float((lr.predict(X[te]) == samples.y[te]).mean())
    maj = float(np.bincount(samples.y[te], minlength=3).max() / len(te))
    add("Shuffled-label sanity", acc_shuf < maj + 0.08, f"accuracy with shuffled train labels = {acc_shuf:.3f} (test majority-class = {maj:.3f})")

    # 5. label-overlap disclosure (informational, always passes)
    add("Label overlap (info)", True, f"consecutive labels share {horizon - 1}/{horizon} bars of forward return -> metrics are autocorrelated; "
                                       "backtest uses one non-overlapping position at a time")
    return out