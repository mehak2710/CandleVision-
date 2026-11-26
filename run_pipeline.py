from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from candlevision import data as D, charts, dataset as DS, models, train as T, backtest as B, checks as C


def cls_metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p.argmax(1), labels=[0, 1, 2], zero_division=0)
    return {"accuracy": float(accuracy_score(y, p.argmax(1))), "balanced_accuracy": float(balanced_accuracy_score(y, p.argmax(1))),
            "macro_f1": float(f1_score(y, p.argmax(1), average="macro")),
            "per_class": {c: {"precision": float(a), "recall": float(b), "f1": float(f)} for c, a, b, f in zip(DS.CLASSES, pr, rc, f1)},
            "confusion": confusion_matrix(y, p.argmax(1), labels=[0, 1, 2]).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SPY"); ap.add_argument("--source", default="yfinance", choices=["yfinance", "ccxt", "synthetic"])
    ap.add_argument("--interval", default="1d"); ap.add_argument("--period", default="10y")
    ap.add_argument("--window", type=int, default=30); ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--flat-k", type=float, default=0.5); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-samples", type=int, default=3000, help="use the most recent N samples (limits image rendering time)")
    ap.add_argument("--conf", type=float, default=0.40); ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--cost-bps", type=float, default=5.0); ap.add_argument("--slip-bps", type=float, default=2.0)
    ap.add_argument("--refresh", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = f"{a.source}_{a.symbol.replace('/', '-')}_{a.interval}"
    out = Path("artifacts") / name; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[1/7] data: {a.symbol} ({a.source}, {a.interval})")
    df = D.load(a.symbol, a.source, a.interval, a.period, a.refresh)
    print(f"      {len(df)} bars  {df.index[0].date()} -> {df.index[-1].date()}")

    print("[2/7] labels + sequence features")
    S = DS.make_samples(df, a.window, a.horizon, a.flat_k)
    if len(S.y) > a.max_samples:  # keep the most recent samples
        k = slice(len(S.y) - a.max_samples, None)
        S = DS.Samples(S.end_pos[k], S.ts[k], S.y[k], S.fwd_ret[k], S.seq[k])
    tr, va, te = DS.chrono_split(len(S.y), a.horizon)
    split = np.array(["purged"] * len(S.y), dtype=object); split[tr], split[va], split[te] = "train", "val", "test"

    print(f"[3/7] rendering {len(S.y)} candlestick charts (mplfinance)")
    imgs = charts.render_many(df, S.end_pos.tolist(), a.window, progress=lambda i, n: print(f"      {i}/{n}", end="\r"))

    print("[4/7] integrity checks")
    checks = C.run_checks(df, S, (tr, va, te), a.horizon, a.window, a.flat_k, imgs, charts.render_window)
    imb = [C.imbalance_report(S.y[i], n) for i, n in zip((tr, va, te), ("train", "val", "test"))]
    for c in checks:
        print(f"      [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")

    print(f"[5/7] training on {dev}")
    Xi = T.img_to_tensor(imgs); Xs = torch.from_numpy(S.seq)
    probs, hist = {}, {}
    for mname, X in (("cnn", Xi), ("lstm", Xs), ("transformer", Xs)):
        print(f"  {mname}")
        m, h = T.fit(models.build(mname, a.window), X[tr], S.y[tr], X[va], S.y[va], epochs=a.epochs, device=dev, seed=a.seed)
        probs[mname] = T.predict_proba(m, X[te], dev); hist[mname] = h
        torch.save(m.cpu().state_dict(), out / f"{mname}.pt")
    # naive baselines
    mom = S.seq[te][:, -1, 3]; band = np.quantile(np.abs(S.seq[:, -1, 3][tr]), 0.33)
    probs["momentum"] = np.eye(3)[np.where(mom > band, 2, np.where(mom < -band, 0, 1))]
    probs["majority"] = np.tile(np.eye(3)[np.bincount(S.y[tr], minlength=3).argmax()], (len(te), 1))

    print("[6/7] backtest on the untouched test period")
    bt_kw = dict(conf=a.conf, long_only=a.long_only, cost_bps=a.cost_bps, slip_bps=a.slip_bps)
    bpy = B.TRADING_BARS.get(a.interval, 252)
    results = {"models": {}}
    for mname, p in probs.items():
        res = B.run(df, S.end_pos[te], p, a.horizon, **bt_kw)
        met = B.metrics(res["strategy"], bpy, res["trades"], res["exposure"])
        entry = {"classification": cls_metrics(S.y[te], p), "backtest": met, "history": hist.get(mname, [])}
        if mname in ("cnn", "lstm", "transformer"):
            entry["permutation"] = B.permutation_test(df, S.end_pos[te], p, a.horizon, met["total_return"], n=200, **bt_kw)
        results["models"][mname] = entry
        pd.DataFrame({"timestamp": S.ts[te], "y": S.y[te], "fwd_ret": S.fwd_ret[te], "end_pos": S.end_pos[te],
                      "p_down": p[:, 0], "p_flat": p[:, 1], "p_up": p[:, 2]}).to_csv(out / f"preds_{mname}.csv", index=False)
        print(f"      {mname:12s} F1 {entry['classification']['macro_f1']:.3f}  Sharpe {met['sharpe']:+.2f}  ret {met['total_return']:+.1%}  trades {met['n_trades']}")
    bh = B.run(df, S.end_pos[te], np.tile([0, 0, 1.0], (len(te), 1)), a.horizon, conf=0, cost_bps=0, slip_bps=0)["buy_hold"]
    results["buy_hold"] = B.metrics(bh, bpy)

    print("[7/7] saving artifacts")
    df.to_csv(out / "ohlcv.csv")
    np.savez_compressed(out / "images.npz", imgs=imgs[te], end_pos=S.end_pos[te], y=S.y[te])
    results.update(meta={"symbol": a.symbol, "source": a.source, "interval": a.interval, "window": a.window, "horizon": a.horizon,
                         "flat_k": a.flat_k, "bars": len(df), "start": str(df.index[0]), "end": str(df.index[-1]),
                         "n_samples": len(S.y), "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                         "test_start": str(S.ts[te[0]]), "test_end": str(S.ts[te[-1]]), "backtest": bt_kw, "trained_on": dev},
                   checks=checks, imbalance=imb)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {out}/   |   streamlit run app.py")


if __name__ == "__main__":
    main()