import numpy as np
from candlevision import data, dataset as DS, backtest as B, checks


def _setup(h=5):
    df = data.synthetic(900)
    S = DS.make_samples(df, 30, h)
    return df, S


def test_oracle_backtest_is_profitable_and_costs_hurt():
    df, S = _setup()
    oracle = np.eye(3)[S.y]                     # perfect foresight -> must make money
    r0 = B.run(df, S.end_pos, oracle, 5, cost_bps=0, slip_bps=0)
    r1 = B.run(df, S.end_pos, oracle, 5, cost_bps=20, slip_bps=10)
    assert (1 + r0["strategy"]).prod() > 1.0
    assert (1 + r1["strategy"]).prod() < (1 + r0["strategy"]).prod()


def test_flat_predictions_never_trade():
    df, S = _setup()
    flat = np.tile([0, 1.0, 0], (len(S.y), 1))
    r = B.run(df, S.end_pos, flat, 5)
    assert len(r["trades"]) == 0 and float(r["strategy"].abs().sum()) == 0.0


def test_no_overlapping_trades():
    df, S = _setup()
    t = B.run(df, S.end_pos, np.eye(3)[S.y], 5)["trades"]
    assert (t.entry_ts.iloc[1:].values > t.exit_ts.iloc[:-1].values).all()


def test_label_uses_next_open_entry():
    df, S = _setup()
    e, x = S.end_pos[10], S.end_pos[10] + 5
    assert np.isclose(S.fwd_ret[10], df.close.iloc[x] / df.open.iloc[e + 1] - 1, rtol=1e-4)


def test_split_is_chronological_with_gap():
    tr, va, te = DS.chrono_split(1000, 5)
    assert tr[-1] + 5 < va[0] and va[-1] + 5 < te[0]