from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch

from candlevision import backtest as B, dataset as DS, explain, models

st.set_page_config(page_title="CandleVision | AI Candlestick Analytics", page_icon="📈", layout="wide")

BG, CARD, LINE, TXT, MUTED = "#0b0f14", "#121923", "#1f2a37", "#e5e7eb", "#8b98a9"
ACC, UP, DOWN, FLAT = "#38bdf8", "#26a69a", "#ef5350", "#94a3b8"
MCOL = {"cnn": ACC, "lstm": "#f59e0b", "transformer": "#a78bfa", "momentum": "#64748b", "majority": "#475569", "buy_hold": "#e5e7eb"}
MNAME = {"cnn": "CNN (chart images)", "lstm": "LSTM (OHLCV)", "transformer": "Transformer (OHLCV)", "momentum": "Momentum rule", "majority": "Majority class"}
CLS_COL = {"down": DOWN, "flat": FLAT, "up": UP}

st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.4rem; max-width: 1500px; }}
  #MainMenu, footer {{ visibility: hidden; }}
  .hero {{ display:flex; justify-content:space-between; align-items:flex-end; padding:0 0 14px; border-bottom:1px solid {LINE}; margin-bottom:18px; }}
  .hero h1 {{ font-size:1.9rem; margin:0; letter-spacing:-.5px; }}
  .hero h1 span {{ color:{ACC}; }}
  .hero p {{ color:{MUTED}; margin:2px 0 0; font-size:.92rem; }}
  .pill {{ display:inline-block; padding:3px 10px; margin-left:6px; border:1px solid {LINE}; border-radius:999px; background:{CARD}; color:{MUTED}; font-size:.78rem; }}
  .pill b {{ color:{TXT}; font-weight:600; }}
  .kpi {{ background:{CARD}; border:1px solid {LINE}; border-radius:12px; padding:14px 16px; height:100%; }}
  .kpi .l {{ color:{MUTED}; font-size:.74rem; text-transform:uppercase; letter-spacing:.08em; }}
  .kpi .v {{ font-size:1.65rem; font-weight:650; margin-top:2px; }}
  .kpi .s {{ color:{MUTED}; font-size:.78rem; margin-top:2px; }}
  .pos {{ color:{UP}; }} .neg {{ color:{DOWN}; }}
  .note {{ background:{CARD}; border-left:3px solid {ACC}; padding:10px 14px; border-radius:6px; color:{MUTED}; font-size:.88rem; }}
  .warn {{ border-left-color:#f59e0b; }}
  .stTabs [data-baseweb="tab-list"] {{ gap:4px; border-bottom:1px solid {LINE}; }}
  .stTabs [data-baseweb="tab"] {{ background:transparent; padding:8px 16px; border-radius:8px 8px 0 0; color:{MUTED}; }}
  .stTabs [aria-selected="true"] {{ color:{TXT}; background:{CARD}; }}
  div[data-testid="stSidebar"] {{ border-right:1px solid {LINE}; }}
</style>""", unsafe_allow_html=True)


def style(fig, h=380, legend=True):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
                      margin=dict(l=8, r=8, t=30, b=8), showlegend=legend, font=dict(color=TXT, size=12),
                      legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"), hovermode="x unified")
    fig.update_xaxes(gridcolor=LINE, zeroline=False); fig.update_yaxes(gridcolor=LINE, zeroline=False)
    return fig


def kpi(label, value, sub="", cls=""):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v {cls}">{value}</div><div class="s">{sub}</div></div>'


pct = lambda x: f"{x:+.1%}"
sgn = lambda x: "pos" if x > 0 else ("neg" if x < 0 else "")


@st.cache_data(show_spinner=False)
def load_run(path: str):
    p = Path(path)
    res = json.loads((p / "results.json").read_text())
    df = pd.read_csv(p / "ohlcv.csv", index_col=0, parse_dates=True)
    preds = {m: pd.read_csv(p / f"preds_{m}.csv", parse_dates=["timestamp"]) for m in res["models"]}
    z = np.load(p / "images.npz")
    return res, df, preds, z["imgs"], z["end_pos"], z["y"]


@st.cache_data(show_spinner=False)
def backtest(path, model, conf, long_only, cost, slip):
    res, df, preds, *_ = load_run(path)
    P = preds[model]
    r = B.run(df, P.end_pos.to_numpy(), P[["p_down", "p_flat", "p_up"]].to_numpy(), res["meta"]["horizon"],
              conf=conf, long_only=long_only, cost_bps=cost, slip_bps=slip)
    bpy = B.TRADING_BARS.get(res["meta"]["interval"], 252)
    return r, B.metrics(r["strategy"], bpy, r["trades"], r["exposure"]), bpy


@st.cache_resource(show_spinner=False)
def load_cnn(path):
    m = models.CandleCNN(); m.load_state_dict(torch.load(Path(path) / "cnn.pt", map_location="cpu")); return m.eval()


@st.cache_data(show_spinner="Computing Grad-CAM across test set...")
def attention_profile(path, max_n=150):
    _, _, preds, imgs, _, y = load_run(path)
    m = load_cnn(path); rows = []
    for i in np.linspace(0, len(imgs) - 1, min(max_n, len(imgs))).astype(int):
        _, cam, c, p = explain.gradcam(m, imgs[i])
        rows.append({"pred": DS.CLASSES[c], "correct": int(c == y[i]), **dict(zip(["old", "mid", "recent"], explain.attention_by_time(cam)))})
    return pd.DataFrame(rows)


runs = sorted(p.parent for p in Path("artifacts").glob("*/results.json"))
if not runs:
    st.error("No runs found. Run `python run_pipeline.py --symbol SPY` first (or `--source synthetic` for an offline demo).")
    st.stop()

with st.sidebar:
    st.markdown("### 📈 CandleVision")
    run_dir = st.selectbox("Run", runs, format_func=lambda p: p.name)
    RES, DF, PREDS, IMGS, ENDP, YTEST = load_run(str(run_dir))
    META = RES["meta"]
    model = st.selectbox("Model", ["cnn", "lstm", "transformer", "momentum", "majority"], format_func=MNAME.get)
    st.markdown("##### Backtest settings")
    d = META["backtest"]
    conf = st.slider("Min. confidence to trade", 0.33, 0.90, float(d["conf"]), 0.01)
    long_only = st.toggle("Long-only", value=bool(d["long_only"]))
    cost = st.number_input("Fee per side (bps)", 0.0, 50.0, float(d["cost_bps"]), 0.5)
    slip = st.number_input("Slippage per side (bps)", 0.0, 50.0, float(d["slip_bps"]), 0.5)
    st.caption("Backtest re-runs instantly on the saved out-of-sample predictions.")
    st.markdown("---")
    st.caption("Research tool. Not financial advice. Past performance on a backtest does not predict live results.")

st.markdown(f"""
<div class="hero"><div><h1>Candle<span>Vision</span></h1>
<p>Does a CNN reading candlestick images beat sequence models on raw OHLCV — once costs and leakage are accounted for?</p></div>
<div><span class="pill">Instrument <b>{META['symbol']}</b></span><span class="pill">Timeframe <b>{META['interval']}</b></span>
<span class="pill">Window <b>{META['window']} bars</b></span><span class="pill">Horizon <b>{META['horizon']} bars</b></span>
<span class="pill">Test <b>{META['test_start'][:10]} → {META['test_end'][:10]}</b></span></div></div>""", unsafe_allow_html=True)

R, M, BPY = backtest(str(run_dir), model, conf, long_only, cost, slip)
CL = RES["models"][model]["classification"]
BH = B.metrics(R["buy_hold"], BPY)
c = st.columns(6)
c[0].markdown(kpi("Test macro-F1", f"{CL['macro_f1']:.3f}", f"acc {CL['accuracy']:.1%} · chance 0.333"), unsafe_allow_html=True)
c[1].markdown(kpi("Net return", pct(M["total_return"]), f"buy & hold {pct(BH['total_return'])}", sgn(M["total_return"])), unsafe_allow_html=True)
c[2].markdown(kpi("Sharpe", f"{M['sharpe']:.2f}", f"buy & hold {BH['sharpe']:.2f}", sgn(M["sharpe"])), unsafe_allow_html=True)
c[3].markdown(kpi("Max drawdown", f"{M['max_drawdown']:.1%}", f"buy & hold {BH['max_drawdown']:.1%}", "neg"), unsafe_allow_html=True)
c[4].markdown(kpi("Trades", f"{M['n_trades']}", f"win rate {M.get('win_rate', 0):.0%} · PF {min(M.get('profit_factor', 0), 99):.2f}"), unsafe_allow_html=True)
c[5].markdown(kpi("Time in market", f"{M.get('exposure', 0):.0%}", "one position at a time"), unsafe_allow_html=True)
st.write("")

t_over, t_pred, t_bt, t_mod, t_xai, t_int = st.tabs(["Overview", "Predictions", "Backtest", "Model comparison", "Explainability", "Data integrity"])

# ------------------------------------------------------------------ Overview
with t_over:
    rows, fig = [], go.Figure()
    for m in ["cnn", "lstm", "transformer", "momentum", "majority"]:
        r, mt, _ = backtest(str(run_dir), m, conf, long_only, cost, slip)
        cm = RES["models"][m]["classification"]
        perm = RES["models"][m].get("permutation")
        rows.append({"Model": MNAME[m], "Macro-F1": cm["macro_f1"], "Bal. acc": cm["balanced_accuracy"], "Net return": mt["total_return"],
                     "Sharpe": mt["sharpe"], "Max DD": mt["max_drawdown"], "Trades": mt["n_trades"]})
        fig.add_trace(go.Scatter(x=r["strategy"].index, y=(1 + r["strategy"]).cumprod(), name=MNAME[m], line=dict(color=MCOL[m], width=2.4 if m == "cnn" else 1.4)))
    fig.add_trace(go.Scatter(x=R["buy_hold"].index, y=(1 + R["buy_hold"]).cumprod(), name="Buy & hold", line=dict(color=MCOL["buy_hold"], width=1.6, dash="dot")))
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("##### Out-of-sample equity (net of costs)")
        st.plotly_chart(style(fig, 400), width="stretch")
    with right:
        st.markdown("##### Leaderboard")
        tab = pd.DataFrame(rows).set_index("Model")
        st.dataframe(tab.style.format({"Macro-F1": "{:.3f}", "Bal. acc": "{:.1%}", "Net return": "{:+.1%}", "Sharpe": "{:.2f}", "Max DD": "{:.1%}"})
                     .background_gradient(subset=["Macro-F1", "Sharpe"], cmap="Blues"), width="stretch", height=230)
        pv = RES["models"]["cnn"].get("permutation", {}).get("p_value")
        best = tab[["Macro-F1"]].drop("Majority class").idxmax().iloc[0]
        st.markdown(f'<div class="note">Best classifier on out-of-sample data: <b>{best}</b>. Accuracy alone is not evidence of an edge: '
                    f'compare each Macro-F1 with the 0.333 chance level, then check the Backtest tab for costs and the random-timing p-value'
                    f'{f" (CNN: p = {pv:.2f})" if pv is not None else ""}.</div>', unsafe_allow_html=True)

# --------------------------------------------------------------- Predictions
with t_pred:
    P = PREDS[model].set_index("timestamp")
    lo = DF.index.get_loc(P.index[0]); hi = DF.index.get_loc(P.index[-1]) + META["horizon"] + 2
    view = DF.iloc[max(lo - 10, 0): min(hi, len(DF))]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.14, 0.24], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=view.index, open=view.open, high=view.high, low=view.low, close=view.close, name="Price",
                                 increasing_line_color=UP, decreasing_line_color=DOWN), row=1, col=1)
    T = R["trades"]
    if len(T):
        for side, sym, col, nm in ((1, "triangle-up", UP, "Long entry"), (-1, "triangle-down", DOWN, "Short entry")):
            s = T[T.side == side]
            fig.add_trace(go.Scatter(x=s.entry_ts, y=s.entry, mode="markers", name=nm, marker=dict(symbol=sym, size=11, color=col, line=dict(color="white", width=1))), row=1, col=1)
    fig.add_trace(go.Bar(x=view.index, y=view.volume, marker_color="#334155", name="Volume", showlegend=False), row=2, col=1)
    for k, cn in (("p_down", "down"), ("p_flat", "flat"), ("p_up", "up")):
        fig.add_trace(go.Scatter(x=P.index, y=P[k], stackgroup="p", name=f"P({cn})", line=dict(width=0), fillcolor={"down": "rgba(239,83,80,.65)", "flat": "rgba(148,163,184,.4)", "up": "rgba(38,166,154,.65)"}[cn]), row=3, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False); fig.update_yaxes(range=[0, 1], row=3, col=1, title_text="class prob.")
    st.markdown(f"##### {MNAME[model]} — predicted direction over the held-out test period")
    st.plotly_chart(style(fig, 640), width="stretch")
    pr = P.copy(); pr["pred"] = [DS.CLASSES[i] for i in pr[["p_down", "p_flat", "p_up"]].to_numpy().argmax(1)]
    pr["actual"] = [DS.CLASSES[i] for i in pr.y]; pr["confidence"] = pr[["p_down", "p_flat", "p_up"]].max(axis=1)
    st.dataframe(pr[["pred", "actual", "confidence", "fwd_ret"]].tail(200).iloc[::-1].style.format({"confidence": "{:.1%}", "fwd_ret": "{:+.2%}"}), width="stretch", height=260)

# ------------------------------------------------------------------ Backtest
with t_bt:
    eq = (1 + R["strategy"]).cumprod(); ebh = (1 + R["buy_hold"]).cumprod()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=eq.index, y=eq, name=MNAME[model], line=dict(color=MCOL[model], width=2.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ebh.index, y=ebh, name="Buy & hold", line=dict(color=MCOL["buy_hold"], dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=eq.index, y=eq / eq.cummax() - 1, name="Drawdown", fill="tozeroy", line=dict(color=DOWN, width=1), fillcolor="rgba(239,83,80,.25)"), row=2, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    st.plotly_chart(style(fig, 520), width="stretch")
    a, b = st.columns(2)
    T = R["trades"]
    with a:
        st.markdown("##### Trade return distribution")
        if len(T):
            f = go.Figure(go.Histogram(x=T.net_ret, nbinsx=30, marker_color=ACC)); f.add_vline(x=0, line_color=MUTED)
            f.update_xaxes(tickformat=".1%"); st.plotly_chart(style(f, 300, False), width="stretch")
        else:
            st.info("No trades at this confidence threshold. Lower it in the sidebar.")
    with b:
        st.markdown("##### Is it better than random timing?")
        perm = RES["models"][model].get("permutation")
        if perm:
            f = go.Figure(go.Histogram(x=perm["null_returns"], nbinsx=30, marker_color="#475569", name="Shuffled predictions"))
            obs = RES["models"][model]["backtest"]["total_return"]
            f.add_vline(x=obs, line_color=ACC, line_width=3, annotation_text=f"model {obs:+.1%}")
            f.update_xaxes(tickformat=".0%"); st.plotly_chart(style(f, 300, False), width="stretch")
            verdict = "no statistically meaningful edge over random timing" if perm["p_value"] > 0.1 else "better than most random timings"
            st.markdown(f'<div class="note warn">p-value = <b>{perm["p_value"]:.2f}</b> ({verdict}). Computed at the pipeline\'s default settings; 200 shuffles.</div>', unsafe_allow_html=True)
        else:
            st.caption("Permutation test is computed for the three learned models.")
    if len(T):
        st.markdown("##### Trade log")
        st.dataframe(T.assign(side=T.side.map({1: "LONG", -1: "SHORT"})).iloc[::-1].style.format({"entry": "{:.2f}", "exit": "{:.2f}", "gross_ret": "{:+.2%}", "net_ret": "{:+.2%}", "confidence": "{:.1%}"}), width="stretch", height=280)
    st.markdown(f'<div class="note">Execution: signal at close of bar t → enter at the <b>next open</b> → exit at the close of bar t+{META["horizon"]}. '
                f'{cost + slip:.0f} bps per side charged on entry and exit. One position at a time, so overlapping signals are skipped.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------- Model comparison
with t_mod:
    cols = st.columns(3)
    for col, m in zip(cols, ["cnn", "lstm", "transformer"]):
        cm = np.array(RES["models"][m]["classification"]["confusion"]); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        f = go.Figure(go.Heatmap(z=cmn, x=DS.CLASSES, y=DS.CLASSES, colorscale=[[0, CARD], [1, ACC]], zmin=0, zmax=1, text=cm, texttemplate="%{text}", showscale=False))
        f.update_yaxes(autorange="reversed", title="actual"); f.update_xaxes(title="predicted")
        col.markdown(f"**{MNAME[m]}** · F1 {RES['models'][m]['classification']['macro_f1']:.3f}")
        col.plotly_chart(style(f, 300, False), width="stretch")
    a, b = st.columns(2)
    f = go.Figure()
    for m in ["cnn", "lstm", "transformer"]:
        pc = RES["models"][m]["classification"]["per_class"]
        f.add_trace(go.Bar(x=DS.CLASSES, y=[pc[k]["f1"] for k in DS.CLASSES], name=MNAME[m], marker_color=MCOL[m]))
    f.update_layout(barmode="group"); f.update_yaxes(title="F1"); a.markdown("##### Per-class F1"); a.plotly_chart(style(f, 320), width="stretch")
    f = go.Figure()
    for m in ["cnn", "lstm", "transformer"]:
        h = pd.DataFrame(RES["models"][m]["history"])
        if len(h): f.add_trace(go.Scatter(x=h.epoch, y=h.val_macro_f1, name=MNAME[m], line=dict(color=MCOL[m])))
    f.add_hline(y=1 / 3, line_dash="dot", line_color=MUTED, annotation_text="chance"); f.update_yaxes(title="val macro-F1")
    b.markdown("##### Validation curves"); b.plotly_chart(style(f, 320), width="stretch")

# ------------------------------------------------------------- Explainability
with t_xai:
    st.markdown("##### Grad-CAM: where on the chart did the CNN look?")
    if not (run_dir / "cnn.pt").exists():
        st.warning("cnn.pt not found for this run.")
    else:
        cnn = load_cnn(str(run_dir)); P = PREDS["cnn"]
        l, r_ = st.columns([1, 3])
        with l:
            pick = st.selectbox("Prediction", range(len(P))[::-1], format_func=lambda i: f"{P.timestamp[i].date()} · pred {DS.CLASSES[int(P.loc[i, ['p_down','p_flat','p_up']].to_numpy().argmax())]}")
            tgt = st.radio("Explain class", ["predicted", "down", "flat", "up"], horizontal=True)
        ov, cam, cls, pr_ = explain.gradcam(cnn, IMGS[pick], None if tgt == "predicted" else DS.CLASSES.index(tgt))
        up = lambda a: cv2.resize(a, (384, 384), interpolation=cv2.INTER_CUBIC)
        c1, c2, c3 = st.columns([1, 1, 1.15])
        c1.caption("Model input (chart window)"); c1.image(up(IMGS[pick]))
        c2.caption(f"Grad-CAM for class “{DS.CLASSES[cls]}”"); c2.image(up(ov))
        with c3:
            f = go.Figure(go.Bar(x=pr_, y=DS.CLASSES, orientation="h", marker_color=[CLS_COL[k] for k in DS.CLASSES], text=[f"{v:.0%}" for v in pr_], textposition="outside"))
            f.update_xaxes(range=[0, 1.1]); f.update_layout(title="Class probabilities")
            st.plotly_chart(style(f, 190, False), width="stretch")
            at = explain.attention_by_time(cam)
            f = go.Figure(go.Bar(x=["Oldest ⅓", "Middle ⅓", "Latest ⅓"], y=at, marker_color=ACC, text=[f"{v:.0%}" for v in at], textposition="outside"))
            f.update_yaxes(range=[0, 1], tickformat=".0%"); f.update_layout(title="Attention across the window")
            st.plotly_chart(style(f, 210, False), width="stretch")
        actual = DS.CLASSES[int(P.y[pick])]
        st.markdown(f'<div class="note">Actual {META["horizon"]}-bar outcome: <b>{actual}</b> ({P.fwd_ret[pick]:+.2%}). Warm regions raised the score of the selected class. '
                    f'Grad-CAM shows where the network looked, not why a pattern predicts price, so treat it as a debugging lens, not proof of causality.</div>', unsafe_allow_html=True)
        st.markdown("##### Average attention profile (sampled test set)")
        prof = attention_profile(str(run_dir))
        g = prof.groupby("pred")[["old", "mid", "recent"]].mean().reindex(DS.CLASSES).dropna(how="all")
        f = go.Figure()
        for k, nm in (("old", "Oldest ⅓"), ("mid", "Middle ⅓"), ("recent", "Latest ⅓")):
            f.add_trace(go.Bar(x=g.index, y=g[k], name=nm))
        f.update_layout(barmode="group"); f.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(f, 300), width="stretch")

# ------------------------------------------------------------ Data integrity
with t_int:
    a, b = st.columns([1.3, 1])
    with a:
        st.markdown("##### Look-ahead bias & leakage checks")
        for ch in RES["checks"]:
            st.markdown(f'<div class="kpi" style="margin-bottom:8px;padding:10px 14px"><b class="{"pos" if ch["passed"] else "neg"}">{"✓ PASS" if ch["passed"] else "✗ FAIL"}</b> &nbsp; <b>{ch["check"]}</b>'
                        f'<div class="s">{ch["detail"]}</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown("##### Class balance by split")
        f = go.Figure()
        for k in DS.CLASSES:
            f.add_trace(go.Bar(x=[i["split"] for i in RES["imbalance"]], y=[i["pct"][k] for i in RES["imbalance"]], name=k, marker_color=CLS_COL[k]))
        f.update_layout(barmode="stack"); f.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(f, 300), width="stretch")
        st.markdown(f'<div class="note">Imbalance ratio (train): <b>{RES["imbalance"][0]["imbalance_ratio"]:.2f}×</b>. Training uses inverse-frequency class weights; '
                    f'evaluation reports macro-F1 and balanced accuracy, never accuracy alone.</div>', unsafe_allow_html=True)
        st.markdown("##### Dataset")
        st.json({k: META[k] for k in ("bars", "start", "end", "n_train", "n_val", "n_test", "flat_k")}, expanded=False)