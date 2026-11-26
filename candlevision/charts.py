from __future__ import annotations
import io
import numpy as np
import pandas as pd
import mplfinance as mpf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

IMG = 96  # px; square

_STYLE = mpf.make_mpf_style(
    base_mpf_style="charles",
    marketcolors=mpf.make_marketcolors(up="#26a69a", down="#ef5350", edge="inherit", wick="inherit"),
    facecolor="white", figcolor="white", gridstyle="",
)


def render_window(win: pd.DataFrame, size: int = IMG, volume: bool = True) -> np.ndarray:
    """Render ONE window of candles (only candles inside the window - no future info) -> uint8 (size,size,3).
    Axes/labels are removed so the CNN sees shape only, not absolute price level."""
    dpi = 100
    fig, _ = mpf.plot(
        win.rename(columns=str.capitalize), type="candle", style=_STYLE, volume=volume,
        axisoff=True, figsize=(size / dpi, size / dpi), tight_layout=True,
        returnfig=True, scale_padding=0.05, panel_ratios=(4, 1) if volume else None,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def render_many(df: pd.DataFrame, end_positions: list[int], window: int, size: int = IMG,
                volume: bool = True, progress=None) -> np.ndarray:
    out = np.empty((len(end_positions), size, size, 3), dtype=np.uint8)
    for k, e in enumerate(end_positions):
        out[k] = render_window(df.iloc[e - window + 1: e + 1], size, volume)
        if progress and k % 100 == 0:
            progress(k, len(end_positions))
    return out