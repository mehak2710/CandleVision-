from __future__ import annotations
import math
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False);     self.b2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=False)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return self.act(y + (x if self.skip is None else self.skip(x)))


class CandleCNN(nn.Module):
    """Small ResNet (stem + 3 residual stages) sized for 96x96 chart images."""
    def __init__(self, n_classes=3, width=32, p_drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 5, 2, 2, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        self.layer1 = nn.Sequential(ResBlock(width, width), ResBlock(width, width))
        self.layer2 = nn.Sequential(ResBlock(width, width * 2, 2), ResBlock(width * 2, width * 2))
        self.layer3 = nn.Sequential(ResBlock(width * 2, width * 4, 2), ResBlock(width * 4, width * 4))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_drop), nn.Linear(width * 4, n_classes))

    def forward(self, x):
        return self.head(self.layer3(self.layer2(self.layer1(self.stem(x)))))

    @property
    def target_layer(self):  # for Grad-CAM
        return self.layer3[-1]


class LSTMNet(nn.Module):
    def __init__(self, n_features=5, hidden=64, layers=2, n_classes=3, p_drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=p_drop)
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(hidden, n_classes))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class TransformerNet(nn.Module):
    def __init__(self, n_features=5, d_model=64, heads=4, layers=2, n_classes=3, window=30, p_drop=0.2):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, window, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, p_drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(p_drop), nn.Linear(d_model, n_classes))

    def forward(self, x):
        z = self.enc(self.inp(x) + self.pos[:, : x.shape[1]])
        return self.head(z.mean(1))


def build(name: str, window: int):
    return {"cnn": lambda: CandleCNN(), "lstm": lambda: LSTMNet(),
            "transformer": lambda: TransformerNet(window=window)}[name]()