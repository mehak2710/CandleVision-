from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def img_to_tensor(imgs: np.ndarray) -> torch.Tensor:
    x = (imgs.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def predict_proba(model, X: torch.Tensor, device="cpu", bs=256) -> np.ndarray:
    model.eval().to(device)
    out = [torch.softmax(model(X[i:i + bs].to(device)), -1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()


def fit(model, Xtr, ytr, Xva, yva, epochs=15, lr=1e-3, bs=64, patience=4, device="cpu", seed=0, log=print):
    torch.manual_seed(seed)
    model.to(device)
    counts = np.bincount(ytr, minlength=3).astype(np.float32)
    w = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ytr_t = torch.from_numpy(ytr)
    best, best_f1, bad, hist = None, -1, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx].to(device)), ytr_t[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        pva = predict_proba(model, Xva, device)
        f1 = f1_score(yva, pva.argmax(1), average="macro")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(Xtr), "val_macro_f1": float(f1)})
        log(f"  epoch {ep + 1:02d}  loss {tot / len(Xtr):.4f}  val macro-F1 {f1:.3f}")
        if f1 > best_f1:
            best_f1, best, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    return model, hist