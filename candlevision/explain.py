from __future__ import annotations
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from .train import img_to_tensor


def gradcam(model, img: np.ndarray, target: int | None = None):
    """img: uint8 (H,W,3). Returns (overlay uint8, cam float (H,W) in [0,1], predicted class, probs)."""
    model.eval()
    x = img_to_tensor(img[None])
    with torch.no_grad():
        probs = torch.softmax(model(x), -1)[0].numpy()
    cls = int(probs.argmax()) if target is None else int(target)
    with GradCAM(model=model, target_layers=[model.target_layer]) as cam:
        g = cam(input_tensor=x, targets=[ClassifierOutputTarget(cls)])[0]
    overlay = show_cam_on_image(img.astype(np.float32) / 255.0, g, use_rgb=True, image_weight=0.55)
    return overlay, g, cls, probs


def attention_by_time(cam: np.ndarray, bins: int = 3) -> list[float]:
    """Share of Grad-CAM mass in the oldest / middle / most-recent third of the chart (left -> right)."""
    col = cam.sum(0)
    col = col / (col.sum() + 1e-12)
    return [float(s.sum()) for s in np.array_split(col, bins)]