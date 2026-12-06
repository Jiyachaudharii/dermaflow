"""EfficientNet-B0 inference and Grad-CAM for DermaFlow.

* Images are fetched from the ISIC Archive into memory on demand (never written
  to disk) and preprocessed exactly like the Kaggle training run.
* Leakage-safe scoring: a SIIM-ISIC training image is scored by the fold model
  that never saw its patient (same rule as the paper's out-of-fold scores).
  Images from outside the dataset are scored by the 5-model ensemble.
* The classifier is independent of any LLM: agents only pass its outputs on.
"""
import io
import json
import threading
from collections import OrderedDict
from functools import lru_cache

import httpx
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

from . import config

SIZE = 256
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
_lock = threading.Lock()


@lru_cache(maxsize=1)
def model_card() -> dict:
    return json.loads((config.MODEL_DIR / "model_card.json").read_text())


@lru_cache(maxsize=5)
def fold_model(fold: int) -> torch.nn.Module:
    m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    sd = torch.load(config.MODEL_DIR / "models" / f"effb0_fold{fold}.pth", map_location="cpu",
                    weights_only=True)
    m.load_state_dict({k: v.float() for k, v in sd.items()})
    return m.eval()


@lru_cache(maxsize=1)
def oof_scores() -> pd.DataFrame:
    """Stored out-of-fold scores (the paper's), indexed by image_name."""
    d = pd.read_csv(config.MODEL_DIR / "oof_efficientnet.csv").set_index("image_name")
    d["pct"] = d.pred.rank(pct=True) * 100
    return d


def percentile(prob: float) -> float:
    """Where a score falls among the 33,126 out-of-fold training scores."""
    s = oof_scores().pred.values
    return round(float((s <= prob).mean() * 100), 2)


# ----------------------------------------------------------------- images
class _LRU(OrderedDict):
    def __init__(self, n): super().__init__(); self.n = n
    def get_or(self, k, f):
        if k in self:
            self.move_to_end(k); return self[k], True
        v = f(); self[k] = v
        if len(self) > self.n: self.popitem(last=False)
        return v, False

_cache = _LRU(64)


def _preprocess_bytes(raw: bytes) -> tuple[Image.Image, tuple[int, int]]:
    im = Image.open(io.BytesIO(raw))
    original = im.size
    im.draft("RGB", (SIZE * 2, SIZE * 2))      # same fast reduced-scale decode as training
    im = im.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=95)   # training cached JPEG q95
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), original


def fetch_preprocessed(image_id: str, image_url: str) -> dict:
    """Fetch an ISIC image into memory and preprocess it (cached in RAM, LRU 64)."""
    def load():
        r = httpx.get(image_url, timeout=60, follow_redirects=True)
        r.raise_for_status()
        im, original = _preprocess_bytes(r.content)
        return {"image": im, "original_size": original, "bytes": len(r.content)}
    with _lock:
        v, hit = _cache.get_or(image_id, load)
    return {**v, "cache_hit": hit}


def to_tensor(im: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
    return ((x - MEAN) / STD)[None]


def predict(x: torch.Tensor, folds: list[int]) -> float:
    """Mean sigmoid over flip-TTA (as in training) and over the given fold models."""
    ps = []
    with torch.no_grad():
        for f in folds:
            m = fold_model(f)
            ps.append(((m(x).sigmoid() + m(x.flip(3)).sigmoid() + m(x.flip(2)).sigmoid()) / 3).item())
    return float(np.mean(ps))


# ----------------------------------------------------------------- Grad-CAM
def gradcam(x: torch.Tensor, fold: int) -> np.ndarray:
    """Grad-CAM on the last conv block (conv_head) for the malignant logit. Returns HxW in [0,1]."""
    m = fold_model(fold)
    acts = {}
    h = m.conv_head.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
    try:
        x = x.clone().requires_grad_(False)
        with torch.enable_grad():
            logit = m(x)
            a = acts["a"]
            g, = torch.autograd.grad(logit.sum(), a)
    finally:
        h.remove()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * a).sum(1))[0].detach().numpy()
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return np.array(Image.fromarray(np.uint8(cam * 255)).resize((SIZE, SIZE), Image.BICUBIC)) / 255.0


def overlay(im: Image.Image, cam: np.ndarray) -> Image.Image:
    """Blend a jet-like colour map over the image."""
    c = np.clip(cam, 0, 1)
    rgb = np.stack([np.clip(1.5 - np.abs(4 * c - 3), 0, 1),
                    np.clip(1.5 - np.abs(4 * c - 2), 0, 1),
                    np.clip(1.5 - np.abs(4 * c - 1), 0, 1)], -1)
    base = np.asarray(im).astype(float) / 255
    alpha = 0.45 * c[..., None] + 0.15
    out = (1 - alpha) * base + alpha * rgb
    return Image.fromarray(np.uint8(out * 255))
