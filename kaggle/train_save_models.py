"""DermaFlow: EfficientNet-B0 5-fold training that SAVES the fold models -- run on Kaggle.

Same recipe as melanoma-mcp/kaggle/train_efficientnet_kaggle.py (the paper run),
plus: each fold's final model is saved, so DermaFlow can classify images and draw
Grad-CAM locally. For a dataset image, DermaFlow uses the fold model that never saw
that patient (leakage-safe, same rule as the paper).

Kaggle setup:
  1. New notebook -> Add data -> "SIIM-ISIC Melanoma Classification" (competition).
  2. Settings: Accelerator = GPU T4 x1 (or P100), Internet = On (for pretrained weights).
  3. Paste this file into one cell. Save Version -> "Save & Run All (Commit)".
     Expected time: ~25 min resize + ~45 min training.
Outputs in /kaggle/working:
  models/effb0_fold{0..4}.pth  (fp16 state_dicts, ~8 MB each)
  oof_efficientnet.csv, efficientnet_auc.json, model_card.json
"""
import glob, json, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

os.system("pip -q install timm")
import timm

SEED, SIZE, EPOCHS, BS, LR = 42, 256, 5, 64, 3e-4

def find_input(name, max_depth=5):
    """Locate a file under /kaggle/input. Kaggle's mount layout varies
    (/kaggle/input/<slug>/ vs /kaggle/input/competitions/<slug>/ vs
    /kaggle/input/datasets/<user>/<slug>/...), so search instead of hard-coding."""
    return [Path(p) for d in range(max_depth + 1)
            for p in sorted(glob.glob("/kaggle/input/" + "*/" * d + name))]

print("inputs:", os.listdir("/kaggle/input"))
COMP = next(p.parent for p in find_input("train.csv") if (p.parent / "jpeg" / "train").is_dir())
print("competition data:", COMP)
CACHE = Path(f"/tmp/train_{SIZE}")  # scratch, not /kaggle/working (avoids saving 33k files as output)
WORK = Path("/kaggle/working")
torch.manual_seed(SEED); np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- folds: grouped by patient_id (no patient in train and val) ----------
fold_files = find_input("train_folds.csv")
if fold_files:
    df = pd.read_csv(fold_files[0]); print("using uploaded folds:", fold_files[0])
else:
    df = pd.read_csv(COMP / "train.csv"); df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for f, (_, va) in enumerate(sgkf.split(df, df.target, groups=df.patient_id)):
        df.loc[va, "fold"] = f
    print("recomputed folds (upload train_folds.csv to match the MCP server exactly)")
assert df.groupby("patient_id").fold.nunique().max() == 1

# ---------- one-time resize of the original JPEGs ----------
def resize_one(name):
    out = CACHE / f"{name}.jpg"
    if out.exists():
        return
    im = Image.open(COMP / "jpeg" / "train" / f"{name}.jpg")
    im.draft("RGB", (SIZE * 2, SIZE * 2))          # fast JPEG decode at reduced scale
    im.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC).save(out, quality=95)

CACHE.mkdir(exist_ok=True)
t = time.time()
with ProcessPoolExecutor(os.cpu_count()) as ex:
    list(ex.map(resize_one, df.image_name, chunksize=64))
print(f"resized {len(df)} images in {time.time() - t:.0f}s")

# ---------- data ----------
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

class DS(Dataset):
    def __init__(self, d, train):
        self.names, self.y, self.train = d.image_name.values, d.target.values.astype("float32"), train
    def __len__(self):
        return len(self.names)
    def __getitem__(self, i):
        x = torch.from_numpy(np.asarray(Image.open(CACHE / f"{self.names[i]}.jpg"))).permute(2, 0, 1).float() / 255
        if self.train:
            if np.random.rand() < 0.5: x = x.flip(2)
            if np.random.rand() < 0.5: x = x.flip(1)
            x = torch.rot90(x, np.random.randint(4), (1, 2))
            x = (x * np.random.uniform(0.85, 1.15)).clamp(0, 1)   # brightness jitter
        return (x - MEAN) / STD, self.y[i]

def predict(model, loader):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
        for x, _ in loader:
            x = x.to(dev)
            p = (model(x).sigmoid() + model(x.flip(3)).sigmoid() + model(x.flip(2)).sigmoid()) / 3  # flip TTA
            out.append(p.float().squeeze(1).cpu().numpy())
    return np.concatenate(out)

# ---------- 5-fold training ----------
oof = np.zeros(len(df)); fold_auc = {}
for f in range(5):
    tr, va = df[df.fold != f], df[df.fold == f]
    assert not set(tr.patient_id) & set(va.patient_id)
    tl = DataLoader(DS(tr, True), BS, shuffle=True, num_workers=4, drop_last=True)
    vl = DataLoader(DS(va, False), BS * 2, num_workers=4)
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(tl))
    # class imbalance (~1.8% positives): moderate positive weight
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=dev))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    best, best_pred = -1, None
    for ep in range(EPOCHS):
        model.train(); t = time.time()
        for x, y in tl:
            x, y = x.to(dev), y.to(dev).unsqueeze(1)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        p = predict(model, vl); auc = roc_auc_score(va.target, p)
        print(f"fold {f} epoch {ep} val AUC {auc:.4f} ({time.time() - t:.0f}s)")
        best = max(best, auc)
    # OOF uses the FINAL epoch (fixed schedule), not the best epoch: picking the best
    # epoch on the validation fold would leak validation labels into model selection.
    oof[va.index] = p
    fold_auc[f] = {"last_epoch_auc": round(auc, 4), "best_epoch_auc_for_reference": round(best, 4)}
    # save the FINAL-epoch model (the one that produced this fold's OOF scores)
    (WORK / "models").mkdir(exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
               WORK / "models" / f"effb0_fold{f}.pth")
    del model, opt; torch.cuda.empty_cache()

out = df[["image_name", "patient_id", "fold", "target"]].copy(); out["pred"] = oof
out.to_csv(WORK / "oof_efficientnet.csv", index=False)
res = {"model": "efficientnet_b0", "img_size": SIZE, "epochs": EPOCHS,
       "oof_auc": round(roc_auc_score(df.target, oof), 4), "folds": fold_auc,
       "fold_auc_mean": round(float(np.mean([v["last_epoch_auc"] for v in fold_auc.values()])), 4),
       "fold_auc_std": round(float(np.std([v["last_epoch_auc"] for v in fold_auc.values()])), 4)}
(WORK / "efficientnet_auc.json").write_text(json.dumps(res, indent=2)); print(res)

card = {"name": "effb0-siim2020", "version": "1.0", "arch": "timm efficientnet_b0, num_classes=1 (logit)",
        "input": {"size": SIZE, "resize": "bicubic, square", "mean": [0.485, 0.456, 0.406],
                  "std": [0.229, 0.224, 0.225]},
        "tta": "mean sigmoid of original, horizontal flip, vertical flip",
        "folds": {str(f): {"file": f"models/effb0_fold{f}.pth",
                           "validated_on_fold": f, "trained_on_folds": [g for g in range(5) if g != f]}
                  for f in range(5)},
        "metrics": res, "data": "SIIM-ISIC 2020 training set (CC BY-NC 4.0)",
        "use": "Research/educational only; not a diagnosis."}
(WORK / "model_card.json").write_text(json.dumps(card, indent=2)); print("saved models + model_card.json")
