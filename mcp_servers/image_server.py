"""MCP Server 2: Image Analysis Server (AI operations).

Tools
  preprocess_image, classify_skin_lesion, generate_gradcam, get_model_information,
  compare_predictions
  predict_lesion, patient_outlier_score   (kept from the paper's server for the benchmark)

Images come from the ISIC Archive into memory; nothing from the dataset is written
to disk. Only derived Grad-CAM overlays are saved (var/gradcam/).

    python mcp_servers/image_server.py        # stdio
"""
import time
from typing import Literal

import pandas as pd
from mcp.server.mcpserver import MCPServer

from _common import conn, db
from dermaflow_core import config, inference as inf

mcp = MCPServer("dermaflow-image-analysis", version="1.0.0")
DISCLAIMER = config.DISCLAIMER


def _image(image_id: str) -> dict | None:
    return db.one(conn(), "SELECT image_id, subject_id, cv_fold, image_url FROM skin_images WHERE image_id = :1",
                  [image_id])


def _active_model() -> dict:
    m = db.one(conn(), """SELECT model_version_id, model_name, version, architecture, oof_auc, fold_auc_mean,
                                 fold_auc_std, model_card FROM model_versions WHERE is_active = 'Y'""")
    m["model_card"] = db.as_json(m["model_card"])
    return m


@mcp.tool()
def preprocess_image(image_id: str) -> dict:
    """Fetch one dataset image (e.g. 'ISIC_2637011') from the ISIC Archive into memory
    and preprocess it as in training (bicubic resize to 256x256, RGB). Returns the
    original size, bytes fetched, whether it was cached, and the time taken."""
    img = _image(image_id)
    if not img:
        return {"error": f"image {image_id} not found"}
    t = time.perf_counter()
    try:
        p = inf.fetch_preprocessed(image_id, img["image_url"])
    except Exception as e:
        return {"error": f"could not fetch image: {type(e).__name__}: {e}"}
    return {"image_id": image_id, "original_size": list(p["original_size"]), "input_size": [inf.SIZE, inf.SIZE],
            "bytes_fetched": p["bytes"], "cache_hit": p["cache_hit"],
            "ms": round((time.perf_counter() - t) * 1000, 1), "stored_on_disk": False}


@mcp.tool()
def classify_skin_lesion(image_id: str, mode: Literal["leakage_safe", "ensemble"] = "leakage_safe") -> dict:
    """Classify one dataset image as benign or malignant with EfficientNet-B0.
    mode='leakage_safe' (default) uses the fold model that never saw this patient;
    'ensemble' averages all 5 fold models (only fair for images outside the training set).
    Returns malignant probability, predicted class at the model's decision threshold,
    percentile among all training scores, model version and fold used.
    Model confidence is not clinical certainty. Research use only."""
    img = _image(image_id)
    if not img:
        return {"error": f"image {image_id} not found"}
    try:
        p = inf.fetch_preprocessed(image_id, img["image_url"])
    except Exception as e:
        return {"error": f"could not fetch image: {type(e).__name__}: {e}"}
    t = time.perf_counter()
    folds = [int(img["cv_fold"])] if mode == "leakage_safe" else [0, 1, 2, 3, 4]
    prob = inf.predict(inf.to_tensor(p["image"]), folds)
    m = _active_model()
    thr = m["model_card"]["decision_threshold"]["threshold"]
    return {"image_id": image_id, "subject_id": img["subject_id"], "malignant_probability": round(prob, 6),
            "predicted_class": "malignant" if prob >= thr else "benign", "decision_threshold": thr,
            "percentile": inf.percentile(prob), "mode": mode,
            "fold_used": folds[0] if mode == "leakage_safe" else None,
            "model_version_id": m["model_version_id"], "model": f'{m["model_name"]} v{m["version"]}',
            "inference_ms": round((time.perf_counter() - t) * 1000, 1), "note": DISCLAIMER}


@mcp.tool()
def generate_gradcam(image_id: str) -> dict:
    """Grad-CAM heatmap for one dataset image: which regions most raised the malignant
    score, using the same leakage-safe fold model as classify_skin_lesion. Saves a PNG
    overlay and returns its path, where the attention peaks (3x3 grid), and a reliability
    flag: for images scored below the decision threshold the heatmap is weak and should
    not be read as an explanation. A heatmap shows model attention, not a lesion
    boundary or a diagnosis."""
    img = _image(image_id)
    if not img:
        return {"error": f"image {image_id} not found"}
    try:
        p = inf.fetch_preprocessed(image_id, img["image_url"])
    except Exception as e:
        return {"error": f"could not fetch image: {type(e).__name__}: {e}"}
    t = time.perf_counter()
    fold = int(img["cv_fold"])
    x = inf.to_tensor(p["image"])
    cam = inf.gradcam(x, fold)
    prob = inf.predict(x, [fold])
    thr = _active_model()["model_card"]["decision_threshold"]["threshold"]
    config.GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    out = config.GRADCAM_DIR / f"{image_id}_fold{fold}.png"
    inf.overlay(p["image"], cam).save(out)
    r, c = divmod(int(cam.argmax()), inf.SIZE)
    names = ["top", "middle", "bottom"], ["left", "centre", "right"]
    return {"image_id": image_id, "fold_used": fold, "gradcam_path": str(out.relative_to(config.ROOT)),
            "peak_region": f"{names[0][r * 3 // inf.SIZE]}-{names[1][c * 3 // inf.SIZE]}",
            "share_of_image_above_50pct": round(float((cam >= 0.5).mean()), 3),
            "malignant_probability": round(prob, 6),
            "explanation_reliability": "normal" if prob >= thr else "low",
            "caution": None if prob >= thr else ("Score is below the decision threshold: a heatmap of the "
                                                "malignant score is weak and often highlights background "
                                                "(hair, edges, ruler marks). Do not read it as an explanation."),
            "ms": round((time.perf_counter() - t) * 1000, 1), "note": DISCLAIMER}


@mcp.tool()
def get_model_information() -> dict:
    """The active classification model: name, version, architecture, cross-validated
    performance (out-of-fold AUC, fold mean and SD), decision threshold with its
    sensitivity/specificity, preprocessing, and the training data and license."""
    m = _active_model()
    card = m.pop("model_card")
    return {**m, "decision_threshold": card["decision_threshold"], "input": card["input"],
            "tta": card["tta"], "data": card["data"], "use": card["use"],
            "leakage_rule": "dataset images are scored by the fold model that excluded their patient"}


@mcp.tool()
def compare_predictions(image_id: str) -> dict:
    """Compare model outputs for one image: the live EfficientNet score, the stored
    out-of-fold EfficientNet score from the paper's run, and the metadata-only
    logistic-regression baseline (age, sex, site). Research use only."""
    img = _image(image_id)
    if not img:
        return {"error": f"image {image_id} not found"}
    live = classify_skin_lesion(image_id)
    if "error" in live:
        return live
    oof = inf.oof_scores()
    meta = _meta_scores()
    return {"image_id": image_id,
            "efficientnet_live": live["malignant_probability"],
            "efficientnet_stored_oof": round(float(oof.loc[image_id, "pred"]), 6),
            "abs_difference": round(abs(live["malignant_probability"] - float(oof.loc[image_id, "pred"])), 6),
            "metadata_logreg_oof": round(float(meta.loc[image_id, "pred"]), 6),
            "efficientnet_percentile": live["percentile"],
            "metadata_percentile": round(float(meta.loc[image_id, "pct"]), 2),
            "note": DISCLAIMER}


_meta = None
def _meta_scores() -> pd.DataFrame:
    global _meta
    if _meta is None:
        _meta = pd.read_csv(config.MODEL_DIR / "oof_metadata_logreg.csv").set_index("image_name")
        _meta["pct"] = _meta.pred.rank(pct=True) * 100
    return _meta


# ------------------------------------------------- paper benchmark tools (unchanged)
_df = pd.read_csv(config.DATA_DIR / "train_folds.csv")
_df["anatom_site_general_challenge"] = _df["anatom_site_general_challenge"].fillna("unknown")
_df = _df.merge(pd.read_csv(config.MODEL_DIR / "oof_efficientnet.csv")[["image_name", "pred"]],
                on="image_name", how="left")
_df["pred_pct"] = _df["pred"].rank(pct=True)
PRED_MODEL = "efficientnet"


@mcp.tool()
def predict_lesion(image_name: str) -> dict:
    """Out-of-fold model score for one lesion image (e.g. 'ISIC_2637011'):
    predicted malignancy probability, its percentile among all 33,126
    training images, the model used, and the CV fold. The score comes from a
    model trained on folds that exclude this patient. Research use only."""
    d = _df[_df.image_name == image_name]
    if d.empty:
        return {"error": f"image_name {image_name} not found"}
    r = d.iloc[0]
    return {"image_name": image_name, "patient_id": r.patient_id, "model": PRED_MODEL, "fold": int(r.fold),
            "score": round(float(r.pred), 4), "percentile": round(float(r.pred_pct) * 100, 1),
            "note": DISCLAIMER}


@mcp.tool()
def patient_outlier_score(patient_id: str) -> dict:
    """'Ugly duckling' analysis for one patient: compares each lesion's model
    score with the patient's other lesions (z-score within patient) and
    returns the most atypical lesion. Needs at least 3 lesions for a
    within-patient comparison. Research use only."""
    d = _df[_df.patient_id == patient_id]
    if d.empty:
        return {"error": f"patient_id {patient_id} not found"}
    if len(d) < 3:
        return {"patient_id": patient_id, "n_lesions": int(len(d)),
                "error": "need at least 3 lesions for within-patient comparison"}
    mu, sd = d.pred.mean(), d.pred.std(ddof=0)
    z = (d.pred - mu) / sd if sd > 0 else d.pred * 0
    d = d.assign(z=z).sort_values("z", ascending=False)
    top = d.iloc[0]
    return {"patient_id": patient_id, "model": PRED_MODEL, "n_lesions": int(len(d)),
            "patient_mean_score": round(float(mu), 4),
            "most_atypical": {"image_name": top.image_name, "site": top.anatom_site_general_challenge,
                              "score": round(float(top.pred), 4), "z": round(float(top.z), 2)},
            "top3": [{"image_name": r.image_name, "score": round(float(r.pred), 4), "z": round(float(r.z), 2)}
                     for r in d.head(3).itertuples()],
            "note": DISCLAIMER}


if __name__ == "__main__":
    mcp.run()
