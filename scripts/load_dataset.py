"""Load SIIM-ISIC 2020 metadata (no images) and the model registry into Oracle.

Sources (all small CSV/JSON files in the repo):
  data/train_folds.csv  - Kaggle metadata + patient-grouped CV fold (same folds as the paper)
  data/isic_index.csv   - ISIC Archive lesion_id, image/thumbnail URLs, license, attribution
  models/model_card.json, models/efficientnet_auc.json, models/oof_efficientnet.csv

    python scripts/load_dataset.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dermaflow_core import config, db  # noqa: E402


def decision_threshold(oof: pd.DataFrame) -> dict:
    """Youden's J on the out-of-fold scores (chosen on OOF data: report as such)."""
    fpr, tpr, thr = roc_curve(oof.target, oof.pred)
    i = int(np.argmax(tpr - fpr))
    return {"threshold": float(thr[i]), "sensitivity": round(float(tpr[i]), 4),
            "specificity": round(float(1 - fpr[i]), 4), "method": "Youden J on out-of-fold scores"}


def main():
    t = pd.read_csv(config.DATA_DIR / "train_folds.csv")
    idx = pd.read_csv(config.DATA_DIR / "isic_index.csv")
    df = t.merge(idx, left_on="image_name", right_on="image_id", how="left", suffixes=("", "_isic"))
    assert df.image_id.notna().all(), "every image must be in the ISIC index"
    assert (df.patient_id == df.patient_id_isic).all(), "patient ids must agree"
    df["sex"] = df.sex.fillna("unknown")
    df["anatom_site_general_challenge"] = df.anatom_site_general_challenge.fillna("unknown")
    none = lambda v: None if pd.isna(v) else v  # noqa: E731

    subjects = df.groupby("patient_id").sex.agg(lambda s: s.mode().iat[0]).reset_index()
    conn = db.connect("loader")
    cur = conn.cursor()
    for table in ["review_notes", "case_activities", "agent_executions", "ai_analyses", "case_images",
                  "lesion_cases", "model_versions", "image_metadata", "skin_images", "research_subjects"]:
        cur.execute(f"DELETE FROM {table}")
    cur.executemany("INSERT INTO research_subjects (subject_id, sex) VALUES (:1, :2)",
                    list(subjects.itertuples(index=False, name=None)))
    cur.executemany(
        """INSERT INTO skin_images (image_id, subject_id, lesion_id, cv_fold, thumbnail_url, image_url,
                                    license, attribution, gt_diagnosis, gt_benign_malignant, gt_target)
           VALUES (:1, :2, :3, :4, :5, :6, :7, :8, :9, :10, :11)""",
        [(r.image_name, r.patient_id, r.lesion_id, int(r.fold), r.thumbnail_url, r.image_url,
          r.license, none(r.attribution), r.diagnosis, r.benign_malignant, int(r.target))
         for r in df.itertuples()], batch_size=5000)
    cur.executemany(
        "INSERT INTO image_metadata (image_id, sex, age_approx, anatom_site) VALUES (:1, :2, :3, :4)",
        [(r.image_name, r.sex, None if pd.isna(r.age_approx) else int(r.age_approx),
          r.anatom_site_general_challenge) for r in df.itertuples()], batch_size=5000)

    card = json.loads((config.MODEL_DIR / "model_card.json").read_text())
    auc = json.loads((config.MODEL_DIR / "efficientnet_auc.json").read_text())
    oof = pd.read_csv(config.MODEL_DIR / "oof_efficientnet.csv")
    card["decision_threshold"] = decision_threshold(oof)
    cur.execute(
        """INSERT INTO model_versions (model_name, version, architecture, oof_auc, fold_auc_mean,
                                       fold_auc_std, artifact_path, model_card, is_active)
           VALUES (:1, :2, :3, :4, :5, :6, :7, :8, 'Y')""",
        [card["name"], card["version"], card["arch"], auc["oof_auc"], auc["fold_auc_mean"],
         auc["fold_auc_std"], "models/models/effb0_fold{0..4}.pth", json.dumps(card)])
    conn.commit()
    print("loaded:", db.one(conn, "SELECT * FROM v_dashboard_stats"))
    print("threshold:", card["decision_threshold"])


if __name__ == "__main__":
    main()
