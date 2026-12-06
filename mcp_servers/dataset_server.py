"""MCP Server 1: Dataset Server (read-only data access).

Tools
  search_images, get_image_metadata, get_subject_profile, get_lesion_history,
  get_ground_truth (restricted)
  dataset_stats, query_metadata, get_patient_lesions   (kept from the paper's server
  so the 95-question benchmark runs unchanged)

Per-image ground-truth labels are never returned by the general tools. Only
get_ground_truth returns them, and only when the server is started with
DERMAFLOW_ALLOW_GROUND_TRUTH=1 (the evaluation/report context).

    python mcp_servers/dataset_server.py        # stdio
"""
import os
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from mcp.server.mcpserver import MCPServer

from _common import conn, db

mcp = MCPServer("dermaflow-dataset", version="1.0.0")
ALLOW_GT = os.environ.get("DERMAFLOW_ALLOW_GROUND_TRUTH") == "1"

# In-memory frame for the aggregate tools (33k rows, loaded once from Oracle)
df = pd.DataFrame(db.rows(conn(), """
    SELECT l.image_id AS image_name, l.subject_id AS patient_id, l.lesion_id, l.sex, l.age_approx,
           l.anatom_site AS anatom_site_general_challenge, l.cv_fold AS fold, i.gt_target AS target
      FROM v_image_library l JOIN skin_images i ON i.image_id = l.image_id"""))
df["age_approx"] = pd.to_numeric(df.age_approx)
# keep the original Kaggle row order, so list outputs match the paper's server exactly
_order = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "train_folds.csv", usecols=["image_name"])
df = _order.merge(df, on="image_name", how="left")


def _summary(d: pd.DataFrame) -> dict:
    return {"images": int(len(d)), "patients": int(d.patient_id.nunique()),
            "malignant": int(d.target.sum()),
            "malignant_rate": round(float(d.target.mean()), 4) if len(d) else None}


# ------------------------------------------------------------- DermaFlow tools
@mcp.tool()
def search_images(subject_id: Optional[str] = None, lesion_id: Optional[str] = None,
                  sex: Optional[Literal["male", "female", "unknown"]] = None,
                  site: Optional[str] = None, age_min: Optional[int] = None,
                  age_max: Optional[int] = None, limit: int = 20, offset: int = 0) -> dict:
    """Search the image library (SIIM-ISIC 2020 training images). Filters: subject_id
    (e.g. 'IP_7279968'), lesion_id, sex, anatomical site ('torso', 'head/neck',
    'upper extremity', 'lower extremity', 'palms/soles', 'oral/genital', 'unknown'),
    age range. Returns image IDs, metadata and thumbnail URLs; never diagnosis labels.
    limit is capped at 100."""
    where, p = [], {}
    for col, val in [("subject_id", subject_id), ("lesion_id", lesion_id), ("sex", sex), ("anatom_site", site)]:
        if val:
            where.append(f"{col} = :{col}"); p[col] = val
    if age_min is not None:
        where.append("age_approx >= :age_min"); p["age_min"] = age_min
    if age_max is not None:
        where.append("age_approx <= :age_max"); p["age_max"] = age_max
    w = ("WHERE " + " AND ".join(where)) if where else ""
    total = db.one(conn(), f"SELECT COUNT(*) AS n FROM v_image_library {w}", p)["n"]
    p.update(off=max(offset, 0), lim=max(1, min(limit, 100)))
    items = db.rows(conn(), f"""SELECT image_id, subject_id, lesion_id, sex, age_approx, anatom_site,
                                       thumbnail_url, license FROM v_image_library {w}
                                 ORDER BY subject_id, image_id OFFSET :off ROWS FETCH NEXT :lim ROWS ONLY""", p)
    return {"total": int(total), "offset": p["off"], "count": len(items), "images": items}


@mcp.tool()
def get_image_metadata(image_id: str) -> dict:
    """Metadata for one image (e.g. 'ISIC_2637011'): subject, lesion, sex, approximate
    age, anatomical site, CV fold, image/thumbnail URLs, license and attribution.
    No diagnosis label."""
    r = db.one(conn(), "SELECT * FROM v_image_library WHERE image_id = :1", [image_id])
    return r or {"error": f"image {image_id} not found"}


@mcp.tool()
def get_subject_profile(subject_id: str) -> dict:
    """Profile of one pseudonymous research subject (e.g. 'IP_7279968'): sex, age range,
    number of images and lesions, the lesion list, and the subject's DermaFlow cases."""
    s = db.one(conn(), "SELECT * FROM v_subject_summary WHERE subject_id = :1", [subject_id])
    if not s:
        return {"error": f"subject {subject_id} not found"}
    s["lesions"] = db.rows(conn(), """SELECT lesion_id, COUNT(*) AS n_images, MIN(anatom_site) AS site,
                                             LISTAGG(image_id, ',') WITHIN GROUP (ORDER BY image_id) AS image_ids
                                        FROM v_image_library WHERE subject_id = :1
                                       GROUP BY lesion_id ORDER BY lesion_id""", [subject_id])
    s["cases"] = db.rows(conn(), """SELECT case_id, case_number, title, status, n_images, latest_class,
                                           latest_probability FROM v_case_overview
                                     WHERE subject_id = :1 ORDER BY case_id""", [subject_id])
    return s


@mcp.tool()
def get_lesion_history(lesion_id: str) -> dict:
    """History of one lesion (e.g. 'IL_7972535'): its images, every DermaFlow case that
    includes it, and every AI analysis run on its images (newest first)."""
    imgs = db.rows(conn(), """SELECT image_id, subject_id, age_approx, anatom_site, thumbnail_url
                                FROM v_image_library WHERE lesion_id = :1 ORDER BY image_id""", [lesion_id])
    if not imgs:
        return {"error": f"lesion {lesion_id} not found"}
    cases = db.rows(conn(), """SELECT DISTINCT c.case_id, c.case_number, c.status, c.title
                                 FROM lesion_cases c JOIN case_images ci ON ci.case_id = c.case_id
                                 JOIN skin_images i ON i.image_id = ci.image_id
                                WHERE i.lesion_id = :1 ORDER BY c.case_id""", [lesion_id])
    analyses = db.rows(conn(), """SELECT a.analysis_id, a.case_id, a.image_id, a.predicted_class,
                                         a.malignant_probability, a.fold_used, a.created_at
                                    FROM ai_analyses a JOIN skin_images i ON i.image_id = a.image_id
                                   WHERE i.lesion_id = :1 ORDER BY a.analysis_id DESC""", [lesion_id])
    return {"lesion_id": lesion_id, "subject_id": imgs[0]["subject_id"], "images": imgs,
            "cases": cases, "analyses": analyses}


@mcp.tool()
def get_ground_truth(image_id: str) -> dict:
    """RESTRICTED. Histopathology/follow-up label for one image (diagnosis, benign or
    malignant). Only available in the evaluation context; returns an access-denied
    error otherwise."""
    if not ALLOW_GT:
        return {"error": "access denied: ground truth is only available to the evaluation context",
                "denied": True}
    r = db.one(conn(), """SELECT image_id, gt_diagnosis AS diagnosis, gt_benign_malignant AS benign_malignant,
                                 gt_target AS target FROM skin_images WHERE image_id = :1""", [image_id])
    return r or {"error": f"image {image_id} not found"}


# ------------------------------------------------- paper benchmark tools (unchanged)
@mcp.tool()
def dataset_stats() -> dict:
    """Overall statistics of the SIIM-ISIC 2020 training set: image count,
    patient count, malignant count and rate, and missing-value counts."""
    return {**_summary(df),
            "missing_age": int(df.age_approx.isna().sum()),
            "unknown_sex": int((df.sex == "unknown").sum()),
            "unknown_site": int((df.anatom_site_general_challenge == "unknown").sum())}


@mcp.tool()
def query_metadata(
    sex: Optional[Literal["male", "female", "unknown"]] = None,
    site: Optional[str] = None,
    age_min: Optional[float] = None,
    age_max: Optional[float] = None,
    group_by: Optional[Literal["sex", "site", "age"]] = None,
) -> dict:
    """Filter the training-set metadata and return aggregate counts
    (images, patients, malignant, malignant_rate). Optional filters: sex,
    anatomical site (e.g. 'torso', 'head/neck', 'upper extremity',
    'lower extremity', 'palms/soles', 'oral/genital', 'unknown'),
    and an inclusive age range. Optional group_by splits the result
    by sex, site, or 10-year age band. Returns aggregates only."""
    d = df
    if sex:
        d = d[d.sex == sex]
    if site:
        d = d[d.anatom_site_general_challenge == site]
    if age_min is not None:
        d = d[d.age_approx >= age_min]
    if age_max is not None:
        d = d[d.age_approx <= age_max]
    result = {"filters": {"sex": sex, "site": site, "age_min": age_min, "age_max": age_max},
              "overall": _summary(d)}
    if group_by:
        key = {"sex": d.sex, "site": d.anatom_site_general_challenge,
               "age": (d.age_approx // 10 * 10).astype("Int64").astype(str) + "s"}[group_by]
        result["groups"] = {str(k): _summary(g) for k, g in d.groupby(key)}
    return result


@mcp.tool()
def get_patient_lesions(patient_id: str) -> dict:
    """List all lesion images for one patient (e.g. 'IP_7279968') with sex,
    approximate age, anatomical site, and CV fold. Per-lesion malignancy
    labels are intentionally NOT returned; use predict_lesion for model scores."""
    d = df[df.patient_id == patient_id]
    if d.empty:
        return {"error": f"patient_id {patient_id} not found"}
    return {"patient_id": patient_id, "n_lesions": int(len(d)),
            "sites": d.anatom_site_general_challenge.value_counts().to_dict(),
            "lesions": [{"image_name": r.image_name, "sex": r.sex,
                         "age_approx": None if pd.isna(r.age_approx) else float(r.age_approx),
                         "site": r.anatom_site_general_challenge, "fold": int(r.fold)}
                        for r in d.itertuples()]}


if __name__ == "__main__":
    mcp.run()
