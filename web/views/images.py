from flask import Blueprint, abort, render_template, request

from . import one, page_args, pager, rows

bp = Blueprint("images", __name__, url_prefix="/images")
SITES = ["torso", "lower extremity", "upper extremity", "head/neck", "palms/soles", "oral/genital", "unknown"]


@bp.get("/")
def index():
    a = request.args
    f = {"subject": (a.get("subject") or "").strip().upper(), "lesion": (a.get("lesion") or "").strip().upper(),
         "site": a.get("site") or "", "sex": a.get("sex") or "",
         "age_min": a.get("age_min", type=int), "age_max": a.get("age_max", type=int),
         "labels": a.get("labels") == "1", "q": (a.get("q") or "").strip().upper()}
    where, p = [], {}
    if f["q"]:
        where.append("l.image_id LIKE :q"); p["q"] = f"%{f['q']}%"
    if f["subject"]:
        where.append("l.subject_id = :subject"); p["subject"] = f["subject"]
    if f["lesion"]:
        where.append("l.lesion_id = :lesion"); p["lesion"] = f["lesion"]
    if f["site"] in SITES:
        where.append("l.anatom_site = :site"); p["site"] = f["site"]
    if f["sex"] in ("male", "female", "unknown"):
        where.append("l.sex = :sex"); p["sex"] = f["sex"]
    if f["age_min"] is not None:
        where.append("l.age_approx >= :amin"); p["amin"] = f["age_min"]
    if f["age_max"] is not None:
        where.append("l.age_approx <= :amax"); p["amax"] = f["age_max"]
    w = ("WHERE " + " AND ".join(where)) if where else ""
    total = one(f"SELECT COUNT(*) AS n FROM v_image_library l {w}", p)["n"]
    page, off, size = page_args(48)
    items = rows(f"""SELECT l.image_id, l.subject_id, l.lesion_id, l.sex, l.age_approx, l.anatom_site,
                            l.thumbnail_url, i.gt_benign_malignant
                       FROM v_image_library l JOIN skin_images i ON i.image_id = l.image_id {w}
                      ORDER BY l.image_id OFFSET :off ROWS FETCH NEXT :lim ROWS ONLY""",
                 {**p, "off": off, "lim": size})
    return render_template("images/index.html", items=items, pg=pager(total, page, size), f=f, sites=SITES)


@bp.get("/<image_id>")
def detail(image_id):
    im = one("""SELECT l.*, i.gt_diagnosis, i.gt_benign_malignant FROM v_image_library l
                  JOIN skin_images i ON i.image_id = l.image_id WHERE l.image_id = :1""", [image_id])
    if not im:
        abort(404)
    same_lesion = rows("""SELECT image_id, thumbnail_url FROM v_image_library
                           WHERE lesion_id = :1 AND image_id <> :2""", [im["lesion_id"], image_id])
    cases = rows("""SELECT c.case_id, c.case_number, c.title, c.status FROM lesion_cases c
                      JOIN case_images ci ON ci.case_id = c.case_id WHERE ci.image_id = :1""", [image_id])
    open_cases = rows("""SELECT case_id, case_number, title FROM lesion_cases
                          WHERE subject_id = :1 AND status <> 'CLOSED'
                            AND case_id NOT IN (SELECT case_id FROM case_images WHERE image_id = :2)
                          ORDER BY case_id DESC""", [im["subject_id"], image_id])
    analyses = rows("""SELECT a.analysis_id, a.case_id, a.predicted_class, a.malignant_probability, a.created_at
                         FROM ai_analyses a WHERE a.image_id = :1 ORDER BY a.analysis_id DESC""", [image_id])
    return render_template("images/detail.html", im=im, same_lesion=same_lesion, cases=cases,
                           open_cases=open_cases, analyses=analyses, show_label=request.args.get("labels") == "1")
