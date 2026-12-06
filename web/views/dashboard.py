from flask import Blueprint, render_template

from dermaflow_core import db as _db
from . import one, rows

bp = Blueprint("dashboard", __name__)


@bp.get("/")
def index():
    stats = one("SELECT * FROM v_dashboard_stats")
    stats["lesions"] = one("SELECT COUNT(DISTINCT lesion_id) AS n FROM skin_images")["n"]
    model = one("""SELECT model_name, version, oof_auc, fold_auc_mean, fold_auc_std, model_card
                     FROM model_versions WHERE is_active = 'Y'""")
    if model:
        model["threshold"] = _db.as_json(model.pop("model_card"))["decision_threshold"]
    by_site = rows("""SELECT m.anatom_site AS label, COUNT(*) AS images, SUM(i.gt_target) AS malignant
                        FROM skin_images i JOIN image_metadata m ON m.image_id = i.image_id
                       GROUP BY m.anatom_site ORDER BY images DESC""")
    by_age = rows("""SELECT CASE WHEN m.age_approx IS NULL THEN 'Unknown'
                                 ELSE TO_CHAR(TRUNC(m.age_approx / 10) * 10) || 's' END AS label,
                            COUNT(*) AS images, SUM(i.gt_target) AS malignant,
                            MIN(NVL(m.age_approx, 999)) AS sort_key
                       FROM skin_images i JOIN image_metadata m ON m.image_id = i.image_id
                      GROUP BY CASE WHEN m.age_approx IS NULL THEN 'Unknown'
                                    ELSE TO_CHAR(TRUNC(m.age_approx / 10) * 10) || 's' END
                      ORDER BY sort_key""")
    statuses = {r["status"]: r["n"] for r in rows("SELECT status, COUNT(*) AS n FROM lesion_cases GROUP BY status")}
    recent = rows("""SELECT a.activity_type, a.detail, a.actor, a.created_at, a.new_status, a.old_status,
                            c.case_id, c.case_number
                       FROM case_activities a JOIN lesion_cases c ON c.case_id = a.case_id
                      ORDER BY a.activity_id DESC FETCH FIRST 8 ROWS ONLY""")
    review = rows("""SELECT case_id, case_number, title, subject_id, status, latest_class, latest_probability,
                            updated_at FROM v_case_overview WHERE status IN ('ANALYZED', 'IN_REVIEW')
                      ORDER BY updated_at DESC FETCH FIRST 6 ROWS ONLY""")
    return render_template("dashboard.html", stats=stats, model=model, by_site=by_site, by_age=by_age,
                           statuses=statuses, recent=recent, review=review)
