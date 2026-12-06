"""Reports: model performance and experiment results (results/experiments.json) plus
live operational statistics from the case database."""
import json

from flask import Blueprint, abort, render_template, send_file

from dermaflow_core import config
from . import one, rows

bp = Blueprint("reports", __name__)
RESULTS = config.ROOT / "results" / "experiments.json"


@bp.get("/reports/")
def index():
    exp = json.loads(RESULTS.read_text()) if RESULTS.exists() else None
    volume = rows("""SELECT TO_CHAR(TRUNC(created_at), 'YYYY-MM-DD') AS label, COUNT(*) AS n,
                            SUM(CASE WHEN predicted_class = 'malignant' THEN 1 ELSE 0 END) AS malignant
                       FROM ai_analyses GROUP BY TRUNC(created_at) ORDER BY TRUNC(created_at)
                      FETCH FIRST 30 ROWS ONLY""")
    totals = one("""SELECT COUNT(*) AS analyses, COUNT(DISTINCT image_id) AS images, COUNT(DISTINCT case_id) AS cases,
                           SUM(CASE WHEN predicted_class = 'malignant' THEN 1 ELSE 0 END) AS malignant
                      FROM ai_analyses""")
    agents = rows("""SELECT agent_name, COUNT(*) AS steps,
                            SUM(CASE WHEN status = 'COMPLETED' THEN 1 ELSE 0 END) AS completed,
                            SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) AS failed,
                            SUM(CASE WHEN status = 'DENIED' THEN 1 ELSE 0 END) AS denied,
                            ROUND(MEDIAN(CASE WHEN status = 'COMPLETED' THEN duration_ms END), 1) AS median_ms
                       FROM agent_executions WHERE agent_name <> 'Coordinator'
                      GROUP BY agent_name ORDER BY agent_name""")
    awaiting = rows("""SELECT case_id, case_number, title, subject_id, status, latest_class, latest_probability,
                              updated_at FROM v_case_overview WHERE status IN ('ANALYZED', 'IN_REVIEW')
                        ORDER BY updated_at FETCH FIRST 10 ROWS ONLY""")
    return render_template("reports.html", exp=exp, volume=volume, totals=totals, agents=agents, awaiting=awaiting)


@bp.get("/reports/experiments.json")
def download():
    if not RESULTS.exists():
        abort(404)
    return send_file(RESULTS, mimetype="application/json", as_attachment=True, download_name="dermaflow_experiments.json")
