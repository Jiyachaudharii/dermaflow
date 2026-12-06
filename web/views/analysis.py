"""AI analysis: start the A2A Analyze workflow, follow it live, list past runs."""
import asyncio
import sys
import threading
import uuid

from flask import Blueprint, abort, flash, jsonify, redirect, render_template, request, send_from_directory, url_for

from dermaflow_core import config
from . import one, rows

sys.path.insert(0, str(config.ROOT / "agents"))
import launcher  # noqa: E402
import workflow  # noqa: E402

bp = Blueprint("analysis", __name__)


def _run_in_background(case_id: int, image_id: str, wf: str):
    def target():
        try:
            asyncio.run(workflow.analyze(case_id, image_id, wf))
        except Exception as e:  # agents unreachable mid-run etc.; the case page shows the failure
            print(f"[workflow {wf}] crashed: {type(e).__name__}: {e}", file=sys.stderr)
    threading.Thread(target=target, daemon=True, name=f"wf-{wf}").start()


@bp.post("/cases/<int:case_id>/analyze")
def start(case_id):
    if not one("SELECT case_id FROM lesion_cases WHERE case_id = :1", [case_id]):
        abort(404)
    image_id = (request.form.get("image_id") or "").strip().upper()
    status = launcher.agent_status()
    if not all(status.values()):
        down = ", ".join(k for k, up in status.items() if not up)
        flash(f"The AI agents are not running ({down}). Start DermaFlow with run_web.py.", "danger")
        return redirect(url_for("cases.detail", case_id=case_id))
    wf = uuid.uuid4().hex[:12]
    _run_in_background(case_id, image_id, wf)
    return redirect(url_for("cases.detail", case_id=case_id, wf=wf) + "#workflow")


@bp.get("/api/workflows/<wf>")
def workflow_status(wf):
    steps = rows("""SELECT execution_id, agent_name, tool_name, status, duration_ms, a2a_task_id, mcp_server,
                           analysis_id, detail, created_at FROM agent_executions
                     WHERE workflow_id = :1 ORDER BY execution_id""", [wf])
    done = next((s for s in steps if s["agent_name"] == "Coordinator" and s["tool_name"] == "complete"), None)
    return jsonify({"workflow_id": wf, "steps": steps, "done": bool(done),
                    "status": done["status"] if done else "RUNNING"})


@bp.get("/gradcam/<path:name>")
def gradcam(name):
    return send_from_directory(config.GRADCAM_DIR, name, max_age=3600)


@bp.get("/analysis/")
def index():
    runs = rows("""SELECT e.workflow_id, MIN(e.created_at) AS started, MAX(e.case_id) AS case_id,
                          MAX(c.case_number) AS case_number, MAX(c.subject_id) AS subject_id,
                          COUNT(*) - 2 AS agent_steps,
                          MAX(CASE WHEN e.tool_name = 'complete' THEN e.status END) AS status,
                          MAX(CASE WHEN e.tool_name = 'complete' THEN e.duration_ms END) AS total_ms,
                          MAX(e.analysis_id) AS analysis_id,
                          SUM(CASE WHEN e.status = 'DENIED' THEN 1 ELSE 0 END) AS denied
                     FROM agent_executions e LEFT JOIN lesion_cases c ON c.case_id = e.case_id
                    GROUP BY e.workflow_id ORDER BY MIN(e.execution_id) DESC FETCH FIRST 30 ROWS ONLY""")
    analyses = rows("""SELECT a.analysis_id, a.case_id, c.case_number, a.image_id, a.predicted_class,
                              a.malignant_probability, a.decision_threshold, a.percentile, a.fold_used,
                              a.gradcam_path, a.created_by, a.created_at
                         FROM ai_analyses a LEFT JOIN lesion_cases c ON c.case_id = a.case_id
                        ORDER BY a.analysis_id DESC FETCH FIRST 12 ROWS ONLY""")
    totals = one("""SELECT COUNT(DISTINCT workflow_id) AS runs,
                           SUM(CASE WHEN tool_name = 'complete' AND status = 'COMPLETED' THEN 1 ELSE 0 END) AS ok,
                           SUM(CASE WHEN tool_name = 'complete' AND status = 'FAILED' THEN 1 ELSE 0 END) AS failed,
                           ROUND(MEDIAN(CASE WHEN tool_name = 'complete' AND status = 'COMPLETED'
                                             THEN duration_ms END)) AS median_ms
                      FROM agent_executions""")
    return render_template("analysis.html", runs=runs, analyses=analyses, totals=totals,
                           agents=launcher.agent_status())
