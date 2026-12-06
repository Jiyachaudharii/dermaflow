from flask import Blueprint, render_template, request

from . import one, page_args, pager, rows

bp = Blueprint("activity", __name__, url_prefix="/activity")
TYPES = ["CREATED", "IMAGE_ATTACHED", "STATUS_CHANGE", "ANALYSIS_SAVED", "NOTE_ADDED"]


@bp.get("/")
def index():
    t = request.args.get("type") if request.args.get("type") in TYPES else ""
    actor = (request.args.get("actor") or "").strip()
    where, p = [], {}
    if t:
        where.append("a.activity_type = :t"); p["t"] = t
    if actor:
        where.append("LOWER(a.actor) LIKE :actor"); p["actor"] = f"%{actor.lower()}%"
    w = ("WHERE " + " AND ".join(where)) if where else ""
    total = one(f"SELECT COUNT(*) AS n FROM case_activities a {w}", p)["n"]
    page, off, size = page_args(40)
    items = rows(f"""SELECT a.*, c.case_number, c.subject_id FROM case_activities a
                       JOIN lesion_cases c ON c.case_id = a.case_id {w}
                      ORDER BY a.activity_id DESC OFFSET :off ROWS FETCH NEXT :lim ROWS ONLY""",
                 {**p, "off": off, "lim": size})
    steps = rows("""SELECT e.*, c.case_number FROM agent_executions e
                      LEFT JOIN lesion_cases c ON c.case_id = e.case_id
                     ORDER BY e.execution_id DESC FETCH FIRST 15 ROWS ONLY""")
    return render_template("activity.html", items=items, steps=steps, pg=pager(total, page, size),
                           f={"type": t, "actor": actor}, types=TYPES)
