import oracledb
from flask import Blueprint, abort, flash, redirect, render_template, request, session, url_for

from .. import NEXT_STATUS, STATUS_LABELS
from . import call, one, ora_message, page_args, pager, rows

bp = Blueprint("cases", __name__, url_prefix="/cases")


def _case_or_404(case_id):
    c = one("SELECT * FROM v_case_overview WHERE case_id = :1", [case_id])
    if not c:
        abort(404)
    return c


@bp.get("/")
def index():
    status = request.args.get("status") if request.args.get("status") in STATUS_LABELS else ""
    q = (request.args.get("q") or "").strip()
    where, p = [], {}
    if status:
        where.append("status = :status"); p["status"] = status
    if q:
        where.append("(UPPER(case_number) LIKE :q OR UPPER(subject_id) LIKE :q OR UPPER(title) LIKE :q)")
        p["q"] = f"%{q.upper()}%"
    w = ("WHERE " + " AND ".join(where)) if where else ""
    total = one(f"SELECT COUNT(*) AS n FROM v_case_overview {w}", p)["n"]
    page, off, size = page_args()
    items = rows(f"""SELECT * FROM v_case_overview {w} ORDER BY updated_at DESC
                     OFFSET :off ROWS FETCH NEXT :lim ROWS ONLY""", {**p, "off": off, "lim": size})
    counts = {r["status"]: r["n"] for r in rows("SELECT status, COUNT(*) AS n FROM lesion_cases GROUP BY status")}
    return render_template("cases/index.html", items=items, pg=pager(total, page, size),
                           f={"status": status, "q": q}, counts=counts)


@bp.route("/new", methods=["GET", "POST"])
def new():
    form = {"subject_id": (request.values.get("subject_id") or "").strip().upper(),
            "image_id": (request.values.get("image_id") or "").strip().upper(),
            "title": (request.values.get("title") or "").strip(),
            "priority": request.values.get("priority") or "NORMAL"}
    if request.method == "POST":
        if not form["subject_id"] or not form["title"]:
            flash("Subject and title are required.", "danger")
        else:
            try:
                cid = call("create_case", [form["subject_id"], form["title"][:200], form["priority"]], out=True)
                if form["image_id"]:
                    call("attach_image", [cid, form["image_id"]])
                flash("Case opened.", "success")
                return redirect(url_for("cases.detail", case_id=cid))
            except oracledb.DatabaseError as e:
                flash(ora_message(e), "danger")
    subject = one("SELECT * FROM v_subject_summary WHERE subject_id = :1", [form["subject_id"]]) \
        if form["subject_id"] else None
    return render_template("cases/new.html", form=form, subject=subject)


@bp.get("/<int:case_id>")
def detail(case_id):
    c = _case_or_404(case_id)
    images = rows("""SELECT ci.image_id, ci.attached_by, ci.attached_at, l.lesion_id, l.anatom_site,
                            l.age_approx, l.thumbnail_url
                       FROM case_images ci JOIN v_image_library l ON l.image_id = ci.image_id
                      WHERE ci.case_id = :1 ORDER BY ci.attached_at""", [case_id])
    candidates = rows("""SELECT image_id, lesion_id, anatom_site, thumbnail_url FROM v_image_library
                          WHERE subject_id = :1
                            AND image_id NOT IN (SELECT image_id FROM case_images WHERE case_id = :2)
                          ORDER BY CASE WHEN lesion_id = :3 THEN 0 ELSE 1 END, image_id""",
                      [c["subject_id"], case_id, c["lesion_id"] or "-"])
    analyses = rows("""SELECT a.*, m.model_name || ' v' || m.version AS model FROM ai_analyses a
                         JOIN model_versions m ON m.model_version_id = a.model_version_id
                        WHERE a.case_id = :1 ORDER BY a.analysis_id DESC""", [case_id])
    notes = rows("SELECT * FROM review_notes WHERE case_id = :1 ORDER BY note_id DESC", [case_id])
    history = rows("SELECT * FROM case_activities WHERE case_id = :1 ORDER BY activity_id DESC", [case_id])
    steps = rows("SELECT * FROM agent_executions WHERE case_id = :1 ORDER BY execution_id DESC", [case_id])
    return render_template("cases/detail.html", c=c, images=images, candidates=candidates, analyses=analyses,
                           notes=notes, history=history, steps=steps, next_status=NEXT_STATUS.get(c["status"], []))


@bp.post("/<int:case_id>/attach")
def attach(case_id):
    _case_or_404(case_id)
    try:
        call("attach_image", [case_id, (request.form.get("image_id") or "").strip().upper()])
        flash("Image attached.", "success")
    except oracledb.DatabaseError as e:
        flash(ora_message(e), "danger")
    return redirect(request.form.get("next") or url_for("cases.detail", case_id=case_id))


@bp.post("/<int:case_id>/status")
def status(case_id):
    _case_or_404(case_id)
    try:
        call("set_status", [case_id, request.form.get("status", "")])
        flash(f"Status changed to {STATUS_LABELS.get(request.form.get('status'), '?')}.", "success")
    except oracledb.DatabaseError as e:
        flash(ora_message(e), "danger")
    return redirect(url_for("cases.detail", case_id=case_id))


@bp.post("/<int:case_id>/note")
def note(case_id):
    _case_or_404(case_id)
    text = (request.form.get("note") or "").strip()
    if not text:
        flash("Write a note first.", "danger")
    else:
        try:
            call("add_note", [case_id, request.form.get("analysis_id", type=int), session.get("reviewer"),
                              request.form.get("decision") or None, text[:2000]], out=True)
            flash("Note added.", "success")
        except oracledb.DatabaseError as e:
            flash(ora_message(e), "danger")
    return redirect(url_for("cases.detail", case_id=case_id))
