"""DermaFlow web app: the CRM-style user-facing layer (Flask + Oracle).

Human actions (opening cases, attaching images, notes, status changes) call the
same DF_API PL/SQL package the Case Management MCP server uses, so the business
rules and the audit trail are identical for people and agents.
"""
import secrets
import sys
from pathlib import Path

import oracledb
from flask import Flask, abort, flash, g, redirect, request, session, url_for

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dermaflow_core import config  # noqa: E402

ISIC_HOST = "https://isic-archive.s3.us-east-1.amazonaws.com"
STATUS_LABELS = {"OPEN": "Open", "IMAGE_ATTACHED": "Image attached", "ANALYZING": "Analyzing",
                 "ANALYZED": "Analyzed", "IN_REVIEW": "In review", "CLOSED": "Closed"}
STATUS_FLOW = ["OPEN", "IMAGE_ATTACHED", "ANALYZING", "ANALYZED", "IN_REVIEW", "CLOSED"]
NEXT_STATUS = {"OPEN": ["CLOSED"], "IMAGE_ATTACHED": ["CLOSED"], "ANALYZING": [],
               "ANALYZED": ["IN_REVIEW", "CLOSED"], "IN_REVIEW": ["CLOSED"], "CLOSED": ["IN_REVIEW"]}


def create_app() -> Flask:
    import os
    app = Flask(__name__)
    # A fixed key keeps sessions across restarts; without one, a random key is made per start.
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or secrets.token_urlsafe(32)

    pool = oracledb.create_pool(user=config.ORACLE_USER, password=config.ORACLE_PASSWORD,
                                dsn=config.ORACLE_DSN, min=1, max=6, increment=1)

    @app.before_request
    def open_db_and_check_csrf():
        session.setdefault("reviewer", "Research reviewer")
        session.setdefault("csrf", secrets.token_urlsafe(24))
        if request.method == "POST" and request.form.get("csrf") != session["csrf"]:
            abort(400, "Form expired; reload the page and try again.")

    @app.teardown_appcontext
    def close_db(_exc=None):
        c = g.pop("db", None)
        if c is not None:
            c.rollback(); c.close()

    def get_db():
        if "db" not in g:
            g.db = pool.acquire()
            g.db.client_identifier = "web:" + session.get("reviewer", "anonymous")
            g.db.module = "DermaFlow web"
        return g.db
    app.get_db = get_db

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("Content-Security-Policy",
                                f"default-src 'self'; img-src 'self' data: {ISIC_HOST}; "
                                "style-src 'self' 'unsafe-inline'; script-src 'self'; font-src 'self'; "
                                "frame-ancestors 'none'")
        return resp

    @app.context_processor
    def helpers():
        return {"STATUS_LABELS": STATUS_LABELS, "STATUS_FLOW": STATUS_FLOW, "csrf": session.get("csrf"),
                "reviewer": session.get("reviewer"), "DISCLAIMER": config.DISCLAIMER}

    @app.template_filter("pct")
    def pct(v, digits=1):
        return "-" if v is None else f"{float(v) * 100:.{digits}f}%"

    @app.template_filter("num")
    def num(v):
        return "-" if v is None else f"{int(v):,}"

    @app.template_filter("gradcam_url")
    def gradcam_url(path):
        from flask import url_for as _u
        return _u("analysis.gradcam", name=Path(path).name) if path else None

    @app.template_filter("when")
    def when(v):
        return "" if not v else str(v).replace("T", " ")[:16]

    @app.post("/reviewer")
    def set_reviewer():
        name = (request.form.get("reviewer") or "").strip()[:60]
        if name:
            session["reviewer"] = name
            flash(f"Now acting as {name}. Your actions are recorded under this name.", "info")
        return redirect(request.referrer or url_for("dashboard.index"))

    from .views import activity, analysis, cases, dashboard, images, profiles, reports
    for bp in (dashboard.bp, profiles.bp, images.bp, cases.bp, analysis.bp, activity.bp, reports.bp):
        app.register_blueprint(bp)
    return app
