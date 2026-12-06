"""MCP Server 3: Case Management Server (CRM operations).

Tools
  create_research_case, attach_image_to_case, get_case_details, save_analysis_result,
  update_case_status, add_reviewer_note, get_case_activity_history, log_agent_execution

All writes go through the DF_API PL/SQL package; status rules and the case
history are enforced by database triggers. The acting agent (DERMAFLOW_ACTOR)
is recorded on every history row.

    python mcp_servers/case_server.py        # stdio
"""
import json
from typing import Literal, Optional

import oracledb
from mcp.server.mcpserver import MCPServer

from _common import ACTOR, conn, db, ora_error

mcp = MCPServer("dermaflow-case-management", version="1.0.0")


def _case_id(case: str | int) -> int | None:
    """Accept a numeric case_id or a case number like 'DF-000012'."""
    s = str(case).strip().upper()
    if s.startswith("DF-"):
        r = db.one(conn(), "SELECT case_id FROM lesion_cases WHERE case_number = :1", [s])
        return r["case_id"] if r else None
    try:                      # numbers that crossed JSON/protobuf may arrive as 41.0
        f = float(s)
        return int(f) if f.is_integer() and f > 0 else None
    except ValueError:
        return None


def _call(proc: str, args: list, out_type=None):
    c = conn()
    with c.cursor() as cur:
        out = cur.var(out_type) if out_type else None
        cur.callproc(f"df_api.{proc}", args + ([out] if out is not None else []))
    c.commit()
    return out.getvalue() if out is not None else None


@mcp.tool()
def create_research_case(subject_id: str, title: str,
                         priority: Literal["LOW", "NORMAL", "HIGH"] = "NORMAL") -> dict:
    """Open a new lesion case for a research subject (e.g. 'IP_7279968'). Returns the
    case_id and case number (DF-000001). The case starts in status OPEN."""
    try:
        cid = int(_call("create_case", [subject_id, title, priority], oracledb.NUMBER))
    except oracledb.DatabaseError as e:
        conn().rollback(); return ora_error(e)
    return get_case_details(cid)


@mcp.tool()
def attach_image_to_case(case: str, image_id: str) -> dict:
    """Attach a dataset image to a case (case_id or case number). The image must belong
    to the case's subject. The first image sets the case's lesion and site and moves
    the case from OPEN to IMAGE_ATTACHED."""
    cid = _case_id(case)
    if cid is None:
        return {"error": f"case {case} not found"}
    try:
        _call("attach_image", [cid, image_id])
    except oracledb.DatabaseError as e:
        conn().rollback(); return ora_error(e)
    return get_case_details(cid)


@mcp.tool()
def get_case_details(case: str) -> dict:
    """Full record for one case (case_id or case number): subject, status, priority,
    attached images, analyses (newest first) and reviewer notes."""
    cid = _case_id(case)
    c = db.one(conn(), "SELECT * FROM v_case_overview WHERE case_id = :1", [cid]) if cid else None
    if not c:
        return {"error": f"case {case} not found"}
    c["images"] = db.rows(conn(), """SELECT ci.image_id, l.lesion_id, l.anatom_site, l.thumbnail_url,
                                            ci.attached_by, ci.attached_at
                                       FROM case_images ci JOIN v_image_library l ON l.image_id = ci.image_id
                                      WHERE ci.case_id = :1 ORDER BY ci.attached_at""", [cid])
    c["analyses"] = db.rows(conn(), """SELECT a.analysis_id, a.image_id, a.predicted_class, a.malignant_probability,
                                              a.decision_threshold, a.percentile, a.fold_used, a.gradcam_path,
                                              m.model_name || ' v' || m.version AS model, a.a2a_task_id,
                                              a.created_by, a.created_at
                                         FROM ai_analyses a JOIN model_versions m
                                           ON m.model_version_id = a.model_version_id
                                        WHERE a.case_id = :1 ORDER BY a.analysis_id DESC""", [cid])
    c["review_notes"] = db.rows(conn(), """SELECT note_id, analysis_id, reviewer, decision, note_text, created_at
                                             FROM review_notes WHERE case_id = :1 ORDER BY note_id""", [cid])
    return c


@mcp.tool()
def save_analysis_result(case: str, image_id: str, malignant_probability: float,
                         fold_used: Optional[int] = None, percentile: Optional[float] = None,
                         gradcam_path: Optional[str] = None, a2a_task_id: Optional[str] = None) -> dict:
    """Store an AI analysis on a case. The model version and decision threshold are
    taken from the active model in the database (not from the caller), and the
    predicted class is computed in the database. The case moves to ANALYZED."""
    cid = _case_id(case)
    if cid is None:
        return {"error": f"case {case} not found"}
    m = db.one(conn(), "SELECT model_version_id, model_card FROM model_versions WHERE is_active = 'Y'")
    thr = db.as_json(m["model_card"])["decision_threshold"]["threshold"]
    try:
        aid = int(_call("save_analysis", [cid, image_id, m["model_version_id"], fold_used,
                                          float(malignant_probability), thr, percentile, gradcam_path,
                                          a2a_task_id], oracledb.NUMBER))
    except oracledb.DatabaseError as e:
        conn().rollback(); return ora_error(e)
    a = db.one(conn(), """SELECT analysis_id, case_id, image_id, predicted_class, malignant_probability,
                                 decision_threshold, created_by, created_at FROM ai_analyses
                           WHERE analysis_id = :1""", [aid])
    a["case_status"] = db.one(conn(), "SELECT status FROM lesion_cases WHERE case_id = :1", [cid])["status"]
    return a


@mcp.tool()
def update_case_status(case: str, status: Literal["OPEN", "IMAGE_ATTACHED", "ANALYZING", "ANALYZED",
                                                  "IN_REVIEW", "CLOSED"]) -> dict:
    """Change a case's status. Only valid workflow transitions are accepted (for example
    ANALYZED -> IN_REVIEW, IN_REVIEW -> CLOSED, CLOSED -> IN_REVIEW to reopen)."""
    cid = _case_id(case)
    if cid is None:
        return {"error": f"case {case} not found"}
    try:
        _call("set_status", [cid, status])
    except oracledb.DatabaseError as e:
        conn().rollback(); return ora_error(e)
    return db.one(conn(), "SELECT case_id, case_number, status, updated_at FROM lesion_cases WHERE case_id = :1",
                  [cid])


@mcp.tool()
def add_reviewer_note(case: str, note: str,
                      decision: Optional[Literal["AGREE", "DISAGREE", "NEEDS_FOLLOWUP"]] = None,
                      analysis_id: Optional[int] = None, reviewer: Optional[str] = None) -> dict:
    """Add a human reviewer note (optionally a decision on a specific analysis).
    An ANALYZED case moves to IN_REVIEW."""
    cid = _case_id(case)
    if cid is None:
        return {"error": f"case {case} not found"}
    try:
        nid = int(_call("add_note", [cid, analysis_id, reviewer or ACTOR, decision, note], oracledb.NUMBER))
    except oracledb.DatabaseError as e:
        conn().rollback(); return ora_error(e)
    return db.one(conn(), "SELECT * FROM review_notes WHERE note_id = :1", [nid])


@mcp.tool()
def get_case_activity_history(case: str) -> dict:
    """Complete, time-ordered history of a case: creation, image attachments, status
    changes, saved analyses and notes, each with the acting user or agent; plus the
    agent execution steps recorded for the case."""
    cid = _case_id(case)
    if cid is None:
        return {"error": f"case {case} not found"}
    acts = db.rows(conn(), """SELECT activity_id, activity_type, old_status, new_status, detail, actor, created_at
                                FROM case_activities WHERE case_id = :1 ORDER BY activity_id""", [cid])
    steps = db.rows(conn(), """SELECT execution_id, workflow_id, a2a_task_id, agent_name, mcp_server, tool_name,
                                      status, duration_ms, created_at FROM agent_executions
                                WHERE case_id = :1 ORDER BY execution_id""", [cid])
    return {"case_id": cid, "activities": acts, "agent_steps": steps}


@mcp.tool()
def log_agent_execution(workflow_id: str, agent_name: str, status: Literal["COMPLETED", "FAILED", "DENIED"],
                        case: Optional[str] = None, a2a_task_id: Optional[str] = None,
                        analysis_id: Optional[int] = None, mcp_server: Optional[str] = None,
                        tool_name: Optional[str] = None, duration_ms: Optional[float] = None,
                        detail: Optional[str | dict] = None) -> dict:
    """Record one agent step of a workflow (used by the Coordinator for the audit trail).
    detail may be text or a JSON object (stored as JSON text, max 4000 chars)."""
    cid = _case_id(case) if case else None
    if isinstance(detail, (dict, list)):
        detail = json.dumps(detail)
    try:
        _call("log_execution", [workflow_id, a2a_task_id, cid, analysis_id, agent_name, mcp_server,
                                tool_name, status, duration_ms, detail])
    except oracledb.DatabaseError as e:
        conn().rollback(); return ora_error(e)
    return {"logged": True, "workflow_id": workflow_id}


if __name__ == "__main__":
    mcp.run()
