"""Shared bits for the three DermaFlow MCP servers.

Each agent starts its own stdio server process and passes its identity in
DERMAFLOW_ACTOR; the servers tag Oracle connections with it, so the database
triggers record which agent did what.
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaflow_core import db  # noqa: E402

ACTOR = os.environ.get("DERMAFLOW_ACTOR", "mcp-client")
_conn = None


def conn():
    """One Oracle connection per server process, reconnecting if it drops."""
    global _conn
    if _conn is None or not _conn.is_healthy():
        _conn = db.connect(ACTOR)
    return _conn


def ora_error(e: Exception) -> dict:
    """Turn ORA-20xxx business-rule errors into a clean message for the agent."""
    msg = str(e)
    m = re.search(r"ORA-20\d{3}: ([^\n]+)", msg)
    return {"error": m.group(1) if m else msg.splitlines()[0]}
