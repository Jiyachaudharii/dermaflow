"""Small Oracle helper for scripts and MCP servers (python-oracledb Thin mode).

Every connection carries a CLIENT_IDENTIFIER (the acting agent or user); the
database triggers write it into the case history.
"""
import datetime as _dt
import json as _json
from decimal import Decimal

import oracledb

from . import config


def connect(actor: str = "system") -> oracledb.Connection:
    conn = oracledb.connect(user=config.ORACLE_USER, password=config.ORACLE_PASSWORD,
                            dsn=config.ORACLE_DSN)
    conn.client_identifier = actor
    conn.module = "DermaFlow"
    return conn


def rows(conn, sql: str, params=None) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(sql, params or {})
        cols = [d[0].lower() for d in cur.description]
        out = []
        for r in cur.fetchall():
            out.append({c: _jsonable(v) for c, v in zip(cols, r)})
        return out


def _jsonable(v):
    if isinstance(v, oracledb.LOB):
        return v.read()
    if isinstance(v, (_dt.datetime, _dt.date)):
        return v.isoformat(timespec="seconds") if isinstance(v, _dt.datetime) else v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    return v


def one(conn, sql: str, params=None) -> dict | None:
    r = rows(conn, sql, params)
    return r[0] if r else None


def as_json(v):
    """JSON columns come back as dict (Oracle 23ai) or str/LOB (older): normalise to dict."""
    if isinstance(v, (dict, list)):
        return v
    return _json.loads(v.read() if isinstance(v, oracledb.LOB) else v)
