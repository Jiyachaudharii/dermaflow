"""Shared helpers for the view modules."""
import re
from math import ceil

import oracledb
from flask import current_app, request

from dermaflow_core import db as _db

PAGE = 25


def conn():
    return current_app.get_db()


def rows(sql, params=None):
    return _db.rows(conn(), sql, params)


def one(sql, params=None):
    return _db.one(conn(), sql, params)


def page_args(size=PAGE):
    p = max(1, request.args.get("page", 1, type=int))
    return p, (p - 1) * size, size


def pager(total, page, size=PAGE):
    return {"page": page, "pages": max(1, ceil(total / size)), "total": total, "size": size}


def ora_message(e: oracledb.DatabaseError) -> str:
    m = re.search(r"ORA-20\d{3}: ([^\n]+)", str(e))
    return m.group(1) if m else "Database error: " + str(e).splitlines()[0]


def call(proc, args, out=False):
    """Call a DF_API procedure and commit. Returns the OUT number when out=True."""
    c = conn()
    with c.cursor() as cur:
        v = cur.var(oracledb.NUMBER) if out else None
        cur.callproc(f"df_api.{proc}", args + ([v] if out else []))
    c.commit()
    return int(v.getvalue()) if out else None
