"""Build the DermaFlow schema and load the SIIM-ISIC metadata. Works on macOS, Windows and Linux.

    python scripts/setup_db.py              # build schema if missing, load data if empty
    python scripts/setup_db.py --rebuild    # drop and rebuild everything (deletes cases!)
    python scripts/setup_db.py --wait 600   # wait up to 600 s for the database to accept connections

Runs the SQL files in database/ through python-oracledb (no sqlplus or bash needed), then
scripts/load_dataset.py. Connection settings come from .env or the environment
(ORACLE_USER, ORACLE_PASSWORD, ORACLE_DSN).
"""
import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import oracledb  # noqa: E402

from dermaflow_core import config  # noqa: E402

SQL_FILES = ["00_drop_all.sql", "01_schema.sql", "02_triggers.sql", "03_procedures.sql", "04_views.sql"]
SQLPLUS_CMD = re.compile(r"^\s*(SET|WHENEVER|PROMPT|SPOOL|EXIT|SHOW|COLUMN|@@?|REM\b)", re.I)
PLSQL_START = re.compile(r"^\s*(CREATE\s+(OR\s+REPLACE\s+)?(EDITIONABLE\s+)?(PACKAGE|TRIGGER|FUNCTION|PROCEDURE|TYPE)\b"
                         r"|DECLARE\b|BEGIN\b)", re.I)


def statements(sql: str):
    """Split a SQL*Plus script into statements: PL/SQL units end at a line holding only '/',
    plain SQL ends at a trailing ';'. SQL*Plus commands and comment-only lines are skipped."""
    buf, plsql = [], False
    for line in sql.splitlines():
        s = line.strip()
        if not buf:
            if not s or s.startswith("--") or SQLPLUS_CMD.match(s):
                continue
            plsql = bool(PLSQL_START.match(s))
        if plsql:
            if s == "/":
                yield "\n".join(buf).strip()
                buf = []
            else:
                buf.append(line)
        else:
            if s == "/":            # stray terminator after plain SQL
                continue
            buf.append(line)
            if s.endswith(";") and not s.startswith("--"):
                yield "\n".join(buf).strip().rstrip(";")
                buf = []
    if "".join(buf).strip():
        yield "\n".join(buf).strip().rstrip(";")


def connect(wait: int):
    t0, last = time.time(), None
    while time.time() - t0 < wait:
        try:
            return oracledb.connect(user=config.ORACLE_USER, password=config.ORACLE_PASSWORD, dsn=config.ORACLE_DSN)
        except oracledb.Error as e:
            last = e
            print(f"  waiting for Oracle at {config.ORACLE_DSN} ... ({int(time.time() - t0)} s)", flush=True)
            time.sleep(5)
    raise SystemExit(f"Could not connect to Oracle at {config.ORACLE_DSN}: {last}")


def schema_exists(conn) -> bool:
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM user_tables WHERE table_name = 'LESION_CASES'")
    return cur.fetchone()[0] == 1


def build_schema(conn):
    cur = conn.cursor()
    for name in SQL_FILES:
        n = 0
        for stmt in statements((ROOT / "database" / name).read_text()):
            try:
                cur.execute(stmt)
                n += 1
            except oracledb.DatabaseError as e:
                if name == "00_drop_all.sql":      # dropping objects that don't exist yet is fine
                    continue
                raise SystemExit(f"{name}: {e}\n--- statement ---\n{stmt[:600]}")
        print(f"  {name}: {n} statements", flush=True)
    cur.execute("SELECT object_type, object_name FROM user_objects WHERE status <> 'VALID'")
    bad = cur.fetchall()
    if bad:
        raise SystemExit(f"Invalid objects after build: {bad}")
    conn.commit()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="drop and rebuild the schema (deletes all cases)")
    ap.add_argument("--wait", type=int, default=900, help="seconds to wait for the database")
    a = ap.parse_args()
    conn = connect(a.wait)
    if a.rebuild or not schema_exists(conn):
        print("Building schema ...", flush=True)
        build_schema(conn)
    else:
        print("Schema already present.", flush=True)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM skin_images")
    if a.rebuild or cur.fetchone()[0] == 0:
        print("Loading SIIM-ISIC metadata ...", flush=True)
        sys.path.insert(0, str(ROOT / "scripts"))
        import load_dataset
        load_dataset.main()
    else:
        print("Dataset already loaded.", flush=True)
    conn.close()
    print("Database ready.", flush=True)


if __name__ == "__main__":
    main()
