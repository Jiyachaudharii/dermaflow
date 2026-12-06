"""Container start-up: wait for Oracle, build the schema and load the data on first run,
then start the three A2A agents and the web app."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
subprocess.run([sys.executable, str(ROOT / "scripts" / "setup_db.py")], check=True)
os.execv(sys.executable, [sys.executable, str(ROOT / "run_web.py")])
