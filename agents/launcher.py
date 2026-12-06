"""Start the three specialist A2A agents as subprocesses and wait until their Agent Cards answer.

    python agents/launcher.py        # runs until Ctrl+C
"""
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
AGENTS = {"data": 9101, "classifier": 9102, "case": 9103}
LOG_DIR = ROOT / "var" / "logs"


def is_up(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/.well-known/agent-card.json", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


def start_agents(timeout: float = 90) -> list[subprocess.Popen]:
    """Start any agent that is not already running; return the processes this call started."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    procs = []
    for kind, port in AGENTS.items():
        if not is_up(port):
            log = open(LOG_DIR / f"agent_{kind}.log", "a")
            procs.append(subprocess.Popen([sys.executable, str(ROOT / "agents" / "specialist_agents.py"), kind],
                                          stdout=log, stderr=subprocess.STDOUT, cwd=ROOT))
    t = time.time()
    while time.time() - t < timeout and not all(is_up(p) for p in AGENTS.values()):
        if any(p.poll() is not None for p in procs):
            raise RuntimeError(f"an agent exited during startup; see {LOG_DIR}")
        time.sleep(0.5)
    if not all(is_up(p) for p in AGENTS.values()):
        raise RuntimeError(f"agents not ready after {timeout}s; see {LOG_DIR}")
    return procs


def agent_status() -> dict:
    return {kind: is_up(port) for kind, port in AGENTS.items()}


if __name__ == "__main__":
    ps = start_agents()
    print("agents up:", agent_status())
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        for p in ps:
            p.terminate()
