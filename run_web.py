"""Run DermaFlow: starts the three A2A agents, then the web app.

    python run_web.py                  ->  http://localhost:5051
    DERMAFLOW_NO_AGENTS=1 ...          (web only)
    DERMAFLOW_HOST / DERMAFLOW_PORT    (default 127.0.0.1 / 5051; the Docker image uses 0.0.0.0)
"""
import atexit
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "agents"))
from web import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    if not os.environ.get("DERMAFLOW_NO_AGENTS"):
        import launcher
        procs = launcher.start_agents()
        atexit.register(lambda: [p.terminate() for p in procs])
        print("A2A agents up:", launcher.agent_status())
    app.run(host=os.environ.get("DERMAFLOW_HOST", "127.0.0.1"), port=int(os.environ.get("DERMAFLOW_PORT", "5051")),
            debug=False, threaded=True)
