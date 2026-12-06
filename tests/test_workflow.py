"""End-to-end test of the A2A Analyze workflow and agent access control.

    .venv/bin/python tests/test_workflow.py      (starts the agents if they are not running)
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "agents")]
from a2a_common import A2AAgentClient  # noqa: E402
from dermaflow_core import db  # noqa: E402
import launcher  # noqa: E402
import workflow  # noqa: E402

passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    passed, failed = (passed + 1, failed) if cond else (passed, failed + 1)
    print(f"  {'PASS' if cond else 'FAIL'} {name} {'' if cond else detail}")


async def main():
    procs = launcher.start_agents()
    c = db.connect("test-workflow"); cur = c.cursor()
    out = cur.var(int); cur.callproc("df_api.create_case", ["IP_7644786", "TEST workflow (auto-deleted)", "NORMAL", out])
    cid = int(out.getvalue()); cur.callproc("df_api.attach_image", [cid, "ISIC_5602826"]); c.commit()
    try:
        print("Analyze workflow")
        r = await workflow.analyze(cid, "ISIC_5602826")
        check("workflow completes", r["ok"], r)
        check("malignant image classified malignant", r.get("predicted_class") == "malignant", r)
        check("live score matches stored OOF 0.9917 (<0.002)", abs(r.get("malignant_probability", 0) - 0.9917) < 0.002, r)
        check("Grad-CAM saved, reliability normal", (ROOT / r.get("gradcam_path", "x")).exists()
              and r.get("explanation_reliability") == "normal", r)
        steps = db.rows(c, "SELECT agent_name, tool_name, status, a2a_task_id FROM agent_executions "
                           "WHERE workflow_id = :1 ORDER BY execution_id", [r["workflow_id"]])
        check("6 audit steps in order", [s["tool_name"] for s in steps] ==
              ["plan", "start_analysis", "gather_image_context", "analyze_image", "record_analysis", "complete"], steps)
        check("every agent step is a distinct A2A task",
              len({s["a2a_task_id"] for s in steps if s["agent_name"] != "Coordinator"}) == 4, steps)
        st = db.one(c, "SELECT status FROM lesion_cases WHERE case_id = :1", [cid])["status"]
        check("case ends ANALYZED", st == "ANALYZED", st)
        hist = db.rows(c, "SELECT activity_type, actor FROM case_activities WHERE case_id = :1", [cid])
        check("analysis saved by CaseManagementAgent",
              {"activity_type": "ANALYSIS_SAVED", "actor": "CaseManagementAgent"} in hist, hist)

        r2 = await workflow.analyze(cid, "ISIC_0015719")
        check("unattached image -> workflow FAILED", not r2["ok"] and "not attached" in r2["error"], r2)
        check("failed run leaves case unchanged",
              db.one(c, "SELECT status FROM lesion_cases WHERE case_id = :1", [cid])["status"] == "ANALYZED")

        print("Access control (agent allowlists)")
        img = await A2AAgentClient("http://127.0.0.1:9102").connect()
        data = await A2AAgentClient("http://127.0.0.1:9101").connect()
        try:
            x = (await img.send("save_analysis_result", {"case": str(cid), "image_id": "ISIC_5602826",
                                                          "malignant_probability": 0.0}))["result"]
            check("ImageAnalysisAgent cannot write to cases", x.get("denied") is True, x)
            x = (await data.send("get_ground_truth", {"image_id": "ISIC_5602826"}))["result"]
            check("DataAgent cannot read ground truth", x.get("denied") is True, x)
            x = (await data.send("classify_skin_lesion", {"image_id": "ISIC_5602826"}))["result"]
            check("DataAgent cannot run the classifier", x.get("denied") is True, x)
            n = db.one(c, "SELECT COUNT(*) AS n FROM ai_analyses WHERE case_id = :1", [cid])["n"]
            check("denied write left no trace in the database", n == 1, n)
        finally:
            await data.close(); await img.close()
    finally:
        cur.execute("DELETE FROM lesion_cases WHERE case_id = :1", [cid]); c.commit()
        print(f"cleaned up test case {cid}")
        for p in procs:
            p.terminate()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
