"""End-to-end test of the three MCP servers over real stdio MCP sessions.

    .venv/bin/python tests/test_mcp_servers.py

Creates one test case, walks it through the workflow, checks the business
rules and audit trail, then deletes the test case it created.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dermaflow_core import db  # noqa: E402

PY = sys.executable
SUBJECT, IMAGE, OTHER_IMAGE = "IP_7279968", "ISIC_2637011", "ISIC_0015719"   # OTHER_IMAGE: another subject
passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1; print(f"  PASS {name}")
    else:
        failed += 1; print(f"  FAIL {name} {detail}")


class Server:
    def __init__(self, script, actor, extra_env=None):
        env = {**os.environ, "DERMAFLOW_ACTOR": actor, **(extra_env or {})}
        self.params = StdioServerParameters(command=PY, args=[str(ROOT / "mcp_servers" / script)], env=env)

    async def __aenter__(self):
        self._cm = stdio_client(self.params)
        r, w = await self._cm.__aenter__()
        self._s = ClientSession(r, w)
        self.s = await self._s.__aenter__()
        await self.s.initialize()
        return self

    async def __aexit__(self, *a):
        await self._s.__aexit__(*a); await self._cm.__aexit__(*a)

    async def tools(self):
        return sorted(t.name for t in (await self.s.list_tools()).tools)

    async def call(self, tool, args=None):
        res = await asyncio.wait_for(self.s.call_tool(tool, args or {}), 120)
        if res.is_error:
            return {"error": "TOOL ERROR: " + (res.content[0].text if res.content else "?")}
        return res.structured_content if res.structured_content is not None else json.loads(res.content[0].text)


async def main():
    case_id = None
    try:
        print("Dataset server")
        async with Server("dataset_server.py", "DataAgent") as ds:
            t = await ds.tools()
            check("dataset tools", {"search_images", "get_image_metadata", "get_subject_profile",
                                    "get_lesion_history", "get_ground_truth"} <= set(t), t)
            r = await ds.call("dataset_stats")
            check("dataset_stats matches paper (33126 / 2056 / 584)",
                  (r["images"], r["patients"], r["malignant"]) == (33126, 2056, 584), r)
            r = await ds.call("search_images", {"subject_id": SUBJECT, "limit": 5})
            check("search_images by subject", r["total"] > 0 and all(i["subject_id"] == SUBJECT for i in r["images"]))
            check("search_images hides labels", all("gt_target" not in i and "target" not in i for i in r["images"]))
            r = await ds.call("get_image_metadata", {"image_id": IMAGE})
            check("get_image_metadata has lesion + url", r.get("lesion_id") and r.get("image_url"), r)
            lesion = r["lesion_id"]
            r = await ds.call("get_subject_profile", {"subject_id": SUBJECT})
            check("get_subject_profile", r.get("n_images", 0) > 0 and r.get("lesions"), r)
            r = await ds.call("get_ground_truth", {"image_id": IMAGE})
            check("get_ground_truth denied by default", r.get("denied") is True, r)
        async with Server("dataset_server.py", "Evaluator", {"DERMAFLOW_ALLOW_GROUND_TRUTH": "1"}) as ds:
            r = await ds.call("get_ground_truth", {"image_id": IMAGE})
            check("get_ground_truth allowed in evaluation context", r.get("benign_malignant") == "benign", r)

        print("Image analysis server")
        async with Server("image_server.py", "ImageAnalysisAgent") as im:
            r = await im.call("get_model_information")
            check("model info: OOF AUC 0.8865", abs(r["oof_auc"] - 0.8865) < 1e-9, r)
            r = await im.call("preprocess_image", {"image_id": IMAGE})
            check("preprocess_image (in memory)", r.get("input_size") == [256, 256] and r["stored_on_disk"] is False, r)
            cls = await im.call("classify_skin_lesion", {"image_id": IMAGE})
            check("classify uses the patient's held-out fold", cls.get("fold_used") == 1, cls)
            r = await im.call("compare_predictions", {"image_id": IMAGE})
            check("live score reproduces stored OOF score (<0.002)", r.get("abs_difference", 1) < 0.002, r)
            cam = await im.call("generate_gradcam", {"image_id": IMAGE})
            check("generate_gradcam writes PNG", (ROOT / cam.get("gradcam_path", "missing")).exists(), cam)
            r = await im.call("predict_lesion", {"image_name": IMAGE})
            check("legacy predict_lesion", r.get("fold") == 1 and "score" in r, r)

        print("Case management server")
        async with Server("case_server.py", "CaseManagementAgent") as cs:
            r = await cs.call("create_research_case", {"subject_id": SUBJECT, "title": "TEST case (auto-deleted)"})
            case_id = r.get("case_id")
            check("create_research_case -> OPEN, DF- number",
                  r.get("status") == "OPEN" and str(r.get("case_number", "")).startswith("DF-"), r)
            r = await cs.call("create_research_case", {"subject_id": "IP_0000000", "title": "x"})
            check("create for unknown subject rejected", "not found" in r.get("error", ""), r)
            r = await cs.call("attach_image_to_case", {"case": str(case_id), "image_id": OTHER_IMAGE})
            check("attach other subject's image rejected", "belongs to subject" in r.get("error", ""), r)
            r = await cs.call("attach_image_to_case", {"case": str(case_id), "image_id": IMAGE})
            check("attach image -> IMAGE_ATTACHED, lesion set",
                  r.get("status") == "IMAGE_ATTACHED" and r.get("lesion_id") == lesion, r)
            r = await cs.call("update_case_status", {"case": str(case_id), "status": "CLOSED"})
            r = await cs.call("update_case_status", {"case": str(case_id), "status": "ANALYZED"})
            check("invalid transition CLOSED -> ANALYZED rejected", "Invalid case status change" in r.get("error", ""), r)
            r = await cs.call("update_case_status", {"case": str(case_id), "status": "IN_REVIEW"})
            check("reopen CLOSED -> IN_REVIEW", r.get("status") == "IN_REVIEW", r)
            r = await cs.call("save_analysis_result", {
                "case": str(case_id), "image_id": IMAGE, "malignant_probability": cls["malignant_probability"],
                "fold_used": cls["fold_used"], "percentile": cls["percentile"],
                "gradcam_path": cam["gradcam_path"], "a2a_task_id": "test-task"})
            check("save_analysis_result -> ANALYZED, class from DB threshold",
                  r.get("case_status") == "ANALYZED" and r.get("predicted_class") == cls["predicted_class"], r)
            aid = r.get("analysis_id")
            r = await cs.call("add_reviewer_note", {"case": str(case_id), "note": "Test note", "decision": "AGREE",
                                                    "analysis_id": aid, "reviewer": "test-reviewer"})
            check("add_reviewer_note", r.get("decision") == "AGREE", r)
            r = await cs.call("log_agent_execution", {"workflow_id": "test-wf", "agent_name": "Coordinator",
                                                      "status": "COMPLETED", "case": str(case_id)})
            check("log_agent_execution", r.get("logged") is True, r)
            d = await cs.call("get_case_details", {"case": f"DF-{case_id:06d}"})
            check("get_case_details by case number", d.get("status") == "IN_REVIEW" and len(d["analyses"]) == 1
                  and len(d["images"]) == 1 and len(d["review_notes"]) == 1, d)
            h = await cs.call("get_case_activity_history", {"case": str(case_id)})
            types = [a["activity_type"] for a in h["activities"]]
            check("history complete", types.count("CREATED") == 1 and "IMAGE_ATTACHED" in types
                  and "ANALYSIS_SAVED" in types and "NOTE_ADDED" in types and types.count("STATUS_CHANGE") >= 5,
                  types)
            check("history records the acting agent",
                  any(a["actor"] == "CaseManagementAgent" for a in h["activities"]), h["activities"])
            check("agent step recorded", len(h["agent_steps"]) == 1, h["agent_steps"])
    finally:
        if case_id:
            c = db.connect("test-cleanup")
            c.cursor().execute("DELETE FROM lesion_cases WHERE case_id = :1", [case_id]); c.commit()
            print(f"cleaned up test case {case_id}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
