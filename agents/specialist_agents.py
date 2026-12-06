"""Specialist A2A agents. Each one is an independent A2A server backed by its own MCP server.

    python agents/specialist_agents.py data        # DataAgent            :9101 -> Dataset MCP server
    python agents/specialist_agents.py classifier  # ImageAnalysisAgent   :9102 -> Image Analysis MCP server
    python agents/specialist_agents.py case        # CaseManagementAgent  :9103 -> Case Management MCP server

Access control: an agent may only call the MCP tools in its own allowlist. Any other
request is refused and reported as DENIED (and the agent never connects to the other
MCP servers at all). get_ground_truth is in no agent's allowlist.

Each agent exposes its MCP tools as A2A skills (quick lookups, answered with a Message)
plus one workflow skill that chains several MCP calls and runs as an A2A Task.
"""
import asyncio
import json
import sys
import time

import uvicorn

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from a2a_common import MCPToolClient, build_a2a_app, make_card  # noqa: E402

AGENTS = {
    "data": {
        "name": "DataAgent", "port": 9101, "server": "dataset_server.py",
        "description": "Finds images and retrieves metadata, subject profiles and lesion history from the "
                       "SIIM-ISIC 2020 research dataset. Never returns per-lesion diagnosis labels.",
        "tools": ["dataset_stats", "query_metadata", "get_patient_lesions", "search_images",
                  "get_image_metadata", "get_subject_profile", "get_lesion_history"],
        "workflow": {"gather_image_context": "Workflow: fetch an image's metadata and its lesion's history "
                                             "(prior cases and analyses). Args: image_id."},
    },
    "classifier": {
        "name": "ImageAnalysisAgent", "port": 9102, "server": "image_server.py",
        "description": "Runs the EfficientNet-B0 classifier and Grad-CAM on dermoscopic images, and returns "
                       "out-of-fold scores and within-patient outlier analysis. Research use only, not diagnosis.",
        "tools": ["predict_lesion", "patient_outlier_score", "preprocess_image", "classify_skin_lesion",
                  "generate_gradcam", "get_model_information", "compare_predictions"],
        "workflow": {"analyze_image": "Workflow: preprocess -> classify (leakage-safe fold model) -> Grad-CAM "
                                      "for one image. Args: image_id."},
    },
    "case": {
        "name": "CaseManagementAgent", "port": 9103, "server": "case_server.py",
        "description": "Creates and updates lesion cases, saves AI analysis results, reviewer notes and "
                       "the audit trail in the DermaFlow case database.",
        "tools": ["create_research_case", "attach_image_to_case", "get_case_details", "save_analysis_result",
                  "update_case_status", "add_reviewer_note", "get_case_activity_history", "log_agent_execution"],
        "workflow": {"start_analysis": "Workflow: check that the image is attached and the case is open, then "
                                       "move the case to ANALYZING. Args: case, image_id.",
                     "record_analysis": "Workflow: save an analysis result on the case (case moves to ANALYZED). "
                                        "Args: case, image_id, classification, gradcam, a2a_task_id."},
    },
}


async def _timed(mcp, calls, tool, args):
    t = time.perf_counter()
    r = await mcp.call(tool, args)
    calls.append({"mcp_tool": tool, "ms": round((time.perf_counter() - t) * 1000, 1),
                  "ok": not (isinstance(r, dict) and r.get("error"))})
    return r


async def run_workflow(kind: str, skill: str, args: dict, mcp) -> dict:
    """The multi-step skills. Each returns {..., "mcp_calls": [...]} or {"error": ...}."""
    calls = []
    if skill == "gather_image_context":
        meta = await _timed(mcp, calls, "get_image_metadata", {"image_id": args["image_id"]})
        if meta.get("error"):
            return {**meta, "mcp_calls": calls}
        hist = await _timed(mcp, calls, "get_lesion_history", {"lesion_id": meta["lesion_id"]})
        return {"image": meta, "lesion_images": len(hist.get("images", [])),
                "prior_cases": len(hist.get("cases", [])), "prior_analyses": len(hist.get("analyses", [])),
                "mcp_calls": calls}
    if skill == "analyze_image":
        iid = args["image_id"]
        pre = await _timed(mcp, calls, "preprocess_image", {"image_id": iid})
        if pre.get("error"):
            return {**pre, "mcp_calls": calls}
        cls = await _timed(mcp, calls, "classify_skin_lesion", {"image_id": iid})
        if cls.get("error"):
            return {**cls, "mcp_calls": calls}
        cam = await _timed(mcp, calls, "generate_gradcam", {"image_id": iid})
        return {"preprocess": pre, "classification": cls, "gradcam": cam, "mcp_calls": calls,
                **({"error": cam["error"]} if cam.get("error") else {})}
    if skill == "start_analysis":
        case = await _timed(mcp, calls, "get_case_details", {"case": str(args["case"])})
        if case.get("error"):
            return {**case, "mcp_calls": calls}
        if args["image_id"] not in [i["image_id"] for i in case["images"]]:
            return {"error": f"image {args['image_id']} is not attached to case {case['case_number']}",
                    "mcp_calls": calls}
        if case["status"] == "CLOSED":
            return {"error": "case is closed; reopen it before analyzing", "mcp_calls": calls}
        prev = case["status"]
        if prev != "ANALYZING":
            st = await _timed(mcp, calls, "update_case_status", {"case": str(args["case"]), "status": "ANALYZING"})
            if st.get("error"):
                return {**st, "mcp_calls": calls}
        return {"case_id": case["case_id"], "case_number": case["case_number"], "previous_status": prev,
                "status": "ANALYZING", "mcp_calls": calls}
    if skill == "record_analysis":
        c, g = args["classification"], args.get("gradcam") or {}
        saved = await _timed(mcp, calls, "save_analysis_result", {
            "case": str(args["case"]), "image_id": args["image_id"],
            "malignant_probability": c["malignant_probability"], "fold_used": c.get("fold_used"),
            "percentile": c.get("percentile"), "gradcam_path": g.get("gradcam_path"),
            "a2a_task_id": args.get("a2a_task_id")})
        return {**saved, "mcp_calls": calls}
    return {"error": f"unknown workflow skill {skill}"}


def build(kind: str):
    spec = AGENTS[kind]
    mcp = MCPToolClient(spec["server"], spec["name"])

    async def startup():
        await mcp.start()

    async def shutdown():
        await mcp.close()

    async def handler(tool, args):
        if tool in spec["workflow"]:
            return await run_workflow(kind, tool, args, mcp)
        if tool not in spec["tools"]:
            return {"error": f"access denied: {spec['name']} is not allowed to use '{tool}'", "denied": True}
        return await mcp.call(tool, args)

    # Skill descriptions are copied from the MCP tool docstrings at build time; the MCP
    # input schema is carried in the description so the coordinator can build arguments
    # from the Agent Card alone.
    async def _describe():
        c = MCPToolClient(spec["server"], spec["name"]); await c.start()
        tools = {t.name: t for t in await c.list_tools()}
        await c.close()
        skills = [{"id": n, "description": tools[n].description.strip()
                   + "\nArguments (JSON Schema): " + json.dumps((tools[n].input_schema or {}).get("properties", {})),
                   "tags": [kind]} for n in spec["tools"]]
        skills += [{"id": n, "description": d, "tags": [kind, "workflow"]} for n, d in spec["workflow"].items()]
        return skills
    skills = asyncio.run(_describe())

    url = f"http://127.0.0.1:{spec['port']}/"
    card = make_card(spec["name"], spec["description"], url, skills)
    return build_a2a_app(card, handler, [startup], [shutdown], task_skills=set(spec["workflow"])), spec["port"]


if __name__ == "__main__":
    app, port = build(sys.argv[1])
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
