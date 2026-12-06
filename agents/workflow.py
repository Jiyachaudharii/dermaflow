"""Coordinator: the "Analyze" workflow over A2A.

    python agents/workflow.py <case_id> <image_id>       # needs the 3 specialist agents running

The Coordinator discovers the three specialist agents from their Agent Cards and
delegates each step as an A2A task:

    1. CaseManagementAgent.start_analysis      case open + image attached -> ANALYZING
    2. DataAgent.gather_image_context          image metadata + lesion history
    3. ImageAnalysisAgent.analyze_image        preprocess -> classify -> Grad-CAM
    4. CaseManagementAgent.record_analysis     save result -> ANALYZED

Every step (agent, skill, A2A task id/state, MCP calls, duration) is written to
AGENT_EXECUTIONS through CaseManagementAgent.log_agent_execution, so the web app
can show the workflow live. The Coordinator never calls an MCP server itself and
never computes a prediction: it only routes tasks and combines their results.
On failure the case is moved back to IMAGE_ATTACHED and the step is logged FAILED.
"""
import asyncio
import json
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a2a_common import A2AAgentClient  # noqa: E402

AGENT_URLS = {"data": "http://127.0.0.1:9101", "image": "http://127.0.0.1:9102", "case": "http://127.0.0.1:9103"}


class AnalyzeWorkflow:
    def __init__(self, urls: dict | None = None):
        self.urls = urls or AGENT_URLS
        self.agents: dict[str, A2AAgentClient] = {}

    async def connect(self):
        for k, url in self.urls.items():
            self.agents[k] = await A2AAgentClient(url).connect()   # A2A discovery via Agent Card
        return self

    async def close(self):
        for a in reversed(list(self.agents.values())):
            await a.close()

    async def _log(self, wf, case, agent, skill, status, ms, task_id=None, detail=None, analysis_id=None,
                   mcp_server=None):
        r = await self.agents["case"].send("log_agent_execution", {
            "workflow_id": wf, "agent_name": agent, "status": status, "case": str(case),
            "a2a_task_id": task_id, "analysis_id": analysis_id, "mcp_server": mcp_server,
            "tool_name": skill, "duration_ms": ms, "detail": detail})
        if r.get("result", {}).get("error"):
            print(f"[workflow {wf}] audit log failed: {r['result']['error']}", file=sys.stderr)

    async def _step(self, wf, case, key, skill, args):
        """Delegate one A2A task and log it. Returns (result, task_id)."""
        agent = self.agents[key]
        t = time.perf_counter()
        resp = await agent.send(skill, args)
        ms = round((time.perf_counter() - t) * 1000, 1)
        result = resp.get("result", {})
        state = resp.get("task_state", "")
        ok = state == "TASK_STATE_COMPLETED" and not result.get("error")
        status = "DENIED" if result.get("denied") else ("COMPLETED" if ok else "FAILED")
        calls = result.get("mcp_calls", [])
        detail = {"a2a_state": state, "mcp_calls": calls}
        if result.get("error"):
            detail["error"] = result["error"]
        await self._log(wf, case, agent.card.name, skill, status, ms, resp.get("task_id"), detail,
                        mcp_server={"data": "dataset", "image": "image-analysis", "case": "case-management"}[key])
        if status != "COMPLETED":
            raise WorkflowError(f"{agent.card.name}.{skill}: {result.get('error', state)}")
        return result, resp.get("task_id")

    async def run(self, case_id: int, image_id: str, workflow_id: str | None = None) -> dict:
        wf = workflow_id or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        await self._log(wf, case_id, "Coordinator", "plan", "COMPLETED", 0.0,
                        detail={"plan": ["CaseManagementAgent.start_analysis", "DataAgent.gather_image_context",
                                         "ImageAnalysisAgent.analyze_image", "CaseManagementAgent.record_analysis"],
                                "image_id": image_id})
        started = False
        try:
            st, _ = await self._step(wf, case_id, "case", "start_analysis", {"case": str(case_id), "image_id": image_id})
            started = True
            ctx, _ = await self._step(wf, case_id, "data", "gather_image_context", {"image_id": image_id})
            img, img_task = await self._step(wf, case_id, "image", "analyze_image", {"image_id": image_id})
            rec, _ = await self._step(wf, case_id, "case", "record_analysis", {
                "case": str(case_id), "image_id": image_id, "classification": img["classification"],
                "gradcam": img.get("gradcam"), "a2a_task_id": img_task})
            total = round((time.perf_counter() - t0) * 1000, 1)
            summary = {"workflow_id": wf, "case_id": case_id, "image_id": image_id,
                       "analysis_id": int(rec["analysis_id"]) if rec.get("analysis_id") else None,
                       "predicted_class": rec.get("predicted_class"),
                       "malignant_probability": rec.get("malignant_probability"),
                       "percentile": img["classification"].get("percentile"),
                       "gradcam_path": img["gradcam"].get("gradcam_path"),
                       "explanation_reliability": img["gradcam"].get("explanation_reliability"),
                       "lesion_prior_analyses": ctx.get("prior_analyses"), "total_ms": total}
            await self._log(wf, case_id, "Coordinator", "complete", "COMPLETED", total,
                            analysis_id=summary["analysis_id"], detail=summary)
            return {"ok": True, **summary}
        except WorkflowError as e:
            if started:   # roll the case back out of ANALYZING
                await self.agents["case"].send("update_case_status", {"case": str(case_id), "status": "IMAGE_ATTACHED"})
            total = round((time.perf_counter() - t0) * 1000, 1)
            await self._log(wf, case_id, "Coordinator", "complete", "FAILED", total, detail={"error": str(e)})
            return {"ok": False, "workflow_id": wf, "error": str(e), "total_ms": total}


class WorkflowError(Exception):
    pass


async def analyze(case_id: int, image_id: str, workflow_id: str | None = None) -> dict:
    w = await AnalyzeWorkflow().connect()
    try:
        return await w.run(case_id, image_id, workflow_id)
    finally:
        await w.close()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(analyze(int(sys.argv[1]), sys.argv[2])), indent=2))
