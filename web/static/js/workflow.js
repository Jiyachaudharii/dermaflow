// Follows a running Analyze workflow: polls the agent-execution log and renders each A2A step.
(function () {
  const box = document.querySelector("[data-workflow]");
  if (!box) return;
  const list = box.querySelector("[data-wf-steps]"), badge = box.querySelector("[data-wf-status]");
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const icon = st => st === "COMPLETED" ? "bi-check-lg" : st === "DENIED" ? "bi-shield-x" : "bi-x-lg";
  let tries = 0;
  function render(d) {
    list.innerHTML = d.steps.map(s => {
      let det = {}; try { det = JSON.parse(s.detail || "{}"); } catch (e) {}
      const calls = (det.mcp_calls || []).map(c => `${esc(c.mcp_tool)} ${Math.round(c.ms)} ms`).join(" · ");
      const what = s.agent_name === "Coordinator"
        ? (s.tool_name === "plan" ? "Planned 4 A2A tasks" : (s.status === "COMPLETED" ? "Combined results and finished" : "Stopped: " + esc(det.error)))
        : `${esc(s.tool_name)}${s.a2a_task_id ? ` <span class="calls">task ${esc(s.a2a_task_id.slice(0, 8))} · ${esc((det.a2a_state || "").replace("TASK_STATE_", "").toLowerCase())}</span>` : ""}`;
      return `<li class="${s.status === "COMPLETED" ? "ok" : "fail"}"><span class="ico"><i class="bi ${icon(s.status)}"></i></span>
        <div><span class="who">${esc(s.agent_name)}</span> · ${what}${calls ? `<div class="calls">MCP: ${calls}</div>` : ""}${det.error && s.agent_name !== "Coordinator" ? `<div class="calls text-danger">${esc(det.error)}</div>` : ""}</div>
        <span class="ms">${s.duration_ms != null ? Math.round(s.duration_ms) + " ms" : ""}</span></li>`;
    }).join("") || '<li class="df-note">Waiting for the Coordinator…</li>';
    if (!d.done) list.insertAdjacentHTML("beforeend", '<li class="df-note"><span class="spinner-border spinner-border-sm"></span> Working…</li>');
  }
  async function poll() {
    tries++;
    try {
      const d = await (await fetch(box.dataset.api, { cache: "no-store" })).json();
      render(d);
      if (d.done) {
        badge.textContent = d.status === "COMPLETED" ? "Completed" : "Failed";
        badge.className = "df-status " + (d.status === "COMPLETED" ? "CLOSED" : "IN_REVIEW");
        if (d.status === "COMPLETED" && !sessionStorage.getItem("wf-" + box.dataset.workflow)) {
          sessionStorage.setItem("wf-" + box.dataset.workflow, "1");
          setTimeout(() => location.reload(), 900);   // show the saved result + Grad-CAM
        }
        return;
      }
    } catch (e) { /* keep polling */ }
    if (tries < 240) setTimeout(poll, 500);
  }
  poll();
})();
