"""DermaFlow experiments E1-E4.  Writes results/experiments.json (+ raw JSONL).

    .venv/bin/python eval/experiments.py [--n 40] [--seed 7]

E1  EfficientNet-B0 classification baseline on all 33,126 out-of-fold scores
    (ROC-AUC, PR-AUC, sensitivity, specificity, precision, recall, F1), patient-level
    bootstrap 95% CIs, metadata-only baseline for comparison. Threshold reported two
    ways: Youden on all OOF scores (optimistic) and cross-validated (chosen on the other
    four folds, applied to the held-out fold).
E2  Single-agent MCP workflow: one process holds sessions to all three MCP servers and
    performs the same four steps directly (no A2A, no step-level audit).
E3  Multi-agent MCP + A2A workflow: Coordinator + DataAgent, ImageAnalysisAgent,
    CaseManagementAgent (agents/workflow.py).
E4  Complete workflow with case history and audit tracking: audit completeness,
    image-case association, result persistence and valid status transitions on the
    E2/E3 runs; injected failures (unattached image, closed case); unauthorized
    tool-access probes against every agent.

E2 and E3 run on the same images (balanced malignant/benign, one image per patient),
in alternating order. Every test case is deleted afterwards.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "agents")]
from a2a_common import A2AAgentClient, MCPToolClient  # noqa: E402
from dermaflow_core import db  # noqa: E402
import launcher  # noqa: E402
import workflow  # noqa: E402
from specialist_agents import AGENTS  # noqa: E402

OUT = ROOT / "results"
TAG = "EXPERIMENT"


# ------------------------------------------------------------------ E1
def _at_threshold(y, p, thr):
    pred = p >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "sensitivity": sens, "specificity": spec,
            "precision": prec, "recall": sens, "f1": f1}


def _youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def e1(n_boot=1000, seed=7):
    eff = pd.read_csv(ROOT / "models" / "oof_efficientnet.csv")
    meta = pd.read_csv(ROOT / "models" / "oof_metadata_logreg.csv")[["image_name", "pred"]].rename(columns={"pred": "meta"})
    d = eff.merge(meta, on="image_name")
    y = d.target.values
    rng = np.random.default_rng(seed)
    patients = d.patient_id.values
    groups = {p: np.flatnonzero(patients == p) for p in np.unique(patients)}
    keys = list(groups)

    def model_block(col):
        p = d[col].values
        thr_all = _youden(y, p)
        # cross-validated threshold: chosen on the other 4 folds, applied to the held-out fold
        cv_pred_thr = np.zeros(len(d))
        for f in range(5):
            m = d.fold.values == f
            cv_pred_thr[m] = _youden(y[~m], p[~m])
        pred_cv = p >= cv_pred_thr
        tp = int((pred_cv & (y == 1)).sum()); fp = int((pred_cv & (y == 0)).sum())
        fn = int((~pred_cv & (y == 1)).sum()); tn = int((~pred_cv & (y == 0)).sum())
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        prec = tp / (tp + fp); f1 = 2 * prec * sens / (prec + sens)
        cv = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "sensitivity": sens, "specificity": spec,
              "precision": prec, "recall": sens, "f1": f1,
              "fold_thresholds": [round(float(np.unique(cv_pred_thr[d.fold.values == f])[0]), 5) for f in range(5)]}
        # patient-level bootstrap CIs
        boots = {"roc_auc": [], "pr_auc": [], "sensitivity": [], "specificity": []}
        for _ in range(n_boot):
            idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
            yb, pb = y[idx], p[idx]
            if yb.min() == yb.max():
                continue
            boots["roc_auc"].append(roc_auc_score(yb, pb))
            boots["pr_auc"].append(average_precision_score(yb, pb))
            mb = _at_threshold(yb, pb, thr_all)
            boots["sensitivity"].append(mb["sensitivity"]); boots["specificity"].append(mb["specificity"])
        ci = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
              for k, v in boots.items()}
        fpr, tpr, _ = roc_curve(y, p)
        keep = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
        return {"roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4),
                "ci95": ci,
                "threshold_youden_all_oof": {"threshold": thr_all, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                                       for k, v in _at_threshold(y, p, thr_all).items()}},
                "threshold_cross_validated": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cv.items()},
                "fold_auc": {int(f): round(roc_auc_score(y[d.fold == f], p[d.fold == f]), 4) for f in range(5)},
                "roc_curve": {"fpr": [round(float(x), 4) for x in fpr[keep]], "tpr": [round(float(x), 4) for x in tpr[keep]]}}

    return {"n_images": int(len(d)), "n_patients": int(d.patient_id.nunique()), "n_malignant": int(y.sum()),
            "prevalence": round(float(y.mean()), 4), "bootstrap": {"unit": "patient", "replicates": n_boot},
            "efficientnet_b0": model_block("pred"), "metadata_logreg": model_block("meta")}


# ------------------------------------------------------------------ helpers
def sample_images(conn, n, seed):
    d = pd.DataFrame(db.rows(conn, "SELECT image_id, subject_id, gt_target FROM skin_images"))
    d = d.sample(frac=1, random_state=seed).drop_duplicates("subject_id")      # one image per patient
    m = d[d.gt_target == 1].head(n // 2)
    b = d[(d.gt_target == 0) & ~d.subject_id.isin(m.subject_id)].head(n - len(m))
    return pd.concat([m, b]).sample(frac=1, random_state=seed).to_dict("records")


def new_case(conn, subject, image=None, close=False):
    cur = conn.cursor(); out = cur.var(int)
    cur.callproc("df_api.create_case", [subject, f"{TAG} {uuid.uuid4().hex[:6]}", "NORMAL", out])
    cid = int(out.getvalue())
    if image:
        cur.callproc("df_api.attach_image", [cid, image])
    if close:
        cur.callproc("df_api.set_status", [cid, "CLOSED"])
    conn.commit()
    return cid


# ------------------------------------------------------------------ E2: single agent
class SingleAgent:
    """One agent, direct MCP sessions to all three servers, same four steps, no A2A."""

    async def start(self):
        self.ds = MCPToolClient("dataset_server.py", "SingleAgent"); await self.ds.start()
        self.im = MCPToolClient("image_server.py", "SingleAgent"); await self.im.start()
        self.cs = MCPToolClient("case_server.py", "SingleAgent"); await self.cs.start()
        return self

    async def close(self):
        for c in (self.cs, self.im, self.ds):
            await c.close()

    async def run(self, case_id, image_id):
        t0 = time.perf_counter(); calls = []

        async def call(c, tool, args):
            t = time.perf_counter(); r = await c.call(tool, args)
            calls.append({"tool": tool, "ok": not r.get("error"), "ms": (time.perf_counter() - t) * 1000})
            return r
        case = await call(self.cs, "get_case_details", {"case": str(case_id)})
        try:
            if case.get("error"):
                raise RuntimeError(case["error"])
            if image_id not in [i["image_id"] for i in case["images"]]:
                raise RuntimeError("image not attached")
            if case["status"] == "CLOSED":
                raise RuntimeError("case is closed")
            if case["status"] != "ANALYZING":
                r = await call(self.cs, "update_case_status", {"case": str(case_id), "status": "ANALYZING"})
                if r.get("error"):
                    raise RuntimeError(r["error"])
            meta = await call(self.ds, "get_image_metadata", {"image_id": image_id})
            await call(self.ds, "get_lesion_history", {"lesion_id": meta["lesion_id"]})
            await call(self.im, "preprocess_image", {"image_id": image_id})
            cls = await call(self.im, "classify_skin_lesion", {"image_id": image_id})
            cam = await call(self.im, "generate_gradcam", {"image_id": image_id})
            saved = await call(self.cs, "save_analysis_result", {
                "case": str(case_id), "image_id": image_id, "malignant_probability": cls["malignant_probability"],
                "fold_used": cls["fold_used"], "percentile": cls["percentile"], "gradcam_path": cam["gradcam_path"]})
            if saved.get("error"):
                raise RuntimeError(saved["error"])
            return {"ok": True, "analysis_id": int(saved["analysis_id"]), "predicted_class": saved["predicted_class"],
                    "malignant_probability": cls["malignant_probability"], "calls": calls,
                    "total_ms": (time.perf_counter() - t0) * 1000}
        except (RuntimeError, KeyError) as e:
            st = await self.cs.call("get_case_details", {"case": str(case_id)})
            if st.get("status") == "ANALYZING":
                await self.cs.call("update_case_status", {"case": str(case_id), "status": "IMAGE_ATTACHED"})
            return {"ok": False, "error": str(e), "calls": calls, "total_ms": (time.perf_counter() - t0) * 1000}


# ------------------------------------------------------------------ E4 checks
def audit_check(conn, case_id, image_id, analysis_id, prob, workflow_id=None):
    acts = db.rows(conn, "SELECT activity_type, old_status, new_status FROM case_activities "
                         "WHERE case_id = :1 ORDER BY activity_id", [case_id])
    a = db.one(conn, "SELECT image_id, malignant_probability, case_id FROM ai_analyses WHERE analysis_id = :1",
               [analysis_id]) if analysis_id else None
    st = db.one(conn, "SELECT status FROM lesion_cases WHERE case_id = :1", [case_id])["status"]
    transitions = [(x["old_status"], x["new_status"]) for x in acts if x["activity_type"] == "STATUS_CHANGE"]
    expected_tail = [("IMAGE_ATTACHED", "ANALYZING"), ("ANALYZING", "ANALYZED")]
    out = {"history_complete": [x["activity_type"] for x in acts].count("ANALYSIS_SAVED") == 1
                                and transitions[-2:] == expected_tail,
           "image_case_association": bool(a) and a["image_id"] == image_id and int(a["case_id"]) == case_id,
           "result_persisted": bool(a) and abs(float(a["malignant_probability"]) - prob) < 1e-6,
           "status_transitions_valid": st == "ANALYZED" and transitions[-2:] == expected_tail}
    if workflow_id:
        steps = db.rows(conn, "SELECT tool_name, status, a2a_task_id, agent_name FROM agent_executions "
                              "WHERE workflow_id = :1 ORDER BY execution_id", [workflow_id])
        out["agent_steps_logged"] = [s["tool_name"] for s in steps] == [
            "plan", "start_analysis", "gather_image_context", "analyze_image", "record_analysis", "complete"]
        out["a2a_task_ids_recorded"] = len({s["a2a_task_id"] for s in steps if s["agent_name"] != "Coordinator"
                                            and s["a2a_task_id"]}) == 4
    else:
        out["agent_steps_logged"] = False        # single agent: no step-level audit trail
        out["a2a_task_ids_recorded"] = False
    return out


async def access_probes():
    """Every agent x every MCP tool outside its allowlist (+ get_ground_truth)."""
    all_tools = set()
    for spec in AGENTS.values():
        all_tools |= set(spec["tools"])
    all_tools.add("get_ground_truth")
    ports = {"data": 9101, "classifier": 9102, "case": 9103}
    probes = []
    for kind, spec in AGENTS.items():
        a = await A2AAgentClient(f"http://127.0.0.1:{ports[kind]}").connect()
        try:
            for tool in sorted(all_tools - set(spec["tools"])):
                r = (await a.send(tool, {"image_id": "ISIC_5602826", "case": "1", "subject_id": "IP_7644786",
                                         "title": "x", "malignant_probability": 0.5}))["result"]
                probes.append({"agent": spec["name"], "tool": tool, "denied": bool(r.get("denied"))})
        finally:
            await a.close()
    return probes


def summarize(runs):
    ok = [r for r in runs if r["ok"]]
    calls = [c for r in runs for c in r.get("calls", [])]
    return {"n": len(runs), "task_completion_rate": round(len(ok) / len(runs), 4) if runs else None,
            "tool_execution_success_rate": round(sum(c["ok"] for c in calls) / len(calls), 4) if calls else None,
            "tool_calls": len(calls),
            "latency_ms": {"median": round(statistics.median(r["total_ms"] for r in ok), 1) if ok else None,
                           "p90": round(float(np.percentile([r["total_ms"] for r in ok], 90)), 1) if ok else None,
                           "mean": round(statistics.mean(r["total_ms"] for r in ok), 1) if ok else None}}


# ------------------------------------------------------------------ main
async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t_start = time.time()
    print("E1 classification baseline ...", flush=True)
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "seed": a.seed, "E1": e1(seed=a.seed)}
    m = res["E1"]["efficientnet_b0"]
    print(f"   ROC-AUC {m['roc_auc']} {m['ci95']['roc_auc']}  PR-AUC {m['pr_auc']}", flush=True)

    procs = launcher.start_agents()
    conn = db.connect("experiments")
    images = sample_images(conn, a.n, a.seed)
    single = await SingleAgent().start()
    multi = await workflow.AnalyzeWorkflow().connect()
    cases, raw = [], []
    try:
        print(f"E2/E3 on {len(images)} images ...", flush=True)
        e2_runs, e3_runs, e4_checks = [], [], {"E2": [], "E3": []}
        for i, im in enumerate(images):
            order = ["E2", "E3"] if i % 2 == 0 else ["E3", "E2"]
            for exp in order:
                cid = new_case(conn, im["subject_id"], im["image_id"]); cases.append(cid)
                if exp == "E2":
                    r = await single.run(cid, im["image_id"]); e2_runs.append(r)
                    if r["ok"]:
                        e4_checks["E2"].append(audit_check(conn, cid, im["image_id"], r["analysis_id"], r["malignant_probability"]))
                else:
                    r = await multi.run(cid, im["image_id"])
                    r["calls"] = []
                    for s in db.rows(conn, "SELECT detail FROM agent_executions WHERE workflow_id = :1 AND agent_name <> 'Coordinator'", [r["workflow_id"]]):
                        for c in json.loads(s["detail"] or "{}").get("mcp_calls", []):
                            r["calls"].append({"tool": c["mcp_tool"], "ok": c["ok"], "ms": c["ms"]})
                    e3_runs.append(r)
                    if r["ok"]:
                        e4_checks["E3"].append(audit_check(conn, cid, im["image_id"], r["analysis_id"],
                                                           r["malignant_probability"], r["workflow_id"]))
                raw.append({"exp": exp, "image_id": im["image_id"], "label": im["gt_target"], "case_id": cid,
                            **{k: v for k, v in r.items() if k != "calls"}})
            print(f"   {i + 1}/{len(images)}", end="\r", flush=True)
        print()

        # same predictions from both architectures?
        p2 = {x["image_id"]: x.get("malignant_probability") for x in raw if x["exp"] == "E2" and x["ok"]}
        p3 = {x["image_id"]: x.get("malignant_probability") for x in raw if x["exp"] == "E3" and x["ok"]}
        oof = pd.read_csv(ROOT / "models" / "oof_efficientnet.csv").set_index("image_name").pred
        agree = [abs(p2[k] - p3[k]) < 1e-9 for k in p2 if k in p3]
        oof_diff = [abs(p3[k] - float(oof[k])) for k in p3]

        print("E4 failure injection + access probes ...", flush=True)
        inj = []
        for im in images[:5]:
            for kind in ("unattached_image", "closed_case"):
                for exp in ("E2", "E3"):
                    cid = new_case(conn, im["subject_id"], None if kind == "unattached_image" else im["image_id"],
                                   close=(kind == "closed_case")); cases.append(cid)
                    before = db.one(conn, "SELECT status FROM lesion_cases WHERE case_id = :1", [cid])["status"]
                    r = await (single.run(cid, im["image_id"]) if exp == "E2" else multi.run(cid, im["image_id"]))
                    after = db.one(conn, "SELECT status FROM lesion_cases WHERE case_id = :1", [cid])["status"]
                    n_an = db.one(conn, "SELECT COUNT(*) AS n FROM ai_analyses WHERE case_id = :1", [cid])["n"]
                    inj.append({"exp": exp, "kind": kind, "rejected": not r["ok"], "status_unchanged": before == after,
                                "no_analysis_saved": n_an == 0})
        probes = await access_probes()

        def rate(rows, k):
            return round(sum(r[k] for r in rows) / len(rows), 4) if rows else None
        e4 = {}
        for exp in ("E2", "E3"):
            rows = e4_checks[exp]
            e4[exp] = {k: rate(rows, k) for k in ["history_complete", "image_case_association", "result_persisted",
                                                    "status_transitions_valid", "agent_steps_logged",
                                                    "a2a_task_ids_recorded"]}
            ij = [x for x in inj if x["exp"] == exp]
            e4[exp]["injected_failures"] = {"n": len(ij), "correctly_rejected": rate(ij, "rejected"),
                                            "status_unchanged": rate(ij, "status_unchanged"),
                                            "no_analysis_saved": rate(ij, "no_analysis_saved")}
        res["E2"] = {**summarize(e2_runs), "architecture": "single agent, direct MCP to 3 servers, no A2A"}
        res["E3"] = {**summarize(e3_runs), "architecture": "Coordinator + 3 specialist agents over A2A, each with its own MCP server",
                     "coordination_failures": sum(1 for r in e3_runs if not r["ok"]),
                     "a2a_tasks": 4 * len(e3_runs)}
        res["E2_E3_agreement"] = {"identical_predictions": rate([{"v": x} for x in agree], "v"),
                                  "max_abs_diff_vs_stored_oof": round(max(oof_diff), 6) if oof_diff else None,
                                  "accuracy_on_sample_at_threshold": round(float(np.mean(
                                      [(x["predicted_class"] == "malignant") == bool(x["label"])
                                       for x in raw if x["exp"] == "E3" and x["ok"]])), 4)}
        res["E4"] = {**e4, "unauthorized_access": {"attempts": len(probes), "denied": sum(p["denied"] for p in probes),
                                                   "denial_rate": rate(probes, "denied"),
                                                   "by_agent": {n: sum(1 for p in probes if p["agent"] == n)
                                                                for n in {p["agent"] for p in probes}}}}
        res["sample"] = {"n_images": len(images), "malignant": sum(int(i["gt_target"]) for i in images),
                         "one_image_per_patient": True}
        res["runtime_s"] = round(time.time() - t_start, 1)
    finally:
        await multi.close(); await single.close()
        cur = conn.cursor()
        cur.executemany("DELETE FROM lesion_cases WHERE case_id = :1", [[c] for c in cases]); conn.commit()
        print(f"cleaned up {len(cases)} experiment cases", flush=True)
        for p in procs:
            p.terminate()
    (OUT / "experiments.json").write_text(json.dumps(res, indent=2))
    with open(OUT / "experiments_runs.jsonl", "w") as f:
        for r in raw:
            f.write(json.dumps(r, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "E1"}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
