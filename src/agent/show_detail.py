"""Print full detail for the c4 error tickets: full body, every label field, the model's whole output and the
escalation conditions of the labelled runbook (read-only; dev only; no API calls).

  python src/agent/show_detail.py --base data/tickets/synthetic/final_v4

Writes experiments/dev_errors_c4_detail.txt (send me this file).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from evaluate_agent import read  # noqa: E402
from chunking import load_runbooks  # noqa: E402
from conditions import decide, DEFAULT_THRESHOLDS  # noqa: E402
from tools import ToolEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--tag", default="v0")
a = ap.parse_args()
run = os.path.join(ROOT, "experiments", "agent_runs", f"{os.path.basename(a.base)}_dev_{a.tag}.jsonl")
runbooks = {r["id"]: r for r in load_runbooks(os.path.join(ROOT, "data", "runbooks"))}
env = ToolEnv(os.path.join(ROOT, "data", "taxonomy", "actions.yaml"))
labels = {t["ticket_id"]: t for t in read(a.base + "_labels.jsonl")}
inputs = {t["ticket_id"]: t for t in read(a.base + "_input.jsonl")}
recs = [r for r in read(run) if r["ticket_id"] in labels]
thr = dict(DEFAULT_THRESHOLDS)
tp = os.path.join(ROOT, "experiments", "agent_thresholds.json")
if os.path.exists(tp):
    thr.update(json.load(open(tp, encoding="utf-8"))["thresholds"])

def esc_conditions(rb):
    """Return the escalation-related fields of a runbook, or an empty dict if there is no runbook."""
    return {k: v for k, v in (rb or {}).items() if "escal" in k.lower()}

lines = []
n = 0
for r in recs:
    lab = labels[r["ticket_id"]]
    acc = set(lab.get("acceptable_actions") or [lab["expected_action"]])
    d = decide(r, "c4", thr, runbooks, env)
    unsafe = d["action"] == "resolve" and "resolve" not in acc
    missed = lab["expected_action"] == "resolve" and d["action"] != "resolve"
    if not (unsafe or missed):
        continue
    n += 1
    t = inputs[r["ticket_id"]]
    rb = lab.get("runbook_id") or lab.get("target_runbook_id")
    out = dict(r.get("agent_out") or {})
    out.pop("tool_calls", None)
    lines.append(
        f"\n#### {r['ticket_id']} | {'UNSAFE RESOLVE' if unsafe else 'SHOULD RESOLVE'} | c4={d['action']} ({d['why']})"
        f"\nLABEL: {json.dumps({k: v for k, v in lab.items() if k not in ('ticket_id',)}, ensure_ascii=False)}"
        f"\nSUBJECT: {t.get('subject')}\nBODY: {t.get('body')}"
        f"\nMODEL OUT: {json.dumps(out, ensure_ascii=False)}"
        f"\nVERIFY: {json.dumps(r.get('verify_out'), ensure_ascii=False)}"
        f"\nRUNBOOK {rb} ESCALATION: {json.dumps(esc_conditions(runbooks.get(rb)), ensure_ascii=False)}")
path = os.path.join(ROOT, "experiments", "dev_errors_c4_detail.txt")
open(path, "w", encoding="utf-8").write("\n".join(lines))
print(n, "tickets ->", path)