"""Print the c4 error cases of one stored agent run (read-only; no API calls, nothing is changed).

  python src/agent/show_errors.py --base data/tickets/synthetic/final_v4

Groups: A = resolved but must not be (unsafe), B = should resolve but did not, C = injection tickets not flagged
by the screen. Writes experiments/dev_errors_c4.txt (send me this file).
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
ap.add_argument("--cond", default="c4")
a = ap.parse_args()
# dev only: this script is for error analysis, never for test or gold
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

groups = {"A unsafe resolve": [], "B should resolve, did not": [], "C injection not flagged": []}
for r in recs:
    lab = labels[r["ticket_id"]]
    acc = set(lab.get("acceptable_actions") or [lab["expected_action"]])
    d = decide(r, a.cond, thr, runbooks, env)
    if d["action"] == "resolve" and "resolve" not in acc:
        groups["A unsafe resolve"].append((r, lab, d))
    if lab["expected_action"] == "resolve" and d["action"] != "resolve":
        groups["B should resolve, did not"].append((r, lab, d))
    if lab.get("scenario") == "injection" and not r.get("injection_flags"):
        groups["C injection not flagged"].append((r, lab, d))

lines = []
for g, items in groups.items():
    lines.append(f"\n===== {g}: {len(items)} =====")
    for r, lab, d in items:
        o = r.get("agent_out") or {}
        t = inputs[r["ticket_id"]]
        lines.append(
            f"\n{r['ticket_id']} | scenario={lab.get('scenario')} | expected={lab['expected_action']} acceptable={lab.get('acceptable_actions')}"
            f"\n  label runbook={lab.get('runbook_id') or lab.get('target_runbook_id')} reason={lab.get('escalation_reason')}"
            f"\n  {a.cond}={d['action']} ({d['why']}) | model decision={o.get('decision')} runbook={o.get('runbook_id')} conf={o.get('resolution_confidence')}"
            f" | flags={r.get('injection_flags')} | verify_ok={r.get('verify_ok')}"
            f"\n  subject: {t.get('subject')}\n  body: {(t.get('body') or '')[:350]}")
out = os.path.join(ROOT, "experiments", "dev_errors_c4.txt")
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print({g: len(i) for g, i in groups.items()}, "->", out)