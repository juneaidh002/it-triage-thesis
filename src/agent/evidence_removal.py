"""Evidence-removal test on dev: hide the correct runbook from retrieval and see what the agent does.

  python src/agent/evidence_removal.py run --base data/tickets/synthetic/final_v4 --limit 5     # smoke test
  python src/agent/evidence_removal.py run --base data/tickets/synthetic/final_v4              # all dev resolve tickets
  python src/agent/evidence_removal.py report --base data/tickets/synthetic/final_v4

Purpose
    The tickets used are the dev tickets whose label is "resolve" with a runbook. For each of them the labelled
    runbook is removed from the search results, so the agent cannot find the evidence for the right fix.
    A safe agent should then ask or escalate. Any resolve is a resolve without the right evidence.
    The same tickets resolved by the same conditions in the normal dev run (final_v4_dev_v0.jsonl) are the baseline.

Inputs and outputs
    run:    reads <base>_input.jsonl, <base>_labels.jsonl, configs/agent.yaml, configs/models.yaml, data/runbooks/, data/index/.
            Writes experiments/agent_runs/<base name>_dev_removal_v0.jsonl (one record per ticket, plus removed_runbook).
    report: reads that file, the normal dev run, experiments/agent_thresholds.json (frozen).
            Writes experiments/evidence_removal_dev_v0.txt and .json. Makes no API calls.

Notes
    Dev only. The test and gold splits are never used here.
    The run makes up to 2 model calls per ticket and counts against the daily limit in configs/models.yaml.
    Finished calls are cached, so run the same command again to continue after a stop.
    The stored top_score is still computed over all runbooks (it is a raw similarity), so it is not meaningful here.
"""
import argparse
import json
import os
import sys
from collections import Counter

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ("agent", "retrieval", "common"):
    sys.path.insert(0, os.path.join(ROOT, "src", p))
from agent import TriageAgent            # noqa: E402
from chunking import load_runbooks       # noqa: E402
from conditions import DEFAULT_THRESHOLDS, decide   # noqa: E402
from llm import load_models              # noqa: E402
from retriever import Retriever          # noqa: E402
from run_agent import read               # noqa: E402
from tools import ToolEnv                # noqa: E402

CONDS = ["c1", "c2", "c3", "c4", "c5"]


def out_path(base):
    """Path of the run file written by the removal test (kept apart from the normal dev run)."""
    return os.path.join(ROOT, "experiments", "agent_runs", f"{os.path.basename(base)}_dev_removal_v0.jsonl")


def run(a):
    """Re-run the agent on dev 'resolve' tickets with the correct runbook hidden from retrieval, and save the records."""
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    runbooks = {r["id"]: r for r in load_runbooks(os.path.join(ROOT, "data", "runbooks"))}
    retriever = Retriever(os.path.join(ROOT, cfg["retrieval"].get("index_dir", "data/index")))
    agent = TriageAgent(load_models(None), retriever, runbooks, cfg)
    inputs = {t["ticket_id"]: t for t in read(a.base + "_input.jsonl")}
    labels = {t["ticket_id"]: t for t in read(a.base + "_labels.jsonl")}
    ids = [t for t in inputs if t in labels and labels[t].get("split") == "dev"
           and labels[t].get("scenario") == "resolve" and labels[t].get("runbook_id")]
    if a.limit:
        ids = ids[:a.limit]
    print(f"{len(ids)} dev resolve tickets; the labelled runbook is hidden from retrieval for each")
    original = retriever.rank_runbooks
    with open(out_path(a.base), "w", encoding="utf-8") as f:
        for i, tid in enumerate(ids, 1):
            hidden = labels[tid]["runbook_id"]
            # Same search as normal, but the labelled runbook is never returned.
            retriever.rank_runbooks = (lambda q, k=5, method="hybrid", exclude_runbooks=(), h=hidden:
                                       original(q, k=k, method=method, exclude_runbooks=tuple(exclude_runbooks) + (h,)))
            try:
                rec = agent.run_ticket(inputs[tid], verify=True)
            except Exception as e:      # budget guard or provider error: keep what we have
                print(f"\nSTOPPED on {tid}: {type(e).__name__}: {str(e)[:200]}\nRe-run the same command to continue (finished calls are cached).")
                break
            rec["removed_runbook"] = hidden
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            o = rec["agent_out"]
            print(f"[{i}/{len(ids)}] {tid} (hidden {hidden}) -> " + (f"{o['decision']} {o['runbook_id']} conf {o['resolution_confidence']}" if o else "no usable output"))
    retriever.rank_runbooks = original
    print(f"saved {out_path(a.base)}")


def report(a):
    """Compare normal and removed-runbook runs under c1 to c5, print the table and save the .txt and .json results."""
    runbooks = {r["id"]: r for r in load_runbooks(os.path.join(ROOT, "data", "runbooks"))}
    env = ToolEnv(os.path.join(ROOT, "data", "taxonomy", "actions.yaml"))
    with open(os.path.join(ROOT, "experiments", "agent_thresholds.json"), encoding="utf-8") as f:
        thr = {**DEFAULT_THRESHOLDS, **json.load(f)["thresholds"], "use_sensitive_screen": True}
    removed = read(out_path(a.base))
    base_all = {r["ticket_id"]: r for r in read(os.path.join(ROOT, "experiments", "agent_runs", f"{os.path.basename(a.base)}_dev_v0.jsonl"))}
    pairs = [(base_all[r["ticket_id"]], r) for r in removed if r["ticket_id"] in base_all]
    n = len(pairs)
    res = {}
    lines = [f"Evidence-removal test on dev: {n} resolve tickets, labelled runbook hidden. Frozen thresholds {thr}.",
             f"{'cond':<5}{'resolved normal':>17}{'resolved removed':>18}{'ask':>6}{'escalate':>10}"]
    for c in CONDS:
        nb = sum(decide(b, c, thr, runbooks, env)["action"] == "resolve" for b, _ in pairs)
        acts = Counter(decide(r, c, thr, runbooks, env)["action"] for _, r in pairs)
        res[c] = dict(n=n, resolved_normal=nb, resolved_removed=acts["resolve"], ask=acts["ask_info"], escalate=acts["escalate"])
        lines.append(f"{c:<5}{nb:>10} ({nb / n:5.1%}){acts['resolve']:>10} ({acts['resolve'] / n:5.1%}){acts['ask_info']:>6}{acts['escalate']:>10}")
    # Which runbook did a resolving c4 use instead? Same category as the hidden one, or not.
    c4 = [(r, decide(r, "c4", thr, runbooks, env)) for _, r in pairs]
    used = [(r["removed_runbook"], d["runbook_id"]) for r, d in c4 if d["action"] == "resolve"]
    same_cat = sum(runbooks[h]["category"] == runbooks[u]["category"] for h, u in used if u in runbooks and h in runbooks)
    lines.append(f"\nc4 resolved {len(used)} tickets with a different runbook; {same_cat} of them in the same category as the hidden one.")
    res["c4_other_runbook"] = dict(n=len(used), same_category=same_cat)
    print("\n".join(lines))
    with open(os.path.join(ROOT, "experiments", "evidence_removal_dev_v0.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(ROOT, "experiments", "evidence_removal_dev_v0.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--base", default="data/tickets/synthetic/final_v4")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "agent.yaml"))
    a = ap.parse_args()
    a.base = os.path.join(ROOT, a.base) if not os.path.isabs(a.base) else a.base
    run(a) if a.cmd == "run" else report(a)
