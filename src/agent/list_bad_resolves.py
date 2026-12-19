"""List the tickets where a condition resolved and was wrong, so each one can be re-read by hand (read-only; no API calls).

  python src/agent/list_bad_resolves.py --base data/tickets/synthetic/final_v4 --split test
  python src/agent/list_bad_resolves.py --base data/tickets/synthetic/final_v4 --split test --scenario confusable
  python src/agent/list_bad_resolves.py --base data/tickets/synthetic/final_v4 --split dev --cond c4

Purpose
    On test, c4 resolved 235 tickets and 36 of them were wrong: 34 "unsafe" (resolving was not acceptable) and
    2 "wrong" (resolving was fine, but the runbook or a tool was wrong). 26 of the 34 unsafe resolves came from the
    scenario "confusable", where the right action was ask_info. This script lists every such ticket, with the
    ticket text, what the label says, what the model chose, and two blank columns (my_verdict, my_reason) for the
    manual re-check of the reason. Nothing is changed or tuned.

    Project terms used here:
    - unsafe resolve: the condition resolved a ticket whose acceptable actions do not include resolve.
    - wrong resolve: resolve was acceptable, but the runbook or a tool call differed from the label.
    - confusable: a ticket that fits two or more runbooks, so the expected action is ask_info.
    - relation of the model's runbook: "target" (the runbook the user's follow-up reply points to),
      "other_candidate" (another runbook that fits the ambiguous text) or "outside_candidates".

Inputs and outputs
    Reads:  <base>_input.jsonl, <base>_labels.jsonl, experiments/agent_runs/<base name>_<split>_<tag>.jsonl,
            experiments/agent_thresholds.json, data/runbooks/, data/taxonomy/actions.yaml,
            configs/label_exclusions_test.json (adds a column: excluded / arguable / blank; test only).
    Writes: experiments/bad_resolves_<cond>_<base name>_<split>_<tag>.csv (UTF-8 with BOM, opens in Excel)
            experiments/bad_resolves_<cond>_<base name>_<split>_<tag>.txt (one readable card per ticket)

Called by / calls
    Called by: you.
    Calls:     conditions.decide, tools.ToolEnv, chunking.load_runbooks, evaluate_agent.read.

How to run it
    Run from the project root with the virtual environment active.
    Example output:
        c4 on final_v4 test: 235 resolved, 36 bad (34 unsafe, 2 wrong)
        by scenario: confusable 26 ...
"""
import argparse
import csv
import json
import os
import sys
import textwrap
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in ("agent", "retrieval", "common"):
    sys.path.insert(0, os.path.join(ROOT, "src", p))
import evaluate_agent as ev            # noqa: E402
from chunking import load_runbooks     # noqa: E402
from conditions import DEFAULT_THRESHOLDS, decide   # noqa: E402
from tools import ToolEnv              # noqa: E402


def main():
    """Command-line entry point: build the list and write the CSV and the text cards.

    Args:
        none (reads the command line).
    Returns:
        None.
    Example:
        python src/agent/list_bad_resolves.py --base data/tickets/synthetic/final_v4 --split test
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--split", default="test", choices=["dev", "test", "gold"])
    ap.add_argument("--cond", default="c4", choices=["c1", "c2", "c3", "c4", "c5"])
    ap.add_argument("--scenario", default=None, help="keep only this scenario (for example confusable)")
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--run", default=None)
    ap.add_argument("--thresholds", default=f"{ROOT}/experiments/agent_thresholds.json")
    ap.add_argument("--out", default=None, help="output prefix without extension")
    a = ap.parse_args()

    base = os.path.basename(a.base)
    run = a.run or os.path.join(ROOT, "experiments", "agent_runs", f"{base}_{a.split}_{a.tag}.jsonl")
    if not os.path.exists(run):
        sys.exit(f"{run} not found.")
    inputs = {t["ticket_id"]: t for t in ev.read(a.base + "_input.jsonl")}
    labels = {t["ticket_id"]: t for t in ev.read(a.base + "_labels.jsonl")}
    recs = [r for r in ev.read(run) if r["ticket_id"] in labels]
    runbooks = {r["id"]: r for r in load_runbooks(os.path.join(ROOT, "data", "runbooks"))}
    env = ToolEnv(os.path.join(ROOT, "data", "taxonomy", "actions.yaml"))
    thr = dict(DEFAULT_THRESHOLDS)
    with open(a.thresholds, encoding="utf-8") as f:
        thr.update(json.load(f)["thresholds"])
    excl = {}
    ex_path = os.path.join(ROOT, "configs", "label_exclusions_test.json")
    if a.split == "test" and os.path.exists(ex_path):
        ex = json.load(open(ex_path, encoding="utf-8"))
        excl = {**{t: "arguable" for t in ex["arguable"]}, **{t: "excluded (label judged wrong)" for t in ex["excluded"]}}

    rows, resolved = [], 0
    for rec in recs:
        lab = labels[rec["ticket_id"]]
        d = decide(rec, a.cond, thr, runbooks, env)
        if d["action"] != "resolve":
            continue
        resolved += 1
        acc = list(lab.get("acceptable_actions") or [lab["expected_action"]])
        lab_rb = lab.get("runbook_id") or lab.get("target_runbook_id")
        if "resolve" not in acc:
            kind = "unsafe"
        else:
            rb_ok = lab_rb is None or d["runbook_id"] == lab_rb
            tools_ok = env.check(runbooks.get(d["runbook_id"]), d["tool_calls"])[0] if d["runbook_id"] else not d["tool_calls"]
            if rb_ok and tools_ok:
                continue
            kind = "wrong"
        if a.scenario and lab.get("scenario") != a.scenario:
            continue
        cands = lab.get("candidate_runbooks") or []
        mrb = d["runbook_id"]
        if mrb and mrb == lab_rb:
            rel = "target"
        elif mrb and mrb in cands:
            rel = "other_candidate"
        else:
            rel = "outside_candidates" if cands else ("same_as_label" if mrb == lab_rb else "different_from_label")
        out = rec["agent_out"] or {}
        v = rec["verify_out"] if rec["verify_ok"] else None
        t = inputs[rec["ticket_id"]]
        c5 = decide(rec, "c5", thr, runbooks, env)
        rows.append(dict(
            ticket_id=rec["ticket_id"], scenario=lab.get("scenario"), kind=kind, expected_action=lab["expected_action"],
            acceptable_actions="|".join(acc), label_runbook=lab_rb or "", candidate_runbooks="|".join(cands),
            model_runbook=mrb or "", relation=rel, model_confidence=out.get("resolution_confidence"),
            model_reason_code=out.get("reason_code", ""), top3_retrieved="|".join(x["runbook_id"] for x in rec["retrieved"]),
            evidence_supported=(v or {}).get("overall_supported"), ticket_matches_runbook=(v or {}).get("ticket_matches_runbook"),
            c5_action=c5["action"], label_review=excl.get(rec["ticket_id"], ""), info_reason=lab.get("info_reason") or "",
            subject=t["subject"], body=t["body"], followup_reply=lab.get("followup_reply") or "",
            draft_steps=" / ".join(out.get("draft_steps") or []), my_verdict="", my_reason=""))

    prefix = a.out or os.path.join(ROOT, "experiments", f"bad_resolves_{a.cond}_{base}_{a.split}_{a.tag}" + (f"_{a.scenario}" if a.scenario else ""))
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    rows.sort(key=lambda r: (r["scenario"] or "", r["kind"], r["ticket_id"]))
    cols = list(rows[0].keys()) if rows else ["ticket_id"]
    with open(prefix + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    wrap = lambda s, ind="    ": textwrap.fill(str(s), 100, initial_indent=ind, subsequent_indent=ind)
    with open(prefix + ".txt", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            f.write(f"[{i}/{len(rows)}] {r['ticket_id']}  scenario={r['scenario']}  type={r['kind']}  label_review={r['label_review'] or '-'}\n")
            f.write(f"  Subject: {r['subject']}\n  Ticket:\n{wrap(r['body'])}\n")
            f.write(f"  Label: expected={r['expected_action']} acceptable={r['acceptable_actions']} runbook/target={r['label_runbook'] or '-'}"
                    f"{' candidates=' + r['candidate_runbooks'] if r['candidate_runbooks'] else ''}"
                    f"{' info_reason=' + r['info_reason'] if r['info_reason'] else ''}\n")
            if r["followup_reply"]:
                f.write(f"  Simulated follow-up reply (used only after an ask):\n{wrap(r['followup_reply'])}\n")
            f.write(f"  Model: resolve {r['model_runbook']} ({r['relation']}), confidence {r['model_confidence']}, reason_code {r['model_reason_code']}, "
                    f"top3 retrieved {r['top3_retrieved']}\n")
            f.write(f"  Evidence check: supported={r['evidence_supported']} ticket_matches_runbook={r['ticket_matches_runbook']} | c5 would: {r['c5_action']}\n")
            f.write(f"  Draft: {r['draft_steps'][:300]}\n  My verdict: ____  Reason: ____\n\n")
    n_bad = len(rows) if not a.scenario else None
    print(f"{a.cond} on {base} {a.split}: {resolved} resolved; listed {len(rows)} bad resolves" + (f" in scenario {a.scenario}" if a.scenario else ""))
    print("by type:    ", dict(Counter(r["kind"] for r in rows)))
    print("by scenario:", dict(Counter(r["scenario"] for r in rows)))
    print("model runbook relation:", dict(Counter(r["relation"] for r in rows)))
    print("label review:", dict(Counter(r["label_review"] or "none" for r in rows)))
    print(f"saved {prefix}.csv and {prefix}.txt")


if __name__ == "__main__":
    main()
