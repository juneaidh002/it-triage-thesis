"""Run the agent over a ticket set and store the raw model outputs (no condition is applied here).

  python src/agent/run_agent.py --base data/tickets/synthetic/final_v2 --split dev --limit 10    # smoke test
  python src/agent/run_agent.py --base data/tickets/synthetic/final_v2 --split dev
  python src/agent/run_agent.py --base data/tickets/gold/gold_v1 --split gold --final

Every model call is cached, so an interrupted or budget-stopped run continues where it stopped when you run it again.
The test and gold sets need --final: use them once, with thresholds already tuned on dev.

Purpose
    Runs TriageAgent (agent.py) on every ticket of a split and saves one record per ticket.
    The records hold the model's raw decisions and evidence checks; the five experimental
    conditions are applied later by evaluate_agent.py, so this (costly) step runs only once.

    Project terms used here:
    - split: dev (for tuning), test (final synthetic results) or gold (hand-written tickets).
    - guardrails: redaction and the rule-based injection / sensitive-topic screens.
    - evidence check (verify): the second LLM call that checks the draft against the runbook.
    - escalate / ask_info / resolve: hand to a human, ask one question, or fix it.

Inputs and outputs
    Reads:  <base>_input.jsonl, <base>_labels.jsonl (only to pick the split), configs/agent.yaml,
            configs/models.yaml, data/runbooks/, data/index/.
    Writes: experiments/agent_runs/<base name>_<split>_<tag>.jsonl (one record per ticket),
            plus LLM cache files in experiments/llm_cache/.

Called by / calls
    Called by: you. Output read by src/agent/evaluate_agent.py.
    Calls:     src/agent/agent.py (TriageAgent), src/retrieval/chunking.py (load_runbooks),
               src/retrieval/retriever.py (Retriever), src/common/llm.py (load_models).

How to run it
    python src/agent/run_agent.py --base data/tickets/synthetic/final_v2 --split dev --limit 10
    Example output:
        10 tickets from data/tickets/synthetic/final_v2 (dev); agent model: ...; verify=True
        [1/10] T-S11-0002 -> resolve RB-VPN-01 conf 85
        ...
        done 10/10 in 41s | unusable agent outputs 0 | failed evidence checks 0 | ...
        saved .../experiments/agent_runs/final_v2_dev_v0.jsonl
"""
import argparse
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
# Make this folder importable; importing agent also adds src/retrieval and src/common.
sys.path.insert(0, HERE)
from agent import TriageAgent  # noqa: E402  (also puts retrieval and common on the path)
from chunking import load_runbooks  # noqa: E402
from llm import load_models  # noqa: E402
from retriever import Retriever  # noqa: E402


def read(path):
    """Read a JSONL file into a list of dicts (falls back to cp1252 for old Windows files).

    Args:
        path: file path.
    Returns:
        list of dicts.
    Example:
        read("final_v2_input.jsonl")[0]  ->  {"ticket_id": "...", "subject": "...", "body": "..."}
    """
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main(argv=None, call_fn=None):
    """Command-line entry point: run the agent over the chosen split and save the records.

    Args:
        argv: optional list of arguments (for tests); None reads the real command line.
        call_fn: optional fake model function (for tests).
    Returns:
        None.
    Example:
        main(["--base", "data/tickets/synthetic/final_v2", "--limit", "2"])
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "gold", "all"])
    ap.add_argument("--final", action="store_true", help="required for test, gold and all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-verify", action="store_true", help="skip call 2 (conditions c3 and c4 then cannot be evaluated)")
    ap.add_argument("--no-guardrails", action="store_true")
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--config", default=f"{ROOT}/configs/agent.yaml")
    ap.add_argument("--models", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    # Protect test and gold: they may only be run on purpose, after tuning on dev.
    if a.split != "dev" and not a.final:
        sys.exit("Only the dev split can be run freely. For test or gold, tune the thresholds on dev first, then add --final.")

    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Ablation: switch off redaction and the injection screen.
    if a.no_guardrails:
        cfg["guardrails"] = {"pii_redaction": False, "injection_screen": False}
    runbooks = {r["id"]: r for r in load_runbooks(os.path.join(ROOT, "data", "runbooks"))}
    retriever = Retriever(os.path.join(ROOT, cfg["retrieval"].get("index_dir", "data/index")))
    models = load_models(a.models)
    agent = TriageAgent(models, retriever, runbooks, cfg, call_fn=call_fn)

    # Only the agent's input fields are passed to the agent; labels are used to choose the split.
    inputs = {t["ticket_id"]: t for t in read(a.base + "_input.jsonl")}
    labels = {t["ticket_id"]: t for t in read(a.base + "_labels.jsonl")}
    ids = [t for t in inputs if t in labels and (a.split == "all" or labels[t].get("split") == a.split)]
    if a.limit:
        ids = ids[:a.limit]
    out = a.out or os.path.join(ROOT, "experiments", "agent_runs", f"{os.path.basename(a.base)}_{a.split}_{a.tag}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"{len(ids)} tickets from {a.base} ({a.split}); agent model: {models['agent']['model']}; verify={not a.no_verify}")

    # Counters for the final summary: done, unusable call-1 outputs, failed call-2 checks,
    # injection-flagged tickets, total tokens.
    n_done = n_bad = n_vbad = n_flag = tok = 0
    t0 = time.time()
    # The output file is rewritten from the start each run; finished calls come from the cache,
    # so re-running after a stop is cheap.
    with open(out, "w", encoding="utf-8") as f:
        for i, tid in enumerate(ids, 1):
            try:
                rec = agent.run_ticket(inputs[tid], verify=not a.no_verify)
            except RuntimeError as e:                       # daily budget guard from the model module
                print(f"\nSTOPPED: {e}")
                break
            except Exception as e:                          # network or provider error: keep what we have, resume later
                print(f"\nSTOPPED on {tid}: {type(e).__name__}: {str(e)[:200]}\nRe-run the same command to continue (finished calls are cached).")
                break
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            # Flush after each ticket, so the file is complete up to the last one if the run stops.
            f.flush()
            n_done += 1
            n_bad += not rec["agent_ok"]
            # A failed check counts only when call 2 should have run (call 1 ok, runbook chosen).
            n_vbad += (rec["agent_ok"] and bool(rec["agent_out"]["runbook_id"]) and not rec["verify_ok"] and not a.no_verify)
            n_flag += bool(rec["injection_flags"])
            for u in rec["usage"].values():
                tok += (u.get("input_tokens") or 0) + (u.get("output_tokens") or 0)
            # Progress line. Example: "[3/10] T-S11-0005 -> escalate None conf 20 flags [...]"
            o = rec["agent_out"]
            print(f"[{i}/{len(ids)}] {tid} -> " + (f"{o['decision']} {o['runbook_id']} conf {o['resolution_confidence']}" if o else "no usable output")
                  + (f" flags {rec['injection_flags']}" if rec["injection_flags"] else ""))
    print(f"\ndone {n_done}/{len(ids)} in {time.time() - t0:.0f}s | unusable agent outputs {n_bad} | failed evidence checks {n_vbad} | "
          f"injection flagged {n_flag} | tokens {tok}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
