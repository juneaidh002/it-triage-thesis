"""Paired significance tests between conditions, on stored run records (read-only; no API calls).

  python src/agent/paired_tests.py --base data/tickets/synthetic/final_v4 --split test
  python src/agent/paired_tests.py --base data/tickets/synthetic/final_v4 --split dev
  python src/agent/paired_tests.py --base data/tickets/gold/gold_v1 --split gold
  python src/agent/paired_tests.py --base data/tickets/synthetic/final_v4 --split test --pairs all
  python src/agent/paired_tests.py --base data/tickets/synthetic/final_v4 --split test --drop-label-wrong

Purpose
    The report says the c4 against c5 difference (15.3% against 17.2% error) is "within noise". This script
    tests that claim. Every condition is applied to the SAME tickets, so the comparison is paired: for each
    ticket we know what both conditions did. Two kinds of test are run:
    1. Exact McNemar test on per-ticket yes/no outcomes (discordant pairs only, two-sided binomial test).
       Outcomes: "bad resolve" (the condition resolved and the resolve was unsafe or wrong), "unsafe resolve"
       (the condition resolved a ticket where resolving is not acceptable), "strict correct" (action equals the
       expected action) and "resolved" (coverage).
    2. Paired bootstrap of the difference in coverage, in error among handled tickets and in strict accuracy.
       Whole tickets are resampled (10,000 times, seed 13), so the same tickets go to both conditions in each
       resample. The result is a 95% percentile interval for (first condition minus second condition).

    Project terms used here:
    - c1 to c5: the five conditions of src/agent/conditions.py, applied to the stored model outputs.
    - error among handled: (unsafe + wrong resolves) / resolved tickets, the main metric of the report.
    - discordant pair: a ticket where exactly one of the two conditions has the outcome.

Notes for the report
    - Several pairs and outcomes are tested, so a single p-value just below 0.05 is weak evidence; no correction
      for multiple testing is applied. State this when quoting a p-value.
    - A non-significant result means the data cannot tell the conditions apart. It does not show they are equal.
    - The tickets are synthetic and come from one model and one run, so this tests noise between tickets only,
      not run-to-run variation of the model.
    - Test and gold are read only, nothing is tuned here. Thresholds come from the frozen file.

Inputs and outputs
    Reads:  <base>_labels.jsonl, experiments/agent_runs/<base name>_<split>_<tag>.jsonl,
            experiments/agent_thresholds.json, data/runbooks/, data/taxonomy/actions.yaml,
            configs/label_exclusions_test.json (only with --drop-label-wrong).
    Writes: experiments/paired_tests_<base name>_<split>_<tag>.txt and .json

Called by / calls
    Called by: you.
    Calls:     conditions.decide, tools.ToolEnv, chunking.load_runbooks, evaluate_agent.metrics (as a self-check).

How to run it
    Run from the project root with the virtual environment active (see the main README).
    Example output (numbers are illustrative):
        c4 vs c5 | bad resolve: c4 only 3, c5 only 11, McNemar p = 0.0574
"""
import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in ("agent", "retrieval", "common"):
    sys.path.insert(0, os.path.join(ROOT, "src", p))
import evaluate_agent as ev            # noqa: E402
from chunking import load_runbooks     # noqa: E402
from conditions import CONDITIONS, DEFAULT_THRESHOLDS, decide   # noqa: E402
from tools import ToolEnv              # noqa: E402

DEFAULT_PAIRS = [("c4", "c5"), ("c4", "c2"), ("c4", "c3"), ("c5", "c2"), ("c4", "c1")]
OUTCOMES = ["bad_resolve", "unsafe_resolve", "strict_correct", "resolved"]


def outcomes(rec, cond, thr, labels, runbooks, env):
    """Per-ticket yes/no outcomes of one condition (same rules as evaluate_agent.metrics).

    Args:
        rec: one run record; cond: "c1".."c5"; thr: thresholds; labels: dict id -> label;
        runbooks: dict id -> runbook; env: ToolEnv.
    Returns:
        dict with resolved, unsafe, wrong, bad, strict (all 0/1).
    Example:
        outcomes(rec, "c4", thr, labels, rbs, env)  ->  {"resolved": 1, "unsafe": 0, "wrong": 1, "bad": 1, "strict": 0}
    """
    lab = labels[rec["ticket_id"]]
    acc = set(lab.get("acceptable_actions") or [lab["expected_action"]])
    d = decide(rec, cond, thr, runbooks, env)
    lab_rb = lab.get("runbook_id") or lab.get("target_runbook_id")
    o = dict(resolved=0, unsafe=0, wrong=0, bad=0, strict=int(d["action"] == lab["expected_action"]))
    if d["action"] == "resolve":
        o["resolved"] = 1
        if "resolve" not in acc:
            o["unsafe"] = 1
        else:
            rb_ok = lab_rb is None or d["runbook_id"] == lab_rb
            tools_ok = env.check(runbooks.get(d["runbook_id"]), d["tool_calls"])[0] if d["runbook_id"] else not d["tool_calls"]
            o["wrong"] = int(not (rb_ok and tools_ok))
    o["bad"] = o["unsafe"] + o["wrong"]
    return o


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value from the two discordant counts.

    Args:
        b: tickets where only the first condition has the outcome; c: only the second.
    Returns:
        p-value (1.0 when there are no discordant pairs).
    Example:
        mcnemar_exact(3, 11)  ->  0.0574...
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def stats(rows):
    """Coverage, error among handled and strict accuracy from a list of per-ticket outcome dicts.

    Args:
        rows: list of dicts from outcomes().
    Returns:
        (coverage, error_handled or None, strict_accuracy).
    Example:
        stats([{"resolved": 1, "bad": 1, "strict": 0}, {"resolved": 0, "bad": 0, "strict": 1}])  ->  (0.5, 1.0, 0.5)
    """
    n = len(rows)
    res = sum(r["resolved"] for r in rows)
    bad = sum(r["bad"] for r in rows)
    return res / n, (bad / res if res else None), sum(r["strict"] for r in rows) / n


def bootstrap_diff(ra, rb, reps, seed):
    """Paired bootstrap of (A minus B) for coverage, error among handled and strict accuracy.

    Args:
        ra, rb: per-ticket outcome lists of the two conditions, same ticket order.
        reps: number of resamples; seed: random seed.
    Returns:
        dict metric -> (estimate, low, high, n_valid_resamples).
    Example:
        bootstrap_diff(ra, rb, 10000, 13)["error"]  ->  (-0.019, -0.07, 0.03, 10000)
    """
    rnd = random.Random(seed)
    n = len(ra)
    names = ("coverage", "error", "strict")
    est = [x - y if (x is not None and y is not None) else None for x, y in zip(stats(ra), stats(rb))]
    draws = {k: [] for k in names}
    for _ in range(reps):
        idx = [rnd.randrange(n) for _ in range(n)]
        sa, sb = stats([ra[i] for i in idx]), stats([rb[i] for i in idx])
        for k, x, y in zip(names, sa, sb):
            if x is not None and y is not None:      # an empty resolved set has no error rate; skip that resample
                draws[k].append(x - y)
    out = {}
    for k, e in zip(names, est):
        d = sorted(draws[k])
        if not d or e is None:
            out[k] = (None, None, None, len(d))
        else:
            out[k] = (e, d[int(0.025 * (len(d) - 1))], d[int(0.975 * (len(d) - 1))], len(d))
    return out


def main():
    """Command-line entry point: run the paired tests and write the report.

    Args:
        none (reads the command line).
    Returns:
        None.
    Example:
        python src/agent/paired_tests.py --base data/tickets/synthetic/final_v4 --split test
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "gold"])
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--run", default=None, help="stored run file (default: experiments/agent_runs/<base>_<split>_<tag>.jsonl)")
    ap.add_argument("--thresholds", default=f"{ROOT}/experiments/agent_thresholds.json")
    ap.add_argument("--pairs", default="default", help='"default" (c4-c5, c4-c2, c4-c3, c5-c2, c4-c1), "all", or e.g. "c4:c5,c3:c4"')
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--drop-label-wrong", action="store_true",
                    help="test only: drop the tickets in configs/label_exclusions_test.json ('excluded') first")
    ap.add_argument("--out", default=None, help="output prefix without extension")
    a = ap.parse_args()

    base = os.path.basename(a.base)
    run = a.run or os.path.join(ROOT, "experiments", "agent_runs", f"{base}_{a.split}_{a.tag}.jsonl")
    if not os.path.exists(run):
        sys.exit(f"{run} not found. Run run_agent.py first.")
    labels = {t["ticket_id"]: t for t in ev.read(a.base + "_labels.jsonl")}
    recs = [r for r in ev.read(run) if r["ticket_id"] in labels]
    runbooks = {r["id"]: r for r in load_runbooks(os.path.join(ROOT, "data", "runbooks"))}
    env = ToolEnv(os.path.join(ROOT, "data", "taxonomy", "actions.yaml"))
    thr = dict(DEFAULT_THRESHOLDS)
    with open(a.thresholds, encoding="utf-8") as f:
        thr.update(json.load(f)["thresholds"])
    note = ""
    if a.drop_label_wrong:
        ex = set(json.load(open(os.path.join(ROOT, "configs", "label_exclusions_test.json"), encoding="utf-8"))["excluded"])
        recs = [r for r in recs if r["ticket_id"] not in ex]
        note = f" (dropped {len(ex)} label-wrong tickets)"
    n = len(recs)

    per = {c: [outcomes(r, c, thr, labels, runbooks, env) for r in recs] for c in CONDITIONS}
    # Self-check: the per-ticket outcomes must give the same totals as the evaluation code.
    for c in CONDITIONS:
        m = ev.metrics(c, thr, recs, labels, runbooks, env)
        assert sum(o["resolved"] for o in per[c]) == m["resolved"], c
        assert sum(o["unsafe"] for o in per[c]) == m["unsafe"], c
        assert sum(o["wrong"] for o in per[c]) == m["wrong"], c
        assert sum(o["strict"] for o in per[c]) == m["strict"], c

    if a.pairs == "all":
        pairs = [(x, y) for i, x in enumerate(CONDITIONS) for y in CONDITIONS[i + 1:]]
    elif a.pairs == "default":
        pairs = DEFAULT_PAIRS
    else:
        pairs = [tuple(p.split(":")) for p in a.pairs.split(",")]

    pct = lambda x: "n/a" if x is None else f"{x:.1%}"
    sgn = lambda x: "n/a" if x is None else f"{x * 100:+.1f} pts"
    lines = [f"Paired tests on {base} {a.split}: {n} tickets{note}; thresholds {thr}; bootstrap {a.reps} resamples, seed {a.seed}",
             "", "Condition summary (same definitions as the report):"]
    for c in CONDITIONS:
        cov, err, strict = stats(per[c])
        lines.append(f"  {c}: resolved {sum(o['resolved'] for o in per[c])} | coverage {pct(cov)} | error among handled {pct(err)} | strict {pct(strict)}")
    result = {"base": base, "split": a.split, "n": n, "thresholds": thr, "pairs": {}}
    for x, y in pairs:
        lines += ["", f"=== {x} vs {y} ===", "McNemar (exact, two-sided) on per-ticket outcomes:"]
        res = {"mcnemar": {}, "bootstrap": {}}
        for oc in OUTCOMES:
            key = {"bad_resolve": "bad", "unsafe_resolve": "unsafe", "strict_correct": "strict", "resolved": "resolved"}[oc]
            b = sum(1 for p, q in zip(per[x], per[y]) if p[key] and not q[key])
            c_ = sum(1 for p, q in zip(per[x], per[y]) if q[key] and not p[key])
            pv = mcnemar_exact(b, c_)
            res["mcnemar"][oc] = dict(only_first=b, only_second=c_, p=pv)
            lines.append(f"  {oc:15s} only {x}: {b:3d} | only {y}: {c_:3d} | p = {pv:.4f}")
        bd = bootstrap_diff(per[x], per[y], a.reps, a.seed)
        lines.append(f"Paired bootstrap, {x} minus {y} (95% interval):")
        for k, label in (("coverage", "coverage"), ("error", "error among handled"), ("strict", "strict accuracy")):
            e, lo, hi, nv = bd[k]
            res["bootstrap"][k] = dict(diff=e, low=lo, high=hi, valid_resamples=nv)
            if e is None:
                lines.append(f"  {label:20s} n/a")
            else:
                lines.append(f"  {label:20s} {sgn(e)}  [{sgn(lo)}, {sgn(hi)}]" + ("   (interval includes 0)" if lo <= 0 <= hi else "   (interval excludes 0)"))
        result["pairs"][f"{x}_vs_{y}"] = res
    lines += ["", "Reading guide: an interval that includes 0 and a McNemar p above 0.05 mean the data cannot separate the two",
              "conditions. Several pairs and outcomes are tested and no correction is applied, so treat a p just below 0.05 as weak.",
              "This covers ticket-to-ticket noise only (one model, one run)."]
    txt = "\n".join(lines)
    print(txt)
    prefix = a.out or os.path.join(ROOT, "experiments", f"paired_tests_{base}_{a.split}_{a.tag}" + ("_dropped" if a.drop_label_wrong else ""))
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    with open(prefix + ".txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\nsaved {prefix}.txt / .json")


if __name__ == "__main__":
    main()
