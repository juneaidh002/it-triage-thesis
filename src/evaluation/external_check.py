"""External check: prepare public tickets for the agent, then build a review sheet and summary from the run.

Purpose
    Tests the frozen agent on tickets from a public dataset (default: tasksource/it-support-tickets, CC BY 4.0,
    Zenodo 10.5281/zenodo.7648117). Nothing is tuned. The result is an exploratory check reported separately
    from the dev, test and gold results.

Steps (run from the project root, virtual environment active)
    1. python src/evaluation/external_check.py inspect
         Downloads the dataset and prints its splits and columns. Read this first.
    2. python src/evaluation/external_check.py prepare --n 100 --seed 13 [--text-col X] [--label-col Y]
         Removes the ticket-system prefix, keeps English tickets (simple word-count test), keeps at most 2 tickets per
         template (first 40 letters), draws a random sample with a fixed seed, and writes
         data/tickets/external/ext_v1_input.jsonl, ext_v1_labels.jsonl (stub, only ids and the source category)
         and ext_v1_source.csv.
    3. python src/agent/run_agent.py --base data/tickets/external/ext_v1 --split all --final
         Runs the agent once. About 2 model calls per ticket.
    4. python src/evaluation/external_check.py review --base data/tickets/external/ext_v1
         Prints the share of resolve, ask and escalate per condition and the no-runbook and flag counts, and writes
         data/tickets/external/ext_v1_review.csv for the author's judgement (columns to fill: fit, c4_ok, note).

Notes
    The tickets have no ground-truth action, so the review sheet is the author's judgement. Use the text-only
    rules of the label review. The stub labels file exists only because run_agent.py needs one.
    Texts longer than --max-chars are cut and marked in the source file.
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Words that are also common in German, Spanish, Portuguese or French (a, no, as, do, die, in...) are left out.
EN_WORDS = set("the an and or to of for with is are was were my i it this that not can cannot please have has "
               "be but we you your our from at when after before still keep keeps does did if yes by "
               "unable access cannot working error email password".split())
BOILERPLATE = re.compile(r"^\s*(\[TICKET ID\]\s*-\s*)?(A Support Ticket was forwarded to (your role|you)|New Support Ticket received)\s*-\s*", re.I)
MAX_PER_TEMPLATE = 2
TEMPLATE_CHARS = 40
TEXT_CANDIDATES = ("text", "Document", "document", "body", "description", "ticket")
LABEL_CANDIDATES = ("label", "category", "Topic_group", "queue", "class")


def looks_english(text, min_hits=2, min_share=0.15):
    """Crude English test: share of the words that are common English words."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if len(words) < 5:
        return False
    hits = sum(w in EN_WORDS for w in words)
    return hits >= min_hits and hits / len(words) >= min_share


def pick_columns(columns, text_col=None, label_col=None):
    """Find the text and label columns of the external dataset from known names, or exit with a hint."""
    t = text_col or next((c for c in TEXT_CANDIDATES if c in columns), None)
    lab = label_col or next((c for c in LABEL_CANDIDATES if c in columns), None)
    if t is None:
        sys.exit(f"Could not find the text column in {list(columns)}. Pass --text-col.")
    return t, lab


def strip_boilerplate(text):
    """Remove the ticket-system prefix ("[TICKET ID] - A Support Ticket was forwarded to your role -")."""
    return BOILERPLATE.sub("", text).strip()


def template_key(text):
    """First characters with digits, placeholders and case removed: tickets from one template share it."""
    return re.sub(r"\[[^\]]*\]|[^a-z ]", "", text.lower())[:TEMPLATE_CHARS].strip()


def build_sample(rows, text_col, label_col, n, seed, max_chars):
    """rows: list of dicts. Returns (inputs, labels, source rows) for a random English sample."""
    cand = []
    for i, r in enumerate(rows):
        text = strip_boilerplate(str(r.get(text_col) or "").strip())
        if text and looks_english(text):
            cand.append((i, text, r.get(label_col) if label_col else None))
    rnd = random.Random(seed)
    rnd.shuffle(cand)
    inputs, labels, source = [], [], []
    seen, kept = {}, []
    for c in cand:  # random order; at most MAX_PER_TEMPLATE tickets per template
        key = template_key(c[1])
        if seen.get(key, 0) < MAX_PER_TEMPLATE:
            seen[key] = seen.get(key, 0) + 1
            kept.append(c)
    for k, (i, text, lab) in enumerate(kept[:n], 1):
        tid = f"EXT-{k:04d}"
        cut = len(text) > max_chars
        body = text[:max_chars]
        inputs.append({"ticket_id": tid, "subject": "", "body": body})
        labels.append({"ticket_id": tid, "split": "external", "source": "tasksource/it-support-tickets",
                       "source_row": i, "source_category": lab})
        source.append({"ticket_id": tid, "source_row": i, "source_category": lab, "chars": len(text), "truncated": cut})
    return inputs, labels, source, len(kept)


def write_jsonl(path, rows):
    """Write a list of dicts to a .jsonl file, one JSON object per line."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_hf(name):
    """Load a Hugging Face dataset by name, or exit with an install hint if 'datasets' is missing."""
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("Install the library first: pip install datasets")
    return load_dataset(name)


def cmd_inspect(a):
    """Command 'inspect': print the splits, columns and first row of the dataset."""
    ds = load_hf(a.dataset)
    print(ds)
    for split, d in ds.items():
        print(f"\n[{split}] rows {len(d)} columns {d.column_names}")
        print(json.dumps(d[0], ensure_ascii=False)[:600])


def cmd_prepare(a):
    """Command 'prepare': sample public tickets and write the _input, _labels and _source files."""
    ds = load_hf(a.dataset)
    split = a.split or next(iter(ds))
    d = ds[split]
    t, lab = pick_columns(d.column_names, a.text_col, a.label_col)
    rows = [d[i] for i in range(len(d))]
    inputs, labels, source, n_en = build_sample(rows, t, lab, a.n, a.seed, a.max_chars)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(f"{out}_input.jsonl", inputs)
    write_jsonl(f"{out}_labels.jsonl", labels)
    with open(f"{out}_source.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(source[0].keys()))
        w.writeheader()
        w.writerows(source)
    print(f"dataset {a.dataset} split {split}: {len(rows)} rows, text column {t!r}, label column {lab!r}")
    print(f"English, boilerplate removed, at most {MAX_PER_TEMPLATE} per template: {n_en}. Sampled {len(inputs)} with seed {a.seed}; "
          f"truncated {sum(s['truncated'] for s in source)} at {a.max_chars} characters.")
    print(f"saved {out}_input.jsonl / _labels.jsonl / _source.csv")


def cmd_review(a):
    """Command 'review': read the agent run on the external tickets and write the review sheet and summary."""
    for p in ("agent", "retrieval", "common"):
        sys.path.insert(0, str(ROOT / "src" / p))
    from chunking import load_runbooks
    from conditions import CONDITIONS, DEFAULT_THRESHOLDS, decide
    from tools import ToolEnv
    base = ROOT / a.base
    run = ROOT / "experiments" / "agent_runs" / f"{base.name}_all_v0.jsonl"
    if not run.exists():
        sys.exit(f"{run} not found. Run run_agent.py first (step 3).")
    runbooks = {r["id"]: r for r in load_runbooks(str(ROOT / "data" / "runbooks"))}
    env = ToolEnv(str(ROOT / "data" / "taxonomy" / "actions.yaml"))
    thr = dict(DEFAULT_THRESHOLDS)
    thr.update(json.loads((ROOT / "experiments" / "agent_thresholds.json").read_text(encoding="utf-8"))["thresholds"])
    tickets = {t["ticket_id"]: t for t in map(json.loads, open(f"{base}_input.jsonl", encoding="utf-8"))}
    cats = {t["ticket_id"]: t for t in map(json.loads, open(f"{base}_labels.jsonl", encoding="utf-8"))}
    recs = [json.loads(line) for line in open(run, encoding="utf-8") if line.strip()]
    n = len(recs)
    print(f"{n} tickets; frozen thresholds c2 {thr['c2_confidence']}, c3 {thr['c3_confidence']}\n")
    rows = []
    counts = {c: {"resolve": 0, "ask_info": 0, "escalate": 0} for c in CONDITIONS}
    for r in recs:
        acts = {c: decide(r, c, thr, runbooks, env) for c in CONDITIONS}
        for c in CONDITIONS:
            counts[c][acts[c]["action"]] += 1
        out = r["agent_out"] or {}
        t = tickets[r["ticket_id"]]
        rows.append({"ticket_id": r["ticket_id"], "source_category": cats[r["ticket_id"]].get("source_category"),
                     "text": t["body"][:600].replace("\n", " "),
                     "top_retrieved": (r["retrieved"][0]["runbook_id"] if r["retrieved"] else ""),
                     "model_decision": out.get("decision", ""), "model_runbook": out.get("runbook_id") or "",
                     "confidence": out.get("resolution_confidence", ""), "why_c4": acts["c4"]["why"],
                     **{c: acts[c]["action"] for c in CONDITIONS}, "fit": "", "c4_ok": "", "note": ""})
    print("Share of tickets by final action")
    print(f"{'cond':<5}{'resolve':>9}{'ask_info':>10}{'escalate':>10}")
    for c in CONDITIONS:
        k = counts[c]
        print(f"{c:<5}{k['resolve'] / n:>9.1%}{k['ask_info'] / n:>10.1%}{k['escalate'] / n:>10.1%}")
    no_rb = sum(1 for r in recs if not (r["agent_out"] or {}).get("runbook_id"))
    print(f"\nmodel chose no runbook: {no_rb} ({no_rb / n:.1%}) | injection flags: {sum(bool(r['injection_flags']) for r in recs)}"
          f" | sensitive flags: {sum(bool(r.get('sensitive_flags')) for r in recs)} | unusable outputs: {sum(not r['agent_ok'] for r in recs)}")
    outp = f"{base}_review.csv"
    with open(outp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {outp}\nFill: fit = does the model's runbook fit the ticket (y/n/none: no runbook should fit); "
          "c4_ok = is the c4 action reasonable (y/n); note = free text. Use the ticket text and runbooks only.")


def main():
    """Parse the command line and run the chosen command (inspect, prepare or review)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inspect", "prepare"):
        s = sub.add_parser(name)
        s.add_argument("--dataset", default="tasksource/it-support-tickets")
    p = sub.choices["prepare"]
    p.add_argument("--split", default=None)
    p.add_argument("--text-col", default=None)
    p.add_argument("--label-col", default=None)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--max-chars", type=int, default=1500)
    p.add_argument("--out", default="data/tickets/external/ext_v1")
    r = sub.add_parser("review")
    r.add_argument("--base", default="data/tickets/external/ext_v1")
    a = ap.parse_args()
    {"inspect": cmd_inspect, "prepare": cmd_prepare, "review": cmd_review}[a.cmd](a)


if __name__ == "__main__":
    main()
