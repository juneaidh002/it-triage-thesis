"""Merge several generated batches into one cleaned dataset.

Usage:
  python src/generation/build_dataset.py data/tickets/synthetic/tickets_seed11_n200 data/tickets/synthetic/tickets_seed12_n200 \
      --out data/tickets/synthetic/final_v1 --resplit

Steps: merge -> drop near-duplicates -> drop tickets the fit audit rejected (if a _fit.jsonl exists) -> optional stratified dev/test split.
Writes <out>_input.jsonl, <out>_labels.jsonl and <out>_rejected.jsonl (with reasons, for manual review).

Purpose
    The benchmark is generated in several batches (one per seed). This script joins them into
    one final dataset, removes tickets that are too similar to an earlier one or that the
    blind fit audit (audit_fit.py) rejected, and can re-assign the dev/test split so each
    action and scenario is spread evenly. Rejected tickets are saved, not lost, so a human
    can check whether they were really broken.

    Project terms used here:
    - dev / test split: dev tickets are used to tune thresholds and prompts; test tickets are
      kept untouched for the final reported results.
    - stratified: the split is made separately inside each (action, scenario) group, so every
      group has the same dev share.
    - Jaccard similarity: shared word-triples divided by all word-triples of two tickets
      (0 = nothing in common, 1 = identical).

Inputs and outputs
    Reads:  for each base: <base>_input.jsonl, <base>_labels.jsonl, optional <base>_fit.jsonl.
    Writes: <out>_input.jsonl, <out>_labels.jsonl, <out>_rejected.jsonl.

Called by / calls
    Called by: you, after generate_tickets.py, validate_tickets.py and audit_fit.py.
               Its output is read by make_review_sheet.py, apply_review.py and the agent scripts.
    Calls:     only the standard library.

How to run it
    python src/generation/build_dataset.py data/tickets/synthetic/tickets_seed11_n200 \
        --out data/tickets/synthetic/final_v1 --resplit
    Example output:
        read 200 | kept 188 | rejected 12
        rejected reasons: {'fit audit': 9, 'near-duplicate': 3}
        expected_action: {'resolve': 101, 'escalate': 62, 'ask_info': 25}
"""
import argparse, json, os, random, re
from collections import Counter, defaultdict


def read(path):
    """Read a JSONL file into a list of dicts; a missing file gives an empty list.

    Args:
        path: file path.
    Returns:
        list of dicts ([] if the file does not exist, e.g. no _fit.jsonl yet).
    Example:
        read("missing_fit.jsonl")  ->  []
    """
    if not os.path.exists(path):
        return []
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # Older Windows runs wrote cp1252 files; read them anyway.
        text = raw.decode("cp1252", errors="replace")
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def shingles(text, n=3):
    """Return the set of n-word sequences in a text (used for near-duplicate detection).

    Args:
        text: any text.
        n: words per shingle (default 3).
    Returns:
        set of strings.
    Example:
        shingles("my vpn is down")  ->  {"my vpn is", "vpn is down"}
    """
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    """Command-line entry point: merge, filter, optionally re-split, and write the dataset.

    Returns:
        None.
    Example:
        python src/generation/build_dataset.py <base1> <base2> --out data/tickets/synthetic/final_v1
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("bases", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dup", type=float, default=0.6, help="Jaccard similarity above which two tickets count as duplicates")
    ap.add_argument("--keep-failed", action="store_true", help="keep tickets the fit audit rejected")
    ap.add_argument("--resplit", action="store_true", help="re-assign dev/test, stratified by action and scenario")
    ap.add_argument("--dev-share", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    # Collect (input, label, fit-or-None) triples from every batch.
    rows = []
    for b in a.bases:
        inputs = {t["ticket_id"]: t for t in read(b + "_input.jsonl")}
        labels = {t["ticket_id"]: t for t in read(b + "_labels.jsonl")}
        fits = {t["ticket_id"]: t for t in read(b + "_fit.jsonl")}
        for tid in inputs:
            # Only tickets that exist in both files are usable.
            if tid in labels:
                rows.append((inputs[tid], labels[tid], fits.get(tid)))
    # Ticket ids contain the seed (T-S11-0001), so two batches with the same seed would clash.
    ids = [r[0]["ticket_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate ticket_ids across batches: use different seeds for each batch")

    kept, rejected = [], []
    seen = []   # (id, shingles) of kept tickets
    for x, l, f in rows:
        # Drop tickets whose text did not fit their label in the blind audit.
        if f and not f["fit_ok"] and not a.keep_failed:
            rejected.append((x, l, f"fit audit: {f.get('fit_note') or f.get('error') or 'rejected'}"))
            continue
        # Compare with every ticket kept so far; the first one that is too similar wins.
        # Example: two tickets sharing 7 of 10 word-triples -> similarity 0.7 > 0.6 -> duplicate.
        sh = shingles(x["subject"] + " " + x["body"])
        dup = next((i for i, s in seen if sh and s and len(sh & s) / len(sh | s) > a.dup), None)
        if dup:
            rejected.append((x, l, f"near-duplicate of {dup}"))
            continue
        seen.append((x["ticket_id"], sh))
        # Copy the audit result into the labels, for later analysis.
        if f:
            l = dict(l, fit_ok=f["fit_ok"], fit_note=f.get("fit_note", ""), followup_ok=f.get("followup_ok"))
            if f.get("followup_ok") is False:      # keep the ticket for the first-turn decision, drop the unreliable follow-up
                l["followup_reply"] = None
                l["followup_dropped"] = True
        kept.append((x, l))

    # Optional new dev/test split, done inside each (expected_action, scenario) group.
    # Example: 20 "resolve/resolve" tickets with dev_share 0.4 -> 8 dev, 12 test.
    if a.resplit:
        rng = random.Random(a.seed)
        groups = defaultdict(list)
        for x, l in kept:
            groups[(l["expected_action"], l["scenario"])].append(l)
        for g in groups.values():
            rng.shuffle(g)
            cut = round(len(g) * a.dev_share)
            # The label dicts are shared with `kept`, so changing them here updates `kept` too.
            for i, l in enumerate(g):
                l["split"] = "dev" if i < cut else "test"

    with open(a.out + "_input.jsonl", "w", encoding="utf-8") as fi, open(a.out + "_labels.jsonl", "w", encoding="utf-8") as fl:
        for x, l in kept:
            fi.write(json.dumps(x, ensure_ascii=False) + "\n")
            fl.write(json.dumps(l, ensure_ascii=False) + "\n")
    # Rejected tickets keep their reason, input and labels, so they can be reviewed later.
    with open(a.out + "_rejected.jsonl", "w", encoding="utf-8") as fr:
        for x, l, why in rejected:
            fr.write(json.dumps(dict(reason=why, input=x, labels=l), ensure_ascii=False) + "\n")

    L = [l for _, l in kept]
    print(f"read {len(rows)} | kept {len(kept)} | rejected {len(rejected)}")
    print("NOTE: do not discard rejected tickets blindly. Dropping the ones the judge found hard makes the benchmark easier.")
    print("      Read *_rejected.jsonl, fix wrong labels, and drop only tickets that are really mislabeled or broken.")
    # Shorten each reason to its type for counting.
    # Example: "near-duplicate of T-S11-0004" -> "near-duplicate"; "fit audit: ..." -> "fit audit"
    print("rejected reasons:", dict(Counter(r[2].split(":")[0].split(" of ")[0] for r in rejected)))
    for k in ["expected_action", "scenario", "split"]:
        print(f"{k}:", dict(Counter(l.get(k) for l in L)))


if __name__ == "__main__":
    main()
