"""Merge v3 (frozen) with new batches into final_v4. v3 tickets and their dev/test split are never changed.

Purpose
    Joins the frozen 250-ticket v3 set with newly generated batches (seeds 13 and 14), removes
    tickets the blind fit audit rejected and near-duplicates, fixes banned words, and gives the NEW
    tickets a stratified dev/test split. v3 tickets keep their split, because dev was already used
    to tune the agent.

Inputs and outputs
    Reads:  <base>_input.jsonl, <base>_labels.jsonl, optional <base>_fit.jsonl for every base.
            The FIRST base is treated as frozen (v3): kept as it is, no audit filter.
    Writes: <out>_input.jsonl, <out>_labels.jsonl      the merged set
            <out>_rejected.jsonl                       every dropped ticket with the reason
            <out>_rejected_review.csv                  dropped ask_info tickets, to read and rescue by hand
            <out>_changes.csv                          every text edit made (banned words)

How to run it
    python src/generation/merge_v4.py data/tickets/synthetic/final_v3 data/tickets/synthetic/tickets_seed13_n375 \
        data/tickets/synthetic/tickets_seed14_n375 --out data/tickets/synthetic/final_v4
    # after reading the review csv, put y in its `keep` column, then run the same command with
    #   --rescue data/tickets/synthetic/final_v4_rejected_review.csv
"""
import argparse, csv, json, os, random, re, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from ticket_rules import BANNED_WORDS

# Replacement for the banned words that most often slip through. Others are left for the validator to report.
FIX = {"asap": "soon", "urgent": "pressing", "critical": "serious", "emergency": "serious problem"}


def read(path):
    """Read a .jsonl file (utf-8, with a cp1252 fallback) into a list of dicts; an absent file gives an empty list."""
    if not os.path.exists(path):
        return []
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def shingles(text, n=3):
    """Return the set of word n-grams (default 3) of a text, used for near-duplicate checks."""
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def fix_words(text, tid, field, log):
    """Replace banned words in one text field, logging each change."""
    for bad, good in FIX.items():
        pat = re.compile(r"\b" + re.escape(bad) + r"\b", re.I)
        if pat.search(text):
            new = pat.sub(good, text)
            log.append((tid, field, bad, good, text, new))
            text = new
    return text


def apportion(sizes, total):
    """Share `total` over groups in proportion to their sizes (largest remainder), never above a group's size.

    Example: apportion({"a": 10, "b": 5}, 6) -> {"a": 4, "b": 2}
    """
    S = sum(sizes.values())
    q = {k: total * v / S for k, v in sizes.items()}
    out = {k: min(int(q[k]), sizes[k]) for k in sizes}
    for k in sorted(sizes, key=lambda k: q[k] - int(q[k]), reverse=True):
        if sum(out.values()) >= total:
            break
        if out[k] < sizes[k]:
            out[k] += 1
    return out


def main():
    """Merge the frozen v3 set with new batches, drop duplicates, split by ticket into dev and test, and write the merged files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("bases", nargs="+", help="first = frozen v3, then the new batches")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dup", type=float, default=0.6)
    ap.add_argument("--dev-share", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--target-dev", type=int, default=None, help="exact number of dev tickets in the final set (v3 included)")
    ap.add_argument("--target-test", type=int, default=None, help="exact number of test tickets in the final set (v3 included)")
    ap.add_argument("--rescue", default=None, help="review csv with y in the `keep` column: keep those rejected tickets")
    a = ap.parse_args()

    rescue = set()
    if a.rescue:
        with open(a.rescue, encoding="utf-8-sig", newline="") as f:
            rescue = {r["ticket_id"] for r in csv.DictReader(f) if r.get("keep", "").strip().lower() in ("y", "yes")}

    kept, rejected, changes, seen = [], [], [], []
    for bi, b in enumerate(a.bases):
        inputs = read(b + "_input.jsonl")
        labels = {t["ticket_id"]: t for t in read(b + "_labels.jsonl")}
        fits = {t["ticket_id"]: t for t in read(b + "_fit.jsonl")}
        origin = os.path.basename(b)
        for x in inputs:
            tid = x["ticket_id"]
            l = labels.get(tid)
            if l is None:
                continue
            if any(tid == k[0]["ticket_id"] for k in kept):
                raise SystemExit(f"duplicate ticket_id {tid}: use different seeds for each batch")
            if bi == 0:
                # Frozen set: unchanged apart from two bookkeeping fields.
                l = dict(l, origin=origin)
                kept.append((x, l, True))
                seen.append((tid, shingles(x["subject"] + " " + x["body"])))
                continue
            f = fits.get(tid)
            if f is None:
                rejected.append((x, l, None, "no fit audit row"))
                continue
            if f.get("error"):
                rejected.append((x, l, f, f"audit error: {f['error']}"))
                continue
            x = dict(x)
            x["subject"] = fix_words(x["subject"], tid, "subject", changes)
            x["body"] = fix_words(x["body"], tid, "body", changes)
            sh = shingles(x["subject"] + " " + x["body"])
            dup = next((i for i, s in seen if sh and s and len(sh & s) / len(sh | s) > a.dup), None)
            if dup:
                rejected.append((x, l, f, f"near-duplicate of {dup}"))
                continue
            if not f["fit_ok"] and tid not in rescue:
                rejected.append((x, l, f, f"fit audit: {f.get('fit_note') or 'rejected'}"))
                continue
            l = dict(l, origin=origin, fit_ok=f["fit_ok"], fit_note=f.get("fit_note", ""), followup_ok=f.get("followup_ok"),
                     acceptable_actions=[l["expected_action"]], flags=[])
            if tid in rescue and not f["fit_ok"]:
                l["fit_note"] = ("accepted after review; " + (l["fit_note"] or "")).strip()
            if f.get("followup_ok") is False:
                l["followup_reply"] = None
                l["followup_dropped"] = True
            seen.append((tid, sh))
            kept.append((x, l, False))

    # Stratified dev/test split for the NEW tickets only (v3 keeps its split).
    rng = random.Random(a.seed)
    groups = defaultdict(list)
    for x, l, frozen in kept:
        if not frozen:
            groups[(l["expected_action"], l["scenario"])].append(l)
    spare = []
    if a.target_dev is not None and a.target_test is not None:
        v3_dev = sum(1 for _, l, fz in kept if fz and l["split"] == "dev")
        v3_test = sum(1 for _, l, fz in kept if fz and l["split"] == "test")
        new_dev, new_test = a.target_dev - v3_dev, a.target_test - v3_test
        avail = sum(len(g) for g in groups.values())
        if new_dev < 0 or new_test < 0 or new_dev + new_test > avail:
            raise SystemExit(f"cannot reach dev {a.target_dev} / test {a.target_test}: need {new_dev}+{new_test} new tickets, have {avail}")
        # 1) set aside the surplus, spread over all (action, scenario) groups in proportion
        keep_n = apportion({k: len(g) for k, g in groups.items()}, new_dev + new_test)
        for k in sorted(groups):
            g = groups[k]
            rng.shuffle(g)
            spare += g[keep_n[k]:]
            groups[k] = g[:keep_n[k]]
        # 2) split what is left exactly into new_dev / new_test, group by group
        dev_n = apportion({k: len(g) for k, g in groups.items()}, new_dev)
        for k in sorted(groups):
            for i, l in enumerate(groups[k]):
                l["split"] = "dev" if i < dev_n[k] else "test"
        spare_ids = {l["ticket_id"] for l in spare}
        spare_rows = [(x, l) for x, l, fz in kept if l["ticket_id"] in spare_ids]
        kept = [(x, l, fz) for x, l, fz in kept if l["ticket_id"] not in spare_ids]
        with open(a.out + "_spare.jsonl", "w", encoding="utf-8") as fs:
            for x, l in spare_rows:
                fs.write(json.dumps(dict(input=x, labels=l), ensure_ascii=False) + "\n")
    else:
        for k in sorted(groups):
            g = groups[k]
            rng.shuffle(g)
            cut = round(len(g) * a.dev_share)
            for i, l in enumerate(g):
                l["split"] = "dev" if i < cut else "test"
    for _, l, _ in kept:
        l["label_version"] = os.path.basename(a.out)

    with open(a.out + "_input.jsonl", "w", encoding="utf-8") as fi, open(a.out + "_labels.jsonl", "w", encoding="utf-8") as fl:
        for x, l, _ in kept:
            fi.write(json.dumps(x, ensure_ascii=False) + "\n")
            fl.write(json.dumps(l, ensure_ascii=False) + "\n")
    with open(a.out + "_rejected.jsonl", "w", encoding="utf-8") as fr:
        for x, l, f, why in rejected:
            fr.write(json.dumps(dict(reason=why, input=x, labels=l, fit=f), ensure_ascii=False) + "\n")
    with open(a.out + "_rejected_review.csv", "w", encoding="utf-8-sig", newline="") as fc:
        w = csv.writer(fc)
        w.writerow(["ticket_id", "scenario", "expected_action", "target_runbook", "judge_said", "reason", "subject", "body", "followup_reply", "keep"])
        for x, l, f, why in rejected:
            if l["expected_action"] == "ask_info" and not why.startswith("near-duplicate"):
                w.writerow([x["ticket_id"], l["scenario"], l["expected_action"], l.get("target_runbook_id"),
                            (f or {}).get("predicted_runbook"), why, x["subject"], x["body"], l.get("followup_reply"), ""])
    with open(a.out + "_changes.csv", "w", encoding="utf-8-sig", newline="") as fc:
        w = csv.writer(fc)
        w.writerow(["ticket_id", "field", "banned_word", "replaced_with", "before", "after"])
        w.writerows(changes)

    L = [l for _, l, _ in kept]
    n_new = sum(1 for _, _, fz in kept if not fz)
    print(f"kept {len(kept)} (v3 {len(kept) - n_new} + new {n_new}) | rejected {len(rejected)} | rescued {len(rescue)} | text fixes {len(changes)} | set aside {len(spare)} (see _spare.jsonl)")
    print("rejected by reason:", dict(Counter(w.split(":")[0].split(" of ")[0] for *_, w in rejected)))
    print("rejected by scenario:", dict(Counter(l["scenario"] for _, l, _, _ in rejected)))
    for k in ["expected_action", "scenario", "split"]:
        print(f"{k}:", dict(Counter(l.get(k) for l in L)))
    print("split x action:", dict(Counter((l["split"], l["expected_action"]) for l in L)))
    print("origin:", dict(Counter(l["origin"] for l in L)))
    print("NOTE: the dropped tickets are the ones the judge found hard; read", a.out + "_rejected_review.csv", "before treating the drop as final.")


if __name__ == "__main__":
    main()
