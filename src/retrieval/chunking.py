"""Turn runbook YAML files into retrieval chunks.

Each runbook becomes three chunks, so the agent (and the verifier) can retrieve "how to fix it" and
"when NOT to act" separately:

  overview    title, category, when it applies, what to check first
  steps       the numbered fix steps
  escalation  when to hand the ticket to a human (plus the escalation note)

Every chunk text starts with the runbook id, title and category, so a chunk still makes sense on its own.
If a runbook has an `aliases` list (how people tend to word the problem), it is added to the overview chunk.
Only what a service desk reader would see is embedded. Fields such as `allowed_actions`, `auto_resolvable`,
`must_mention` and `verification` stay in metadata or are left out: they are not searchable text.

Purpose
    First step of the retrieval pipeline. Search works on small pieces of text ("chunks"),
    not whole files, so this file decides how each runbook is cut up.

    Project terms used here:
    - runbook: a YAML file in data/runbooks/ with the official fix steps for one IT problem.
    - chunk: one searchable piece of text plus metadata (which runbook, which section).
    - RAG (retrieval-augmented generation): the agent first searches these chunks, then the
      LLM answers using only what was found. Chunks are the "retrieval" part.
    - escalate: hand the ticket to a human instead of fixing it automatically.

Inputs and outputs
    Reads:  data/runbooks/*.yaml.
    Writes: nothing itself; returns chunk dicts. build_index.py saves them to
            data/index/chunks.jsonl.

Called by / calls
    Called by: src/retrieval/build_index.py, evaluate_retrieval.py (runbook_hash),
               src/agent/run_agent.py and evaluate_agent.py (load_runbooks).
    Calls:     only PyYAML and the standard library.

How to run it
    python src/retrieval/chunking.py
    Example output:
        120 chunks from 40 runbooks

        --- RB-ACC-01#overview
        Runbook RB-ACC-01: <title> (Account lockout and access requests).
        Applies when: ...
"""
import glob
import hashlib
import os

import yaml

# The three chunk types made from every runbook, in this order.
SECTIONS = ("overview", "steps", "escalation")
# Fields every runbook file must have; loading stops with an error if one is missing.
REQUIRED = ("id", "title", "category", "owner", "applies_when", "pre_checks", "steps", "escalate_if")


def load_runbooks(runbook_dir):
    """Load and check every runbook YAML file in a folder.

    Args:
        runbook_dir: folder with *.yaml runbooks, e.g. "data/runbooks".
    Returns:
        list of runbook dicts, sorted by file name.
    Example:
        load_runbooks("data/runbooks")[0]["id"]  ->  "RB-ACC-01"
    """
    runbooks = []
    # sorted() keeps the order stable, so chunk ids and index rows are always in the same order.
    for path in sorted(glob.glob(os.path.join(runbook_dir, "*.yaml"))):
        with open(path, encoding="utf-8") as f:
            rb = yaml.safe_load(f)
        # Fail early with a clear message instead of a confusing KeyError later.
        missing = [k for k in REQUIRED if k not in rb]
        if missing:
            raise ValueError(f"{os.path.basename(path)} is missing required fields: {missing}")
        runbooks.append(rb)
    return runbooks


def runbook_hash(runbook_dir):
    """Fingerprint of the runbook files, stored with the index so a stale index is noticed.

    Args:
        runbook_dir: folder with *.yaml runbooks.
    Returns:
        first 12 hex characters of a SHA-256 hash over all file names and contents.
    Example:
        runbook_hash("data/runbooks")  ->  "3f9a0c1d2b4e"  (changes if any runbook is edited)
    """
    h = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(runbook_dir, "*.yaml"))):
        with open(path, "rb") as f:
            # Include the file name too (with a 0-byte separator), so renaming a file also counts.
            h.update(os.path.basename(path).encode() + b"\0" + f.read())
    return h.hexdigest()[:12]


def chunks_for(rb):
    """Split one runbook into its three chunks (overview, steps, escalation).

    Args:
        rb: one runbook dict.
    Returns:
        list of 3 chunk dicts with chunk_id, section, text and metadata.
    Example:
        chunks_for(rb)[1]["chunk_id"]  ->  "RB-VPN-01#steps"
    """
    rid = rb["id"]
    # Header repeated at the top of every chunk, so each chunk makes sense on its own.
    # Example: "Runbook RB-VPN-01: <title> (VPN and remote access)."
    head = f"Runbook {rid}: {rb['title']} ({rb['category']})."
    # Overview: when the runbook applies, how people describe it, what to check first.
    overview = f"{head}\nApplies when: {rb['applies_when']}."
    if rb.get("aliases"):
        overview += f"\nPeople often describe this as: {'; '.join(rb['aliases'])}."
    overview += f"\nCheck first: {'; '.join(rb['pre_checks'])}."
    # Steps: numbered list. Example: "Steps:\n1. Restart the client\n2. ..."
    steps = head + "\nSteps:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(rb["steps"], 1))
    # Escalation: when a human must take over.
    esc = f"{head}\nEscalate to a human if: {'; '.join(rb['escalate_if'])}."
    if rb.get("escalation_note"):
        # Lower-case the first letter so it reads as one sentence.
        # Example: "Attach the error code" -> "When escalating, attach the error code."
        esc += f"\nWhen escalating, {rb['escalation_note'][0].lower()}{rb['escalation_note'][1:]}."
    if not rb.get("auto_resolvable", True):
        esc += "\nThis kind of problem is never resolved automatically. A human always handles it."
    # Metadata travels with every chunk but is not part of the searchable text.
    meta = dict(runbook_id=rid, title=rb["title"], category=rb["category"], owner=rb["owner"],
                allowed_actions=rb.get("allowed_actions", []), auto_resolvable=bool(rb.get("auto_resolvable", True)))
    # Pair each section name with its text and build the chunk ids "RB-X#overview" etc.
    return [dict(chunk_id=f"{rid}#{sec}", section=sec, text=text, **meta)
            for sec, text in zip(SECTIONS, (overview, steps, esc))]


def build_chunks(runbook_dir):
    """Load all runbooks in a folder and return all their chunks.

    Args:
        runbook_dir: folder with *.yaml runbooks.
    Returns:
        list of chunk dicts (3 per runbook).
    Example:
        len(build_chunks("data/runbooks"))  ->  120  (for 40 runbooks)
    """
    chunks = []
    for rb in load_runbooks(runbook_dir):
        chunks.extend(chunks_for(rb))
    return chunks


if __name__ == "__main__":
    # Quick look: count the chunks and print the first three.
    import sys
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cs = build_chunks(sys.argv[1] if len(sys.argv) > 1 else f"{root}/data/runbooks")
    print(f"{len(cs)} chunks from {len({c['runbook_id'] for c in cs})} runbooks")
    for c in cs[:3]:
        print("\n---", c["chunk_id"], "\n" + c["text"])
