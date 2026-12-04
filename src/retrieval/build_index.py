"""Build the runbook index.

  python src/retrieval/build_index.py                                  # keyword indexes only (no model download)
  python src/retrieval/build_index.py --embedder fastembed             # adds dense vectors, small ONNX model, no torch
  python src/retrieval/build_index.py --embedder st                    # adds dense vectors with sentence-transformers
  python src/retrieval/build_index.py --embedder fastembed --chroma    # also writes a Chroma vector database

Writes data/index/chunks.jsonl, meta.json and (with an embedder) dense.npy.
BM25 and TF-IDF are rebuilt in memory when the index is loaded, which takes well under a second for about 120 chunks.
The meta file records the runbook fingerprint, embedder and model, so an old index is noticed (see evaluate_retrieval.py).

Purpose
    Prepares the searchable copy of the runbooks (the "index") that the retriever loads.
    Keyword search needs only the chunk texts; dense (meaning-based) search also needs one
    embedding vector per chunk, which takes a model and some seconds, so those are saved.

    Project terms used here:
    - runbook: a YAML file in data/runbooks/ with the official fix steps for one IT problem.
    - chunk: one searchable piece of a runbook (overview, steps or escalation), see chunking.py.
    - BM25 / TF-IDF: keyword-based ranking methods (no model needed).
    - embedding / dense vector: a list of numbers that represents a text's meaning; similar
      meanings give similar vectors.
    - Chroma: an optional vector database, only for tools that want one.

Inputs and outputs
    Reads:  data/runbooks/*.yaml (through chunking.py).
    Writes: data/index/chunks.jsonl, data/index/meta.json, data/index/dense.npy (with an
            embedder), data/index/chroma/ (with --chroma).

Called by / calls
    Called by: you, whenever a runbook changes. The output is read by retriever.py.
    Calls:     src/retrieval/chunking.py (build_chunks, runbook_hash),
               src/retrieval/retriever.py (Embedder), optionally chromadb.

How to run it
    python src/retrieval/build_index.py --embedder fastembed
    Example output:
        indexed 120 chunks from 40 runbooks into .../data/index
        embedder: fastembed  runbook fingerprint: 3f9a0c1d2b4e
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# Make chunking.py and retriever.py (same folder) importable.
sys.path.insert(0, os.path.dirname(__file__))
from chunking import build_chunks, runbook_hash
from retriever import Embedder

# Project root (two folders up from this file).
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def export_chroma(index_dir, chroma_dir):
    """Optional: copy the chunks and vectors into a persistent Chroma collection (pip install chromadb).

    Args:
        index_dir: folder with chunks.jsonl and dense.npy.
        chroma_dir: folder for the Chroma database.
    Returns:
        number of items stored in the collection.
    Example:
        export_chroma("data/index", "data/index/chroma")  ->  120
    """
    import chromadb
    with open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    vecs = np.load(os.path.join(index_dir, "dense.npy"))
    # Open (or create) the database stored in chroma_dir.
    client = chromadb.PersistentClient(path=chroma_dir)
    # Start fresh: delete an old "runbooks" collection; the error when none exists is ignored.
    try:
        client.delete_collection("runbooks")
    except Exception:
        pass
    # Cosine distance matches how the vectors are compared in retriever.py.
    col = client.create_collection("runbooks", metadata={"hnsw:space": "cosine"})
    # Chroma accepts only simple values, so the action list becomes "a,b,c".
    metas = [dict(runbook_id=c["runbook_id"], section=c["section"], category=c["category"], owner=c["owner"],
                  title=c["title"], auto_resolvable=c["auto_resolvable"],
                  allowed_actions=",".join(c["allowed_actions"])) for c in chunks]     # Chroma metadata must be flat
    col.add(ids=[c["chunk_id"] for c in chunks], embeddings=vecs.tolist(),
            documents=[c["text"] for c in chunks], metadatas=metas)
    return col.count()


def main():
    """Command-line entry point: build chunks, save them, optionally add dense vectors and Chroma.

    Returns:
        None.
    Example:
        python src/retrieval/build_index.py            # keyword-only index
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--runbooks", default=f"{ROOT}/data/runbooks")
    ap.add_argument("--out", default=f"{ROOT}/data/index")
    ap.add_argument("--embedder", choices=["none", "fastembed", "st", "hash"], default="none",
                    help="hash is a no-download stand-in for testing only")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--chroma", action="store_true", help="also write data/index/chroma (needs --embedder)")
    a = ap.parse_args()

    # 1. Cut every runbook into its three chunks and save them, one JSON object per line.
    chunks = build_chunks(a.runbooks)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    # 2. Facts about this build. runbook_hash lets later scripts warn if runbooks changed since.
    # model is the model name for real embedders, "hash" for the test embedder, else None.
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), n_chunks=len(chunks),
                n_runbooks=len({c["runbook_id"] for c in chunks}), runbook_hash=runbook_hash(a.runbooks),
                embedder=a.embedder if a.embedder != "none" else None,
                model=a.model if a.embedder in ("fastembed", "st") else (a.embedder if a.embedder == "hash" else None))
    dense_path = os.path.join(a.out, "dense.npy")
    if a.embedder == "none":
        if os.path.exists(dense_path):
            os.remove(dense_path)          # do not leave vectors from an older build next to a keyword-only meta file
    else:
        # 3. Embed every chunk and save the vectors as a numpy array (rows = chunks).
        emb = Embedder(a.embedder, a.model)
        t0 = time.time()
        vecs = emb.passages([c["text"] for c in chunks])
        np.save(dense_path, vecs)
        meta.update(dim=int(vecs.shape[1]), embed_seconds=round(time.time() - t0, 2))
    # 4. Save the build facts next to the chunks.
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"indexed {meta['n_chunks']} chunks from {meta['n_runbooks']} runbooks into {a.out}")
    print(f"embedder: {meta['embedder'] or 'none (keyword search only)'}  runbook fingerprint: {meta['runbook_hash']}")
    # 5. Optional copy into a Chroma database.
    if a.chroma:
        if a.embedder == "none":
            sys.exit("--chroma needs --embedder, because Chroma stores the vectors")
        n = export_chroma(a.out, os.path.join(a.out, "chroma"))
        print(f"chroma collection 'runbooks' written with {n} items to {os.path.join(a.out, 'chroma')}")


if __name__ == "__main__":
    main()
