"""Search the runbook index.

  from retriever import Retriever
  r = Retriever("data/index")
  r.search("vpn wont connect from home", k=5)                    # top chunks, for the agent's context
  r.rank_runbooks("vpn wont connect from home", k=3)             # top runbooks, for Recall@k
  r.search(q, exclude_runbooks=["RB-VPN-01"])                    # evidence-removal test

Methods:
  bm25    keyword search
  tfidf   keyword search with word pairs (a second lexical baseline, no model download)
  dense   sentence-embedding search (needs an index built with --embedder)
  hybrid  rank fusion (RRF) of bm25 and dense; if there is no dense index, of bm25 and tfidf

Try it:  python src/retrieval/retriever.py "printer queue stuck" --k 3

Purpose
    The search engine of the project. Given a ticket's text, it finds the runbook chunks that
    best match, so the agent can answer from real runbook content instead of guessing.

    Project terms used here:
    - runbook: a YAML file in data/runbooks/ with the official fix steps for one IT problem.
    - chunk: one searchable piece of a runbook (overview, steps or escalation).
    - RAG (retrieval-augmented generation): search first, then let the LLM answer using
      only the retrieved text. This file is the search half.
    - BM25: a classic keyword ranking formula; it rewards words that are rare overall but
      frequent in a chunk.
    - TF-IDF: a simpler keyword weighting (term frequency x inverse document frequency).
    - dense retrieval: compare meaning via embedding vectors, so "can't log in" can match
      "sign-in fails" even with no shared words.
    - hybrid retrieval: combine keyword and dense results.
    - RRF (reciprocal rank fusion): combine rankings by adding 1 / (60 + rank) from each
      method; items ranked high by several methods win.
    - Recall@k: share of tickets whose correct runbook appears in the top k results.

Inputs and outputs
    Reads:  data/index/chunks.jsonl, data/index/meta.json, optional data/index/dense.npy.
    Writes: nothing.

Called by / calls
    Called by: src/retrieval/build_index.py (Embedder), evaluate_retrieval.py,
               src/agent/agent.py (make_query), src/agent/run_agent.py (Retriever).
    Calls:     rank_bm25, scikit-learn, numpy; fastembed or sentence-transformers for dense.

How to run it
    python src/retrieval/retriever.py "printer queue stuck" --k 3
    Example output:
        methods available: ['bm25', 'tfidf', 'hybrid']

        0.0325  RB-PRT-01#steps  [Printers and peripherals]
            3. Clear the print queue ...
"""
import argparse
import json
import os
import re

import numpy as np

# Very common words that carry no meaning for search; they are removed from BM25 tokens.
STOP = set("a an and are as at be but by can for from has have i if in is it its me my of on or our so that "
           "the this to was we with you your".split())
# The constant k in RRF: 1 / (RRF_K + rank). 60 is the usual value from the original RRF paper.
# Example: rank 1 -> 1/61 = 0.0164, rank 2 -> 1/62 = 0.0161.
RRF_K = 60


def tokens(text):
    """Split text into lower-case words, dropping stop words (used by BM25).

    Args:
        text: any text.
    Returns:
        list of words.
    Example:
        tokens("My VPN is down!")  ->  ["vpn", "down"]
    """
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def make_query(subject, body, mode="plain", min_body_words=4):
    """Build the search text from a ticket.
    plain       subject + body
    body_first  the body alone when it has enough words (a poor subject then cannot mislead the search),
                otherwise subject + body (the subject carries the problem when the body is thin or empty)

    Args:
        subject, body: ticket fields (None is treated as "").
        mode: "plain" or "body_first".
        min_body_words: body length needed to use the body alone in body_first mode.
    Returns:
        the query string.
    Example:
        make_query("VPN down", "cannot connect since morning")
          ->  "VPN down cannot connect since morning"
        make_query("help", "outlook keeps asking for password", mode="body_first")
          ->  "outlook keeps asking for password"
    """
    subject, body = (subject or "").strip(), (body or "").strip()
    if mode == "body_first" and len(body.split()) >= min_body_words:
        return body
    return f"{subject} {body}".strip()


class Embedder:
    """Wraps the embedding backends. `hash` needs no download and is for testing only.

    An embedder turns text into a vector of numbers so that texts with similar meaning get
    similar vectors. Backends:
      fastembed  small ONNX models, no PyTorch needed
      st         sentence-transformers (needs PyTorch)
      hash       word-hashing, not real meaning; only for quick tests

    Example:
        e = Embedder("hash", "hash"); e.queries(["vpn down"]).shape  ->  (1, 1024)
    """

    def __init__(self, backend, model):
        """Load the chosen backend.

        Args:
            backend: "fastembed", "st" or "hash".
            model: model name, e.g. "BAAI/bge-small-en-v1.5" (ignored for hash).
        Returns:
            None.
        Example:
            Embedder("fastembed", "BAAI/bge-small-en-v1.5")
        """
        self.backend, self.model = backend, model
        # Imports are inside each branch so only the chosen library must be installed.
        if backend == "fastembed":
            from fastembed import TextEmbedding
            self._m = TextEmbedding(model_name=model)
        elif backend == "st":
            from sentence_transformers import SentenceTransformer
            self._m = SentenceTransformer(model)
        elif backend == "hash":
            from sklearn.feature_extraction.text import HashingVectorizer
            self._m = HashingVectorizer(n_features=1024, ngram_range=(1, 2), alternate_sign=False, norm=None)
        else:
            raise ValueError(f"unknown embedder backend: {backend}")

    @staticmethod
    def _norm(x):
        """Scale every row to length 1, so a dot product equals cosine similarity.

        Args:
            x: 2-D array-like of vectors.
        Returns:
            float32 numpy array with unit-length rows (all-zero rows stay zero).
        Example:
            Embedder._norm([[3, 4]])  ->  array([[0.6, 0.8]])
        """
        x = np.asarray(x, dtype="float32")
        n = np.linalg.norm(x, axis=1, keepdims=True)
        # Avoid dividing by zero for empty texts.
        return x / np.where(n == 0, 1, n)

    def passages(self, texts):
        """Embed documents (runbook chunks).

        Args:
            texts: list of strings.
        Returns:
            array of shape (len(texts), dim).
        Example:
            emb.passages(["Runbook RB-VPN-01 ..."]).shape  ->  (1, 384)
        """
        if self.backend == "fastembed":
            return self._norm(list(self._m.passage_embed(texts)))
        if self.backend == "st":
            return self._norm(self._m.encode(texts, normalize_embeddings=True))
        return self._norm(self._m.transform(texts).toarray())

    def queries(self, texts):
        """Embed search queries (ticket text). Some models expect a special query prefix.

        Args:
            texts: list of strings.
        Returns:
            array of shape (len(texts), dim).
        Example:
            emb.queries(["vpn wont connect"]).shape  ->  (1, 384)
        """
        if self.backend == "fastembed":
            return self._norm(list(self._m.query_embed(texts)))
        if self.backend == "st":
            # BGE models were trained with this instruction in front of queries.
            pre = "Represent this sentence for searching relevant passages: " if "bge" in self.model.lower() else ""
            return self._norm(self._m.encode([pre + t for t in texts], normalize_embeddings=True))
        return self._norm(self._m.transform(texts).toarray())


class Retriever:
    """Loads the index folder and searches it with bm25, tfidf, dense or hybrid.

    Example:
        r = Retriever("data/index"); r.search("printer jam", k=2)[0]["chunk_id"]  ->  "RB-PRT-..."
    """

    def __init__(self, index_dir="data/index"):
        """Load chunks and metadata, and build the keyword indexes in memory.

        Args:
            index_dir: folder written by build_index.py.
        Returns:
            None.
        Example:
            Retriever("data/index").methods  ->  ["bm25", "tfidf", "hybrid"]
        """
        self.dir = index_dir
        with open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f if line.strip()]
        with open(os.path.join(index_dir, "meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        from rank_bm25 import BM25Okapi
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = [c["text"] for c in self.chunks]
        # Keyword indexes are fast to build (~120 chunks), so they are not saved to disk.
        self._bm25 = BM25Okapi([tokens(t) for t in texts])
        # ngram_range=(1, 2): single words and word pairs ("print queue").
        # sublinear_tf: a word repeated 10 times does not count 10x as much.
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._tfidf_matrix = self._tfidf.fit_transform(texts)
        # Dense vectors exist only if the index was built with --embedder.
        dense_path = os.path.join(index_dir, "dense.npy")
        self._dense = np.load(dense_path) if os.path.exists(dense_path) else None
        # The query embedder is loaded lazily (only when a dense search is first needed).
        self._embedder = None
        self.has_dense = self._dense is not None
        self.methods = ["bm25", "tfidf"] + (["dense"] if self.has_dense else []) + ["hybrid"]
        # Hybrid = bm25 + dense when possible, else bm25 + tfidf.
        self.hybrid_parts = ["bm25", "dense"] if self.has_dense else ["bm25", "tfidf"]
        # Arrays of runbook id and section per chunk, for fast filtering.
        self._rid = np.array([c["runbook_id"] for c in self.chunks])
        self._sec = np.array([c["section"] for c in self.chunks])

    # ---- scoring -------------------------------------------------------------------------------
    def _query_embedding(self, query):
        """Embed one query with the same embedder the index was built with.

        Args:
            query: search text.
        Returns:
            1-D vector.
        Example:
            r._query_embedding("vpn down").shape  ->  (384,)
        """
        if self._embedder is None:
            self._embedder = Embedder(self.meta["embedder"], self.meta["model"])
        return self._embedder.queries([query])[0]

    def raw_scores(self, method, query):
        """Score of every chunk for one method (not fused).

        Args:
            method: "bm25", "tfidf" or "dense".
            query: search text.
        Returns:
            numpy array, one score per chunk (higher = better match).
        Example:
            r.raw_scores("bm25", "printer jam")[:3]  ->  array([0.0, 4.2, 0.0])
        """
        if method == "bm25":
            return np.asarray(self._bm25.get_scores(tokens(query)), dtype=float)
        if method == "tfidf":
            # Dot product of the chunk matrix with the query vector = similarity per chunk.
            return (self._tfidf_matrix @ self._tfidf.transform([query]).T).toarray().ravel()
        if method == "dense":
            if not self.has_dense:
                raise RuntimeError("this index has no dense vectors; rebuild with --embedder")
            # Vectors are unit length, so the dot product is the cosine similarity (-1 to 1).
            return self._dense @ self._query_embedding(query)
        raise ValueError(f"unknown method {method}")

    def _allowed(self, exclude_runbooks, sections):
        """Mask of chunks that may be returned.

        Args:
            exclude_runbooks: runbook ids to hide (for the evidence-removal test).
            sections: optional list of sections to keep, e.g. ["escalation"].
        Returns:
            boolean numpy array, True = allowed.
        Example:
            r._allowed(["RB-VPN-01"], None)  ->  False for the 3 RB-VPN-01 chunks, True elsewhere
        """
        # "~" means NOT: allowed if the chunk's runbook is not in the exclude list.
        ok = ~np.isin(self._rid, list(exclude_runbooks or ()))
        if sections:
            ok &= np.isin(self._sec, list(sections))
        return ok

    def scores(self, method, query, exclude_runbooks=(), sections=None):
        """Scores for ranking. Not allowed chunks get -inf. Hybrid uses rank fusion, so its scores are rank based.

        Args:
            method: "bm25", "tfidf", "dense" or "hybrid".
            query: search text.
            exclude_runbooks, sections: filters, see _allowed().
        Returns:
            numpy array, one score per chunk; -inf = never return this chunk.
        Example:
            r.scores("hybrid", "vpn down").max()  ->  about 0.0328 (rank 1 in both methods: 2/61)
        """
        ok = self._allowed(exclude_runbooks, sections)
        if method != "hybrid":
            s = self.raw_scores(method, query)
            s = np.where(ok, s, -np.inf)
            if method != "dense":
                s = np.where(s > 0, s, -np.inf)       # a keyword score of 0 means "no match", not a weak match
            return s
        # Hybrid: RRF. For each method, walk its ranking and add 1 / (60 + rank) to each chunk.
        # Example: a chunk ranked 1st by bm25 and 3rd by dense gets 1/61 + 1/63 = 0.0323.
        fused = np.zeros(len(self.chunks))
        hit = np.zeros(len(self.chunks), dtype=bool)
        for m in self.hybrid_parts:
            s = self.scores(m, query, exclude_runbooks, sections)
            # Only chunks with a real (finite) score take part in the ranking.
            order = [i for i in np.argsort(-s) if np.isfinite(s[i])]
            for rank, i in enumerate(order, 1):
                fused[i] += 1.0 / (RRF_K + rank)
                hit[i] = True
        # Chunks that no method found stay at -inf.
        return np.where(hit & ok, fused, -np.inf)

    # ---- public search -------------------------------------------------------------------------
    def search(self, query, k=5, method="hybrid", exclude_runbooks=(), sections=None):
        """Return the top-k chunks for a query.

        Args:
            query: search text.
            k: how many chunks to return.
            method: "bm25", "tfidf", "dense" or "hybrid".
            exclude_runbooks, sections: filters, see _allowed().
        Returns:
            list of chunk dicts, each with an added "score", best first.
        Example:
            r.search("printer queue stuck", k=1)[0]["chunk_id"]  ->  "RB-PRT-01#steps"
        """
        s = self.scores(method, query, exclude_runbooks, sections)
        # argsort(-s) = indices from highest to lowest score; skip -inf (not allowed / no match).
        order = [i for i in np.argsort(-s) if np.isfinite(s[i])][:k]
        return [dict(score=float(s[i]), **self.chunks[i]) for i in order]

    def rank_runbooks(self, query, k=5, method="hybrid", exclude_runbooks=()):
        """Top runbooks: each runbook is ranked by its best chunk.

        Args:
            query: search text.
            k: how many runbooks to return.
            method: search method.
            exclude_runbooks: runbook ids to hide.
        Returns:
            list of (runbook_id, score), best first, no duplicates.
        Example:
            r.rank_runbooks("vpn down", k=2)  ->  [("RB-VPN-01", 0.033), ("RB-VPN-02", 0.031)]
        """
        s = self.scores(method, query, exclude_runbooks)
        seen, out = set(), []
        for i in np.argsort(-s):
            # Scores are sorted, so the first -inf means there is nothing more to find.
            if not np.isfinite(s[i]):
                break
            rid = self.chunks[i]["runbook_id"]
            # The first chunk seen for a runbook is its best one; later ones are skipped.
            if rid not in seen:
                seen.add(rid)
                out.append((rid, float(s[i])))
                if len(out) == k:
                    break
        return out

    def top_raw_score(self, method, query):
        """Best raw score of one method; used to see whether a ticket matches ANY runbook well.

        Args:
            method: "bm25", "tfidf" or "dense" (not "hybrid").
            query: search text.
        Returns:
            float, the highest score over all chunks.
        Example:
            r.top_raw_score("bm25", "order new office chair")  ->  a low value such as 1.2
        """
        return float(np.max(self.raw_scores(method, query)))


if __name__ == "__main__":
    # Small command-line search tool for trying queries by hand.
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--index", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "index"))
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--method", default="hybrid")
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    r = Retriever(a.index)
    print(f"methods available: {r.methods}\n")
    # Show score, chunk id, category and the last line of each hit (shortened to 110 chars).
    for h in r.search(a.query, k=a.k, method=a.method, exclude_runbooks=a.exclude):
        print(f"{h['score']:.4f}  {h['chunk_id']}  [{h['category']}]\n    {h['text'].splitlines()[-1][:110]}")
