"""Cross-lingual RAG pipeline for potato disease QA (English / Urdu / Roman Urdu).

Systems
  R1  BM25 on the raw query
  R2  BGE-M3 dense retrieval on the raw query (multilingual, no translation)
  R3  LLM translation to English -> hybrid (BM25 + BGE-M3, weighted RRF) -> cross-encoder rerank
  R4  Roman Urdu normalisation + glossary-aided translation -> same as R3
Settings follow AgriSkill-Agent (Qin et al., Agronomy 2026): 650-char chunks, 80 overlap,
RRF weights 0.6 dense / 0.4 lexical, k=60, rerank top 30, max 2 chunks per document, top 5.
"""
import re, math, random
import numpy as np
from rank_bm25 import BM25Okapi

# ---------- chunking ----------
def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

def chunk_text(text, max_chars=650, overlap=80, min_chars=50):
    chunks, cur = [], ""
    for s in split_sentences(text):
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip()
        else:
            if cur: chunks.append(cur)
            tail = cur[-overlap:] if cur else ""
            cur = (tail + " " + s).strip()
            while len(cur) > max_chars:            # very long sentence
                chunks.append(cur[:max_chars]); cur = cur[max_chars - overlap:]
    if cur: chunks.append(cur)
    return [c for c in chunks if len(c) >= min_chars]

def build_chunks(docs):
    """docs: list of dicts with doc_id, title, text, condition, source."""
    out = []
    for d in docs:
        for j, c in enumerate(chunk_text(f"{d['title']}. {d['text']}")):
            out.append({"chunk_id": f"{d['doc_id']}#{j}", "doc_id": d["doc_id"], "text": c,
                        "condition": d.get("condition", ""), "source": d.get("source", "")})
    return out

# ---------- retrievers ----------
_tok = lambda s: re.findall(r"\w+", s.lower(), flags=re.UNICODE)

class BM25:
    def __init__(self, chunks):
        self.chunks = chunks; self.bm = BM25Okapi([_tok(c["text"]) for c in chunks])
    def search(self, q, k=30):
        sc = self.bm.get_scores(_tok(q)); idx = np.argsort(-sc)[:k]
        return [(int(i), float(sc[i])) for i in idx if sc[i] > 0]

class Dense:
    """encoder: object with .encode(list[str]) -> np.ndarray (L2-normalised)."""
    def __init__(self, chunks, encoder, batch_size=32):
        self.enc = encoder
        self.E = np.asarray(encoder.encode([c["text"] for c in chunks], batch_size=batch_size,
                                           normalize_embeddings=True, show_progress_bar=True))
    def search(self, q, k=30):
        v = np.asarray(self.enc.encode([q], normalize_embeddings=True))[0]
        sc = self.E @ v; idx = np.argsort(-sc)[:k]
        return [(int(i), float(sc[i])) for i in idx]

def rrf(dense_hits, lex_hits, wd=0.6, wl=0.4, k=60):
    s = {}
    for r, (i, _) in enumerate(dense_hits, 1): s[i] = s.get(i, 0) + wd / (k + r)
    for r, (i, _) in enumerate(lex_hits, 1):   s[i] = s.get(i, 0) + wl / (k + r)
    return sorted(s.items(), key=lambda x: -x[1])

def diversify(ids, chunks, per_doc=2, k=5):
    seen, out = {}, []
    for i in ids:
        d = chunks[i]["doc_id"]
        if seen.get(d, 0) < per_doc:
            out.append(i); seen[d] = seen.get(d, 0) + 1
        if len(out) == k: break
    return out

class HybridRerank:
    def __init__(self, chunks, bm25, dense, reranker=None, pool=30):
        self.c, self.bm, self.de, self.rr, self.pool = chunks, bm25, dense, reranker, pool
    def search(self, q, k=5):
        fused = rrf(self.de.search(q, 20), self.bm.search(q, 20))
        cand = [i for i, _ in fused[: self.pool]]
        if self.rr is not None and cand:
            sc = self.rr.predict([(q, self.c[i]["text"]) for i in cand])
            cand = [cand[j] for j in np.argsort(-np.asarray(sc))]
        return diversify(cand, self.c, 2, k)

# ---------- metrics ----------
def dcg(rels): return sum(r / math.log2(i + 2) for i, r in enumerate(rels))

def eval_run(ranked_ids, rel, k=5):
    """rel: dict chunk_index -> graded relevance (0/1/2). Returns recall, ndcg, mrr, hit."""
    top = ranked_ids[:k]; got = [rel.get(i, 0) for i in top]
    n_rel = sum(1 for v in rel.values() if v > 0)
    recall = sum(1 for g in got if g > 0) / n_rel if n_rel else 0.0
    ideal = dcg(sorted(rel.values(), reverse=True)[:k])
    ndcg = dcg(got) / ideal if ideal > 0 else 0.0
    mrr = next((1 / (j + 1) for j, g in enumerate(got) if g > 0), 0.0)
    prec = sum(1 for g in got if g > 0) / k
    return {"recall@5": recall, "precision@5": prec, "ndcg@5": ndcg, "mrr@5": mrr, "hit@5": float(any(g > 0 for g in got))}

def bootstrap_ci(x, n=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def paired_perm_test(a, b, n=10000, seed=0):
    """Two-sided sign-flip permutation test on paired per-query differences."""
    d = np.asarray(a, float) - np.asarray(b, float); rng = np.random.default_rng(seed)
    obs = abs(d.mean()); flips = rng.choice([-1, 1], (n, len(d)))
    return float(((np.abs((flips * d).mean(1)) >= obs).sum() + 1) / (n + 1))

def silver_relevance(question_condition, chunks):
    """Silver labels: a chunk is relevant (1) if its source document is about the question's condition."""
    return {i: 1 for i, c in enumerate(chunks) if question_condition in c["condition"].split(";")}

# ---------- language checks ----------
URDU_RE = re.compile(r"[\u0600-\u06FF]")
ROMAN_MARKERS = {"hai","hain","ka","ki","ke","ko","mein","se","aur","kya","nahi","karein","kar","ye","yeh","jo","par"}
def detect_lang(text):
    letters = [ch for ch in text if ch.isalpha()]
    if not letters: return "unknown"
    if sum(bool(URDU_RE.match(ch)) for ch in letters) / len(letters) > 0.5: return "urdu"
    toks = set(_tok(text))
    return "roman_urdu" if len(toks & ROMAN_MARKERS) >= 2 else "english"
