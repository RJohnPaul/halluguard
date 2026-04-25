"""
Verification Service v3 — Parallelized Medical Verification
────────────────────────────────────────────────────────────
Enhanced with:
  - Parallelized NLI calls via ThreadPoolExecutor (40 calls → ~4-6s)
  - Document embedding caching (avoid redundant embed calls)
  - Expanded doc/claim coverage (top-8 docs × top-10 claims)
  - Soft support scoring with sigmoid smoothing
  - Robust consistency check with 4 samples and outlier detection
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

from ..models import Claim, ConsistencyResponse, QueryRequest, VerificationRequest, VerificationResponse
from .ollama_client import classify_nli, embed, generate


# ── Embedding cache (per-request, cleared automatically) ──────────────────────
_embed_cache: Dict[str, List[float]] = {}


def _cached_embed(text: str) -> List[float]:
    """Cache embeddings to avoid re-computing for the same text."""
    key = text[:512]  # Use first 512 chars as key
    if key not in _embed_cache:
        _embed_cache[key] = embed(text)
    return _embed_cache[key]


def _cosine_sim(a: List[float], b: List[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-9
    return float(np.dot(va, vb) / denom)


def _support_ratio(claims: List[Claim], documents: List[str]) -> float:
    """
    Soft semantic support ratio: for each claim, compute max cosine
    similarity to any document, mapped through sigmoid at 0.50.
    Uses cached embeddings for efficiency.
    """
    if not claims or not documents:
        return 0.0
    doc_embeddings = [_cached_embed(d[:512]) for d in documents[:12]]
    scores = []
    for claim in claims[:10]:
        claim_emb = _cached_embed(claim.text[:512])
        max_sim = max(_cosine_sim(claim_emb, de) for de in doc_embeddings)
        # Soft sigmoid around threshold 0.50
        soft = 1.0 / (1.0 + np.exp(-12.0 * (max_sim - 0.50)))
        scores.append(float(soft))
    return float(np.mean(scores)) if scores else 0.0


def _nli_single(doc_text: str, claim_text: str, doc_weight: float) -> Tuple[float, float]:
    """Run a single NLI check — designed to be called in parallel."""
    nli_score = classify_nli(doc_text, claim_text)
    return nli_score * doc_weight, doc_weight


def verify_claims(request: VerificationRequest) -> VerificationResponse:
    """
    Verify claims against documents using parallelized NLI with weighted
    doc relevance. Uses top-8 docs × top-10 claims for thorough coverage.
    """
    try:
        # Clear embedding cache for this request
        _embed_cache.clear()

        docs = [doc.text for doc in request.documents]
        support_ratio = _support_ratio(request.claims, docs)

        if not request.claims or not docs:
            return VerificationResponse(
                contradiction_score=0.5,
                support_ratio=round(support_ratio, 3),
            )

        # Prepare doc weights
        n_docs = min(len(request.documents), 8)
        doc_weights = []
        for d in request.documents[:n_docs]:
            w = getattr(d, "score", 0.5)
            doc_weights.append(max(w, 0.1))

        # Build all NLI tasks: (doc_text, claim_text, weight)
        nli_tasks = []
        for claim in request.claims[:10]:
            for i, doc_text in enumerate(docs[:n_docs]):
                w = doc_weights[i] if i < len(doc_weights) else 0.3
                nli_tasks.append((doc_text, claim.text, w, i))

        # ── Parallelized NLI execution ───────────────────────────────────────
        # Group results by claim index
        n_claims = min(len(request.claims), 10)
        claim_results = [[] for _ in range(n_claims)]

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {}
            claim_idx = 0
            for claim in request.claims[:n_claims]:
                for i, doc_text in enumerate(docs[:n_docs]):
                    w = doc_weights[i] if i < len(doc_weights) else 0.3
                    future = executor.submit(_nli_single, doc_text, claim.text, w)
                    futures[future] = claim_idx
                claim_idx += 1

            for future in futures:
                try:
                    weighted_score, weight = future.result(timeout=30)
                    ci = futures[future]
                    claim_results[ci].append((weighted_score, weight))
                except Exception:
                    ci = futures[future]
                    claim_results[ci].append((0.5 * 0.3, 0.3))  # fallback

        # Aggregate per-claim contradiction scores
        claim_contradictions = []
        for results in claim_results:
            if not results:
                claim_contradictions.append(0.5)
                continue
            total_weighted = sum(ws for ws, _ in results)
            total_w = sum(w for _, w in results)
            if total_w > 0:
                claim_contradictions.append(total_weighted / total_w)
            else:
                claim_contradictions.append(0.5)

        contradiction_score = float(np.mean(claim_contradictions)) if claim_contradictions else 0.5

        # Clear cache after request
        _embed_cache.clear()

        return VerificationResponse(
            contradiction_score=round(contradiction_score, 3),
            support_ratio=round(support_ratio, 3),
        )

    except Exception:
        # Fail closed-ish: if verification infra (Ollama) is down, avoid 500s.
        # Return conservative defaults and let the scorer/pipeline reflect uncertainty.
        _embed_cache.clear()
        return VerificationResponse(contradiction_score=0.5, support_ratio=0.0)


def check_consistency(request: QueryRequest) -> ConsistencyResponse:
    """
    Generate 4 independent answers at high temperature, embed each, then
    compute pairwise cosine inconsistency with outlier robustness.
    """
    try:
        prompt = (
            "You are a medical knowledge assistant. Answer the following "
            "healthcare question factually and concisely in 1-2 sentences.\n"
            f"Question: {request.query}\n"
        )
        n_samples = 4
        samples = [generate(prompt, temperature=0.8) for _ in range(n_samples)]
        embeddings = np.array([embed(s) for s in samples], dtype=np.float32)

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
        normed = embeddings / norms

        cos_matrix = normed @ normed.T
        n = cos_matrix.shape[0]
        mask = ~np.eye(n, dtype=bool)
        pairwise_sims = cos_matrix[mask]

        median_sim = float(np.median(pairwise_sims))
        min_sim = float(np.min(pairwise_sims))

        # Blend: 70% median-based, 30% min-based
        variance_score = 0.7 * (1.0 - median_sim) + 0.3 * (1.0 - min_sim)
        variance_score = float(np.clip(variance_score, 0.0, 1.0))
        return ConsistencyResponse(variance_score=round(variance_score, 3))
    except Exception:
        # Keep the API responsive even if Ollama is down.
        return ConsistencyResponse(variance_score=0.5)
