"""
Verification Service v2
───────────────────────
Enhanced claim-level verification with:
  - Expanded document coverage (top-5 docs × top-5 claims)
  - Weighted contradiction scoring (best-matching doc gets highest weight)
  - Soft support scoring (continuous cosine, not binary threshold)
  - Improved consistency check with 4 samples
"""

from typing import List, Tuple

import numpy as np

from ..models import Claim, ConsistencyResponse, QueryRequest, VerificationRequest, VerificationResponse
from .ollama_client import classify_nli, embed, generate


def _cosine_sim(a: List[float], b: List[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-9
    return float(np.dot(va, vb) / denom)


def _support_ratio(claims: List[Claim], documents: List[str]) -> float:
    """
    Soft semantic support ratio: for each claim, compute max cosine
    similarity to any document. Return mean of per-claim max similarities
    mapped through a soft threshold (sigmoid at 0.50).
    Uses up to 10 documents and 10 claims for better coverage.
    """
    if not claims or not documents:
        return 0.0
    doc_embeddings = [embed(d) for d in documents[:10]]
    scores = []
    for claim in claims[:10]:
        claim_emb = embed(claim.text)
        max_sim = max(_cosine_sim(claim_emb, de) for de in doc_embeddings)
        # Soft sigmoid around threshold 0.50
        soft = 1.0 / (1.0 + np.exp(-12.0 * (max_sim - 0.50)))
        scores.append(float(soft))
    return float(np.mean(scores)) if scores else 0.0


def verify_claims(request: VerificationRequest) -> VerificationResponse:
    """
    Verify claims against documents using NLI with weighted doc relevance.
    Uses top-3 docs × top-5 claims for better coverage.
    """
    docs = [doc.text for doc in request.documents]
    support_ratio = _support_ratio(request.claims, docs)

    if not request.claims or not docs:
        return VerificationResponse(
            contradiction_score=0.5,
            support_ratio=round(support_ratio, 3),
        )

    # Weighted NLI: each claim against top-5 docs (up from 3), weight by doc relevance
    n_docs = min(len(request.documents), 5)
    doc_weights = []
    for d in request.documents[:n_docs]:
        w = getattr(d, "score", 0.5)
        doc_weights.append(max(w, 0.1))

    claim_contradictions: List[float] = []
    for claim in request.claims[:8]:  # up from 5
        weighted_scores = []
        for i, doc_text in enumerate(docs[:n_docs]):
            nli_score = classify_nli(doc_text, claim.text)
            w = doc_weights[i] if i < len(doc_weights) else 0.3
            weighted_scores.append(nli_score * w)
        total_w = sum(doc_weights[:len(weighted_scores)])
        if total_w > 0:
            claim_contradictions.append(sum(weighted_scores) / total_w)
        else:
            claim_contradictions.append(0.5)

    contradiction_score = float(np.mean(claim_contradictions))
    return VerificationResponse(
        contradiction_score=round(contradiction_score, 3),
        support_ratio=round(support_ratio, 3),
    )


def check_consistency(request: QueryRequest) -> ConsistencyResponse:
    """
    Generate 4 independent answers at high temperature, embed each, then compute
    pairwise cosine inconsistency with outlier robustness.
    """
    prompt = (
        "Answer the following question factually and concisely in 1-2 sentences.\n"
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

    # Use median instead of mean for robustness to single outlier
    median_sim = float(np.median(pairwise_sims))
    min_sim = float(np.min(pairwise_sims))

    # Blend: 70% median-based, 30% min-based (catches worst-case divergence)
    variance_score = 0.7 * (1.0 - median_sim) + 0.3 * (1.0 - min_sim)
    variance_score = float(np.clip(variance_score, 0.0, 1.0))
    return ConsistencyResponse(variance_score=round(variance_score, 3))
