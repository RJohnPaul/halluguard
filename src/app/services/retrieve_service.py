import logging
import re
from typing import List

import numpy as np

from ..config import CONFIG
from ..db import get_engine, search_documents
from ..models import Document, QueryRequest, RetrieveResponse
from .ollama_client import embed, generate


def _expand_query(query: str) -> List[str]:
    """Generate 2 alternative phrasings via LLM to broaden recall."""
    prompt = (
        "Rewrite the following question in 2 different ways to improve search recall.\n"
        "Return ONLY the two rewritten queries, one per line. No numbering or bullets.\n\n"
        f"Question: {query}\n\nRewrites:"
    )
    try:
        raw = generate(prompt, temperature=0.4)
        lines = [l.strip().lstrip("0123456789.-) ") for l in raw.strip().splitlines() if len(l.strip()) > 10]
        return lines[:2]
    except Exception:
        return []


def _rerank_by_nli(query: str, documents: List[Document]) -> List[Document]:
    """Re-score documents by semantic similarity to the query embedding."""
    if not documents:
        return documents
    try:
        q_emb = np.array(embed(query), dtype=np.float32)
        scored = []
        for doc in documents:
            d_emb = np.array(embed(doc.text[:512]), dtype=np.float32)
            cos = float(np.dot(q_emb, d_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(d_emb) + 1e-9))
            # Blend original vector-search score with cross-embed score
            blended = 0.6 * doc.score + 0.4 * cos
            scored.append(Document(id=doc.id, text=doc.text, score=round(blended, 4)))
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored
    except Exception:
        logging.exception("Rerank failed, returning original order")
        return documents


def retrieve_documents(request: QueryRequest) -> RetrieveResponse:
    """
    Multi-pass retrieval:
      1. Embed the original query → top-15 from pgvector
      2. Generate 2 query expansions → top-10 each
      3. Deduplicate by doc id, keep highest score
      4. Re-rank via cross-embed blending
      5. Return up to 12 documents above min_score threshold
    """
    try:
        engine = get_engine()
        min_score = request.min_score if request.min_score is not None else CONFIG.retrieval_min_score

        # Pass 1: original query
        query_embedding = embed(request.query)
        rows = search_documents(engine, query_embedding, limit=15)
        doc_map = {}
        for row in rows:
            if row.score >= min_score:
                doc_map[row.id] = Document(id=row.id, text=row.text, score=row.score)

        # Pass 2: expanded queries for broader recall
        expansions = _expand_query(request.query)
        for alt_query in expansions:
            try:
                alt_emb = embed(alt_query)
                alt_rows = search_documents(engine, alt_emb, limit=10)
                for row in alt_rows:
                    if row.score >= min_score:
                        if row.id not in doc_map or row.score > doc_map[row.id].score:
                            doc_map[row.id] = Document(id=row.id, text=row.text, score=row.score)
            except Exception:
                logging.exception("Expansion retrieval failed for: %s", alt_query)

        # Deduplicate and sort
        documents = sorted(doc_map.values(), key=lambda d: d.score, reverse=True)[:12]

        # Pass 3: re-rank with cross-embedding
        documents = _rerank_by_nli(request.query, documents)

    except Exception:
        logging.exception("Retrieval failed")
        documents = []
    return RetrieveResponse(documents=documents)
