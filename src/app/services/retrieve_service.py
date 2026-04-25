"""
Retrieval Service v3 — Enhanced Medical Retrieval
──────────────────────────────────────────────────
Multi-pass retrieval with:
  - 4 query expansions (up from 2) with medical synonym expansion
  - Medical abbreviation expansion (HTN→hypertension, DM→diabetes)
  - Increased document limits (top-20 initial, return top-15)
  - Cross-embedding re-ranking with blended scoring
"""

import logging
import re
from typing import List

import numpy as np

from ..config import CONFIG
from ..db import get_engine, search_documents, search_documents_text
from ..models import Document, QueryRequest, RetrieveResponse
from .ollama_client import embed, generate


# ── Medical abbreviation expansions ───────────────────────────────────────────
MEDICAL_ABBREVIATIONS = {
    "htn": "hypertension high blood pressure",
    "dm": "diabetes mellitus",
    "dm2": "type 2 diabetes mellitus",
    "dm1": "type 1 diabetes mellitus",
    "mi": "myocardial infarction heart attack",
    "cva": "cerebrovascular accident stroke",
    "copd": "chronic obstructive pulmonary disease",
    "chf": "congestive heart failure",
    "ckd": "chronic kidney disease",
    "aki": "acute kidney injury",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "uti": "urinary tract infection",
    "ards": "acute respiratory distress syndrome",
    "nsaid": "nonsteroidal anti-inflammatory drug ibuprofen naproxen",
    "ssri": "selective serotonin reuptake inhibitor sertraline fluoxetine",
    "maoi": "monoamine oxidase inhibitor",
    "ace": "angiotensin converting enzyme inhibitor",
    "arb": "angiotensin receptor blocker",
    "bp": "blood pressure",
    "hr": "heart rate",
    "rr": "respiratory rate",
    "spo2": "oxygen saturation",
    "bmi": "body mass index",
    "hba1c": "glycated hemoglobin blood sugar",
    "inr": "international normalized ratio warfarin",
    "gfr": "glomerular filtration rate kidney function",
    "ldl": "low density lipoprotein cholesterol",
    "hdl": "high density lipoprotein cholesterol",
    "cbc": "complete blood count",
    "bmp": "basic metabolic panel",
}


def _expand_medical_abbreviations(query: str) -> str:
    """Expand medical abbreviations in the query for better retrieval."""
    query_lower = query.lower()
    expansions = []
    for abbr, expansion in MEDICAL_ABBREVIATIONS.items():
        pattern = r"\b" + re.escape(abbr) + r"\b"
        if re.search(pattern, query_lower):
            expansions.append(expansion)
    if expansions:
        return query + " " + " ".join(expansions)
    return query


def _expand_query(query: str) -> List[str]:
    """Generate 4 alternative phrasings via LLM to broaden recall."""
    prompt = (
        "You are a medical search query optimizer. Rewrite the following "
        "medical/healthcare question in 4 different ways to improve search recall. "
        "Use clinical terminology, drug names, and medical synonyms.\n"
        "Return ONLY the four rewritten queries, one per line. No numbering or bullets.\n\n"
        f"Original question: {query}\n\nRewrites:"
    )
    try:
        raw = generate(prompt, temperature=0.4)
        lines = [l.strip().lstrip("0123456789.-) ") for l in raw.strip().splitlines() if len(l.strip()) > 10]
        return lines[:4]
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
    Multi-pass medical retrieval:
      1. Expand medical abbreviations in query
      2. Embed the expanded query → top-20 from pgvector
      3. Generate 4 query expansions → top-10 each
      4. Deduplicate by doc id, keep highest score
      5. Re-rank via cross-embed blending
      6. Return up to 15 documents above min_score threshold
    """
    try:
        engine = get_engine()
        min_score = request.min_score if request.min_score is not None else CONFIG.retrieval_min_score

        # Step 0: Expand medical abbreviations
        expanded_query = _expand_medical_abbreviations(request.query)

        doc_map = {}

        # Pass 1: expanded query (with medical abbreviations resolved)
        try:
            query_embedding = embed(expanded_query)
            rows = search_documents(engine, query_embedding, limit=20)
            for row in rows:
                if row.score >= min_score:
                    doc_map[row.id] = Document(id=row.id, text=row.text, score=row.score)
        except Exception:
            logging.exception("Vector retrieval failed; falling back to text search")
            rows = search_documents_text(engine, expanded_query, limit=15)
            for row in rows:
                doc_map[row.id] = Document(id=row.id, text=row.text, score=row.score)

        # Pass 2: 4 LLM-generated query expansions for broader recall (best-effort)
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

        # If we still have nothing, try a final text-search to avoid empty sources.
        if not doc_map:
            try:
                rows = search_documents_text(engine, request.query, limit=15)
                for row in rows:
                    doc_map[row.id] = Document(id=row.id, text=row.text, score=row.score)
            except Exception:
                logging.exception("Text fallback retrieval failed")

        # Deduplicate and sort
        documents = sorted(doc_map.values(), key=lambda d: d.score, reverse=True)[:15]

        # Pass 3: re-rank with cross-embedding
        documents = _rerank_by_nli(request.query, documents)

    except Exception:
        logging.exception("Retrieval failed")
        documents = []
    return RetrieveResponse(documents=documents)
