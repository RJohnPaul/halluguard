import json
import re
from typing import List

from ..models import Claim, Document, GenerationResponse, QueryRequest
from .ollama_client import generate


def _format_sources(documents: List[Document]) -> str:
    if not documents:
        return ""
    lines = [f"[{idx + 1}] {doc.text}" for idx, doc in enumerate(documents)]
    return "\n".join(lines)


def _parse_response(raw: str) -> GenerationResponse:
    # Primary: full JSON parse
    try:
        payload = json.loads(raw)
        claims_raw = payload.get("claims", [])
        claims = []
        for c in claims_raw:
            try:
                claims.append(Claim(**c))
            except Exception:
                pass
        return GenerationResponse(answer=payload.get("answer", "").strip(), claims=claims)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # Fallback: extract JSON block from markdown code fences or partial response
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence_match:
        try:
            payload = json.loads(fence_match.group(1))
            claims_raw = payload.get("claims", [])
            claims = [Claim(**c) for c in claims_raw if isinstance(c, dict)]
            return GenerationResponse(answer=payload.get("answer", "").strip(), claims=claims)
        except Exception:
            pass

    # Last resort: return raw text with a low-confidence claim
    answer = raw.strip()
    claims = [Claim(text=answer[:200], type="uncertain", confidence=0.1)] if answer else []
    return GenerationResponse(answer=answer, claims=claims)


def _fallback_knowledge_generation(request: QueryRequest) -> GenerationResponse:
    """
    When retrieval cannot provide sufficient grounding, attempt a best-effort
    answer using the model's parametric knowledge, explicitly flagged as unverified.
    This is preferable to silently returning 'Insufficient verified data' because
    it gives the risk scoring pipeline real claims to evaluate.
    """
    prompt = (
        "Answer the following question as accurately as possible using your training knowledge. "
        "Be concise and factual. If you are uncertain, state it explicitly in the answer.\n\n"
        "IMPORTANT: Return ONLY valid JSON (no markdown, no extra text) with keys:\n"
        "  \"answer\": <your factual answer>\n"
        "  \"claims\": <list of {\"text\": <one factual claim>, \"type\": \"uncertain\", "
        "\"confidence\": <float 0–0.6 max since this is from model knowledge only, not verified sources>}>\n\n"
        f"Question: {request.query}\n\n"
        "JSON:"
    )
    raw = generate(prompt, temperature=0.1)
    result = _parse_response(raw)
    # Prefix the answer to make it clear this is from model knowledge, not sources
    if result.answer and "Insufficient" not in result.answer:
        result = GenerationResponse(
            answer=f"[From model knowledge — NOT verified by retrieved sources]\n{result.answer}",
            claims=result.claims,
        )
    return result


def generate_answer(request: QueryRequest, documents: List[Document]) -> GenerationResponse:
    # ── No documents: skip to knowledge fallback immediately ──────────────────
    if not documents:
        return _fallback_knowledge_generation(request)

    sources = _format_sources(documents)
    prompt = (
        "You are a precise fact-checking assistant. Use ONLY the numbered sources below "
        "to answer the question. Do NOT use any prior knowledge beyond what is stated in "
        "the sources.\n\n"
        "Return ONLY a valid JSON object (no markdown, no extra text) with:\n"
        "  \"answer\": <your answer based solely on the sources, or \"Insufficient verified data.\" "
        "if the sources do not contain the answer>\n"
        "  \"claims\": <list of {\"text\": <one factual claim from your answer>, "
        "\"type\": <\"factual\" | \"inferential\" | \"uncertain\">, "
        "\"confidence\": <float 0–1: 1.0 = directly stated in a source, "
        "0.5 = implied, 0.0 = not in sources>}>\n\n"
        f"Question: {request.query}\n\n"
        f"Sources:\n{sources}\n\n"
        "JSON:"
    )
    raw = generate(prompt, temperature=0.1)
    result = _parse_response(raw)

    # ── If sources were present but LLM still returned "Insufficient" ─────────
    # Trigger knowledge fallback so the pipeline has real claims to score.
    if not result.claims or "Insufficient verified data" in result.answer:
        fallback = _fallback_knowledge_generation(request)
        # Keep the factual answer from fallback but flag retrieval gap
        return fallback

    return result
