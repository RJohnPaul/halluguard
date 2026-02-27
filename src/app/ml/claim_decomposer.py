"""
Claim Decomposition Engine v2
──────────────────────────────
Breaks a response into atomic, independently verifiable claims.
Uses a structured LLM prompt with chain-of-thought extraction,
plus a robust rule-based fallback with entity-aware sentence splitting.
"""

import json
import re
from typing import List

from ..services.ollama_client import generate


def decompose_claims(text: str) -> List[dict]:
    """
    Extract atomic factual claims from a passage.
    Returns list of {text, claim_type, verifiable}.
    """
    if not text or len(text.strip()) < 10:
        return []

    prompt = (
        "You are a precise claim decomposition engine used in a hallucination detection system.\n\n"
        "TASK: Break the following text into individual ATOMIC factual claims.\n"
        "Rules:\n"
        "1. Each claim must be ONE independently verifiable statement.\n"
        "2. Split compound sentences (with 'and', 'while', commas) into separate claims.\n"
        "3. Convert relative references ('he', 'it', 'they') into explicit nouns.\n"
        "4. Preserve all numbers, dates, names, and specific details exactly.\n"
        "5. Exclude opinions, greetings, filler, and meta-commentary.\n"
        "6. Classify each claim by type: factual | numerical | temporal | causal | comparative | opinion\n"
        "7. Mark whether each claim is objectively verifiable (true/false).\n\n"
        "Return ONLY a valid JSON array. No other text. Each element:\n"
        '  {"text": "<atomic claim>", "claim_type": "<type>", "verifiable": true|false}\n\n'
        f"Text:\n{text[:2500]}\n\nJSON:"
    )

    raw = generate(prompt, temperature=0.0)
    claims = _parse_claims(raw)

    # Rule-based fallback
    if not claims:
        claims = _rule_based_decompose(text)

    # Deduplicate near-identical claims
    claims = _deduplicate(claims)

    return claims[:12]  # Cap at 12 claims for latency


def _parse_claims(raw: str) -> List[dict]:
    """Parse JSON array from LLM output with robust fallback chain."""
    # Strip markdown artifacts
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    # Direct parse
    try:
        result = json.loads(cleaned)
        if isinstance(result, list):
            return [_validate_claim(c) for c in result if isinstance(c, dict) and c.get("text")]
    except (json.JSONDecodeError, TypeError):
        pass

    # Find array in text
    match = re.search(r"\[\s*\{.*?\}\s*(?:,\s*\{.*?\}\s*)*\]", raw, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group(0))
            if isinstance(result, list):
                return [_validate_claim(c) for c in result if isinstance(c, dict) and c.get("text")]
        except (json.JSONDecodeError, TypeError):
            pass

    # Line-by-line object extraction
    objects = re.findall(r"\{[^{}]+\}", raw)
    claims = []
    for obj_str in objects:
        try:
            obj = json.loads(obj_str)
            if obj.get("text"):
                claims.append(_validate_claim(obj))
        except (json.JSONDecodeError, TypeError):
            pass
    return claims


def _validate_claim(c: dict) -> dict:
    text = str(c.get("text", "")).strip()
    claim_type = c.get("claim_type", "factual")
    valid_types = {"factual", "numerical", "temporal", "causal", "comparative", "opinion"}
    if claim_type not in valid_types:
        claim_type = "factual"
    return {
        "text": text,
        "claim_type": claim_type,
        "verifiable": bool(c.get("verifiable", claim_type != "opinion")),
    }


def _rule_based_decompose(text: str) -> List[dict]:
    """Robust sentence-level decomposition with entity-aware splitting."""
    # Split on sentence boundaries, semicolons, and bullet points
    parts = re.split(r"(?<=[.!?;])\s+|(?:^|\n)\s*[-•]\s*", text.strip())
    claims = []
    for part in parts:
        part = part.strip()
        if len(part) < 12:
            continue
        # Split compound sentences on coordinating conjunctions
        sub_claims = _split_compound(part)
        for sc in sub_claims:
            sc = sc.strip().rstrip(".")
            if len(sc) < 12:
                continue
            claim_type = _guess_type(sc)
            verifiable = claim_type != "opinion"
            claims.append({"text": sc, "claim_type": claim_type, "verifiable": verifiable})
    return claims


def _split_compound(sentence: str) -> List[str]:
    """Split compound sentences at natural conjunction boundaries."""
    # Only split if the sentence has significant clauses on both sides
    parts = re.split(r",\s+(?:and|but|while|whereas|although)\s+", sentence)
    if len(parts) <= 1:
        parts = re.split(r"\s+(?:and|but)\s+(?=[A-Z])", sentence)
    # Only return splits if both parts are substantial
    if all(len(p.strip()) >= 15 for p in parts):
        return parts
    return [sentence]


def _deduplicate(claims: List[dict]) -> List[dict]:
    """Remove near-duplicate claims based on normalized text."""
    seen = set()
    unique = []
    for c in claims:
        norm = re.sub(r"\s+", " ", c["text"].lower().strip())
        if norm not in seen and len(norm) > 5:
            seen.add(norm)
            unique.append(c)
    return unique


_NUM_PATTERN = re.compile(
    r"\d+\.?\d*\s*(%|percent|million|billion|trillion|km|kg|lb|m/s|mph|"
    r"year|century|USD|EUR|INR|dollars|rupees|pounds)", re.I
)
_TEMPORAL_PATTERN = re.compile(
    r"\b(in\s+\d{4}|\d{4}s?|century|decade|year|month|"
    r"january|february|march|april|may|june|july|august|september|"
    r"october|november|december|founded|established|since)\b", re.I
)
_CAUSAL_PATTERN = re.compile(
    r"\b(because|therefore|leads to|causes|results in|due to|hence|"
    r"consequently|as a result|contributes to|stems from)\b", re.I
)
_COMPARATIVE_PATTERN = re.compile(
    r"\b(more than|less than|greater|smaller|larger|highest|lowest|"
    r"fastest|slowest|compared to|versus|vs\.?|than)\b", re.I
)
_OPINION_PATTERN = re.compile(
    r"\b(I think|I believe|in my opinion|arguably|probably|perhaps|might be|"
    r"could be|seems like|it appears|potentially|debatable)\b", re.I
)


def _guess_type(sent: str) -> str:
    if _NUM_PATTERN.search(sent):
        return "numerical"
    if _TEMPORAL_PATTERN.search(sent):
        return "temporal"
    if _CAUSAL_PATTERN.search(sent):
        return "causal"
    if _COMPARATIVE_PATTERN.search(sent):
        return "comparative"
    if _OPINION_PATTERN.search(sent):
        return "opinion"
    return "factual"
