from typing import Any, Dict, List

import json
import re
import httpx

from ..config import CONFIG


def embed(text_value: str) -> List[float]:
    payload = {"model": CONFIG.ollama_embed_model, "prompt": text_value}
    response = httpx.post(f"{CONFIG.ollama_base_url}/api/embeddings", json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    embedding = data.get("embedding")
    if not embedding:
        payload = {"model": CONFIG.ollama_embed_model, "input": text_value}
        response = httpx.post(f"{CONFIG.ollama_base_url}/api/embeddings", json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        embedding = data.get("embedding")
    if embedding is None and "embeddings" in data:
        embeddings = data.get("embeddings")
        embedding = embeddings[0] if isinstance(embeddings, list) and embeddings else None
    if not embedding or not isinstance(embedding, list):
        raise RuntimeError(
            "Ollama embeddings returned no vector. Verify the embed model is pulled "
            f"and reachable at {CONFIG.ollama_base_url}."
        )
    return embedding


def generate(prompt: str, temperature: float = 0.2) -> str:
    payload: Dict[str, Any] = {
        "model": CONFIG.ollama_gen_model,
        "prompt": prompt,
        "temperature": temperature,
        "stream": False,
    }
    response = httpx.post(f"{CONFIG.ollama_base_url}/api/generate", json=payload, timeout=60)
    response.raise_for_status()
    return response.json()["response"]


def classify_nli(premise: str, hypothesis: str) -> float:
    """
    Returns a contradiction score in [0, 1].
    0 = fully entailed (premise supports hypothesis, no hallucination).
    1 = full contradiction (premise contradicts hypothesis, likely hallucination).
    Falls back to 0.65 on parse failure (lean toward uncertain/risky).
    """
    instruction = (
        "You are a strict Natural Language Inference classifier.\n"
        "Given the Premise and Hypothesis below, decide their logical relationship.\n"
        "- If the Hypothesis is directly supported by the Premise, contradiction = 0.0\n"
        "- If the Hypothesis contradicts the Premise, contradiction = 1.0\n"
        "- If it is neutral / unrelated, contradiction = 0.5\n"
        "Output ONLY valid JSON with one key: {\"contradiction\": <float>}"
    )
    prompt = (
        f"{instruction}\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        f"JSON:"
    )
    payload_req: Dict[str, Any] = {
        "model": CONFIG.ollama_nli_model,
        "prompt": prompt,
        "temperature": 0.0,
        "stream": False,
    }
    response = httpx.post(f"{CONFIG.ollama_base_url}/api/generate", json=payload_req, timeout=60)
    response.raise_for_status()
    raw = response.json()["response"].strip()

    # Primary: full JSON parse
    try:
        parsed = json.loads(raw)
        return float(parsed.get("contradiction", 0.65))
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # Fallback: extract first float from {"contradiction": X}
    match = re.search(r'"contradiction"\s*:\s*([0-9]*\.?[0-9]+)', raw)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    # Last resort: any standalone float in the response
    match = re.search(r'\b(0\.[0-9]+|1\.0|0|1)\b', raw)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    # Unknown — lean toward risky default
    return 0.65
