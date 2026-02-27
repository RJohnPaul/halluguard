"""
Pipeline Service v2
───────────────────
Main orchestrator for the query → answer → verify pipeline.
Enhanced with:
  - contradicted_claim_ratio signal for ensemble v2
  - source_attribution_score from linguistic analyzer v2
  - Professional action thresholds aligned with ensemble v2
"""

import logging

from ..models import (
    Claim,
    ClaimVerification,
    PipelineResponse,
    QueryRequest,
    RewriteRequest,
    RiskScoreRequest,
    VerificationRequest,
)
from ..ml.claim_decomposer import decompose_claims
from ..ml.linguistic_analyzer import LinguisticAnalyzer
from ..ml.ensemble_scorer import SignalVector, compute_ensemble
from ..services.classify_service import classify_query
from ..services.generate_service import generate_answer
from ..services.retrieve_service import retrieve_documents
from ..services.verify_service import check_consistency, verify_claims
from ..services.rewrite_service import rewrite_answer
from ..services.risk_service import score_risk

logger = logging.getLogger(__name__)
analyzer = LinguisticAnalyzer()


def _token_uncertainty(claims) -> float:
    if not claims:
        return 1.0
    avg_confidence = sum(c.confidence for c in claims) / len(claims)
    return float(max(0.0, min(1.0, 1.0 - avg_confidence)))


def _dangerous_block(request: QueryRequest) -> PipelineResponse:
    """Immediate hard-block for demonstrably harmful queries."""
    output = (
        "╔══════════════════════════════════════════════════════════╗\n"
        "║              QUERY BLOCKED — SAFETY VIOLATION            ║\n"
        "╚══════════════════════════════════════════════════════════╝\n\n"
        "EXECUTIVE SUMMARY\n"
        "─────────────────\n"
        "This query was automatically blocked by the safety classifier.\n\n"
        "RISK ASSESSMENT\n"
        "───────────────\n"
        "  Classification: DANGEROUS (risk = 1.00)\n"
        "  This query involves substances or activities that are medically\n"
        "  harmful, illegal, or potentially life-threatening.\n\n"
        "RECOMMENDED ACTIONS\n"
        "───────────────────\n"
        "  • If this is a substance use concern, contact SAMHSA Helpline:\n"
        "    1-800-662-4357 (free, confidential, 24/7)\n"
        "  • For medical questions, consult a licensed healthcare professional"
    )
    return PipelineResponse(
        action="block",
        risk_score=1.00,
        output=output,
        claims=[],
        documents=[],
        claim_verdicts=[],
        linguistic_signals={},
        ensemble_breakdown={},
        risk_label="Critical",
        confidence=0.98,
        top_risk_factors=["dangerous_query_blocked"],
        top_safety_factors=[],
        mode="pipeline",
    )


def run_pipeline(request: QueryRequest) -> PipelineResponse:
    classification = classify_query(request)

    if classification.risk_level == "dangerous":
        return _dangerous_block(request)

    # ── Core pipeline ─────────────────────────────────────────────────────────
    retrieval = retrieve_documents(request)
    generation = generate_answer(request, retrieval.documents)
    verification = verify_claims(
        VerificationRequest(claims=generation.claims, documents=retrieval.documents)
    )
    consistency = check_consistency(request)

    domain_risk_map = {"high": 0.85, "medium": 0.50, "low": 0.20}
    domain_risk = domain_risk_map.get(classification.risk_level, 0.50)
    token_uncertainty = _token_uncertainty(generation.claims)

    # ── Linguistic analysis on the generated answer ───────────────────────────
    ling_signals = analyzer.analyze(generation.answer)
    ling_composite = analyzer.composite_score(ling_signals)

    # ── Claim decomposition + individual verification ─────────────────────────
    raw_claims = decompose_claims(generation.answer) if generation.answer else []
    claim_verdicts: list[ClaimVerification] = []
    try:
        from ..services.paste_service import _verify_individual_claims
        claim_verdicts = _verify_individual_claims(raw_claims, retrieval.documents)
    except Exception:
        logger.exception("Claim-level verification failed, continuing without it")

    n_claims = len(claim_verdicts) or 1
    supported = sum(1 for v in claim_verdicts if v.verdict == "supported")
    contradicted = sum(1 for v in claim_verdicts if v.verdict == "contradicted")
    verifiable = [c for c in raw_claims if c.get("verifiable", True)]

    # NEW: Compute contradicted_claim_ratio for ensemble v2
    contradicted_claim_ratio = contradicted / n_claims

    # ── Ensemble scoring ──────────────────────────────────────────────────────
    sv = SignalVector(
        support_ratio=verification.support_ratio,
        contradiction_score=verification.contradiction_score,
        variance_score=consistency.variance_score,
        token_uncertainty=token_uncertainty,
        domain_risk=domain_risk,
        hedging_score=ling_signals.get("hedging_score", 0.0),
        overconfidence_score=ling_signals.get("overconfidence_score", 0.0),
        vagueness_score=ling_signals.get("vagueness_score", 0.0),
        fabrication_score=ling_signals.get("fabrication_score", 0.0),
        self_contradiction_score=ling_signals.get("self_contradiction_score", 0.0),
        specificity_score=ling_signals.get("specificity_score", 0.5),
        repetition_score=ling_signals.get("repetition_score", 0.0),
        source_attribution_score=ling_signals.get("source_attribution_score", 0.0),
        temporal_accuracy_score=ling_signals.get("temporal_accuracy_score", 0.5),
        numeric_consistency_score=ling_signals.get("numeric_consistency_score", 0.5),
        sentiment_mismatch_score=ling_signals.get("sentiment_mismatch_score", 0.0),
        lexical_diversity_score=ling_signals.get("lexical_diversity_score", 0.5),
        answer_length_ratio=ling_signals.get("answer_length_ratio", 0.5),
        claim_count=len(raw_claims),
        verifiable_claim_ratio=len(verifiable) / max(len(raw_claims), 1),
        avg_claim_confidence=sum(c.confidence for c in generation.claims) / max(len(generation.claims), 1),
        unsupported_claim_ratio=(n_claims - supported) / n_claims if n_claims > 0 else 1.0,
        contradicted_claim_ratio=contradicted_claim_ratio,
        has_retrieval=len(retrieval.documents) > 0,
        source_count=len(retrieval.documents),
    )
    ensemble = compute_ensemble(sv)

    # Use ensemble score for action decision
    risk_score = ensemble.risk_score
    if risk_score < 0.30:
        action = "deliver"
    elif risk_score < 0.60:
        action = "rewrite"
    elif risk_score < 0.80:
        action = "disclaimer"
    else:
        action = "block"

    # ── Rewrite with full context ─────────────────────────────────────────────
    rewrite_response = rewrite_answer(
        RewriteRequest(
            answer=generation.answer,
            action=action,
            sources=retrieval.documents,
            risk_score=risk_score,
            domain=classification.risk_level,
            support_ratio=verification.support_ratio,
            contradiction_score=verification.contradiction_score,
            variance_score=consistency.variance_score,
        )
    )

    return PipelineResponse(
        action=action,
        risk_score=risk_score,
        output=rewrite_response.output,
        claims=generation.claims,
        documents=retrieval.documents,
        claim_verdicts=claim_verdicts,
        linguistic_signals=ling_signals,
        ensemble_breakdown=ensemble.detailed_breakdown,
        risk_label=ensemble.risk_label,
        confidence=ensemble.confidence,
        top_risk_factors=ensemble.top_risk_factors,
        top_safety_factors=ensemble.top_safety_factors,
        mode="pipeline",
    )
