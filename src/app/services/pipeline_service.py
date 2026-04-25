"""
Pipeline Service v3 — Parallelized Medical Hallucination Detection
──────────────────────────────────────────────────────────────────────
Main orchestrator with:
  - ThreadPoolExecutor parallelization (NLI ∥ Consistency ∥ Linguistic)
  - No blanket keyword blocking (all queries go through full pipeline)
  - Medical validator integration
  - 23-signal ensemble scoring
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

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
from ..ml.medical_validator import validate_medical_content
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


def run_pipeline(request: QueryRequest) -> PipelineResponse:
    # Default domain to medical if not provided
    if not request.domain:
        request = QueryRequest(query=request.query, domain="medical", min_score=request.min_score)

    try:
        classification = classify_query(request)
    except Exception:
        logger.exception("Classification failed; defaulting to medium")
        from ..models import ClassifyResponse
        classification = ClassifyResponse(risk_level="medium", confidence=0.0)

    # ── Sequential stages (depend on each other) ─────────────────────────────
    retrieval = retrieve_documents(request)
    generation = generate_answer(request, retrieval.documents)

    # ── Parallel stages (independent of each other) ──────────────────────────
    # Stage A: NLI Verification (slowest: ~4-6s parallelized, was ~32s)
    # Stage B: Consistency Checking (~10s)
    # Stage C: Linguistic Analysis + Claim Decomposition + Medical Validation (~1s)
    verification_result = None
    consistency_result = None
    ling_signals = {}
    raw_claims = []
    medical_validation = {}

    with ThreadPoolExecutor(max_workers=4) as executor:
        # Submit all parallel tasks
        future_verify = executor.submit(
            verify_claims,
            VerificationRequest(claims=generation.claims, documents=retrieval.documents)
        )
        future_consistency = executor.submit(check_consistency, request)

        def _analysis_block():
            """Linguistic + Claim Decomposition + Medical Validation (all fast, CPU-only)."""
            ls = analyzer.analyze(generation.answer)
            rc = decompose_claims(generation.answer) if generation.answer else []
            mv = validate_medical_content(generation.answer, generation.claims)
            return ls, rc, mv

        future_analysis = executor.submit(_analysis_block)

        # Collect results as they complete (be resilient to downstream outages)
        try:
            verification_result = future_verify.result(timeout=180)
        except Exception:
            logger.exception("Verification failed; using conservative defaults")
            from ..models import VerificationResponse
            verification_result = VerificationResponse(contradiction_score=0.5, support_ratio=0.0)

        try:
            consistency_result = future_consistency.result(timeout=180)
        except Exception:
            logger.exception("Consistency check failed; using neutral defaults")
            from ..models import ConsistencyResponse
            consistency_result = ConsistencyResponse(variance_score=0.5)

        try:
            ling_signals, raw_claims, medical_validation = future_analysis.result(timeout=60)
        except Exception:
            logger.exception("Local analysis failed; continuing without linguistic/medical signals")
            ling_signals, raw_claims, medical_validation = {}, [], {}

    verification = verification_result
    consistency = consistency_result

    domain_risk_map = {"high": 0.85, "medium": 0.50, "low": 0.20}
    domain_risk = domain_risk_map.get(classification.risk_level, 0.50)
    token_uncertainty = _token_uncertainty(generation.claims)

    ling_composite = analyzer.composite_score(ling_signals)

    # ── Claim-level verification (uses results from parallel retrieval) ────────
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
    contradicted_claim_ratio = contradicted / n_claims

    # ── Ensemble scoring (23 signals) ─────────────────────────────────────────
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
        # NEW medical signals
        dosage_risk_score=medical_validation.get("dosage_risk_score", 0.0),
        drug_interaction_risk=medical_validation.get("drug_interaction_risk", 0.0),
        medical_claim_without_source=medical_validation.get("medical_claim_without_source", 0.0),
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
