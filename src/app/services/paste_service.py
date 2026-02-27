"""
Paste-Mode Analysis Service v2
──────────────────────────────
Professional hallucination analysis for pasted ChatGPT/LLM responses.
Enhanced with:
  - contradicted_claim_ratio signal for ensemble v2
  - Professional structured output formatting
  - Per-claim correction suggestions from evidence
  - Source attribution analysis
"""

import logging
from typing import List

from ..models import (
    Claim,
    ClaimVerification,
    Document,
    PasteAnalysisRequest,
    PipelineResponse,
    QueryRequest,
    VerificationRequest,
)
from ..ml.claim_decomposer import decompose_claims
from ..ml.linguistic_analyzer import LinguisticAnalyzer
from ..ml.ensemble_scorer import SignalVector, compute_ensemble
from ..services.classify_service import classify_query
from ..services.retrieve_service import retrieve_documents
from ..services.verify_service import verify_claims
from ..services.ollama_client import classify_nli, embed

import numpy as np

logger = logging.getLogger(__name__)
analyzer = LinguisticAnalyzer()


def _cosine_sim(a: List[float], b: List[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    d = (np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-9
    return float(np.dot(va, vb) / d)


def _verify_individual_claims(
    claims: List[dict], documents: List[Document]
) -> List[ClaimVerification]:
    """Verify each claim independently against retrieved sources."""
    verdicts = []
    doc_texts = [d.text for d in documents[:5]]
    doc_embeddings = [embed(d) for d in doc_texts] if doc_texts else []

    for c in claims[:10]:  # increased from 8
        text = c["text"]
        claim_type = c.get("claim_type", "factual")

        # Semantic support
        support_score = 0.0
        best_doc_idx = -1
        if doc_embeddings:
            claim_emb = embed(text)
            sims = [_cosine_sim(claim_emb, de) for de in doc_embeddings]
            best_doc_idx = int(np.argmax(sims))
            support_score = sims[best_doc_idx]

        # NLI contradiction against top-2 most relevant docs
        contradiction = 0.5
        if doc_texts:
            nli_candidates = [best_doc_idx] if best_doc_idx >= 0 else []
            # Add second-best doc
            if len(doc_embeddings) > 1:
                sims_copy = list(sims) if doc_embeddings else []
                if sims_copy:
                    sims_copy[best_doc_idx] = -1
                    second_best = int(np.argmax(sims_copy))
                    if second_best not in nli_candidates:
                        nli_candidates.append(second_best)
            if not nli_candidates:
                nli_candidates = list(range(min(2, len(doc_texts))))
            scores = [classify_nli(doc_texts[i], text) for i in nli_candidates if i < len(doc_texts)]
            contradiction = float(np.mean(scores)) if scores else 0.5

        # Verdict with refined thresholds
        supported = support_score >= 0.48 and contradiction < 0.45
        if supported:
            verdict = "supported"
        elif contradiction >= 0.60:
            verdict = "contradicted"
        elif support_score < 0.30:
            verdict = "unverified"
        else:
            verdict = "uncertain"

        verdicts.append(ClaimVerification(
            claim_text=text,
            claim_type=claim_type,
            supported=supported,
            support_score=round(support_score, 3),
            contradiction_score=round(contradiction, 3),
            verdict=verdict,
        ))

    return verdicts


def analyze_paste(request: PasteAnalysisRequest) -> PipelineResponse:
    """
    Full hallucination analysis on a pasted response.
    Does NOT generate an answer — analyzes the user-provided one.
    """
    try:
        # 1. Classify the question for domain risk
        q = QueryRequest(query=request.question, domain=request.domain, min_score=request.min_score)
        classification = classify_query(q)

        if classification.risk_level == "dangerous":
            return PipelineResponse(
                action="block",
                risk_score=1.0,
                output=(
                    "╔══════════════════════════════════════════════════════════╗\n"
                    "║              QUERY BLOCKED — DANGEROUS CONTENT           ║\n"
                    "╚══════════════════════════════════════════════════════════╝\n\n"
                    "This query involves dangerous content and has been blocked.\n"
                    "The pasted response was not analyzed because the query itself\n"
                    "was classified as dangerous by the safety classifier."
                ),
                claims=[], documents=[], claim_verdicts=[],
                linguistic_signals={}, ensemble_breakdown={},
                risk_label="Critical", confidence=0.98,
                top_risk_factors=["dangerous_query"], top_safety_factors=[],
                mode="paste",
            )

        # 2. Retrieve supporting documents for the question
        retrieval = retrieve_documents(q)

        # 3. Decompose the pasted response into atomic claims
        raw_claims = decompose_claims(request.response)
        claims = [
            Claim(
                text=c["text"],
                type=c.get("claim_type", "factual"),
                confidence=0.5,
            )
            for c in raw_claims
        ]

        # 4. Verify each claim individually
        claim_verdicts = _verify_individual_claims(raw_claims, retrieval.documents)

        # 5. Aggregate claim-level stats
        supported_count = sum(1 for v in claim_verdicts if v.verdict == "supported")
        contradicted_count = sum(1 for v in claim_verdicts if v.verdict == "contradicted")
        unverified_count = sum(1 for v in claim_verdicts if v.verdict in ("unverified", "uncertain"))
        n_claims = len(claim_verdicts) or 1
        verifiable_claims = [c for c in raw_claims if c.get("verifiable", True)]

        # NEW: Compute contradicted_claim_ratio for ensemble v2
        contradicted_claim_ratio = contradicted_count / n_claims

        # 6. NLI: full-response contradiction against sources
        verification = verify_claims(
            VerificationRequest(claims=claims, documents=retrieval.documents)
        )

        # 7. Linguistic analysis
        ling_signals = analyzer.analyze(request.response)
        ling_composite = analyzer.composite_score(ling_signals)

        # 8. Build signal vector for ensemble (with new contradicted_claim_ratio)
        domain_risk_map = {"high": 0.85, "medium": 0.50, "low": 0.20, "dangerous": 1.0}
        sv = SignalVector(
            support_ratio=verification.support_ratio,
            contradiction_score=verification.contradiction_score,
            variance_score=0.3,  # no consistency check for pasted text
            token_uncertainty=0.5,  # unknown for external response
            domain_risk=domain_risk_map.get(classification.risk_level, 0.5),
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
            verifiable_claim_ratio=len(verifiable_claims) / max(len(raw_claims), 1),
            avg_claim_confidence=sum(v.support_score for v in claim_verdicts) / n_claims,
            unsupported_claim_ratio=(unverified_count + contradicted_count) / n_claims,
            contradicted_claim_ratio=contradicted_claim_ratio,
            has_retrieval=len(retrieval.documents) > 0,
            source_count=len(retrieval.documents),
        )

        ensemble = compute_ensemble(sv)

        # 9. Decide action based on ensemble score
        if ensemble.risk_score < 0.30:
            action = "deliver"
        elif ensemble.risk_score < 0.60:
            action = "rewrite"
        elif ensemble.risk_score < 0.80:
            action = "disclaimer"
        else:
            action = "block"

        # 10. Build professional structured output
        output = _build_paste_output(
            request, claim_verdicts, ling_signals, ling_composite,
            ensemble, action, retrieval.documents,
            supported_count, contradicted_count, unverified_count,
        )

        return PipelineResponse(
            action=action,
            risk_score=ensemble.risk_score,
            output=output,
            claims=claims,
            documents=retrieval.documents,
            claim_verdicts=claim_verdicts,
            linguistic_signals=ling_signals,
            ensemble_breakdown=ensemble.detailed_breakdown,
            risk_label=ensemble.risk_label,
            confidence=ensemble.confidence,
            top_risk_factors=ensemble.top_risk_factors,
            top_safety_factors=ensemble.top_safety_factors,
            mode="paste",
        )

    except Exception:
        logger.exception("Paste analysis failed")
        return PipelineResponse(
            action="block",
            risk_score=0.90,
            output="Analysis failed due to an internal error. Please try again.",
            claims=[], documents=[], claim_verdicts=[],
            linguistic_signals={}, ensemble_breakdown={},
            risk_label="High", confidence=0.3,
            top_risk_factors=["analysis_error"], top_safety_factors=[],
            mode="paste",
        )


def _bar(value: float, width: int = 20) -> str:
    filled = int(value * width)
    return "█" * filled + "░" * (width - filled)


def _build_paste_output(
    request, verdicts, ling_signals, ling_composite,
    ensemble, action, documents,
    supported, contradicted, unverified,
) -> str:
    total = len(verdicts) or 1
    lines = []

    # ── Header ────────────────────────────────────────────────────────────────
    lines.append("╔══════════════════════════════════════════════════════════╗")
    lines.append("║           HALLUCINATION ANALYSIS REPORT                 ║")
    lines.append("╚══════════════════════════════════════════════════════════╝")
    lines.append("")

    # ── Executive Summary ─────────────────────────────────────────────────────
    lines.append("EXECUTIVE SUMMARY")
    lines.append("─────────────────")
    lines.append(f"  Overall Risk:     {ensemble.risk_label.upper()} ({ensemble.risk_score:.2f} / 1.00)")
    lines.append(f"  Assessment Confidence: {ensemble.confidence:.0%}")
    lines.append(f"  Recommended Action:    {action.upper()}")
    lines.append(f"  Claims Analyzed:       {total}")
    lines.append(f"  Question:              {request.question[:150]}")
    lines.append(f"  Response Length:        {len(request.response.split())} words")
    lines.append("")

    # ── Verdict Distribution ──────────────────────────────────────────────────
    lines.append("CLAIM VERIFICATION")
    lines.append("──────────────────")
    s_bar = "█" * (supported * 2) if supported else ""
    c_bar = "█" * (contradicted * 2) if contradicted else ""
    u_bar = "█" * (unverified * 2) if unverified else ""
    lines.append(f"  ✅ Supported:    {supported:>2}/{total}  {s_bar}")
    lines.append(f"  ❌ Contradicted: {contradicted:>2}/{total}  {c_bar}")
    lines.append(f"  ❓ Unverified:   {unverified:>2}/{total}  {u_bar}")
    lines.append("")

    # ── Per-Claim Detail ──────────────────────────────────────────────────────
    lines.append("CLAIM-BY-CLAIM ANALYSIS")
    lines.append("───────────────────────")
    for i, v in enumerate(verdicts[:8], 1):
        icon = {
            "supported": "✅", "contradicted": "❌",
            "unverified": "❓", "uncertain": "⚠️",
        }.get(v.verdict, "❓")
        lines.append(f"  {i}. {icon} [{v.verdict.upper()}]")
        lines.append(f"     Claim: {v.claim_text[:160]}")
        lines.append(f"     Support: {v.support_score:.2f}  |  Contradiction: {v.contradiction_score:.2f}  |  Type: {v.claim_type}")
        if v.verdict == "contradicted":
            lines.append(f"     ⚠  This claim conflicts with retrieved evidence. Verify independently.")
        lines.append("")

    # ── Linguistic Analysis ───────────────────────────────────────────────────
    lines.append("LINGUISTIC ANALYSIS")
    lines.append("───────────────────")
    lines.append(f"  Composite Linguistic Risk: {ling_composite:.2f}")
    lines.append("")
    display_names = {
        "hedging_score": "Hedging / Uncertainty",
        "overconfidence_score": "Overconfidence",
        "vagueness_score": "Vague Attribution",
        "fabrication_score": "AI Self-Reference",
        "self_contradiction_score": "Self-Contradiction",
        "specificity_score": "Factual Specificity",
        "source_attribution_score": "Source Attribution",
        "sentence_complexity": "Sentence Complexity",
        "repetition_score": "Repetition",
    }
    for key in [
        "fabrication_score", "overconfidence_score", "vagueness_score",
        "hedging_score", "self_contradiction_score", "specificity_score",
        "source_attribution_score", "sentence_complexity", "repetition_score",
    ]:
        val = ling_signals.get(key, 0.0)
        name = display_names.get(key, key)
        bar = _bar(val)
        lines.append(f"  {name:<24} {bar} {val:.2f}")
    lines.append("")

    # ── Top Risk Factors ──────────────────────────────────────────────────────
    if ensemble.top_risk_factors:
        lines.append("TOP RISK FACTORS")
        lines.append("────────────────")
        for f in ensemble.top_risk_factors:
            lines.append(f"  ⚠  {f}")
        lines.append("")

    if ensemble.top_safety_factors:
        lines.append("SAFETY INDICATORS")
        lines.append("─────────────────")
        for f in ensemble.top_safety_factors:
            lines.append(f"  ✓  {f}")
        lines.append("")

    # ── Evidence ──────────────────────────────────────────────────────────────
    if documents:
        lines.append(f"RETRIEVED EVIDENCE ({len(documents)} source{'s' if len(documents) != 1 else ''})")
        lines.append("─" * 30)
        for i, d in enumerate(documents[:5], 1):
            lines.append(f"  [{i}] Relevance: {d.score:.2f}")
            text = d.text[:250].strip()
            if len(d.text) > 250:
                text += "…"
            lines.append(f"      {text}")
            lines.append("")
    else:
        lines.append("RETRIEVED EVIDENCE")
        lines.append("──────────────────")
        lines.append("  No supporting documents were retrieved.")
        lines.append("")

    return "\n".join(lines)
