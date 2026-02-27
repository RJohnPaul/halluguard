"""
Ensemble Hallucination Scorer v3
─────────────────────────────────
Production-grade 20-signal weighted ensemble with:
  1. Logistic sigmoid calibration
  2. Claim-level override logic (hard escalation when majority contradicted)
  3. Cross-signal consistency boosting (5 rules)
  4. Adaptive meta-confidence estimation
  5. Human-readable risk factor generation
  6. Source-coverage & temporal-accuracy signals
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class SignalVector:
    """All hallucination signals collected for one response."""
    # Core pipeline signals
    support_ratio: float = 0.0
    contradiction_score: float = 0.5
    variance_score: float = 0.5
    token_uncertainty: float = 0.5
    domain_risk: float = 0.5

    # Linguistic analysis signals
    hedging_score: float = 0.0
    overconfidence_score: float = 0.0
    vagueness_score: float = 0.0
    fabrication_score: float = 0.0
    self_contradiction_score: float = 0.0
    specificity_score: float = 0.5
    repetition_score: float = 0.0

    # NEW linguistic signals (v3)
    source_attribution_score: float = 0.0   # high = good (has citations)
    temporal_accuracy_score: float = 0.5    # high = dates look correct
    numeric_consistency_score: float = 0.5  # high = numbers agree with sources
    sentiment_mismatch_score: float = 0.0   # high = emotional tone vs factual claim
    lexical_diversity_score: float = 0.5    # high = rich vocab (good)
    answer_length_ratio: float = 0.5        # too short or too long = risky

    # Claim-level signals
    claim_count: int = 0
    verifiable_claim_ratio: float = 0.0
    avg_claim_confidence: float = 0.0
    unsupported_claim_ratio: float = 0.0
    contradicted_claim_ratio: float = 0.0

    # Meta
    has_retrieval: bool = False
    source_count: int = 0


@dataclass
class EnsembleResult:
    """Result from the ensemble scorer."""
    risk_score: float
    confidence: float
    risk_label: str
    signals: Dict[str, float]
    signal_weights: Dict[str, float]
    top_risk_factors: List[str]
    top_safety_factors: List[str]
    detailed_breakdown: Dict[str, Dict]


# ── Weights (must sum to 1.0) ─────────────────────────────────────────────────
ENSEMBLE_WEIGHTS = {
    # Primary factual verification (42%)
    "support_gap":             0.12,
    "contradiction":           0.16,
    "consistency_gap":         0.07,
    "token_uncertainty":       0.07,

    # Linguistic analysis (20%)
    "fabrication":             0.035,
    "overconfidence":          0.03,
    "vagueness":               0.025,
    "hedging":                 0.015,
    "specificity_gap":         0.01,
    "repetition":              0.01,
    "source_attribution_gap":  0.02,
    "temporal_inaccuracy":     0.02,
    "numeric_inconsistency":   0.015,
    "sentiment_mismatch":      0.01,
    "lexical_poverty":         0.005,
    "length_anomaly":          0.005,

    # Claim-level (28%)
    "unsupported_claims":      0.10,
    "contradicted_claims":     0.10,
    "claim_confidence_gap":    0.04,
    "low_verifiability":       0.04,

    # Domain (10%)
    "domain_risk":             0.10,
}

# Human-readable names for risk factor reporting
SIGNAL_DISPLAY_NAMES = {
    "support_gap":            "Low source support",
    "contradiction":          "NLI contradiction detected",
    "consistency_gap":        "Inconsistent regenerations",
    "token_uncertainty":      "Low model confidence",
    "fabrication":            "AI fabrication markers",
    "overconfidence":         "Unsupported certainty language",
    "vagueness":              "Vague attributions",
    "hedging":                "Hedging language",
    "specificity_gap":        "Low factual specificity",
    "repetition":             "Unusual phrase repetition",
    "source_attribution_gap": "Missing source citations",
    "temporal_inaccuracy":    "Temporal / date inconsistency",
    "numeric_inconsistency":  "Numeric fact mismatch",
    "sentiment_mismatch":     "Emotional tone vs factual context",
    "lexical_poverty":        "Low lexical diversity",
    "length_anomaly":         "Abnormal answer length",
    "unsupported_claims":     "Unverified claims present",
    "contradicted_claims":    "Claims contradicted by sources",
    "claim_confidence_gap":   "Low claim-level confidence",
    "low_verifiability":      "Non-verifiable claims",
    "domain_risk":            "High-stakes domain",
}


def _sigmoid(x: float, k: float = 10.0, x0: float = 0.42) -> float:
    """Logistic sigmoid for calibrating raw [0,1] → probability."""
    return 1.0 / (1.0 + math.exp(-k * (x - x0)))


def _label(score: float) -> str:
    if score < 0.15:
        return "Very Low"
    if score < 0.30:
        return "Low"
    if score < 0.50:
        return "Moderate"
    if score < 0.72:
        return "High"
    return "Critical"


def compute_ensemble(sv: SignalVector) -> EnsembleResult:
    """
    Compute ensemble hallucination risk from all collected signals.
    Includes claim-level override and cross-signal boosting.
    """

    # ── Build raw signal dict ─────────────────────────────────────────────────
    raw_signals = {
        "support_gap":            _clamp(1.0 - sv.support_ratio),
        "contradiction":          _clamp(sv.contradiction_score),
        "consistency_gap":        _clamp(sv.variance_score),
        "token_uncertainty":      _clamp(sv.token_uncertainty),
        "fabrication":            _clamp(sv.fabrication_score),
        "overconfidence":         _clamp(sv.overconfidence_score),
        "vagueness":              _clamp(sv.vagueness_score),
        "hedging":                _clamp(sv.hedging_score),
        "specificity_gap":        _clamp(1.0 - sv.specificity_score),
        "repetition":             _clamp(sv.repetition_score),
        "source_attribution_gap": _clamp(1.0 - sv.source_attribution_score),
        "temporal_inaccuracy":    _clamp(1.0 - sv.temporal_accuracy_score),
        "numeric_inconsistency":  _clamp(1.0 - sv.numeric_consistency_score),
        "sentiment_mismatch":     _clamp(sv.sentiment_mismatch_score),
        "lexical_poverty":        _clamp(1.0 - sv.lexical_diversity_score),
        "length_anomaly":         _clamp(sv.answer_length_ratio),
        "unsupported_claims":     _clamp(sv.unsupported_claim_ratio),
        "contradicted_claims":    _clamp(sv.contradicted_claim_ratio),
        "claim_confidence_gap":   _clamp(1.0 - sv.avg_claim_confidence) if sv.claim_count > 0 else 0.5,
        "low_verifiability":      _clamp(1.0 - sv.verifiable_claim_ratio) if sv.claim_count > 0 else 0.4,
        "domain_risk":            _clamp(sv.domain_risk),
    }

    # ── Weighted linear combination ───────────────────────────────────────────
    raw_score = sum(ENSEMBLE_WEIGHTS[k] * raw_signals[k] for k in ENSEMBLE_WEIGHTS)
    raw_score = _clamp(raw_score)

    # ── Cross-signal consistency boost ────────────────────────────────────────
    # Rule 1: NLI + claim-level both bad → boost 15%
    if sv.contradiction_score >= 0.60 and sv.unsupported_claim_ratio >= 0.50:
        raw_score = min(1.0, raw_score * 1.15)

    # Rule 2: Linguistic fabrication + overconfidence → boost 8%
    if sv.fabrication_score >= 0.30 and sv.overconfidence_score >= 0.30:
        raw_score = min(1.0, raw_score * 1.08)

    # Rule 3: No source citations + vague attributions → boost 10%
    if sv.source_attribution_score < 0.15 and sv.vagueness_score >= 0.30:
        raw_score = min(1.0, raw_score * 1.10)

    # Rule 4: Temporal inaccuracy + numeric inconsistency → boost 12%
    if sv.temporal_accuracy_score < 0.40 and sv.numeric_consistency_score < 0.40:
        raw_score = min(1.0, raw_score * 1.12)

    # Rule 5: Sentiment mismatch in high-stakes domain → boost 6%
    if sv.sentiment_mismatch_score >= 0.40 and sv.domain_risk >= 0.70:
        raw_score = min(1.0, raw_score * 1.06)

    # ── Calibrate with sigmoid ────────────────────────────────────────────────
    calibrated = _sigmoid(raw_score, k=10.0, x0=0.42)

    # ── Claim-level override ──────────────────────────────────────────────────
    # If ≥60% of claims are explicitly contradicted, this IS a hallucination
    # regardless of what the weighted score says
    if sv.claim_count >= 2 and sv.contradicted_claim_ratio >= 0.60:
        calibrated = max(calibrated, 0.72)  # Force at least "High"

    # If ≥80% of claims unsupported or contradicted, escalate further
    if sv.claim_count >= 2 and sv.unsupported_claim_ratio >= 0.80:
        calibrated = max(calibrated, 0.65)

    # ── No retrieval override ─────────────────────────────────────────────────
    if not sv.has_retrieval or sv.source_count == 0:
        calibrated = max(calibrated, 0.70)

    calibrated = _clamp(calibrated)

    # ── Build interpretability breakdown ──────────────────────────────────────
    contributions = {
        k: round(ENSEMBLE_WEIGHTS[k] * raw_signals[k], 4) for k in ENSEMBLE_WEIGHTS
    }

    sorted_contrib = sorted(contributions.items(), key=lambda x: -x[1])

    # Human-readable risk/safety factors
    top_risk = []
    for k, v in sorted_contrib[:5]:
        if v > 0.005:
            name = SIGNAL_DISPLAY_NAMES.get(k, k.replace("_", " ").title())
            top_risk.append(f"{name} ({raw_signals[k]:.0%})")

    top_safe = []
    for k, v in sorted_contrib:
        if raw_signals[k] < 0.20 and ENSEMBLE_WEIGHTS[k] >= 0.04:
            name = SIGNAL_DISPLAY_NAMES.get(k, k.replace("_", " ").title())
            top_safe.append(f"{name} ({raw_signals[k]:.0%})")
    top_safe = top_safe[:3]

    detailed = {}
    for k in ENSEMBLE_WEIGHTS:
        detailed[k] = {
            "raw": round(raw_signals[k], 4),
            "weight": ENSEMBLE_WEIGHTS[k],
            "contribution": contributions[k],
        }

    # ── Meta-confidence ───────────────────────────────────────────────────────
    # High when we have many non-default signals + retrieval
    non_default = sum(1 for v in raw_signals.values() if abs(v - 0.5) > 0.05)
    signal_coverage = non_default / len(raw_signals)
    retrieval_boost = 0.15 if sv.has_retrieval and sv.source_count >= 2 else 0.0
    claim_boost = 0.10 if sv.claim_count >= 2 else 0.0
    confidence = min(0.98, 0.35 + 0.40 * signal_coverage + retrieval_boost + claim_boost)

    return EnsembleResult(
        risk_score=round(calibrated, 4),
        confidence=round(confidence, 3),
        risk_label=_label(calibrated),
        signals=raw_signals,
        signal_weights=dict(ENSEMBLE_WEIGHTS),
        top_risk_factors=top_risk,
        top_safety_factors=top_safe,
        detailed_breakdown=detailed,
    )


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))
