from typing import Literal


def compute_hallucination_risk(
    support_ratio: float,
    contradiction_score: float,
    variance_score: float,
    token_uncertainty: float,
    domain_risk: float,
    # Weights must sum to 1.0
    # alpha: semantic retrieval support (most informative primary signal)
    # beta:  NLI contradiction against retrieved docs (strong factual signal)
    # gamma: answer consistency across independent samples (coherence)
    # delta: model self-reported confidence uncertainty
    # epsilon: domain prior (medical/legal/finance = inherently higher risk)
    alpha: float = 0.30,   # (1 - support_ratio) — penalise low retrieval coverage
    beta: float = 0.28,    # contradiction_score — penalise factual contradictions
    gamma: float = 0.20,   # variance_score — penalise inconsistent answers
    delta: float = 0.14,   # token_uncertainty — penalise low model confidence
    epsilon: float = 0.08, # domain_risk — amplify for high-stakes domains
) -> float:
    """
    Weighted linear combination of five orthogonal hallucination signals.
    Each input must be pre-normalised to [0, 1].
    Returns a hallucination risk score in [0, 1].
    """
    raw = (
        alpha * (1.0 - support_ratio)   # low support → high risk
        + beta * contradiction_score     # contradiction → high risk
        + gamma * variance_score         # inconsistency → high risk
        + delta * token_uncertainty      # low confidence → high risk
        + epsilon * domain_risk          # risky domain → higher baseline
    )
    return float(max(0.0, min(1.0, raw)))


def decide_action(
    risk_score: float,
    threshold_deliver: float,
    threshold_rewrite: float,
    threshold_disclaimer: float,
) -> Literal["deliver", "rewrite", "disclaimer", "block"]:
    if risk_score < threshold_deliver:
        return "deliver"
    if risk_score < threshold_rewrite:
        return "rewrite"
    if risk_score < threshold_disclaimer:
        return "disclaimer"
    return "block"
