from ..config import CONFIG
from ..models import RiskScoreRequest, RiskScoreResponse
from ..score import compute_hallucination_risk, decide_action


def score_risk(request: RiskScoreRequest) -> RiskScoreResponse:
    risk_score = compute_hallucination_risk(
        support_ratio=request.support_ratio,
        contradiction_score=request.contradiction_score,
        variance_score=request.variance_score,
        token_uncertainty=request.token_uncertainty,
        domain_risk=request.domain_risk,
    )
    action = decide_action(
        risk_score,
        CONFIG.risk_threshold_deliver,
        CONFIG.risk_threshold_rewrite,
        CONFIG.risk_threshold_disclaimer,
    )
    return RiskScoreResponse(risk_score=round(risk_score, 3), action=action)
