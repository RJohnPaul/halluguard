from fastapi import APIRouter

from ..models import RiskScoreRequest, RiskScoreResponse
from ..services.risk_service import score_risk


router = APIRouter()


@router.post("/risk-score", response_model=RiskScoreResponse)
def risk_score(request: RiskScoreRequest) -> RiskScoreResponse:
    return score_risk(request)
