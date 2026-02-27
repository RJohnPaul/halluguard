from fastapi import APIRouter

from ..models import ConsistencyResponse, QueryRequest, VerificationRequest, VerificationResponse
from ..services.verify_service import check_consistency, verify_claims


router = APIRouter()


@router.post("/verify/nli", response_model=VerificationResponse)
def verify_nli(request: VerificationRequest) -> VerificationResponse:
    return verify_claims(request)


@router.post("/verify/consistency", response_model=ConsistencyResponse)
def verify_consistency(request: QueryRequest) -> ConsistencyResponse:
    return check_consistency(request)
