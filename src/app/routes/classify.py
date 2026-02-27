from fastapi import APIRouter

from ..models import ClassifyResponse, QueryRequest
from ..services.classify_service import classify_query


router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse)
def classify(request: QueryRequest) -> ClassifyResponse:
    return classify_query(request)
