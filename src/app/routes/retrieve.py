from fastapi import APIRouter

from ..models import QueryRequest, RetrieveResponse
from ..services.retrieve_service import retrieve_documents


router = APIRouter()


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request: QueryRequest) -> RetrieveResponse:
    return retrieve_documents(request)
