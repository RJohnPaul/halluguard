from fastapi import APIRouter

from ..models import GenerationResponse, QueryRequest
from ..services.generate_service import generate_answer
from ..services.retrieve_service import retrieve_documents


router = APIRouter()


@router.post("/generate", response_model=GenerationResponse)
def generate(request: QueryRequest) -> GenerationResponse:
    retrieval = retrieve_documents(request)
    return generate_answer(request, retrieval.documents)
