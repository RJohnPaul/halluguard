from fastapi import APIRouter

from ..models import RewriteRequest, RewriteResponse
from ..services.rewrite_service import rewrite_answer


router = APIRouter()


@router.post("/rewrite", response_model=RewriteResponse)
def rewrite(request: RewriteRequest) -> RewriteResponse:
    return rewrite_answer(request)
