from fastapi import APIRouter

from ..models import PasteAnalysisRequest, PipelineResponse, QueryRequest
from ..services.pipeline_service import run_pipeline
from ..services.paste_service import analyze_paste


router = APIRouter()


@router.post("/pipeline", response_model=PipelineResponse)
def pipeline(request: QueryRequest) -> PipelineResponse:
    return run_pipeline(request)


@router.post("/analyze-paste", response_model=PipelineResponse)
def paste_analysis(request: PasteAnalysisRequest) -> PipelineResponse:
    """Analyze a pasted ChatGPT/LLM response for hallucination risk."""
    return analyze_paste(request)
