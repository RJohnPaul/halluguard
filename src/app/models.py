from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str
    domain: Optional[str] = None
    min_score: Optional[float] = None


class PasteAnalysisRequest(BaseModel):
    """For analyzing a pasted ChatGPT (or any LLM) response."""
    question: str
    response: str
    domain: Optional[str] = None
    min_score: Optional[float] = None


class ClassifyResponse(BaseModel):
    risk_level: Literal["low", "medium", "high", "dangerous"]
    confidence: float


class Document(BaseModel):
    id: str
    text: str
    score: float


class RetrieveResponse(BaseModel):
    documents: List[Document]


class Claim(BaseModel):
    text: str
    type: str
    confidence: float = Field(ge=0.0, le=1.0)


class ClaimVerification(BaseModel):
    """Per-claim verification result."""
    claim_text: str
    claim_type: str
    supported: bool
    support_score: float
    contradiction_score: float
    verdict: Literal["supported", "contradicted", "unverified", "uncertain"]


class GenerationResponse(BaseModel):
    answer: str
    claims: List[Claim]


class VerificationRequest(BaseModel):
    claims: List[Claim]
    documents: List[Document]


class VerificationResponse(BaseModel):
    contradiction_score: float
    support_ratio: float


class ConsistencyResponse(BaseModel):
    variance_score: float


class RiskScoreRequest(BaseModel):
    support_ratio: float
    contradiction_score: float
    variance_score: float
    token_uncertainty: float
    domain_risk: float


class RiskScoreResponse(BaseModel):
    risk_score: float
    action: Literal["deliver", "rewrite", "disclaimer", "block"]


class RewriteRequest(BaseModel):
    answer: str
    action: Literal["deliver", "rewrite", "disclaimer", "block"]
    sources: List[Document] = Field(default_factory=list)
    risk_score: Optional[float] = None
    domain: Optional[str] = None
    support_ratio: Optional[float] = None
    contradiction_score: Optional[float] = None
    variance_score: Optional[float] = None


class RewriteResponse(BaseModel):
    output: str


class SignalBreakdown(BaseModel):
    """Individual signal contribution."""
    raw: float
    weight: float
    contribution: float


class PipelineResponse(BaseModel):
    action: Literal["deliver", "rewrite", "disclaimer", "block"]
    risk_score: float
    output: str
    claims: List[Claim]
    documents: List[Document]
    # Enhanced fields
    claim_verdicts: List[ClaimVerification] = Field(default_factory=list)
    linguistic_signals: Dict[str, float] = Field(default_factory=dict)
    ensemble_breakdown: Dict[str, Any] = Field(default_factory=dict)
    risk_label: str = ""
    confidence: float = 0.0
    top_risk_factors: List[str] = Field(default_factory=list)
    top_safety_factors: List[str] = Field(default_factory=list)
    mode: str = "pipeline"  # "pipeline" or "paste"
