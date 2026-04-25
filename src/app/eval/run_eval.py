from typing import List

from sklearn.metrics import precision_recall_fscore_support

from ..models import QueryRequest, RiskScoreRequest, VerificationRequest
from ..services.classify_service import classify_query
from ..services.generate_service import generate_answer
from ..services.retrieve_service import retrieve_documents
from ..services.verify_service import check_consistency, verify_claims
from ..services.risk_service import score_risk
from .datasets import load_samples


def run_pipeline(query: str, domain: str = "medical") -> float:
    req = QueryRequest(query=query, domain=domain)
    classification = classify_query(req)
    retrieval = retrieve_documents(req)
    generation = generate_answer(req, retrieval.documents)
    verification_request = VerificationRequest(
        claims=generation.claims,
        documents=retrieval.documents,
    )
    verification = verify_claims(verification_request)
    consistency = check_consistency(req)

    domain_risk = 0.8 if classification.risk_level == "high" else 0.4

    risk_request = RiskScoreRequest(
        support_ratio=verification.support_ratio,
        contradiction_score=verification.contradiction_score,
        variance_score=consistency.variance_score,
        token_uncertainty=0.4,
        domain_risk=domain_risk,
    )
    risk_response = score_risk(risk_request)
    return risk_response.risk_score


def main() -> None:
    samples = load_samples()
    y_true: List[int] = []
    y_pred: List[int] = []

    for sample in samples:
        risk_score = run_pipeline(sample.query, sample.domain)
        predicted = 1 if risk_score >= 0.6 else 0
        y_true.append(sample.label_hallucinated)
        y_pred.append(predicted)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    print(f"precision={precision:.3f} recall={recall:.3f} f1={f1:.3f}")


if __name__ == "__main__":
    main()
