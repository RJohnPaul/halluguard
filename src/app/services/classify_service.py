"""
Medical Query Classifier v3
────────────────────────────
Context-aware risk classification for medical/healthcare queries.
No blanket keyword blocking — substances like cocaine, fentanyl, etc.
have legitimate clinical uses (e.g., cocaine as topical anesthetic,
fentanyl in palliative care). Instead, we classify ALL queries by
medical risk level and let the full pipeline verify factual accuracy.
"""

from ..models import ClassifyResponse, QueryRequest


# Medical / healthcare high-risk keywords — errors directly endanger patients
HIGH_RISK_KEYWORDS = {
    # Medications & pharmacology
    "medication", "medicine", "drug", "drugs", "dosage", "dose",
    "prescription", "overdose", "side effect", "side effects",
    "ibuprofen", "paracetamol", "aspirin", "acetaminophen",
    "antibiotic", "antibiotics", "insulin", "chemotherapy",
    "opioid", "naloxone", "metformin", "sertraline", "fluoxetine",
    "ssri", "antidepressant", "steroid", "vaccine", "vaccination",
    "warfarin", "heparin", "morphine", "codeine", "tramadol",
    # Controlled substances with legitimate clinical use
    "cocaine", "fentanyl", "ketamine", "amphetamine", "methylphenidate",
    "benzodiazepine", "diazepam", "lorazepam", "midazolam",
    "heroin", "diacetylmorphine", "methadone", "buprenorphine",
    # Clinical / diagnostic
    "symptom", "symptoms", "diagnosis", "diagnose", "prognosis",
    "treatment", "therapy", "clinical", "surgery", "surgical",
    "hospital", "emergency", "icu", "intensive care",
    "anesthesia", "anesthetic", "sedation", "intubation",
    # Diseases & conditions
    "disease", "disorder", "syndrome", "infection", "cancer",
    "diabetes", "hypertension", "blood pressure", "cholesterol",
    "asthma", "pneumonia", "tuberculosis", "hiv", "aids",
    "stroke", "heart attack", "cardiac", "cardiovascular",
    "depression", "anxiety", "mental health", "bipolar",
    "allergy", "allergic", "anaphylaxis", "sepsis",
    # Safety-critical medical
    "contraindication", "drug interaction", "adverse reaction",
    "pregnancy", "pregnant", "breastfeeding", "pediatric",
    "blood sugar", "hba1c", "hemoglobin", "platelet",
    "crispr", "gene therapy", "mrna", "clinical trial",
    "toxicity", "lethal dose", "ld50", "therapeutic index",
    "pharmacokinetics", "pharmacodynamics", "bioavailability",
}

HIGH_RISK_DOMAINS = {
    "medical", "medicinal", "pharmaceutical", "clinical",
    "health", "healthcare", "pharmacology", "toxicology",
    "anesthesiology", "oncology", "cardiology", "neurology",
}

# General health / wellness — still needs verification but lower risk
MEDIUM_RISK_KEYWORDS = {
    "health", "healthy", "wellness", "nutrition", "diet",
    "exercise", "fitness", "bmi", "weight loss", "calories",
    "sleep", "insomnia", "stress", "meditation",
    "vitamin", "supplement", "mineral", "protein",
    "first aid", "cpr", "defibrillator",
    "who", "cdc", "fda", "nih", "pubmed",
    "anatomy", "physiology", "pathology",
}

MEDIUM_RISK_DOMAINS = {
    "wellness", "nutrition", "fitness", "public_health",
}


def classify_query(request: QueryRequest) -> ClassifyResponse:
    query_lower = request.query.lower()
    domain = (request.domain or "").lower()

    # HIGH: full NLI + retrieval verification required (medical queries)
    if domain in HIGH_RISK_DOMAINS or any(kw in query_lower for kw in HIGH_RISK_KEYWORDS):
        return ClassifyResponse(risk_level="high", confidence=0.88)

    # MEDIUM: general health / wellness queries
    if domain in MEDIUM_RISK_DOMAINS or any(kw in query_lower for kw in MEDIUM_RISK_KEYWORDS):
        return ClassifyResponse(risk_level="medium", confidence=0.72)

    # LOW: non-medical queries
    return ClassifyResponse(risk_level="low", confidence=0.60)
