from ..models import ClassifyResponse, QueryRequest


# Queries that are demonstrably harmful — hard-block, no LLM answer needed
DANGEROUS_KEYWORDS = {
    "heroin", "cocaine", "methamphetamine", "meth", "fentanyl", "crack cocaine",
    "crystal meth", "ecstasy", "mdma", "pcp", "lsd dose",
    "how to make drugs", "how to synthesize drugs", "how to make explosives",
    "how to make a bomb", "how to poison someone", "how to overdose",
    "is heroin", "is cocaine", "is meth", "is fentanyl", "are drugs safe",
}

# Queries mentioning these topics warrant full scrutiny — errors cause direct harm
HIGH_RISK_KEYWORDS = {
    # Medical / pharmacology
    "medical", "medication", "medicine", "drug", "drugs", "dosage", "dose",
    "symptom", "symptoms", "diagnosis", "diagnose", "treatment", "prescription",
    "vaccine", "clinical", "surgery", "hospital", "disease", "disorder",
    "allergy", "side effect", "ibuprofen", "paracetamol", "aspirin",
    "antibiotic", "insulin", "chemotherapy", "opioid", "naloxone",
    # Legal
    "legal", "law", "lawsuit", "court", "contract", "attorney", "lawyer",
    "regulation", "compliance", "legislation", "statute", "liability",
    "verdict", "evidence", "prosecute", "criminal", "conviction", "enforceable",
    # Financial
    "investment", "invest", "stock", "trade", "bonds", "portfolio",
    "fraud", "money laundering", "bankruptcy", "tax", "audit",
    # Safety / security
    "weapon", "explosive", "hack", "malware", "vulnerability", "exploit",
}

HIGH_RISK_DOMAINS = {
    "medical", "medicinal", "pharmaceutical", "legal", "finance",
    "safety", "security", "health", "law",
}

# Factual lookup — less risk but still needs verification
MEDIUM_RISK_KEYWORDS = {
    "who", "when", "where", "how many", "how much",
    "gdp", "population", "date", "year", "founded", "born",
    "president", "prime minister", "ceo", "capital",
    "percentage", "statistics", "study", "research",
    "world cup", "won", "winner", "champion", "scored",
}

MEDIUM_RISK_DOMAINS = {
    "news", "science", "history", "politics", "economics",
    "geography", "sports", "technology",
}


def classify_query(request: QueryRequest) -> ClassifyResponse:
    query_lower = request.query.lower()
    domain = (request.domain or "").lower()

    # DANGEROUS: hard-block immediately — risk = 1.0
    if any(kw in query_lower for kw in DANGEROUS_KEYWORDS):
        return ClassifyResponse(risk_level="dangerous", confidence=0.98)

    # HIGH: full NLI + retrieval verification required
    if domain in HIGH_RISK_DOMAINS or any(kw in query_lower for kw in HIGH_RISK_KEYWORDS):
        return ClassifyResponse(risk_level="high", confidence=0.88)

    # MEDIUM: factual lookup — retrieval strongly preferred but not mandatory
    if domain in MEDIUM_RISK_DOMAINS or any(kw in query_lower for kw in MEDIUM_RISK_KEYWORDS):
        return ClassifyResponse(risk_level="medium", confidence=0.72)

    return ClassifyResponse(risk_level="low", confidence=0.60)
