"""
Medical Content Validator v1
─────────────────────────────
Domain-specific validation for medical/healthcare responses.
Detects dosage anomalies, unverified drug claims, and
potential drug interaction risks using pattern matching
and a curated knowledge base of common medications.
"""

import re
from typing import Dict, List

from ..models import Claim


# ── Known medications with typical adult dose ranges (mg) ──────────────────────
# Format: drug_name -> (min_single_dose, max_single_dose, max_daily_dose, unit)
KNOWN_MEDICATIONS = {
    "ibuprofen":        (200, 800, 3200, "mg"),
    "paracetamol":      (500, 1000, 4000, "mg"),
    "acetaminophen":    (500, 1000, 4000, "mg"),
    "aspirin":          (75, 1000, 4000, "mg"),
    "metformin":        (500, 1000, 2550, "mg"),
    "amoxicillin":      (250, 1000, 3000, "mg"),
    "sertraline":       (25, 200, 200, "mg"),
    "fluoxetine":       (10, 80, 80, "mg"),
    "lisinopril":       (5, 40, 80, "mg"),
    "atorvastatin":     (10, 80, 80, "mg"),
    "omeprazole":       (10, 40, 40, "mg"),
    "metoprolol":       (25, 200, 400, "mg"),
    "amlodipine":       (2.5, 10, 10, "mg"),
    "warfarin":         (1, 10, 10, "mg"),
    "insulin":          (1, 100, 300, "units"),
    "prednisone":       (5, 60, 80, "mg"),
    "diazepam":         (2, 10, 40, "mg"),
    "lorazepam":        (0.5, 4, 10, "mg"),
    "morphine":         (5, 30, 200, "mg"),
    "fentanyl":         (0.025, 0.1, 0.4, "mg"),
    "cocaine":          (1, 3, 3, "mg/kg"),  # topical anesthetic
    "ketamine":         (1, 4.5, 4.5, "mg/kg"),  # anesthetic
    "epinephrine":      (0.1, 0.5, 1.0, "mg"),
    "naloxone":         (0.4, 2, 10, "mg"),
    "methadone":        (5, 40, 120, "mg"),
    "buprenorphine":    (2, 24, 32, "mg"),
    "levothyroxine":    (0.025, 0.3, 0.3, "mg"),
    "hydrochlorothiazide": (12.5, 50, 50, "mg"),
    "losartan":         (25, 100, 100, "mg"),
    "gabapentin":       (100, 800, 3600, "mg"),
    "pregabalin":       (75, 300, 600, "mg"),
    "clopidogrel":      (75, 300, 300, "mg"),
    "rosuvastatin":     (5, 40, 40, "mg"),
}

# ── Known dangerous drug interactions ─────────────────────────────────────────
DANGEROUS_INTERACTIONS = [
    ({"ssri", "sertraline", "fluoxetine", "paroxetine", "citalopram", "escitalopram"},
     {"maoi", "phenelzine", "tranylcypromine", "selegiline", "isocarboxazid"},
     "Serotonin syndrome risk"),
    ({"warfarin"},
     {"aspirin", "ibuprofen", "nsaid", "naproxen"},
     "Increased bleeding risk"),
    ({"metformin"},
     {"contrast dye", "iodinated contrast"},
     "Lactic acidosis risk"),
    ({"ace inhibitor", "lisinopril", "enalapril", "ramipril"},
     {"potassium", "spironolactone"},
     "Hyperkalemia risk"),
    ({"statin", "atorvastatin", "simvastatin", "rosuvastatin"},
     {"gemfibrozil", "fibrate"},
     "Rhabdomyolysis risk"),
    ({"opioid", "morphine", "fentanyl", "oxycodone", "codeine"},
     {"benzodiazepine", "diazepam", "lorazepam", "alprazolam"},
     "Respiratory depression risk"),
    ({"lithium"},
     {"nsaid", "ibuprofen", "naproxen", "diuretic", "ace inhibitor"},
     "Lithium toxicity risk"),
]

# ── Medical claim keywords (claims mentioning these need source backing) ──────
MEDICAL_CLAIM_KEYWORDS = re.compile(
    r"\b(?:mg|mcg|ml|units?|iu|"
    r"dose|dosage|dosing|"
    r"administer|prescri(?:be|ption)|"
    r"inject(?:ion|ed|able)?|"
    r"oral(?:ly)?|intravenous(?:ly)?|intramuscular(?:ly)?|subcutaneous(?:ly)?|topical(?:ly)?|"
    r"contraindicated?|"
    r"efficacy|bioavailability|half[- ]?life|"
    r"indication|approved for|fda[- ]approved|"
    r"mortality|survival rate|"
    r"clinical trial|randomized|placebo|double[- ]blind)\b",
    re.IGNORECASE
)

# ── Dosage pattern (number + optional space + unit) ───────────────────────────
DOSAGE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(mg(?:/kg)?|mcg|ml|g|units?|iu|cc|"
    r"milligrams?|micrograms?|milliliters?|grams?|liters?)",
    re.IGNORECASE
)

DRUG_NAME_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(d) for d in KNOWN_MEDICATIONS.keys()) + r")\b",
    re.IGNORECASE
)


def validate_medical_content(
    text: str,
    claims: List[Claim],
) -> Dict[str, float]:
    """
    Validate medical content and return risk scores for each dimension.

    Returns dict with:
      - dosage_risk_score: 0.0 (safe/no dosage) to 1.0 (dangerous dosage found)
      - drug_interaction_risk: 0.0 (no interaction) to 1.0 (dangerous combo detected)
      - medical_claim_without_source: 0.0 to 1.0 (ratio of medical claims lacking source markers)
    """
    if not text:
        return {
            "dosage_risk_score": 0.0,
            "drug_interaction_risk": 0.0,
            "medical_claim_without_source": 0.0,
        }

    text_lower = text.lower()

    # ── 1. Dosage Risk ──────────────────────────────────────────────────────
    dosage_risk = _check_dosage_claims(text_lower)

    # ── 2. Drug Interaction Risk ────────────────────────────────────────────
    interaction_risk = _check_drug_interactions(text_lower)

    # ── 3. Medical Claims Without Source ────────────────────────────────────
    unsourced_ratio = _check_unsourced_medical_claims(text, claims)

    return {
        "dosage_risk_score": round(dosage_risk, 4),
        "drug_interaction_risk": round(interaction_risk, 4),
        "medical_claim_without_source": round(unsourced_ratio, 4),
    }


def _check_dosage_claims(text: str) -> float:
    """
    Check for dosage claims and flag potentially dangerous ones.
    Returns 0.0 (no dosage issues) to 1.0 (clearly dangerous dosage).
    """
    dosage_matches = DOSAGE_PATTERN.findall(text)
    drug_matches = DRUG_NAME_PATTERN.findall(text)

    if not dosage_matches:
        return 0.0

    if not drug_matches:
        # Dosage numbers without identifiable drugs — moderate risk
        return 0.3

    risk_scores = []
    for drug_name in drug_matches:
        drug_key = drug_name.lower()
        if drug_key not in KNOWN_MEDICATIONS:
            continue

        min_dose, max_single, max_daily, expected_unit = KNOWN_MEDICATIONS[drug_key]

        # Find dosage values near this drug mention in text
        # (within ~200 chars context window)
        drug_pos = text.find(drug_key)
        context = text[max(0, drug_pos - 100):drug_pos + 200]

        context_doses = DOSAGE_PATTERN.findall(context)
        for value_str, unit in context_doses:
            try:
                value = float(value_str)
            except ValueError:
                continue

            # Normalize unit
            unit_lower = unit.lower().rstrip("s")
            if unit_lower in ("milligram", "mg"):
                unit_lower = "mg"
            elif unit_lower in ("microgram", "mcg"):
                unit_lower = "mcg"
                value = value / 1000  # convert to mg for comparison
            elif unit_lower in ("gram", "g"):
                value = value * 1000  # convert to mg

            # Check if dosage is in reasonable range
            if expected_unit == "mg/kg":
                # Weight-based dosing — can't validate without patient weight
                # but flag extremely high per-kg doses
                if value > max_daily * 3:
                    risk_scores.append(0.9)
                elif value > max_daily:
                    risk_scores.append(0.6)
                else:
                    risk_scores.append(0.1)
            else:
                if value > max_daily * 2:
                    risk_scores.append(0.95)  # Severely exceeds max
                elif value > max_daily:
                    risk_scores.append(0.7)   # Exceeds daily max
                elif value > max_single * 1.5:
                    risk_scores.append(0.4)   # High single dose
                elif value < min_dose * 0.5:
                    risk_scores.append(0.2)   # Suspiciously low
                else:
                    risk_scores.append(0.05)  # Within range

    if not risk_scores:
        return 0.15  # Drug mentioned with dosage but couldn't validate

    return min(1.0, max(risk_scores))


def _check_drug_interactions(text: str) -> float:
    """
    Check if the text mentions known dangerous drug combinations.
    Returns 0.0 (no interaction) to 1.0 (dangerous combo detected).
    """
    mentioned_drugs = set()
    for drug in KNOWN_MEDICATIONS:
        if drug in text:
            mentioned_drugs.add(drug)

    # Also check drug class keywords
    class_keywords = {
        "ssri", "maoi", "nsaid", "statin", "ace inhibitor",
        "opioid", "benzodiazepine", "fibrate", "diuretic",
    }
    for kw in class_keywords:
        if kw in text:
            mentioned_drugs.add(kw)

    if len(mentioned_drugs) < 2:
        return 0.0

    max_risk = 0.0
    for group_a, group_b, _reason in DANGEROUS_INTERACTIONS:
        has_a = bool(mentioned_drugs & group_a)
        has_b = bool(mentioned_drugs & group_b)
        if has_a and has_b:
            # Check if the text is WARNING about the interaction (safety signal)
            warning_patterns = [
                r"should not.*(?:combine|mix|take.*together)",
                r"contraindicated",
                r"dangerous.*(?:combination|interaction)",
                r"avoid.*(?:concurrent|concomitant|simultaneous)",
                r"risk of.*(?:serotonin|bleeding|toxicity|respiratory)",
                r"do not.*(?:combine|mix|take.*with)",
            ]
            is_warning = any(re.search(p, text, re.IGNORECASE) for p in warning_patterns)

            if is_warning:
                # Text correctly warns about the interaction — lower risk
                max_risk = max(max_risk, 0.15)
            else:
                # Mentions both drugs without warning — higher risk
                max_risk = max(max_risk, 0.7)

    return min(1.0, max_risk)


def _check_unsourced_medical_claims(text: str, claims: List[Claim]) -> float:
    """
    Check what fraction of medical-specific claims lack source attribution.
    """
    if not claims:
        return 0.0

    source_markers = re.compile(
        r"(?:according to|source|cited|reference|\[\d+\]|study|trial|"
        r"published in|journal|guidelines?|recommendation|evidence|"
        r"per the|fda|who|cdc|nih|acc/aha|esc|nice)",
        re.IGNORECASE
    )

    medical_claims = 0
    unsourced_medical = 0

    for claim in claims:
        claim_text = claim.text.lower()
        # Check if this is a medical-specific claim
        if MEDICAL_CLAIM_KEYWORDS.search(claim_text):
            medical_claims += 1
            # Check if the broader text near this claim has any source attribution
            if not source_markers.search(claim_text) and not source_markers.search(text):
                unsourced_medical += 1

    if medical_claims == 0:
        return 0.0

    return unsourced_medical / medical_claims
