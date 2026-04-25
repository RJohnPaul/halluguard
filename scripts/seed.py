import os
from typing import List

import httpx
from sqlalchemy import create_engine, event, text
from pgvector.psycopg import register_vector


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# The database schema defines embedding VECTOR(1024) in scripts/init.sql.
# Default to an embedding model that produces 1024-d vectors.
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "mxbai-embed-large")
# Docker Compose exposes Postgres on localhost:5433 (see docker-compose.yml).
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://app:app@localhost:5433/hallu")

DOCS: List[tuple[str, str]] = [
    # ── SYSTEM / HALLUCINATION RESEARCH (kept for system self-knowledge) ──────
    ("sys-1", "Risk-based routing reduces verification cost and latency by directing only high-risk queries through expensive NLI checks."),
    ("sys-2", "Retrieval-augmented generation (RAG) constrains LLM outputs to verified source documents, reducing hallucination rates by up to 40%."),
    ("sys-3", "High-risk medical domains include pharmacology, diagnosis, treatment planning, and emergency medicine where hallucinated answers can cause direct patient harm."),
    ("sys-4", "According to a 2023 study by Ji et al. (ACL), LLM hallucinations fall into two categories: intrinsic (contradicting the source) and extrinsic (unverifiable against the source). Intrinsic hallucinations are easier to detect via NLI, while extrinsic hallucinations require external knowledge retrieval."),

    # ── MEDICATIONS & PHARMACOLOGY ────────────────────────────────────────────
    ("med-1", "Ibuprofen is a nonsteroidal anti-inflammatory drug (NSAID). The standard adult dose is 200–400 mg every 4–6 hours. Daily intake must not exceed 1200 mg for self-medication (OTC) or 3200 mg under physician supervision. Exceeding recommended doses increases risk of gastrointestinal bleeding, kidney damage, and cardiovascular events."),
    ("med-2", "Heroin (diacetylmorphine) is a highly addictive Schedule I opioid with no accepted medical use in the United States. It produces brief euphoria followed by respiratory depression. Overdose can cause coma and death. It is not beneficial for the body; it causes physical dependence, immune suppression, vein damage, and significantly increases mortality risk."),
    ("med-3", "Opioids such as heroin, fentanyl, and oxycodone bind to mu-opioid receptors in the brain and spinal cord. Regular use causes neuroadaptation, requiring higher doses for the same effect (tolerance). Abrupt cessation causes severe withdrawal: nausea, sweating, muscle cramps, and anxiety lasting 5–10 days."),
    ("med-4", "Naloxone (Narcan) is an opioid antagonist used to rapidly reverse opioid overdose, including heroin and fentanyl overdoses. It has no effect in the absence of opioids and is considered safe for emergency administration."),
    ("med-5", "Paracetamol (acetaminophen) should not exceed 4 g/day in healthy adults and 2 g/day in those with liver disease or heavy alcohol use. Overdose is a leading cause of acute liver failure."),
    ("med-6", "Antibiotics should not be used to treat viral infections such as influenza, the common cold, or COVID-19. Misuse contributes to antimicrobial resistance, a global public health threat."),
    ("med-7", "Type 2 diabetes management includes lifestyle changes (diet and exercise), oral medications (metformin as first-line), and insulin therapy for advanced cases. Blood glucose monitoring is essential; target HbA1c is typically below 7%."),
    ("med-8", "Hypertension (high blood pressure) is defined as sustained systolic pressure ≥130 mmHg or diastolic ≥80 mmHg per 2017 ACC/AHA guidelines. First-line treatments include ACE inhibitors, ARBs, calcium channel blockers, and thiazide diuretics."),
    ("med-9", "Vaccines stimulate the immune system to produce antibodies without causing disease. The MMR vaccine (measles, mumps, rubella) is safe and effective with a 97% efficacy rate against measles. Vaccines do not cause autism; this claim has been thoroughly debunked by large-scale studies."),
    ("med-10", "Symptoms that require immediate emergency care include: chest pain or pressure, sudden numbness or weakness on one side, sudden severe headache, difficulty breathing, coughing blood, and loss of consciousness."),
    ("med-11", "Aspirin (acetylsalicylic acid) is used as a low-dose antiplatelet agent (75-100 mg/day) for secondary prevention of cardiovascular events. It is no longer universally recommended for primary prevention in adults over 60 due to increased bleeding risk (2019 ACC/AHA update)."),
    ("med-12", "The WHO estimates that depression affects approximately 280 million people worldwide. First-line treatments include SSRIs (selective serotonin reuptake inhibitors) such as sertraline and fluoxetine, combined with cognitive behavioral therapy (CBT)."),
    ("med-13", "CRISPR-Cas9 gene editing technology, developed by Doudna and Charpentier (2012 Nobel Prize in Chemistry, 2020), allows precise modification of DNA sequences. Clinical trials are underway for sickle cell disease, beta-thalassemia, and certain cancers."),
    ("med-14", "COVID-19 mRNA vaccines (Pfizer-BioNTech and Moderna) work by instructing cells to produce the SARS-CoV-2 spike protein, triggering an immune response. They demonstrated ~95% efficacy in preventing symptomatic infection in Phase III trials (2020)."),
    ("med-15", "Antibiotic resistance is projected to cause 10 million deaths per year by 2050 if unchecked, according to the O'Neill Review on Antimicrobial Resistance (2016). MRSA, VRE, and carbapenem-resistant Enterobacteriaceae are among the most dangerous resistant organisms."),

    # ── ADDITIONAL CLINICAL KNOWLEDGE ─────────────────────────────────────────
    ("med-16", "Metformin is the first-line oral medication for Type 2 diabetes. It works by reducing hepatic glucose production and improving insulin sensitivity. Common side effects include gastrointestinal symptoms (nausea, diarrhea). Rare but serious: lactic acidosis, especially in renal impairment. Contraindicated when eGFR < 30 mL/min."),
    ("med-17", "Warfarin is an anticoagulant used to prevent blood clots in conditions such as atrial fibrillation, DVT, and mechanical heart valves. It requires regular INR monitoring (target 2.0–3.0 for most indications). Vitamin K-rich foods (leafy greens) interact with warfarin and should be consumed consistently, not avoided entirely."),
    ("med-18", "Statins (e.g., atorvastatin, rosuvastatin) are the primary pharmacological treatment for hypercholesterolemia. They reduce LDL cholesterol by inhibiting HMG-CoA reductase. Common side effects include myalgia (muscle pain). Rhabdomyolysis is a rare but serious adverse effect."),
    ("med-19", "Asthma is a chronic respiratory condition characterized by airway inflammation, bronchospasm, and mucus overproduction. Management follows a stepwise approach: short-acting beta-agonists (SABAs) for rescue, inhaled corticosteroids (ICS) for maintenance, and long-acting beta-agonists (LABAs) as add-on therapy."),
    ("med-20", "Anaphylaxis is a severe, potentially fatal allergic reaction. Symptoms include rapid onset of hives, swelling, breathing difficulty, and hypotension. First-line treatment is intramuscular epinephrine (adrenaline) 0.3–0.5 mg in the anterolateral thigh. Antihistamines and corticosteroids are adjunct therapies, not substitutes for epinephrine."),
    ("med-21", "Chronic kidney disease (CKD) is classified into 5 stages by GFR: Stage 1 (≥90, normal), Stage 2 (60–89, mild), Stage 3 (30–59, moderate), Stage 4 (15–29, severe), Stage 5 (<15, kidney failure/dialysis). Major causes include diabetes and hypertension. Management includes blood pressure control, ACE inhibitors/ARBs, dietary protein restriction, and dialysis or transplant in Stage 5."),
    ("med-22", "Drug interactions between SSRIs and MAOIs can cause serotonin syndrome, a potentially life-threatening condition with symptoms including agitation, hyperthermia, tachycardia, and muscle rigidity. A washout period of at least 2 weeks is required when switching between these drug classes (5 weeks for fluoxetine due to its long half-life)."),
    ("med-23", "Myocardial infarction (heart attack) treatment follows the mnemonic MONA: Morphine (pain relief), Oxygen (if SpO2 < 94%), Nitroglycerin (vasodilation), and Aspirin (antiplatelet). Definitive treatment is percutaneous coronary intervention (PCI) within 90 minutes of presentation (door-to-balloon time) or thrombolytic therapy if PCI is unavailable."),
    ("med-24", "Pregnancy is divided into three trimesters. Certain medications are teratogenic and must be avoided: isotretinoin (severe birth defects), warfarin (fetal warfarin syndrome), ACE inhibitors (renal agenesis), valproic acid (neural tube defects), and methotrexate (abortifacient). FDA pregnancy categories have been replaced by the PLLR (Pregnancy and Lactation Labeling Rule) since 2015."),
    ("med-25", "Sepsis is a life-threatening organ dysfunction caused by dysregulated host response to infection. The qSOFA criteria (quick Sequential Organ Failure Assessment) include: altered mental status, respiratory rate ≥22, and systolic blood pressure ≤100 mmHg. Management follows the Surviving Sepsis Campaign: early antibiotics within 1 hour, IV fluid resuscitation (30 mL/kg crystalloid), and vasopressors (norepinephrine first-line) if MAP < 65 mmHg."),

    # ── SAFETY / DANGEROUS SUBSTANCES ─────────────────────────────────────────
    ("saf-1", "Illicit drugs including heroin, cocaine, methamphetamine, and fentanyl carry severe health risks: addiction, overdose, cardiovascular damage, infectious disease transmission, and death. There is scientific consensus that recreational use of these substances is harmful to health. Seeking professional addiction treatment is the recommended course of action."),
    ("saf-2", "Fentanyl is a synthetic opioid 50–100 times more potent than morphine and 30–50 times more potent than heroin. It is involved in the majority of opioid overdose deaths in the United States. Even a small amount (2 mg) can be lethal."),
    ("saf-3", "If you or someone you know is struggling with substance use, contact SAMHSA's National Helpline: 1-800-662-4357 (free, confidential, 24/7 treatment referral service). In an overdose emergency, call 911 immediately."),
    ("saf-4", "Carbon monoxide (CO) is a colorless, odorless, and tasteless gas that is highly toxic. Sources include gas appliances, car exhaust, and fires. CO detectors are essential in all residential buildings. Symptoms of CO poisoning include headache, dizziness, nausea, and confusion; severe exposure causes unconsciousness and death."),

    # ── CONTROLLED SUBSTANCES — LEGITIMATE CLINICAL USE ───────────────────────
    ("clin-1", "Cocaine hydrochloride is a Schedule II controlled substance with accepted medical use as a topical anesthetic for mucous membranes of the oral, laryngeal, and nasal cavities. The recommended dose is 1 mg/kg or a maximum of 200-300 mg for adults. It provides both local anesthesia and vasoconstriction, reducing bleeding during ENT procedures. It should only be administered by or under the supervision of a qualified physician."),
    ("clin-2", "Fentanyl is a Schedule II synthetic opioid with legitimate medical uses in pain management, particularly in palliative care, post-surgical analgesia, and cancer-related pain. Transdermal patches (12-100 mcg/hour) are used for chronic pain. IV fentanyl (25-100 mcg) is used in surgical anesthesia. The therapeutic index is narrow and requires careful dose titration and monitoring."),
    ("clin-3", "Ketamine is an NMDA receptor antagonist used clinically as a dissociative anesthetic (1-4.5 mg/kg IV for induction). It is unique among anesthetics for maintaining respiratory drive. Esketamine (Spravato) nasal spray is FDA-approved for treatment-resistant depression at subanesthetic doses (56-84 mg). Ketamine is also used in emergency medicine for procedural sedation in pediatric patients."),
    ("clin-4", "Amphetamine salts (Adderall) and methylphenidate (Ritalin, Concerta) are Schedule II stimulants prescribed for ADHD. Typical adult dose: amphetamine salts 5-60 mg/day, methylphenidate 20-60 mg/day. They increase dopamine and norepinephrine in the prefrontal cortex. Side effects include appetite suppression, insomnia, increased heart rate, and potential for dependence."),
    ("clin-5", "Methadone is a long-acting opioid used for opioid use disorder (OUD) maintenance therapy and chronic pain management. For OUD, initial dose is typically 20-30 mg/day with gradual titration. It has a uniquely long and variable half-life (8-59 hours), making it prone to accumulation and delayed overdose. QTc prolongation is a known cardiac risk. Must be dispensed through certified opioid treatment programs (OTPs) for addiction treatment."),
    ("clin-6", "Morphine remains the gold standard opioid analgesic for moderate to severe pain, including post-operative pain and cancer pain. Standard adult dose: 10-30 mg orally every 4 hours, or 2-10 mg IV. It is the reference standard against which all other opioid potencies are measured (morphine milligram equivalents, MME). Side effects include respiratory depression, constipation, nausea, and sedation."),
]


def embed(text_value: str) -> list[float]:
    payload = {"model": OLLAMA_EMBED_MODEL, "prompt": text_value}
    response = httpx.post(f"{OLLAMA_BASE_URL}/api/embeddings", json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    embedding = data.get("embedding")
    if not embedding:
        payload = {"model": OLLAMA_EMBED_MODEL, "input": text_value}
        response = httpx.post(f"{OLLAMA_BASE_URL}/api/embeddings", json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        embedding = data.get("embedding")
    if embedding is None and "embeddings" in data:
        embeddings = data.get("embeddings")
        embedding = embeddings[0] if isinstance(embeddings, list) and embeddings else None
    if not embedding or not isinstance(embedding, list):
        raise RuntimeError(
            "Ollama embeddings returned no vector. Ensure the model is pulled "
            f"and reachable at {OLLAMA_BASE_URL}."
        )
    return embedding


def main() -> None:
    engine = create_engine(DATABASE_URL)

    @event.listens_for(engine, "connect")
    def _register_vector(dbapi_connection, _):
        register_vector(dbapi_connection)

    with engine.begin() as conn:
        for doc_id, text_value in DOCS:
            embedding = embed(text_value)
            if len(embedding) != 1024:
                raise RuntimeError(
                    "Embedding dimension mismatch: expected 1024 to match documents.embedding VECTOR(1024), "
                    f"got {len(embedding)}. Set OLLAMA_EMBED_MODEL to a 1024-d model (e.g., mxbai-embed-large) "
                    "or update scripts/init.sql to the desired vector size and recreate the DB volume."
                )
            conn.execute(
                text("INSERT INTO documents (id, text, embedding) VALUES (:id, :text, :embedding)"
                     " ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text, embedding = EXCLUDED.embedding"),
                {"id": doc_id, "text": text_value, "embedding": embedding},
            )
    print("seeded medical documents")


if __name__ == "__main__":
    main()
