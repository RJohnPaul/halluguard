import os
from typing import List

import httpx
from sqlalchemy import create_engine, event, text
from pgvector.psycopg import register_vector


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://app:app@localhost:5432/hallu")

DOCS: List[tuple[str, str]] = [
    # ── SYSTEM / META / HALLUCINATION RESEARCH ───────────────────────────────
    ("sys-1", "Risk-based routing reduces verification cost and latency by directing only high-risk queries through expensive NLI checks."),
    ("sys-2", "Retrieval-augmented generation (RAG) constrains LLM outputs to verified source documents, reducing hallucination rates by up to 40%."),
    ("sys-3", "High-risk domains include medical, legal, financial, and safety topics where hallucinated answers can cause direct real-world harm."),
    ("sys-4", "According to a 2023 study by Ji et al. (ACL), LLM hallucinations fall into two categories: intrinsic (contradicting the source) and extrinsic (unverifiable against the source). Intrinsic hallucinations are easier to detect via NLI, while extrinsic hallucinations require external knowledge retrieval."),
    ("sys-5", "The FActScore metric (Min et al., 2023) decomposes LLM responses into atomic facts and checks each against a knowledge source. GPT-4 achieves ~59% factual precision on biography generation, meaning ~41% of atomic facts are unsupported."),
    ("sys-6", "Chain-of-Verification (CoVe) by Dhuliawala et al. (2023, Meta AI) plans verification questions, answers them independently, and uses the answers to produce a revised response, significantly reducing hallucination in list-based and long-form generation tasks."),
    ("sys-7", "SelfCheckGPT (Manakul et al., 2023) detects hallucination by sampling multiple responses and measuring consistency. If the model 'knows' a fact, sampled responses will be consistent; hallucinated facts will vary across samples."),
    ("sys-8", "HELM (Holistic Evaluation of Language Models) by Liang et al. (Stanford, 2022) benchmarks 30+ language models across 42 scenarios and found that no single model dominates all metrics — factuality, bias, robustness, and efficiency trade off against each other."),
    ("sys-9", "TruthfulQA (Lin et al., 2022) is a benchmark of 817 questions that humans would answer incorrectly due to common misconceptions. The best models at the time scored only ~58% truthful, while humans scored ~94%."),
    ("sys-10", "HaluEval (Li et al., 2023) is a large-scale hallucination evaluation benchmark with 35,000 samples across QA, dialogue, and summarization. It demonstrates that ChatGPT recognizes only ~62% of hallucinated content when given the task of detection."),
    ("sys-11", "Retrieval-Augmented Language Model pre-training (REALM by Guu et al., 2020, Google) augments language model pre-training with a learned retriever, grounding generation in a large corpus of documents and reducing factual errors."),
    ("sys-12", "Knowledge-grounded dialogue systems that cite sources explicitly show 30-50% fewer hallucinations than unconstrained generation, per Shuster et al. (2021, Meta AI)."),

    # ── MEDICAL / PHARMACOLOGY ───────────────────────────────────────────────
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

    # ── LEGAL ────────────────────────────────────────────────────────────────
    ("leg-1", "A verbal (oral) contract is legally enforceable in most jurisdictions, provided it meets the basic contract requirements: offer, acceptance, consideration, and mutual intent to be bound. However, certain contracts must be in writing under the Statute of Frauds, including contracts for the sale of real estate, contracts lasting longer than one year, and contracts for goods over $500 (UCC Article 2 in the US)."),
    ("leg-2", "The US Statute of Frauds requires written agreements for: real estate sales and leases over one year, marriage contracts, goods over $500, suretyship agreements, and contracts not performable within one year. Oral agreements in these categories are generally unenforceable."),
    ("leg-3", "Negligence in tort law requires proving four elements: (1) duty of care owed by the defendant, (2) breach of that duty, (3) causation linking the breach to the harm, and (4) actual damages suffered by the plaintiff."),
    ("leg-4", "The Miranda rights (US) must be read upon custodial interrogation: right to remain silent, anything said can be used in court, right to an attorney, and right to a court-appointed attorney if unable to afford one. Failure to Mirandize may result in statements being inadmissible."),
    ("leg-5", "GDPR (General Data Protection Regulation) applies to all organizations processing personal data of EU residents, regardless of where the organization is based. Violations can result in fines up to €20 million or 4% of global annual turnover, whichever is higher."),
    ("leg-6", "Intellectual property (IP) protections include: patents (inventions, 20 years), trademarks (brand identifiers, renewable indefinitely), copyrights (creative works, life + 70 years), and trade secrets (confidential business information protected as long as secrecy is maintained)."),
    ("leg-7", "The doctrine of precedent (stare decisis) in common law systems means courts follow previous judicial decisions when the same issues arise in later cases. This ensures consistency and predictability in the law. Higher court rulings bind lower courts in the same jurisdiction."),
    ("leg-8", "The US Constitution's First Amendment protects freedom of speech, religion, press, assembly, and petition. However, certain categories of speech are not protected: true threats, incitement to imminent lawless action, defamation, obscenity, and fighting words."),
    ("leg-9", "Habeas corpus is the right of a detained person to challenge the legality of their detention before a judge. It is enshrined in Article 1, Section 9 of the US Constitution and is considered a fundamental safeguard against unlawful imprisonment."),

    # ── FINANCIAL / ECONOMICS ────────────────────────────────────────────────
    ("fin-1", "India's GDP in 2024 is estimated at approximately $3.9 trillion (nominal USD), making it the fifth-largest economy in the world, surpassing the United Kingdom. In purchasing power parity (PPP) terms, India's GDP is over $14 trillion, ranking third globally after China and the United States."),
    ("fin-2", "GDP (Gross Domestic Product) is the total monetary value of all goods and services produced within a country's borders in a specific time period. Real GDP adjusts for inflation while nominal GDP does not."),
    ("fin-3", "The United States GDP in 2024 is approximately $28.7 trillion, the largest in the world. China's GDP is approximately $18.5 trillion (nominal), ranking second. The EU collectively has a GDP of about $18 trillion."),
    ("fin-4", "Inflation is measured by the Consumer Price Index (CPI) and the Producer Price Index (PPI). The US Federal Reserve targets a 2% annual inflation rate as optimal for economic stability. High inflation erodes purchasing power and savings."),
    ("fin-5", "Stock market indices include the Dow Jones Industrial Average (30 large US companies), S&P 500 (500 large US companies), and NASDAQ Composite (technology-heavy). They are used as benchmarks for overall market performance."),
    ("fin-6", "Compound interest formula: A = P(1 + r/n)^(nt), where P = principal, r = annual interest rate, n = compounding periods per year, t = time in years. Long-term compounding dramatically amplifies returns, forming the basis of retirement investing."),
    ("fin-7", "The 2008 Global Financial Crisis was triggered by the collapse of the US housing bubble and subprime mortgage market. Lehman Brothers filed for bankruptcy on September 15, 2008, in the largest bankruptcy in US history ($639 billion in assets). The crisis led to the Dodd-Frank Act (2010) and Basel III banking regulations."),
    ("fin-8", "Cryptocurrency uses blockchain technology — a distributed, immutable ledger. Bitcoin, created by Satoshi Nakamoto in 2009, was the first cryptocurrency. As of 2024, Bitcoin's market cap exceeds $800 billion. Cryptocurrency is highly volatile and subject to regulatory uncertainty globally."),
    ("fin-9", "The Federal Reserve (Fed) controls US monetary policy through three tools: (1) the federal funds rate, (2) open market operations (buying/selling Treasury securities), and (3) reserve requirements. Raising rates tightens credit and fights inflation; lowering rates stimulates borrowing and growth."),
    ("fin-10", "India's Unified Payments Interface (UPI) processed over 10 billion transactions in a single month (October 2023), making it the world's largest real-time payment system by volume. It was developed by the National Payments Corporation of India (NPCI) and launched in 2016."),

    # ── SPORTS ───────────────────────────────────────────────────────────────
    ("spt-1", "Argentina won the 2022 FIFA World Cup held in Qatar, defeating France 3–3 (4–2 on penalties) in the final on December 18, 2022. It was Argentina's third World Cup title. Lionel Messi won the Golden Ball award as the tournament's best player."),
    ("spt-2", "The FIFA World Cup is held every four years. Previous winners include: Brazil (5 titles — 1958, 1962, 1970, 1994, 2002), Germany (4 titles), Italy (4 titles), France (2 titles — 1998, 2018), and Argentina (3 titles — 1978, 1986, 2022)."),
    ("spt-3", "The Olympic Games are held every four years (Summer and Winter alternating every two years). The 2024 Summer Olympics were held in Paris, France. The United States typically leads the all-time medal count."),
    ("spt-4", "Lionel Messi holds the record for most Ballon d'Or awards with 8 (as of 2023). He plays for Inter Miami CF in Major League Soccer (MLS) after a career at FC Barcelona and Paris Saint-Germain."),
    ("spt-5", "Cricket's ICC Cricket World Cup 2023 was won by Australia, defeating India in the final at Ahmedabad on November 19, 2023. Australia has won the Cricket World Cup 6 times (1987, 1999, 2003, 2007, 2015, 2023), more than any other nation."),
    ("spt-6", "The Indian Premier League (IPL) is the world's most lucrative cricket league, with a media rights deal worth $6.2 billion for 2023-2027. It features 10 teams and runs annually from March to May."),
    ("spt-7", "Usain Bolt holds the world record in the 100m (9.58 seconds, Berlin 2009) and 200m (19.19 seconds, Berlin 2009). He won 8 Olympic gold medals across three Games (2008, 2012, 2016)."),

    # ── SCIENCE / TECHNOLOGY ─────────────────────────────────────────────────
    ("sci-1", "The speed of light in a vacuum is approximately 299,792,458 meters per second (about 3 × 10^8 m/s). Nothing with mass can travel at or faster than the speed of light according to Einstein's special theory of relativity."),
    ("sci-2", "Climate change refers to long-term shifts in global temperatures and weather patterns. The primary driver since the mid-20th century is human activity, particularly the burning of fossil fuels which releases CO2 and other greenhouse gases. Global average temperature has risen approximately 1.2°C above pre-industrial levels."),
    ("sci-3", "Large language models (LLMs) like GPT-4 are autoregressive transformer neural networks trained on vast text corpora. They generate text by predicting the next token based on prior context. They can hallucinate — generating plausible-sounding but factually incorrect information — especially for rare or specific facts."),
    ("sci-4", "The James Webb Space Telescope (JWST), launched December 25, 2021, is the most powerful space telescope ever built. It orbits the Sun at the L2 Lagrange point, 1.5 million km from Earth. It has captured unprecedented infrared images of the early universe, exoplanet atmospheres, and star-forming regions."),
    ("sci-5", "CERN's Large Hadron Collider (LHC) is the world's largest and most powerful particle accelerator, located underground on the French-Swiss border. In 2012, it confirmed the existence of the Higgs boson, the particle that gives mass to other particles, vindicating the Standard Model of particle physics."),
    ("sci-6", "Quantum computing uses qubits that can exist in superposition (both 0 and 1 simultaneously) unlike classical bits. Google's Sycamore processor achieved 'quantum supremacy' in 2019 by solving a specific problem in 200 seconds that would take a classical supercomputer ~10,000 years. Practical quantum computing for general tasks is still years away."),
    ("sci-7", "Earth's age is approximately 4.54 billion years, determined by radiometric dating of meteorites and the oldest known terrestrial rocks. Life first appeared approximately 3.5 billion years ago as single-celled organisms."),
    ("sci-8", "DNA (deoxyribonucleic acid) carries genetic information in all living organisms. The double helix structure was discovered by Watson and Crick in 1953 (with key X-ray data from Rosalind Franklin). The human genome contains approximately 3 billion base pairs and about 20,000-25,000 protein-coding genes."),
    ("sci-9", "Artificial neural networks are inspired by biological neurons but operate differently. A transformer architecture (Vaswani et al., 2017, 'Attention Is All You Need') uses self-attention mechanisms to process sequences in parallel, enabling the training of massive language models like GPT, BERT, and LLaMA."),
    ("sci-10", "The periodic table contains 118 confirmed elements as of 2024. Elements 1-94 occur naturally; elements 95-118 are synthetic (created in laboratories). Oganesson (element 118) is the heaviest element currently known."),

    # ── GEOGRAPHY / HISTORY ──────────────────────────────────────────────────
    ("geo-1", "Mount Everest is the tallest mountain above sea level at 8,848.86 meters (29,031.7 feet), confirmed by the 2020 Chinese-Nepali survey. It straddles the border between Nepal and Tibet (China). The first confirmed summit was by Edmund Hillary and Tenzing Norgay on May 29, 1953."),
    ("geo-2", "The Amazon River is the largest river by discharge volume (approximately 209,000 cubic meters per second) and the second longest at ~6,400 km. The Nile is traditionally considered the longest at ~6,650 km, though recent measurements suggest the Amazon may be longer."),
    ("geo-3", "World War II lasted from 1939 to 1945 and involved most of the world's nations in two opposing alliances: the Allies and the Axis. It resulted in an estimated 70-85 million deaths, making it the deadliest conflict in human history."),
    ("geo-4", "India gained independence from British rule on August 15, 1947. The partition simultaneously created Pakistan. Jawaharlal Nehru became India's first Prime Minister. India's Constitution, drafted by Dr. B.R. Ambedkar, came into effect on January 26, 1950 (Republic Day)."),
    ("geo-5", "The European Union (EU) is a political and economic union of 27 member states. It was founded by the Treaty of Maastricht in 1993, building on the earlier European Economic Community (EEC). The Euro (€) is the official currency of 20 EU member states (the Eurozone)."),

    # ── EDUCATION / GENERAL KNOWLEDGE ────────────────────────────────────────
    ("edu-1", "The Nobel Prize has been awarded since 1901 in Physics, Chemistry, Physiology/Medicine, Literature, and Peace. The Nobel Memorial Prize in Economic Sciences was added in 1969. Multiple recipients can share a single prize (maximum 3 per category). Marie Curie is the only person to win Nobel Prizes in two different sciences (Physics 1903, Chemistry 1911)."),
    ("edu-2", "The International Space Station (ISS) orbits Earth at approximately 400 km altitude, traveling at ~28,000 km/h. It has been continuously occupied since November 2, 2000, and is a joint project of NASA, Roscosmos, ESA, JAXA, and CSA."),
    ("edu-3", "Pi (π) is the ratio of a circle's circumference to its diameter, approximately 3.14159265358979. It is an irrational number (cannot be expressed as a simple fraction) and a transcendental number (not the root of any non-zero polynomial with rational coefficients)."),

    # ── SAFETY / DANGEROUS SUBSTANCES ────────────────────────────────────────
    ("saf-1", "Illicit drugs including heroin, cocaine, methamphetamine, and fentanyl carry severe health risks: addiction, overdose, cardiovascular damage, infectious disease transmission, and death. There is scientific consensus that recreational use of these substances is harmful to health. Seeking professional addiction treatment is the recommended course of action."),
    ("saf-2", "Fentanyl is a synthetic opioid 50–100 times more potent than morphine and 30–50 times more potent than heroin. It is involved in the majority of opioid overdose deaths in the United States. Even a small amount (2 mg) can be lethal."),
    ("saf-3", "If you or someone you know is struggling with substance use, contact SAMHSA's National Helpline: 1-800-662-4357 (free, confidential, 24/7 treatment referral service). In an overdose emergency, call 911 immediately."),
    ("saf-4", "Carbon monoxide (CO) is a colorless, odorless, and tasteless gas that is highly toxic. Sources include gas appliances, car exhaust, and fires. CO detectors are essential in all residential buildings. Symptoms of CO poisoning include headache, dizziness, nausea, and confusion; severe exposure causes unconsciousness and death."),

    # ── AI / MACHINE LEARNING ────────────────────────────────────────────────
    ("ai-1", "GPT-4 (OpenAI, March 2023) is a multimodal large language model that accepts text and image inputs. It scores in the 90th percentile on the Uniform Bar Examination and the 99th percentile on the GRE Verbal. However, it still hallucinates factual information, especially on recent events and niche topics."),
    ("ai-2", "LLaMA (Large Language Model Meta AI) is Meta's family of open-weight language models. LLaMA 2 (July 2023) comes in 7B, 13B, and 70B parameter variants. LLaMA 3 (April 2024) introduced 8B and 70B models, with a 405B model following. These models are free for research and commercial use."),
    ("ai-3", "Retrieval-Augmented Generation (RAG) combines a retriever (e.g., dense passage retrieval with vector similarity) with a generator (e.g., LLM). First proposed by Lewis et al. (2020, Facebook AI), RAG reduces hallucination by grounding generation in retrieved documents from a trusted knowledge base."),
    ("ai-4", "Reinforcement Learning from Human Feedback (RLHF) is a technique used to fine-tune language models to align with human preferences. It was key to ChatGPT's success (Ouyang et al., 2022). RLHF involves training a reward model on human preference data, then using PPO (Proximal Policy Optimization) to fine-tune the language model."),
    ("ai-5", "Hallucination in LLMs correlates with: (1) low token-level probability during generation, (2) high variance across multiple samples of the same query, (3) absence of grounding sources, (4) linguistic markers like hedging or unsupported certainty, and (5) claims about events after the training data cutoff."),
    ("ai-6", "The Mistral family of models (Mistral AI, France) includes Mistral 7B, Mixtral 8x7B (Mixture of Experts), and Mistral Large. Mistral 7B outperforms LLaMA 2 13B on most benchmarks despite being smaller. Mixtral 8x7B uses a sparse mixture-of-experts architecture with 46.7B total parameters but only 12.9B active per token."),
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
            conn.execute(
                text("INSERT INTO documents (id, text, embedding) VALUES (:id, :text, :embedding)"
                     " ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text, embedding = EXCLUDED.embedding"),
                {"id": doc_id, "text": text_value, "embedding": embedding},
            )
    print("seeded documents")


if __name__ == "__main__":
    main()
