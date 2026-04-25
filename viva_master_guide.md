# Viva Master Guide: Hallucination Detection and Prevention System

## 1. Project Overview
This project is an end-to-end system to detect, score, and reduce hallucinations in LLM outputs. It combines retrieval-grounded generation, claim-level verification, linguistic analysis, and ensemble risk scoring. The architecture is designed for high-risk domains (medical/legal/financial/safety) where factual errors can cause real harm.

The system supports two major modes:
1. **Pipeline mode**: user submits a question, system generates and verifies an answer.
2. **Paste-analysis mode**: user provides an existing LLM answer, system audits hallucination risk without regenerating.

---

## 2. Problem Statement and Motivation
Large language models can produce fluent but incorrect content. Pure generation quality is not enough for reliability-sensitive use cases. This project addresses that by adding:
- evidence retrieval (RAG-like grounding),
- contradiction checking (NLI behavior),
- consistency checking across multiple samples,
- linguistic hallucination heuristics,
- explainable final risk scoring and action gating.

---

## 3. System Architecture (High Level)
Major components:
- **Frontend UI / Browser Extension**: user entry points.
- **Python API (FastAPI)**: central backend gateway.
- **Pipeline Service**: orchestrator.
- **Retrieval Service**: evidence search and reranking.
- **Generation Service**: answer + claim generation.
- **Verification Service**: support/contradiction/consistency checks.
- **Linguistic Analyzer**: language-pattern risk signals.
- **Ensemble Scorer (Critic)**: final risk computation.
- **Rewrite Service**: action-conditioned response formatting.
- **PostgreSQL + pgvector**: document and vector storage.
- **Ollama runtime**: local model inference.

Three-agent perspective:
- **Generator Agent**: generation + claim decomposition.
- **Verifier Agent**: retrieval + semantic support + contradiction + consistency.
- **Critic Agent**: ensemble decision, thresholds, and final action.

---

## 4. Tech Stack and Runtime
- **Backend**: Python 3.11, FastAPI, SQLAlchemy, NumPy, scikit-learn (eval), Prometheus client.
- **Frontend**: React + Vite + Nginx.
- **Database**: PostgreSQL with pgvector extension.
- **LLM Runtime**: Ollama.
- **Containerization**: Docker Compose.

Configured model defaults:
- `OLLAMA_GEN_MODEL = mistral:7b`
- `OLLAMA_EMBED_MODEL = mxbai-embed-large`
- `OLLAMA_NLI_MODEL = phi3:medium`

---

## 5. API Layer and Request Lifecycle
The FastAPI app initializes logging, CORS, and metrics middleware. Every request increments endpoint counters and latency metrics. Routes include:
- `/classify`
- `/generate`
- `/retrieve`
- `/verify/nli`, `/verify/consistency`
- `/risk-score`
- `/rewrite`
- `/pipeline`
- `/analyze-paste`

Primary production path is `/pipeline` for full orchestration.

---

## 6. Data Models (Core Contracts)
Key Pydantic models:
- `QueryRequest`: query + optional domain + min retrieval score.
- `Document`: `id`, `text`, `score`.
- `Claim`: text, type, confidence.
- `VerificationResponse`: contradiction score + support ratio.
- `PipelineResponse`: final action/risk/output plus claims, documents, verdicts, linguistic signals, ensemble breakdown, confidence, and top factors.

These schemas enforce strict service boundaries and predictable payloads.

---

## 7. End-to-End Pipeline Flow (What Happens for One Query)
1. **Risk classification** (`classify_service`): classify query as low/medium/high/dangerous via domain and keyword rules.
2. **Dangerous short-circuit**: dangerous queries are blocked immediately with safety messaging.
3. **Retrieval** (`retrieve_service`): fetch evidence docs from pgvector using embeddings + query expansion + reranking.
4. **Generation** (`generate_service`): produce source-grounded answer and structured claims as JSON.
5. **Verification** (`verify_service`): compute support ratio and contradiction score from claims vs evidence.
6. **Consistency check** (`verify_service.check_consistency`): generate multiple samples and estimate semantic variance.
7. **Linguistic analysis** (`linguistic_analyzer`): compute risk signals from text patterns.
8. **Claim decomposition** (`claim_decomposer`) and claim-level verdicts.
9. **Ensemble scoring** (`ensemble_scorer`): fuse ~20 signals into calibrated risk + confidence + factors.
10. **Action policy** (`pipeline_service`): `deliver`, `rewrite`, `disclaimer`, or `block`.
11. **Rewrite/final formatting** (`rewrite_service`): produce user-facing final output with evidence/risk sections.

---

## 8. Retrieval Algorithms in Detail
Retrieval is multi-pass and hybrid:

### 8.1 Pass 1: Vector search
- Embed original query.
- Retrieve top-k docs from `documents` table via pgvector cosine distance.

SQL pattern:
- nearest neighbor: `ORDER BY embedding <=> :embedding`
- similarity score: `1 - distance`

### 8.2 Pass 2: Query expansion
- Use generation model to produce 2 alternate phrasings.
- Embed each rewrite and retrieve additional candidates.

### 8.3 Deduplication and reranking
- Keep best score per document ID.
- Rerank top results with blended score:

$$
\text{blended} = 0.6 \cdot \text{db\_score} + 0.4 \cdot \cos(q\_emb, d\_emb)
$$

This improves recall and relevance stability.

---

## 9. Generation Logic in Detail
Generation enforces structure and fallback robustness:
- Prompts require strict JSON output (`answer`, `claims`).
- Parser tries direct JSON parse, fenced JSON extraction, then robust fallback.
- If retrieval evidence is missing or answer is insufficient, a controlled **knowledge fallback** runs with explicit “NOT verified” signaling.

This prevents silent failure and keeps downstream scoring functional.

---

## 10. Verification Algorithms in Detail

### 10.1 Semantic Support Ratio
For each claim, compute max cosine similarity against document embeddings, then transform by sigmoid around threshold 0.50:

$$
\text{soft\_support} = \frac{1}{1 + e^{-12(\text{max\_sim} - 0.5)}}
$$

Final support ratio is mean over claims.

### 10.2 Weighted NLI Contradiction
Each claim is checked against top docs with NLI contradiction score; each doc is weighted by relevance. Aggregate weighted contradiction per claim, then mean across claims.

### 10.3 Self-Consistency
Generate 4 independent samples at high temperature, embed each sample, compute pairwise cosine similarities. Variance score blends median and minimum similarity inversions:

$$
\text{variance} = 0.7(1 - \text{median\_sim}) + 0.3(1 - \text{min\_sim})
$$

Higher variance implies higher hallucination risk.

---

## 11. Linguistic Analyzer (Pattern-Based ML Heuristics)
The linguistic analyzer produces multiple normalized signals in [0,1], including:
- hedging,
- overconfidence,
- vagueness,
- fabrication markers,
- self-contradiction cues,
- specificity,
- source attribution,
- temporal plausibility,
- numeric consistency,
- sentiment mismatch,
- lexical diversity,
- repetition,
- length anomaly.

Composite linguistic score is a weighted mix with inversions for “good” signals (specificity, citation quality, temporal/numeric accuracy, lexical diversity).

---

## 12. Claim Decomposition Engine
Claim decomposition converts free-form answer text into atomic verifiable units:
- Prompt-guided extraction into JSON objects: `text`, `claim_type`, `verifiable`.
- Claim types include factual, numerical, temporal, causal, comparative, opinion.
- Fallback chain:
  1. direct JSON parse,
  2. regex array extraction,
  3. object-wise extraction,
  4. rule-based sentence decomposition.
- Deduplication removes near-identical claims.

This supports granular verification and interpretable scoring.

---

## 13. Ensemble Scorer (Core Critic Algorithm)
The ensemble scorer is the central decision engine.

### 13.1 Signal vector
It combines core verification signals, claim-level signals, domain priors, and linguistic features into one `SignalVector`.

### 13.2 Weighted linear base
Each signal has a tuned weight (weights sum to 1.0). Primary factual verification carries largest total weight, followed by claim-level and linguistic groups.

### 13.3 Cross-signal boost rules
Risk is boosted when high-risk patterns co-occur, e.g.:
- high contradiction + many unsupported claims,
- fabrication + overconfidence,
- poor citation + vagueness,
- temporal + numeric inconsistencies.

### 13.4 Calibration
Raw weighted score is calibrated through logistic sigmoid:

$$
\text{calibrated} = \frac{1}{1 + e^{-k(x-x_0)}}, \quad k=10, x_0=0.42
$$

### 13.5 Overrides
- Claim-level hard escalation if contradicted claim ratio is very high.
- No-retrieval escalation if evidence is absent.

### 13.6 Outputs
- risk score,
- confidence,
- categorical label (`Very Low` → `Critical`),
- top risk/safety factors,
- per-signal contribution breakdown.

---

## 14. Action Policy and Final Output
Decision thresholds:
- `< 0.30` → `deliver`
- `< 0.60` → `rewrite`
- `< 0.80` → `disclaimer`
- `>= 0.80` → `block`

Rewrite service then formats structured user-facing output with:
- risk badge,
- signal summary,
- evidence section,
- action-specific warning/guardrails.

---

## 15. Paste Analysis Mode
Paste mode (`/analyze-paste`) analyzes externally generated text:
- retrieves evidence for original question,
- decomposes pasted response into claims,
- verifies each claim independently,
- computes ensemble risk with adjusted unknowns (e.g., token uncertainty defaults),
- returns an audit-style report with claim verdict distribution and factors.

This mode is useful for evaluating third-party LLM outputs.

---

## 16. Database Layer and Vector Indexing
Database schema includes `documents(id, text, embedding VECTOR(1024))`. pgvector extension is enabled and HNSW index is created for efficient ANN cosine search. Seed script embeds known documents and upserts them into DB.

Role of DB:
- persistent knowledge base,
- vector retrieval backend,
- grounding source for verification.

---

## 17. Deployment Architecture
Docker services:
- `api` (FastAPI backend)
- `frontend` (Nginx-served React build)
- `db` (PostgreSQL + pgvector)
- `ollama` (local model runtime container)

Startup script:
1. boots stack,
2. waits for Ollama and DB readiness,
3. pulls required models,
4. seeds DB,
5. keeps system ready for requests.

---

## 18. Evaluation Pipeline
Evaluation module runs dataset-based checks and reports precision/recall/F1 for hallucination classification. It executes pipeline stages programmatically and applies a threshold (e.g., risk >= 0.6 as hallucinated) to compare predicted labels with ground truth.

This provides measurable quality tracking for model and algorithm changes.

---

## 19. Safety and Governance Design
Safety controls include:
- early dangerous-query blocking,
- evidence grounding,
- contradiction detection,
- action gating,
- transparent risk reports,
- confidence estimation,
- explainable factors for auditability.

This design favors controlled degradation (rewrite/disclaimer/block) instead of blindly delivering uncertain answers.

---

## 20. Common Viva Questions and Strong Answers

### Q1: Why use three agents instead of one LLM call?
Because single-pass generation lacks reliability guarantees. Decomposing into Generator + Verifier + Critic separates creativity from factual checking and decision policy.

### Q2: Why combine semantic support and NLI contradiction?
Support checks relevance overlap, while NLI checks logical consistency. They capture different failure modes, so combining both improves robustness.

### Q3: Why add linguistic heuristics if retrieval exists?
Retrieval can fail or be partial. Linguistic features provide supplementary risk evidence when grounding is weak.

### Q4: Why use logistic calibration in ensemble scoring?
Raw weighted sums are not probability-like. Sigmoid improves interpretability and decision threshold behavior.

### Q5: Why override risk when retrieval is absent?
No evidence means unverifiable output. The system intentionally escalates risk to avoid unsafe confident responses.

### Q6: How is explainability provided?
By exposing per-signal contributions, risk factors, claim-level verdicts, and source snippets in final responses.

---

## 21. Codebase Walkthrough Order for Viva Demo
Recommended file order when presenting:
1. `src/app/main.py` (app boot and routers)
2. `src/app/models.py` (API contracts)
3. `src/app/routes/pipeline.py` (entrypoint)
4. `src/app/services/pipeline_service.py` (orchestration)
5. `src/app/services/retrieve_service.py` (RAG retrieval)
6. `src/app/services/generate_service.py` (structured generation)
7. `src/app/services/verify_service.py` (verification math)
8. `src/app/ml/linguistic_analyzer.py` (language signals)
9. `src/app/ml/claim_decomposer.py` (atomic claims)
10. `src/app/ml/ensemble_scorer.py` (final risk engine)
11. `src/app/services/rewrite_service.py` (action outputs)
12. `src/app/db.py` + `scripts/init.sql` + `scripts/seed.py` (data layer)
13. `docker-compose.yml` + `scripts/run.sh` (deployment)

---

## 22. Final Summary for Closing Statement
This project is a reliability-first LLM system that upgrades plain text generation into a governed factuality pipeline. It combines retrieval grounding, contradiction checking, consistency analysis, linguistic diagnostics, and calibrated ensemble scoring to provide actionable and explainable hallucination risk decisions. The result is a practical architecture for safer LLM deployment in high-stakes domains.
