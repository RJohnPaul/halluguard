# Code Flow for Architecture Diagram

This document captures the actual runtime code flow so you can build an architecture diagram directly from implementation.

## 1) Application Entry and Routing

### Entry point
- `src/app/main.py`
  - Creates FastAPI app
  - Applies CORS middleware
  - Applies metrics middleware (`REQUEST_COUNT`, `REQUEST_LATENCY`)
  - Registers routers:
    - `/classify`
    - `/generate`
    - `/retrieve`
    - `/verify/*`
    - `/risk-score`
    - `/rewrite`
    - `/pipeline`
    - `/analyze-paste`

### Pipeline route
- `src/app/routes/pipeline.py`
  - `POST /pipeline` → `run_pipeline(request)`
  - `POST /analyze-paste` → `analyze_paste(request)`

---

## 2) End-to-End `/pipeline` Code Flow

Source: `src/app/services/pipeline_service.py`

1. **Classify input**
   - `classify_query(request)`
   - If risk is `dangerous` → immediate hard block (`action = block`) and return.

2. **Retrieve evidence**
   - `retrieve_documents(request)`
   - Multi-pass retrieval + reranking using embeddings.

3. **Generate answer + claims**
   - `generate_answer(request, retrieval.documents)`
   - If no docs or insufficient grounded answer, fallback to model-knowledge generation.

4. **Verify generated claims**
   - `verify_claims(VerificationRequest(...))`
   - Computes:
     - `support_ratio`
     - `contradiction_score`

5. **Check answer consistency**
   - `check_consistency(request)`
   - Multi-sample generation + embedding similarity variance.

6. **Linguistic analysis**
   - `LinguisticAnalyzer.analyze(generation.answer)`
   - Produces linguistic risk/safety signals.

7. **Claim decomposition + claim-level verdicts**
   - `decompose_claims(generation.answer)`
   - `_verify_individual_claims(...)` for claim verdicts where available.

8. **Ensemble risk scoring (Critic logic)**
   - Build `SignalVector`
   - `compute_ensemble(sv)`
   - Returns:
     - `risk_score`
     - `risk_label`
     - `confidence`
     - `top_risk_factors`
     - `top_safety_factors`

9. **Action selection**
   - `risk_score < 0.30` → `deliver`
   - `< 0.60` → `rewrite`
   - `< 0.80` → `disclaimer`
   - `>= 0.80` → `block`

10. **Rewrite/final response formatting**
    - `rewrite_answer(RewriteRequest(...))`
    - Return `PipelineResponse` with output, evidence, claims, and full scoring breakdown.

---

## 3) Three-Agent Mapping (for Diagram)

## Generator Agent
- Primary code paths:
  - `generate_service.generate_answer`
  - `ollama_client.generate`
- Model used:
  - `OLLAMA_GEN_MODEL` (default: `mistral:7b`)
- Outputs:
  - candidate answer
  - structured claims

## Verifier Agent
- Primary code paths:
  - `retrieve_service.retrieve_documents`
  - `verify_service.verify_claims`
  - `verify_service.check_consistency`
  - `ollama_client.classify_nli`
  - `ollama_client.embed`
- Models used:
  - `OLLAMA_EMBED_MODEL` (default: `mxbai-embed-large`)
  - `OLLAMA_NLI_MODEL` (default: `phi3:medium`)
- Outputs:
  - support ratio
  - contradiction score
  - variance score
  - claim-level support/contradiction indicators

## Critic Agent
- Primary code paths:
  - `pipeline_service.run_pipeline`
  - `ml/ensemble_scorer.compute_ensemble`
  - `ml/linguistic_analyzer.LinguisticAnalyzer`
  - `rewrite_service.rewrite_answer` (action-conditioned finalization)
- Inputs:
  - generator outputs
  - verifier outputs
  - linguistic signals
- Outputs:
  - risk score, risk label, confidence
  - action: `deliver|rewrite|disclaimer|block`

---

## 4) Retrieval Subflow

Source: `src/app/services/retrieve_service.py`

1. Embed original query (`embed`) and vector-search in DB (`search_documents`).
2. Expand query with LLM rewrites (`generate`) and repeat retrieval.
3. Deduplicate by document id, keep highest score.
4. Re-rank top docs using cross-embedding cosine.
5. Return top documents above threshold.

Data store involved:
- PostgreSQL + pgvector (`src/app/db.py`)

---

## 5) Ollama Model Call Points

Source: `src/app/services/ollama_client.py`

- `embed(text)`
  - Endpoint: `POST /api/embeddings`
  - Model: `OLLAMA_EMBED_MODEL`

- `generate(prompt, temperature)`
  - Endpoint: `POST /api/generate`
  - Model: `OLLAMA_GEN_MODEL`

- `classify_nli(premise, hypothesis)`
  - Endpoint: `POST /api/generate`
  - Model: `OLLAMA_NLI_MODEL`
  - Output parsed into contradiction score.

---

## 6) Diagram Edges (Copy-Paste Checklist)

Use these directed edges to draw architecture flow:

- User/UI → FastAPI Router
- FastAPI Router → Pipeline Route (`/pipeline`)
- Pipeline Route → Classifier
- Classifier → (Dangerous?) → Immediate Block Response
- Classifier → Retrieval Service
- Retrieval Service ↔ Ollama Embedding Model
- Retrieval Service ↔ PostgreSQL/pgvector
- Retrieval Service → Generator Service
- Generator Service ↔ Ollama Generation Model
- Generator Service → Verifier Service
- Verifier Service ↔ Ollama NLI Model
- Verifier Service ↔ Ollama Embedding Model
- Verifier Service → Critic/Ensemble Scorer
- Linguistic Analyzer → Critic/Ensemble Scorer
- Critic/Ensemble Scorer → Action Decision
- Action Decision → Rewrite Service
- Rewrite Service ↔ Ollama Generation Model
- Final Response → API Response → UI

---

## 7) Mermaid (Architecture-Level)

```mermaid
flowchart LR
    U[User / Frontend / Extension] --> API[FastAPI App]
    API --> PR[/POST /pipeline/]

    PR --> CLS[Classifier]
    CLS -->|dangerous| BLK[Block Response]
    CLS -->|safe/medium/high| RET[Retrieval Service]

    RET --> EMB[(Ollama Embedding\n`mxbai-embed-large`)]
    RET --> DB[(PostgreSQL + pgvector)]
    RET --> GEN[Generator Service]

    GEN --> GLLM[(Ollama Generation\n`mistral:7b`)]
    GEN --> VER[Verifier Service]

    VER --> NLI[(Ollama NLI\n`phi3:medium`)]
    VER --> EMB
    VER --> CONS[Consistency Check]

    GEN --> LING[Linguistic Analyzer]
    VER --> CRIT[Critic / Ensemble Scorer]
    CONS --> CRIT
    LING --> CRIT

    CRIT --> DEC{Action Thresholds}
    DEC -->|deliver| OUT[Final Output]
    DEC -->|rewrite/disclaimer| REW[Rewrite Service]
    REW --> GLLM
    REW --> OUT

    OUT --> API
    API --> U
```

---

## 8) Mermaid (Sequence-Level)

```mermaid
sequenceDiagram
    participant UI as Frontend
    participant API as /pipeline
    participant RET as Retrieval
    participant GEN as Generator
    participant VER as Verifier
    participant CRT as Critic
    participant OLL as Ollama
    participant DB as PostgreSQL

    UI->>API: QueryRequest
    API->>API: classify_query()

    API->>RET: retrieve_documents()
    RET->>OLL: embed(query) [mxbai-embed-large]
    RET->>DB: search_documents(vector)
    RET->>OLL: generate(expanded queries) [mistral:7b]
    RET-->>API: documents

    API->>GEN: generate_answer(query, documents)
    GEN->>OLL: generate(answer+claims) [mistral:7b]
    GEN-->>API: answer, claims

    API->>VER: verify_claims(claims, documents)
    VER->>OLL: classify_nli(...) [phi3:medium]
    VER->>OLL: embed(...) [mxbai-embed-large]
    VER-->>API: support_ratio, contradiction_score

    API->>VER: check_consistency(query)
    VER->>OLL: generate x4 + embed x4
    VER-->>API: variance_score

    API->>CRT: compute_ensemble(signals)
    CRT-->>API: risk_score, action

    API->>API: rewrite_answer(action)
    API-->>UI: PipelineResponse
```
