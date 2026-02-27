# Proposed Methodology

## Purpose
This methodology defines a multi-agent approach for detecting, scoring, and mitigating hallucinations in generated text, comprising three distinct agents: `Generator`, `Verifier`, and `Critic`.

## Scope
- Inputs: user prompts or documents submitted via UI or API.
- Outputs: generated text, hallucination score, risk labels, and verification artifacts.
- System boundaries: local-first execution with optional external resources only through configured services.

## Agent-Based Design

### 1) Generator Agent
- Primary role: produce candidate responses and structured claims.
- Core operations: answer generation, claim decomposition bootstrap, rewrite candidates.
- Ollama model used: `mistral:7b` (`OLLAMA_GEN_MODEL`).

### 2) Verifier Agent
- Primary role: ground and validate claims against retrieved context/evidence.
- Core operations: retrieval-assisted validation, contradiction detection (NLI), consistency checks.
- Ollama models used:
   - `phi3:medium` for NLI contradiction scoring (`OLLAMA_NLI_MODEL`).
   - `mxbai-embed-large` for semantic similarity and retrieval alignment (`OLLAMA_EMBED_MODEL`).

### 3) Critic Agent
- Primary role: assess output risk, hallucination likelihood, and response readiness.
- Core operations: ensemble signal fusion, uncertainty/risk labeling, delivery decision support.
- Ollama model usage: consumes verifier/generator signals and embedding-based evidence scores (via `mxbai-embed-large`) while applying calibration and risk thresholds.

## Ollama Models Coverage (All Used)
- `mistral:7b` → generation tasks (Generator).
- `phi3:medium` → NLI verification tasks (Verifier).
- `mxbai-embed-large` → retrieval/reranking/semantic consistency (Verifier + Critic signals).

This ensures all configured Ollama models are actively used in the end-to-end pipeline.

## Methodology Overview
1. **Ingestion**
   - Accept input through UI or API routes.
   - Normalize text, capture metadata, and log request context.

2. **Retrieval (Optional)**
   - Retrieve relevant context or evidence.
   - Produce embeddings and ranking scores for candidate passages using `mxbai-embed-large`.

3. **Generation**
   - Generator Agent creates candidate responses with `mistral:7b`.
   - Preserve model parameters and prompt template metadata for traceability.

4. **Claim Decomposition**
   - Break generated text into atomic claims.
   - Record claim boundaries for downstream verification.

5. **Linguistic and Semantic Analysis**
   - Extract linguistic features (hedging, modality, specificity, etc.).
   - Capture semantic similarity between claims and retrieved evidence via `mxbai-embed-large`.

6. **Verification**
   - Verifier Agent validates claims against retrieved evidence or known facts.
   - Run NLI contradiction checks with `phi3:medium`.
   - Flag unsupported, weakly supported, or contradictory claims.

7. **Ensemble Scoring**
   - Critic Agent combines signals from verification, linguistic analysis, and retrieval quality.
   - Produce a calibrated hallucination risk score and label.

8. **Response Assembly**
   - Return generated text, scores, and rationale indicators.
   - Persist results and artifacts for evaluation.

## Data Handling
- Inputs are processed in-memory and persisted only when needed for auditing.
- Database records store outputs, scores, and metadata required for evaluation.

## Evaluation Strategy
- Run evaluation workflows on curated datasets.
- Track precision, recall, and calibration of hallucination detection.
- Compare model versions and scoring thresholds over time.

## Risk Controls
- Provide explicit risk labels and confidence scores.
- Maintain logs for auditability and reproducibility.

## Deliverables
- API responses with scored results.
- Stored evaluation artifacts.
- Repeatable pipeline configuration for deployment.
