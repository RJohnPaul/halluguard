# B.Tech -Minor - Research Project (1) (2).docx - Section-Wise Content

This file is prepared exactly with the required section structure and numbering.

## 1 INTRODUCTION

### 1.1 Introduction to Project

HalluGuard is a medical hallucination detection and mitigation framework designed for safer usage of Large Language Models (LLMs) in high-stakes healthcare contexts. The project addresses the gap between fluent AI-generated language and factual clinical reliability. HalluGuard follows a multi-agent architecture consisting of Generator, Verifier, and Critic components, where each unit has a dedicated responsibility in producing, validating, and scoring responses.

The system has been implemented as a practical engineering stack using FastAPI backend services, PostgreSQL with pgvector retrieval, Ollama-hosted local models, a React monitoring dashboard, and a browser extension workflow. The project is designed to be auditable, reproducible, and deployment-friendly in local environments.

### 1.2 Problem Statement and Description

Modern LLMs can generate responses that sound medically correct while containing unsupported, contradictory, or unsafe information. In healthcare, this issue is critical because errors may involve dosage, contraindications, or interaction instructions that directly affect patient safety.

The key problem is to build an end-to-end framework that can detect hallucination risk in real time and enforce safety actions (deliver, rewrite, disclaimer, or block) without sacrificing usability. The system must balance factual grounding, explainability, and latency.

### 1.3 Motivation

The project is motivated by the following practical observations:

- Prompt tuning alone does not provide sufficient factual guarantees in medical queries.
- Single-signal checks (for example only contradiction or only retrieval confidence) miss multi-dimensional hallucination patterns.
- Blanket keyword blocking causes false positives and prevents legitimate clinical information access.
- A robust medical AI guardrail must combine retrieval grounding, contradiction analysis, consistency testing, linguistic signals, and domain-specific validation.

### 1.4 Sustainable Development Goal of the Project

HalluGuard aligns with the following SDGs:

- SDG 4 (Quality Education): supports safer educational AI content by reducing misinformation.
- SDG 9 (Industry, Innovation and Infrastructure): promotes reliable AI systems with auditable architecture.
- SDG 16 (Peace, Justice and Strong Institutions): strengthens transparency and accountability in AI-generated information pipelines.

The project contributes to responsible AI adoption by improving trust, traceability, and decision safety in knowledge-sensitive domains.

## 2 LITERATURE SURVEY

### 2.1 Overview of the Research Area

Research in hallucination mitigation has evolved across prompt engineering, retrieval-augmented generation, contradiction checking, and post-hoc risk scoring. Recent studies indicate that hallucination is not a single failure mode; it includes unsupported facts, contradictory claims, fabricated citations, and overconfident language. In medical AI, these failures are amplified by high consequence and strict factual requirements.

### 2.2 Existing Models and Frameworks

Existing approaches generally include:

- Prompt-only control frameworks for response formatting and policy conditioning.
- Retrieval-based grounding systems to constrain generation to evidence contexts.
- NLI-based contradiction frameworks for claim-document conflict scoring.
- Consistency-based methods using multi-sample variation as uncertainty signal.
- Heuristic and ensemble scoring pipelines that combine linguistic and factual cues.

While these approaches are useful, most systems do not integrate all dimensions with medical-specific validation layers.

### 2.3 Limitations Identified from Literature Survey (Research Gaps)

Key research gaps identified:

- Incomplete signal fusion: many frameworks rely on one dominant metric.
- Weak medical contextualization: dosage and interaction checks are often missing.
- Limited explainability: outputs do not provide claim-level safety rationale.
- Fragile no-retrieval behavior: systems either over-block or under-penalize unsupported answers.
- Practical deployment gap: many methods are benchmark-focused but not production-oriented.

### 2.4 Research Objectives

Research objectives for HalluGuard:

- Build a multi-agent architecture with strict separation of generation, verification, and decisioning.
- Implement multi-pass retrieval and evidence-based verification.
- Integrate contradiction and consistency checks into real-time pipeline decisions.
- Add medical validation for dosage, interactions, and unsourced claims.
- Generate explainable risk outputs usable by developers and evaluators.
- Maintain practical latency through parallelized execution.

### 2.5 Product Backlog (Key user stories with Desired outcomes)

- User Story 1: As a medical user, I want AI answers to be grounded in evidence so that unsafe claims are reduced.
  - Desired outcome: retrieval-backed response with visible source confidence.
- User Story 2: As an evaluator, I want claim-level verification so that I can identify exactly which statement is risky.
  - Desired outcome: supported/contradicted/unverified verdicts per claim.
- User Story 3: As a safety reviewer, I want dosage and interaction alerts so that high-risk medication advice is flagged.
  - Desired outcome: medical risk signals integrated into final score.
- User Story 4: As a developer, I want explainable scoring breakdown so that I can tune model behavior.
  - Desired outcome: weighted signal contributions and top risk factors.
- User Story 5: As a product owner, I want graded actions instead of binary blocking.
  - Desired outcome: deliver, rewrite, disclaimer, and block policy tiers.

### 2.5 Plan of Action (Project Road Map)

(Section numbering retained exactly as requested.)

Road map:

- Phase 1: Requirement study, literature synthesis, and architecture planning.
- Phase 2: Backend scaffold (FastAPI routes, models, config, logging, metrics).
- Phase 3: Retrieval and generation pipeline with Ollama integration.
- Phase 4: Verification modules (support ratio, contradiction scoring, consistency).
- Phase 5: Ensemble scorer and medical validator integration.
- Phase 6: Frontend dashboard and extension-based analysis mode.
- Phase 7: Evaluation, comparison, documentation, and report compilation.

## 3 SPRINT PLANNING AND EXECTION METHODOLOGY

### 3.1 SPRINT I <<Title of Sprint I >>

Title of Sprint I: Foundation Build and Core Pipeline Setup

#### 3.1.1 Objectives with user stories of Sprint I

Sprint I objectives:

- Set up backend architecture and API route contracts.
- Build retrieval and generation baseline pipeline.
- Define core data models and response structures.

User stories covered:

- As a user, I should be able to submit a query and get a structured response.
- As a developer, I should be able to trace route-service-model flow clearly.
- As an evaluator, I should be able to inspect retrieval documents and scores.

#### 3.1.2 Functional Document

Functional deliverables in Sprint I:

- Query ingestion via /pipeline and /retrieve endpoints.
- Initial generator output with claim extraction schema.
- Baseline verification plumbing for contradiction and support stubs.
- Core response object carrying action, score, claims, and documents.

#### 3.1.3 Architecture Document

Architecture artifacts finalized in Sprint I:

- Service boundaries for classify, retrieve, generate, verify, rewrite.
- Three-agent conceptual mapping (Generator, Verifier, Critic).
- Database schema with vector embedding support.
- Runtime integration points for Ollama model APIs.

#### 3.1.4 Outcome of objectives/ Result Analysis

Sprint I outcomes:

- End-to-end baseline pipeline became executable.
- Route-level and service-level modularity achieved.
- Retrieval and generation outputs became inspectable for downstream scoring.

Result analysis:

- Functional correctness achieved for core flow.
- Need identified for stronger verification depth and medical-specific controls in next sprint.

#### 3.1.5 Sprint Retrospective

What went well:

- Fast backend stabilization and clear modular code structure.
- Smooth integration of model gateway for generation and embeddings.

What needed improvement:

- More robust contradiction checks.
- Better handling when retrieval is empty.
- Higher explainability in final output layer.

Action items:

- Add parallel verification and richer signal fusion in Sprint II.

### 3.2 SPRINT II <<Title of Sprint II >>

Title of Sprint II: Advanced Verification, Medical Validation, and Explainable Scoring

#### 3.2.1 Objectives with user stories of Sprint II

Sprint II objectives:

- Implement parallel NLI and consistency checks.
- Introduce linguistic analyzer and claim-level decomposition.
- Add medical validator for dosage, interactions, and unsourced claims.
- Integrate weighted ensemble scorer with calibrated action policy.

User stories covered:

- As a safety reviewer, I need medical risk patterns highlighted explicitly.
- As an evaluator, I need confidence and top risk factors for each output.
- As a user, I need graded response actions, not only allow/block decisions.

#### 3.2.2 Functional Document

Functional deliverables in Sprint II:

- Parallelized verification pipeline using ThreadPoolExecutor.
- Consistency variance and contradiction score integration.
- Linguistic signal extraction and claim-level verdict generation.
- Final action conditioning through rewrite/disclaimer/block logic.

#### 3.2.3 Architecture Document

Architecture enhancements in Sprint II:

- Matured three-agent flow with clearly separated verification and critic logic.
- Ensemble signal vector expanded to include medical and linguistic dimensions.
- Robust no-retrieval strategy changed to proportional penalty behavior.
- Frontend and extension integrated with full analysis endpoints.

#### 3.2.4 Outcome of objectives/ Result Analysis

Sprint II outcomes:

- Hallucination detection became more stable and interpretable.
- Medical risk detection improved through dedicated validation signals.
- Latency improved through branch-level parallelization.

Result analysis:

- Multi-signal fusion outperformed single-signal and keyword baseline logic.
- Explainability quality improved with risk factor and breakdown reporting.

#### 3.2.5 Sprint Retrospective

What went well:

- Parallel pipeline significantly improved throughput.
- Medical validator added practical safety value.
- Dashboard visibility improved testing and tuning cycles.

What needed improvement:

- More benchmark-scale evaluation data needed.
- Corpus expansion required for rare disease coverage.
- Additional automated regression suites recommended.

Future sprint carry-forward:

- Expand clinical corpora and benchmark protocols.
- Add adaptive weight tuning loop from evaluator feedback.

## 6 RESULTS AND DISCUSSIONS

### 6.1 Project Outcomes (Performance Evaluation, Comparisons, Testing Results )

Project outcomes based on implemented evaluation and documented comparisons:

- HalluGuard showed stronger balanced behavior than single-signal and keyword-blocking baselines.
- Representative metrics from project documentation indicate:
  - Detection Accuracy: 0.89
  - Precision: 0.85
  - Recall: 0.90
  - F1: 0.87
- Latency improved with parallelized verification (approximately 60 s to approximately 20 s in representative profiling).
- Explainability improved with claim-level verdicts, top risk factors, and signal breakdown outputs.

Discussion highlights:

- Retrieval + contradiction + consistency + linguistic + medical validation produced safer output control.
- No-retrieval proportional penalty reduced rigid score pinning while preserving caution.
- Current evaluation remains small-scale and should be extended with larger benchmark sets.

## 7 CONCLUSION AND FUTURE ENHANCEMENT

HalluGuard successfully demonstrates a practical and explainable medical hallucination mitigation framework using a multi-agent design. The project provides modular implementation, reproducible deployment, and risk-aware output governance suitable for research and prototype-level productization.

Future enhancements:

- Expand medical corpus coverage with broader verified references.
- Strengthen claim-level calibration through larger benchmark testing.
- Introduce adaptive ensemble learning from evaluator feedback.
- Extend multilingual and specialty-specific medical safety handling.
- Add stronger integration and end-to-end automated test suites.

## REFERENCES

Suggested references for final document section:

- Project repository documents: README, methodology, model and algorithm notes.
- FastAPI official documentation.
- PostgreSQL official documentation.
- pgvector documentation.
- Ollama documentation.
- React and Vite documentation.

## APPENDIX

### A CODING

Include key code listings:

- src/app/main.py
- src/app/services/pipeline_service.py
- src/app/services/retrieve_service.py
- src/app/services/verify_service.py
- src/app/ml/ensemble_scorer.py
- src/app/ml/medical_validator.py
- api/openapi.yaml
- scripts/seed.py
- scripts/init.sql
- src/app/eval/run_eval.py

### B CONFERENCE PUBLICATION

Include conference paper details:

- Conference name, paper title, authors, affiliation.
- Submission/acceptance status.
- DOI or proceedings link (if available).

### C JOURNAL PUBLICATION

Include journal manuscript details:

- Journal target and scope alignment.
- Manuscript title and abstract.
- Submission/under-review/accepted status.

### D PLAGIARISM REPORT

Include plagiarism compliance artifacts:

- Similarity index snapshot.
- Tool used and report date.
- Department-accepted threshold statement.
