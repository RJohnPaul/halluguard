# Hallucination Detection & Prevention (Run Guide)

## Quickstart (Docker only)

1. Start Docker Desktop.
2. Run the one-shot script below. It starts Ollama, pulls models, starts the stack, seeds the DB, and stops Ollama when you press Ctrl+C.

```bash
bash scripts/run.sh
```

When Ctrl+C is pressed, Ollama is stopped so it does not run in the background.

## Access

- Frontend: http://localhost:5173
- API: http://localhost:8000

## Manual stop (if needed)

```bash
pkill ollama
```

## Notes

- Ollama models used: `mistral:7b` (generation), `phi3:medium` (NLI verification), `mxbai-embed-large` (embeddings)
- Database port: 5433 (Docker)

## Quick retrieval sanity check

If retrieval keeps returning zero documents, it usually means the DB isn't seeded or the API is pointing at the wrong DB port.

- Seed (Docker): `bash scripts/run.sh` (it runs `scripts/seed.py` inside the API container)
- Seed (local Python): `DATABASE_URL=postgresql+psycopg://app:app@localhost:5433/hallu OLLAMA_EMBED_MODEL=mxbai-embed-large python scripts/seed.py`

Then verify retrieval:

```bash
curl -s http://localhost:8000/retrieve \
	-H 'Content-Type: application/json' \
	-d '{"query":"What is the standard adult ibuprofen dose?","domain":"medical"}' | jq
```

Expected: a non-empty `documents` list.

## QUICK START
ollama serve & docker compose up -d --build

## QUICK SHUTDOWN

---

# Project Report (Detailed) + Architecture Diagram Guide

## Project Summary
This repository provides an end-to-end hallucination detection and prevention system with a frontend UI, a Python API backend, and supporting services for retrieval, scoring, verification, and risk analysis. The stack is designed to run locally with Docker and integrates an LLM runtime (Ollama), a PostgreSQL database, and a web frontend.

## Goals
- Detect potential hallucinations in generated content.
- Provide explainable scoring and risk indicators.
- Support retrieval-augmented checks and verification flows.
- Offer a simple UI and API for user interaction and automation.

## High-Level Architecture
The system is composed of these major layers:
- **Frontend (Vite + React):** User interface for submitting prompts and viewing results.
- **API (Python app):** Orchestrates pipelines, scoring, and external model calls.
- **ML / Scoring:** Ensemble scoring, linguistic analysis, claim decomposition.
- **Verification & Risk Services:** Domain-specific checks and risk classification.
- **Retrieval & Context:** Optional retrieval to improve grounding.
- **Database (PostgreSQL):** Stores results, metadata, and evaluation artifacts.
- **Ollama (LLM runtime):** Runs local models for generation and embedding.

## Three-Agent Design
- **Generator Agent:** Produces candidate answers and claims using `mistral:7b`.
- **Verifier Agent:** Checks claim grounding using `phi3:medium` (NLI) and `mxbai-embed-large` (semantic retrieval/consistency).
- **Critic Agent:** Aggregates verification + linguistic + retrieval signals to assign final hallucination risk.

## Component Responsibilities (Code Map)
- **API entrypoint:** `src/app/main.py` (FastAPI app wiring, routes, lifecycle).
- **Config & logging:** `src/app/config.py`, `src/app/logging.py`.
- **Database:** `src/app/db.py`, `scripts/init.sql`, `scripts/seed.py`.
- **Models & schemas:** `src/app/models.py`.
- **Routes (HTTP endpoints):** `src/app/routes/`.
	- `classify.py` - classification entrypoint
	- `generate.py` - generation entrypoint
	- `pipeline.py` - orchestrated pipeline
	- `retrieve.py` - retrieval entrypoint
	- `rewrite.py` - rewriting entrypoint
	- `risk.py` - risk analysis entrypoint
	- `verify.py` - verification entrypoint
- **Services (business logic):** `src/app/services/`.
	- `classify_service.py`, `generate_service.py`, `retrieve_service.py`, `rewrite_service.py`
	- `risk_service.py`, `verify_service.py`, `pipeline_service.py`
	- `ollama_client.py` - model runtime client
	- `paste_service.py` - additional utility integration
- **ML / evaluation:** `src/app/ml/`, `src/app/eval/`.
	- `ensemble_scorer.py` - combines multiple signals
	- `linguistic_analyzer.py` - linguistic features
	- `claim_decomposer.py` - claim extraction
	- `run_eval.py` - evaluation harness
- **Frontend:** `frontend/src/` (React app)
- **Browser extension (optional):** `extension/`
- **Diagrams:** `diagrams/` (Mermaid + Draw.io sources)

## Data Flow (Typical Request)
1. User submits input in the frontend or extension.
2. Frontend calls the API endpoint (e.g., `/pipeline`).
3. API orchestrates retrieval (optional), then generation.
4. Generated content is analyzed via claim decomposition and linguistic features.
5. Ensemble scorer produces a hallucination score and risk classification.
6. Verification services run domain checks or evidence alignment.
7. Results are returned to the UI and persisted to PostgreSQL.

## External Dependencies
- **Ollama** for local LLM inference and embeddings.
- **PostgreSQL** for storage.
- **Docker** for local orchestration.

## Environment & Configuration
- `docker-compose.yml` defines the stack.
- `Dockerfile` (root) builds the API container.
- `frontend/Dockerfile` builds the frontend container.
- `requirements.txt` defines Python dependencies.

## Architecture Diagram (Mermaid)
The project includes a Mermaid architecture file at `diagrams/architecture.mmd`.

To render the diagram in Markdown, you can embed it directly:

```mermaid
flowchart LR
	UI[Frontend UI] -->|HTTP| API[Python API]
	EXT[Browser Extension] -->|HTTP| API

	API --> PIPE[Pipeline Service]
	PIPE --> RET[Retrieval Service]
	PIPE --> GEN[Generation Service]
	PIPE --> VER[Verification Service]
	PIPE --> RISK[Risk Service]
	PIPE --> SCORE[Ensemble Scorer]

	GEN --> OLLAMA[Ollama LLM Runtime]
	RET --> OLLAMA

	API --> DB[(PostgreSQL)]
	SCORE --> DB
	VER --> DB
```

If you want to regenerate the diagram from the Mermaid source file, paste the contents of `diagrams/architecture.mmd` into any Mermaid renderer (for example, the Mermaid Live Editor) and export as SVG/PNG.

## Architecture Diagram (Draw.io)
The repository also includes `diagrams/architecture.drawio`. Open it in draw.io (diagrams.net) to edit or export in PNG/SVG/PDF formats.

## Code Flow Reference
- Use `code_flow.md` for implementation-accurate flow mapping (routes → services → models → data stores) and Mermaid templates for architecture/sequence diagrams.

## Diagram Generation Steps (Recommended)
1. Update `diagrams/architecture.mmd` for quick text-based edits.
2. Render it in a Mermaid editor to export SVG/PNG.
3. For polished visuals, open `diagrams/architecture.drawio` and export in your desired format.
4. Place exported images in `diagrams/` and reference them in this README if needed.

## API Surface (Conceptual)
- `/classify` - classify input text or claims
- `/generate` - generate text with scoring hooks
- `/pipeline` - full end-to-end pipeline
- `/retrieve` - retrieval-only endpoint
- `/rewrite` - rewrite and improve grounding
- `/risk` - risk classification
- `/verify` - evidence or claim verification

## Observability & Metrics
- `src/app/metrics.py` provides internal metrics hooks.
- Logging configuration is centralized in `src/app/logging.py`.

## Deployment Notes
- Local development uses Docker Compose (root `docker-compose.yml`).
- The frontend can be served standalone via Vite for development.
- The API can run locally if the environment is set up with Python and dependencies.

## Testing & Evaluation
- `src/app/eval/run_eval.py` runs evaluation workflows.
- Consider running evaluations on sample datasets before model updates.

## Security & Privacy Considerations
- The system runs locally by default, minimizing data egress.
- Evaluate model inputs for sensitive data before processing.

## Suggested Next Improvements
- Add tracing IDs per request for deeper observability.
- Add integration tests for API endpoints and pipeline outputs.
- Expand evaluation datasets for domain-specific hallucination checks.# minorproj
