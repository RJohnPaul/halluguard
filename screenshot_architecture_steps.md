# Screenshot Architecture: Step-by-Step Flow

This document explains the exact flow shown in the screenshot titled **"Hallucination Detection and Prevention System Architecture"**.

## Step 1: User interaction starts in two entry channels
The process begins when a user submits a query through either the **Frontend UI** or the **Browser Extension**. These are the two client-facing interfaces shown at the top of the architecture.

## Step 2: Requests are sent to the Python API
Both entry channels send their requests to the **Python API**. This API acts as the central backend gateway that receives input, validates payloads, and routes execution to internal services.

## Step 3: Python API invokes the Pipeline Service
After receiving a request, the **Python API** forwards it to the **Pipeline Service**. The Pipeline Service is the orchestrator that controls the sequence of analysis and response generation.

## Step 4: Pipeline fan-out into core analysis services
From the Pipeline Service layer, execution is distributed to multiple functional services:
- **Retrieval Service**
- **Generation Service**
- **Verification Service**
- **Risk Service**
- **Ensemble Scorer**

This fan-out indicates that the final decision is not based on one signal, but on multiple coordinated checks.

## Step 5: Retrieval Service gathers grounding context
The **Retrieval Service** fetches relevant supporting information for the query. Its goal is to supply evidence/context that can reduce ungrounded or hallucinated outputs.

## Step 6: Generation Service produces candidate answer
The **Generation Service** creates the candidate response. In this architecture, generation is model-driven and works alongside retrieval so output can be grounded.

## Step 7: Retrieval and Generation use Ollama runtime
Both **Retrieval Service** and **Generation Service** connect to **Ollama LLM Runtime**. This runtime provides the model capabilities used for tasks such as embedding/query expansion and text generation.

## Step 8: Verification Service checks factual reliability
The **Verification Service** evaluates the generated claims against retrieved context. Its purpose is to detect contradictions, weak support, or potentially fabricated statements before final delivery.

## Step 9: Risk Service estimates response risk level
The **Risk Service** computes a risk profile (for example, low/moderate/high risk) based on verification quality and uncertainty indicators.

## Step 10: Ensemble Scorer combines all signals
The **Ensemble Scorer** aggregates signals from retrieval quality, generation confidence, verification outcomes, and risk metrics to produce a final reliability/risk judgment.

## Step 11: Scoring/output artifacts are persisted
The architecture shows data flow from **Ensemble Scorer** to **(PostgreSQL Database)**. This indicates that key scores, metadata, and/or decision artifacts are stored for traceability, analytics, or later evaluation.

## Step 12: Final response path back to clients
After scoring and decisioning, the response is returned through the **Python API** back to the calling client (**Frontend UI** or **Browser Extension**).

---

## One-line narration for PPT
The screenshot depicts a multi-service safety pipeline where user requests enter through UI/extension, pass through a Python API and orchestrated pipeline, use Ollama-backed retrieval and generation, undergo verification and risk analysis, get fused by an ensemble scorer, and are then persisted to PostgreSQL before final response delivery.
