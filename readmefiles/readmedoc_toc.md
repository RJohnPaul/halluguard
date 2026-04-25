# B.Tech -Minor - Research Project TOC.docx - Required Section Structure (Filled)

This file follows your exact required section list and numbering.

## 1 INTRODUCTION

### 1.1 Introduction to Project
HalluGuard is a multi-agent medical hallucination detection and mitigation system designed to improve factual safety of LLM outputs in healthcare use cases.

### 1.2 Problem Statement and Description
The project addresses unsafe AI-generated medical responses by introducing retrieval grounding, contradiction checks, consistency analysis, and medical risk validation in one practical pipeline.

### 1.3 Motivation
Single-signal and prompt-only controls are insufficient for medical safety. A layered verification and explainable scoring framework is needed.

### 1.4 Sustainable Development Goal of the Project
Aligned with SDG 4, SDG 9, and SDG 16 by improving information quality, robust AI infrastructure, and accountability.

## 2 LITERATURE SURVEY

### 2.1 Overview of the Research Area
Review of LLM hallucination detection methods, reliability frameworks, and high-stakes AI safety strategies.

### 2.2 Existing Models and Frameworks
Prompt control, RAG, NLI contradiction systems, consistency checks, and heuristic/ensemble scoring approaches.

### 2.3 Limitations Identified from Literature Survey (Research Gaps)
Identified gaps include weak medical context handling, missing claim-level explainability, and incomplete multi-signal integration.

### 2.4 Research Objectives
Build a real-time, explainable, and modular medical hallucination mitigation framework with practical deployment support.

### 2.5 Product Backlog (Key user stories with Desired outcomes)
Define user stories for safe answer delivery, claim-level verification, medical risk alerts, and developer-facing explainability.

### 2.5 Plan of Action (Project Road Map)
Road map from architecture planning to implementation, integration, evaluation, and final reporting.

## 3 SPRINT PLANNING AND EXECTION METHODOLOGY

### 3.1 SPRINT I <<Title of Sprint I >>
Title: Foundation Build and Core Pipeline Setup

#### 3.1.1 Objectives with user stories of Sprint I
Set up backend modules, route contracts, and initial retrieval-generation flow.

#### 3.1.2 Functional Document
Implement query intake, baseline response generation, and evidence retrieval features.

#### 3.1.3 Architecture Document
Finalize service boundaries and initial three-agent mapping.

#### 3.1.4 Outcome of objectives/ Result Analysis
Core pipeline operational with modular route-service architecture.

#### 3.1.5 Sprint Retrospective
Identified need for stronger contradiction depth and medical-specific safety controls.

### 3.2 SPRINT II <<Title of Sprint II >>
Title: Advanced Verification, Medical Validation, and Explainable Scoring

#### 3.2.1 Objectives with user stories of Sprint II
Add parallel verification, linguistic analysis, medical validator, and ensemble action policy.

#### 3.2.2 Functional Document
Integrate contradiction, consistency, claim decomposition, and action-conditioned rewrite flow.

#### 3.2.3 Architecture Document
Extend critic layer with multi-signal scoring and no-retrieval penalty strategy.

#### 3.2.4 Outcome of objectives/ Result Analysis
Improved safety, explainability, and latency profile compared to baseline behavior.

#### 3.2.5 Sprint Retrospective
Need larger benchmark datasets, broader corpus, and stronger automated test coverage.

## 6 RESULTS AND DISCUSSIONS

### 6.1 Project Outcomes (Performance Evaluation, Comparisons, Testing Results )
Project shows improved representative performance over single-signal and keyword baselines, with parallelization-driven latency improvement and clearer interpretability outputs.

## 7 CONCLUSION AND FUTURE ENHANCEMENT

HalluGuard provides a practical, explainable, and safety-aware framework for medical hallucination mitigation. Future enhancements include larger corpora, adaptive calibration, and expanded benchmarks.

## REFERENCES

Include project documentation references and official framework documentation (FastAPI, PostgreSQL, pgvector, Ollama, React, Vite).

## APPENDIX

### A CODING
Include core source listings and endpoint contracts.

### B CONFERENCE PUBLICATION
Include conference paper details and status.

### C JOURNAL PUBLICATION
Include journal manuscript details and status.

### D PLAGIARISM REPORT
Include similarity report and compliance summary.
