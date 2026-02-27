# Justification of Project SDG Alignment

## Summary
This project supports responsible AI usage by detecting and reducing hallucinations in generated text. It aligns with Sustainable Development Goals (SDGs) focused on quality information, trust, and safe technology adoption.

It is implemented as a three-agent architecture:
- `Generator` (response creation with `mistral:7b`)
- `Verifier` (grounding and contradiction checks with `phi3:medium` + `mxbai-embed-large`)
- `Critic` (risk aggregation and final reliability judgment)

All configured Ollama models are therefore actively used in the end-to-end workflow.

## SDG Alignment

### SDG 4: Quality Education
- Ensures generated educational content is accurate and verifiable.
- Supports safer learning tools by reducing misinformation risks.

### SDG 9: Industry, Innovation and Infrastructure
- Promotes reliable AI infrastructure through verification and scoring layers.
- Encourages robust, auditable model deployment practices.

### SDG 16: Peace, Justice and Strong Institutions
- Helps prevent misinformation in public-facing or decision-support contexts.
- Strengthens accountability with traceable scoring and evaluation artifacts.

## Impact Rationale
- Reduces the spread of inaccurate information produced by AI systems.
- Increases transparency in model outputs through scoring and verification signals.
- Enables safer adoption of AI in education, research, and decision-making workflows.

## Practical Outcomes
- Clear risk labels for users and systems.
- Auditable records for continuous improvement.
- Improved trust in AI-generated content.
