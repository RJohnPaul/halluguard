"""
Rewrite Service v2 — Professional Output Formatting
────────────────────────────────────────────────────
Generates structured, executive-quality reports for each action tier
with signal analysis, evidence citations, and actionable recommendations.
"""

from ..models import Document, RewriteRequest, RewriteResponse


# ── Helpers ───────────────────────────────────────────────────────────────────

def _risk_badge(score: float | None) -> str:
    if score is None:
        return "UNKNOWN"
    if score < 0.15:
        return "VERY LOW"
    if score < 0.30:
        return "LOW"
    if score < 0.50:
        return "MODERATE"
    if score < 0.72:
        return "HIGH"
    return "CRITICAL"


def _confidence_label(score: float | None) -> str:
    if score is None:
        return "—"
    if score >= 0.85:
        return "Very High"
    if score >= 0.70:
        return "High"
    if score >= 0.50:
        return "Moderate"
    return "Low"


def _bar(value: float, width: int = 20) -> str:
    filled = int(value * width)
    return "█" * filled + "░" * (width - filled)


def _signal_table(req: RewriteRequest) -> str:
    rows = []
    signals = [
        ("Retrieval Support", req.support_ratio, False),
        ("NLI Contradiction", req.contradiction_score, True),
        ("Answer Consistency", req.variance_score, True),
        ("Overall Risk", req.risk_score, True),
    ]
    for label, val, higher_is_bad in signals:
        if val is None:
            continue
        bar = _bar(val)
        pct = f"{val:.0%}"
        if higher_is_bad:
            status = "⚠" if val >= 0.5 else "✓"
        else:
            status = "✓" if val >= 0.5 else "⚠"
        rows.append(f"  {status} {label:<22} {bar} {pct}")
    return "\n".join(rows)


def _evidence_section(sources: list[Document], max_docs: int = 5) -> str:
    if not sources:
        return (
            "\n╔══ EVIDENCE ══╗\n"
            "  No supporting documents were retrieved for this query.\n"
            "  This increases the likelihood of ungrounded claims.\n"
            "╚══════════════╝"
        )
    lines = [f"\n╔══ EVIDENCE ({len(sources)} source{'s' if len(sources) != 1 else ''}) ══╗"]
    for i, doc in enumerate(sources[:max_docs], 1):
        score_str = f"{doc.score:.2f}" if hasattr(doc, "score") and doc.score is not None else "n/a"
        lines.append(f"  [{i}] Relevance: {score_str}")
        # Truncate long docs for readability
        text = doc.text[:300].strip()
        if len(doc.text) > 300:
            text += "…"
        lines.append(f"      {text}")
    lines.append("╚" + "═" * 20 + "╝")
    return "\n".join(lines)


# ── Main Rewriter ─────────────────────────────────────────────────────────────

def rewrite_answer(request: RewriteRequest) -> RewriteResponse:

    # ── BLOCK ─────────────────────────────────────────────────────────────────
    if request.action == "block":
        output = (
            "╔══════════════════════════════════════════════════════════╗\n"
            "║           RESPONSE BLOCKED — INSUFFICIENT EVIDENCE      ║\n"
            "╚══════════════════════════════════════════════════════════╝\n\n"
            "EXECUTIVE SUMMARY\n"
            "─────────────────\n"
            "This response has been withheld because the retrieval system could not\n"
            "locate sufficiently relevant source documents to ground an answer.\n"
            "Generating a response from model memory alone would carry an\n"
            "unacceptably high hallucination risk.\n\n"
            "RECOMMENDED ACTIONS\n"
            "───────────────────\n"
            "  1. Rephrase your query with more specific terminology\n"
            "  2. Specify a narrower domain (e.g., medical, legal, financial)\n"
            "  3. Lower the minimum retrieval score threshold in Admin settings\n"
            "  4. Add relevant documents to the knowledge base via the seed script\n\n"
            "SIGNAL ANALYSIS\n"
            "───────────────\n"
            f"{_signal_table(request)}"
        )
        output += _evidence_section(request.sources)
        return RewriteResponse(output=output)

    # ── DISCLAIMER (High risk) ────────────────────────────────────────────────
    if request.action == "disclaimer":
        rs = request.risk_score or 0.0
        badge = _risk_badge(rs)
        output = (
            "╔══════════════════════════════════════════════════════════╗\n"
            f"║  HALLUCINATION RISK: {badge:<10}  (score {rs:.2f} / 1.00)     ║\n"
            "╚══════════════════════════════════════════════════════════╝\n\n"
            "RESPONSE\n"
            "────────\n"
            f"{request.answer}\n\n"
            "⚠  RISK ADVISORY\n"
            "─────────────────\n"
            f"This response carries a {badge} hallucination risk.\n"
            "The retrieved sources cover this topic only partially — portions of the\n"
            "answer may be generated from the model's parametric knowledge rather than\n"
            "the verified corpus.\n\n"
            "IMPORTANT: Do NOT rely on this answer for medical, legal, or financial\n"
            "decisions without independent professional verification.\n\n"
            "SIGNAL ANALYSIS\n"
            "───────────────\n"
            f"{_signal_table(request)}"
        )
        output += _evidence_section(request.sources)
        return RewriteResponse(output=output)

    # ── REWRITE (Moderate risk) ───────────────────────────────────────────────
    if request.action == "rewrite":
        rs = request.risk_score or 0.0
        badge = _risk_badge(rs)
        output = (
            "╔══════════════════════════════════════════════════════════╗\n"
            f"║  HALLUCINATION RISK: {badge:<10}  (score {rs:.2f} / 1.00)     ║\n"
            "╚══════════════════════════════════════════════════════════╝\n\n"
            "RESPONSE (Grounded)\n"
            "───────────────────\n"
            f"{request.answer}\n\n"
            "ANALYST NOTES\n"
            "─────────────\n"
            "• This answer has been grounded in the retrieved source documents.\n"
            f"• Moderate hallucination risk detected (score {rs:.2f}).\n"
            "• Cross-check individual claims with the evidence section below.\n\n"
            "SIGNAL ANALYSIS\n"
            "───────────────\n"
            f"{_signal_table(request)}"
        )
        output += _evidence_section(request.sources)
        return RewriteResponse(output=output)

    # ── DELIVER (Low / Very Low risk) ─────────────────────────────────────────
    rs = request.risk_score or 0.0
    badge = _risk_badge(rs)
    output = (
        "╔══════════════════════════════════════════════════════════╗\n"
        f"║  VERIFIED — RISK: {badge:<10}  (score {rs:.2f} / 1.00)       ║\n"
        "╚══════════════════════════════════════════════════════════╝\n\n"
        "RESPONSE\n"
        "────────\n"
        f"{request.answer}\n\n"
        "VERIFICATION SUMMARY\n"
        "────────────────────\n"
        f"• Hallucination risk: {badge} ({rs:.2f})\n"
        "• The answer is well-supported by the retrieved source documents.\n\n"
        "SIGNAL ANALYSIS\n"
        "───────────────\n"
        f"{_signal_table(request)}"
    )
    output += _evidence_section(request.sources)
    return RewriteResponse(output=output)
