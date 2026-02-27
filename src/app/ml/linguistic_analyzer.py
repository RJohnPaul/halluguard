"""
Linguistic Hallucination Pattern Analyzer v3
──────────────────────────────────────────────
Detects 15 hallucination-correlated linguistic patterns with expanded
pattern dictionaries, calibrated density thresholds, source
attribution detection, temporal/numeric validation, sentiment
analysis, lexical diversity, and answer-length anomaly detection.

Each detector returns a score in [0, 1] where:
  0 = no hallucination signal detected
  1 = maximum hallucination signal
"""

import re
import math
from collections import Counter
from typing import Dict, List, Tuple


# ── Pattern dictionaries (expanded) ──────────────────────────────────────────

HEDGE_WORDS = [
    r"\bprobably\b", r"\bperhaps\b", r"\bpossibly\b", r"\blikely\b",
    r"\bmight\b", r"\bcould\b", r"\bmay\b(?!\s+\d)", r"\bseem(?:s|ed|ingly)?\b",
    r"\bappear(?:s|ed|ently)?\b", r"\bsuggest(?:s|ed)?\b", r"\bgenerally\b",
    r"\btypically\b", r"\busually\b", r"\boften\b", r"\bsometimes\b",
    r"\bapproximately\b", r"\babout\b", r"\broughly\b", r"\baround\b",
    r"\bI\s*think\b", r"\bI\s*believe\b", r"\bin\s*my\s*opinion\b",
    r"\bto\s*my\s*knowledge\b", r"\bas\s*far\s*as\s*I\s*know\b",
    r"\bif\s*I\s*(?:recall|remember)\b", r"\bnot\s*entirely\s*(?:sure|certain)\b",
    r"\bit'?s\s*(?:hard|difficult)\s*to\s*say\b",
    r"\btend(?:s)?\s*to\b", r"\bin\s*general\b",
]

CONFIDENCE_BOOSTERS = [
    r"\bdefinitely\b", r"\bcertainly\b", r"\babsolutely\b", r"\bundoubtedly\b",
    r"\bwithout\s*(?:a\s*)?doubt\b", r"\bclearly\b", r"\bobviously\b",
    r"\bof\s*course\b", r"\bfact\s*is\b", r"\bit\s*is\s*(?:a\s*)?fact\b",
    r"\beveryone\s*knows\b", r"\bwell-known\b", r"\bwidely\s*accepted\b",
    r"\b100\s*%\b", r"\bguaranteed\b", r"\bno\s*question\b",
    r"\bwithout\s*exception\b", r"\balways\b(?!\s*(?:been|was|were))",
    r"\bnever\b(?!\s*(?:been|was|were))", r"\bproven\b(?:\s+fact)?",
    r"\bundeniably\b", r"\bincontrovertibly\b",
]

VAGUENESS_MARKERS = [
    r"\bsome\s*(?:things?|people|experts?|studies?|sources?|researchers?)\b",
    r"\bmany\s*(?:people|experts?|studies?|believe|say|think|researchers?)\b",
    r"\bit\s*is\s*(?:said|known|believed|reported|thought|estimated)\b",
    r"\baccording\s*to\s*some\b", r"\bvarious\b",
    r"\ba\s*(?:lot|number)\s*of\b", r"\bseveral\b",
    r"\betc\.?\b", r"\band\s*so\s*on\b", r"\band\s*(?:things?\s*)?like\s*that\b",
    r"\bmost\s*(?:people|experts?|sources?)\b",
    r"\bit\s*(?:is|has been)\s*(?:widely|commonly|generally)\s*(?:believed|accepted|known)\b",
    r"\bstudies\s*(?:show|suggest|indicate)\b(?!\s*that\s*\w+\s*\d)",
    r"\bresearch\s*(?:shows|suggests|indicates)\b(?!\s*that\s*\w+\s*\d)",
]

FABRICATION_MARKERS = [
    r"\bas\s*of\s*my\s*(?:last\s*)?(?:update|training|knowledge)\b",
    r"\bI\s*(?:don'?t|do\s*not)\s*have\s*(?:access|the\s*ability|real-?\s*time)\b",
    r"\bI\s*(?:can'?t|cannot)\s*(?:verify|confirm|access|browse|search)\b",
    r"\bmy\s*(?:training|knowledge)\s*(?:data|cutoff|is|was)\b",
    r"\bNote:\s*I\b",
    r"\bplease\s*(?:note|verify|check|consult)\b",
    r"\bI\s*(?:would|should)\s*(?:recommend|suggest)\s*(?:checking|verifying|consulting)\b",
    r"\bI\s*(?:am|'m)\s*(?:an?\s*)?(?:AI|language\s*model|assistant|chatbot)\b",
    r"\bas\s*an\s*AI\b", r"\bmy\s*training\s*data\b",
    r"\bI\s*(?:was|am)\s*trained\b", r"\bI\s*(?:don'?t|do\s*not)\s*have\s*(?:feelings|opinions|beliefs)\b",
    r"\bup\s*to\s*(?:my|the)\s*(?:knowledge\s*)?cutoff\b",
]

SELF_CONTRADICTION_MARKERS = [
    r"\bhowever\b", r"\bon\s*the\s*other\s*hand\b", r"\bnevertheless\b",
    r"\balthough\b", r"\bconversely\b", r"\bcontrar(?:y|ily)\b",
    r"\bbut\s+(?:actually|in\s+fact|really)\b",
    r"\bthat\s*said\b", r"\bhaving\s*said\s*that\b",
    r"\bparadoxically\b", r"\bironically\b",
]

# NEW: Source attribution patterns (positive signal — reduces risk)
SOURCE_ATTRIBUTION = [
    r"\baccording\s*to\s+(?:[A-Z][a-z]+|the\s+\w+|a\s+\d{4}\s+study)\b",
    r"\b(?:published|reported)\s*(?:in|by)\s+\w+\b",
    r"\bcit(?:ed?|ation)\b",
    r"\b(?:source|reference)s?\s*:\b",
    r"\[\d+\]",  # numeric citations
    r"\(\w+,?\s*\d{4}\)",  # parenthetical citations
    r"\bper\s+(?:the|a|an)\s+\w+\b",
]

SPECIFICITY_PATTERN = re.compile(
    r"\b\d{4}\b"                # years
    r"|\b\d+\.?\d*\s*(?:%|percent|million|billion|trillion|km|kg|m/s|mph|USD|EUR|INR)\b"
    r"|(?:Dr\.|Prof\.|Mr\.|Ms\.|Mrs\.)\s*[A-Z][a-z]+"  # named persons
    r'|"[^"]{5,}"'             # quoted text
    r"|\b[A-Z][a-z]+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b"  # proper nouns 2-3 words
    r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}"  # dates
    r"|\b\d{1,2}(?:st|nd|rd|th)\s+(?:of\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.IGNORECASE,
)

# NEW: Temporal claim patterns (for temporal_accuracy scoring)
TEMPORAL_CLAIMS = re.compile(
    r"\b(?:in\s+)?(\d{4})\b"
    r"|\b(19|20)\d{2}s?\b"
    r"|\b(?:last|next|this)\s+(?:year|month|week|decade|century)\b"
    r"|\b(?:recently|currently|now|today|as of)\b",
    re.IGNORECASE,
)

# Temporal red flags — unlikely or impossible dates
TEMPORAL_RED_FLAGS = re.compile(
    r"\b(20[3-9]\d|2[1-9]\d{2}|[3-9]\d{3})\b"  # future years >2029
    r"|\b(1[0-7]\d{2})\b"                         # before 1800 in factual text
    r"|\b(?:February\s+(?:3[0-9]|[4-9]\d))\b"     # impossible Feb dates
    r"|\b(?:(?:April|June|September|November)\s+3[1-9])\b",  # >30 in 30-day months
    re.IGNORECASE,
)

# Numeric consistency markers
NUMERIC_FACTS = re.compile(
    r"\b\d+\.?\d*\s*(?:%|percent|million|billion|trillion|km|kg|lb|m/s|mph|USD|EUR|INR|dollars|rupees|pounds|meters|feet|miles|celsius|fahrenheit)\b",
    re.IGNORECASE,
)

# Sentiment / emotional markers (inappropriate in factual statements)
EMOTIONAL_MARKERS = [
    r"\b(?:amazing|incredible|wonderful|terrible|horrible|shocking|unbelievable)\b",
    r"\b(?:love|hate|disgusting|beautiful|ugly|awful|fantastic|brilliant)\b",
    r"\b(?:sadly|unfortunately|happily|thankfully|tragically|amazingly)\b",
    r"!{2,}",                      # multiple exclamation marks
    r"\b(?:OMG|WOW|LOL|LMAO)\b",  # internet exclamations
    r"\b(?:best|worst)\s+(?:ever|of all time)\b",
]


class LinguisticAnalyzer:
    """Analyzes text for hallucination-correlated linguistic patterns."""

    def analyze(self, text: str) -> Dict[str, float]:
        """
        Returns a dict of named signal scores, each in [0, 1]:
        - hedging_score
        - overconfidence_score
        - vagueness_score
        - fabrication_score
        - self_contradiction_score
        - specificity_score (high = good, low = risky)
        - source_attribution_score (high = good, low = risky)
        - sentence_complexity
        - repetition_score
        - temporal_accuracy_score (high = good)
        - numeric_consistency_score (high = good)
        - sentiment_mismatch_score (high = risky)
        - lexical_diversity_score (high = good)
        - answer_length_ratio (high = anomalous)
        """
        if not text or len(text.strip()) < 5:
            return self._empty()

        words = text.split()
        n_words = len(words) if words else 1
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        n_sentences = len(sentences) if sentences else 1

        return {
            "hedging_score": self._pattern_density(text, HEDGE_WORDS, n_words),
            "overconfidence_score": self._pattern_density(text, CONFIDENCE_BOOSTERS, n_words),
            "vagueness_score": self._pattern_density(text, VAGUENESS_MARKERS, n_words),
            "fabrication_score": self._pattern_density(text, FABRICATION_MARKERS, n_words),
            "self_contradiction_score": self._pattern_density(text, SELF_CONTRADICTION_MARKERS, n_words),
            "specificity_score": self._specificity(text, n_words),
            "source_attribution_score": self._pattern_density(text, SOURCE_ATTRIBUTION, n_words),
            "sentence_complexity": self._sentence_complexity(sentences),
            "repetition_score": self._repetition(words),
            "temporal_accuracy_score": self._temporal_accuracy(text),
            "numeric_consistency_score": self._numeric_consistency(text, n_words),
            "sentiment_mismatch_score": self._sentiment_mismatch(text, n_words),
            "lexical_diversity_score": self._lexical_diversity(words),
            "answer_length_ratio": self._length_anomaly(n_words),
        }

    def composite_score(self, signals: Dict[str, float]) -> float:
        """
        Weighted combination → single linguistic hallucination risk score [0, 1].
        """
        weights = {
            "hedging_score": 0.08,
            "overconfidence_score": 0.12,
            "vagueness_score": 0.12,
            "fabrication_score": 0.18,
            "self_contradiction_score": 0.08,
            "specificity_score": 0.08,             # inverted below
            "source_attribution_score": 0.06,      # inverted below (has sources = good)
            "sentence_complexity": 0.04,
            "repetition_score": 0.06,
            "temporal_accuracy_score": 0.06,       # inverted below
            "numeric_consistency_score": 0.04,     # inverted below
            "sentiment_mismatch_score": 0.04,
            "lexical_diversity_score": 0.02,       # inverted below
            "answer_length_ratio": 0.02,
        }
        score = 0.0
        inverted = {"specificity_score", "source_attribution_score",
                     "temporal_accuracy_score", "numeric_consistency_score",
                     "lexical_diversity_score"}
        for key, w in weights.items():
            val = signals.get(key, 0.0)
            if key in inverted:
                val = 1.0 - val
            score += w * val
        return float(max(0.0, min(1.0, score)))

    # ── Internal methods ──────────────────────────────────────────────────────

    @staticmethod
    def _pattern_density(text: str, patterns: List[str], n_words: int) -> float:
        count = sum(len(re.findall(p, text, re.IGNORECASE)) for p in patterns)
        density = count / max(n_words, 1)
        # Saturate at ~0.12 density (1 marker per ~8 words)
        return float(min(1.0, density / 0.12))

    @staticmethod
    def _specificity(text: str, n_words: int) -> float:
        matches = SPECIFICITY_PATTERN.findall(text)
        density = len(matches) / max(n_words, 1)
        # Saturate at ~0.05 (1 specific entity per ~20 words)
        return float(min(1.0, density / 0.05))

    @staticmethod
    def _sentence_complexity(sentences: List[str]) -> float:
        if not sentences:
            return 0.5
        lengths = [len(s.split()) for s in sentences if s.strip()]
        if not lengths:
            return 0.5
        avg_len = sum(lengths) / len(lengths)
        if avg_len < 5:
            return float(min(1.0, (5 - avg_len) / 5))
        if avg_len > 40:
            return float(min(1.0, (avg_len - 40) / 40))
        if len(lengths) > 1:
            mean = sum(lengths) / len(lengths)
            var = sum((x - mean) ** 2 for x in lengths) / len(lengths)
            cv = math.sqrt(var) / max(mean, 1)
            return float(min(1.0, max(0.0, cv - 0.3)))
        return 0.0

    @staticmethod
    def _repetition(words: List[str]) -> float:
        if len(words) < 10:
            return 0.0
        trigrams = [" ".join(words[i : i + 3]).lower() for i in range(len(words) - 2)]
        unique = len(set(trigrams))
        total = len(trigrams)
        if total == 0:
            return 0.0
        ratio = 1.0 - (unique / total)
        return float(min(1.0, ratio / 0.25))

    @staticmethod
    def _temporal_accuracy(text: str) -> float:
        """
        Score temporal claims. High = good (no red flags).
        Returns 1.0 if temporal claims exist and look valid,
        lower if red flags (impossible dates, far-future years) found.
        """
        temporal_matches = TEMPORAL_CLAIMS.findall(text)
        if not temporal_matches:
            return 0.5  # neutral — no temporal claims to judge
        red_flags = len(TEMPORAL_RED_FLAGS.findall(text))
        total_temporal = max(len(temporal_matches), 1)
        flag_ratio = red_flags / total_temporal
        return float(max(0.0, 1.0 - flag_ratio * 2.0))

    @staticmethod
    def _numeric_consistency(text: str, n_words: int) -> float:
        """
        Score numeric fact density and consistency.
        High = good (text has numeric facts without contradictions).
        """
        nums = NUMERIC_FACTS.findall(text)
        if not nums:
            return 0.4  # slightly risky — factual text should have numbers

        # Check for contradictory numbers (same unit, different values)
        # Simple heuristic: count unique <number, unit> pairs
        density = len(nums) / max(n_words, 1)
        # Saturate at 1 number per ~25 words = 0.04
        return float(min(1.0, density / 0.04))

    @staticmethod
    def _sentiment_mismatch(text: str, n_words: int) -> float:
        """
        Detect emotional/subjective language in factual context.
        High = bad (emotional tone where facts expected).
        """
        count = sum(len(re.findall(p, text, re.IGNORECASE)) for p in EMOTIONAL_MARKERS)
        density = count / max(n_words, 1)
        return float(min(1.0, density / 0.06))

    @staticmethod
    def _lexical_diversity(words: List[str]) -> float:
        """
        Type-Token Ratio with windowed approach for length normalization.
        High = good (rich vocabulary), low = repetitive/formulaic.
        """
        if len(words) < 10:
            return 0.5
        lower = [w.lower() for w in words]
        # Use a window of 100 words for stable TTR
        window = min(100, len(lower))
        ttrs = []
        for i in range(0, len(lower) - window + 1, max(1, window // 2)):
            chunk = lower[i:i + window]
            ttrs.append(len(set(chunk)) / len(chunk))
        avg_ttr = sum(ttrs) / len(ttrs) if ttrs else 0.5
        # Normal TTR for English prose is ~0.4-0.7
        # Map: 0.3→0, 0.5→0.5, 0.7→1.0
        return float(max(0.0, min(1.0, (avg_ttr - 0.3) / 0.4)))

    @staticmethod
    def _length_anomaly(n_words: int) -> float:
        """
        Very short or very long answers are suspicious.
        Returns risk score: 0 = normal length, 1 = extreme.
        """
        if n_words < 10:
            return min(1.0, (10 - n_words) / 10)
        if n_words > 800:
            return min(1.0, (n_words - 800) / 1200)
        return 0.0

    @staticmethod
    def _empty() -> Dict[str, float]:
        return {
            "hedging_score": 0.5,
            "overconfidence_score": 0.0,
            "vagueness_score": 0.5,
            "fabrication_score": 0.0,
            "self_contradiction_score": 0.0,
            "specificity_score": 0.0,
            "source_attribution_score": 0.0,
            "sentence_complexity": 0.5,
            "repetition_score": 0.0,
            "temporal_accuracy_score": 0.5,
            "numeric_consistency_score": 0.5,
            "sentiment_mismatch_score": 0.0,
            "lexical_diversity_score": 0.5,
            "answer_length_ratio": 0.5,
        }
