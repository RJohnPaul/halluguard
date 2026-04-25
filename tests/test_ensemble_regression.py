import unittest


class TestEnsembleRegression(unittest.TestCase):
    def test_no_retrieval_does_not_pin_score(self) -> None:
        """Regression: score must not be hard-pinned to 0.70 when retrieval is empty."""
        from src.app.ml.ensemble_scorer import SignalVector, compute_ensemble

        sv_low = SignalVector(
            has_retrieval=False,
            source_count=0,
            domain_risk=0.85,
            support_ratio=0.0,
            contradiction_score=0.20,
            variance_score=0.20,
            token_uncertainty=0.20,
            claim_count=3,
            verifiable_claim_ratio=0.80,
            avg_claim_confidence=0.70,
            unsupported_claim_ratio=0.20,
            contradicted_claim_ratio=0.0,
            source_attribution_score=0.30,
            specificity_score=0.70,
            temporal_accuracy_score=0.70,
            numeric_consistency_score=0.70,
            lexical_diversity_score=0.60,
            answer_length_ratio=0.30,
        )

        result = compute_ensemble(sv_low)
        self.assertGreaterEqual(result.risk_score, 0.0)
        self.assertLessEqual(result.risk_score, 1.0)

        # The historical bug forced a minimum of 0.70 whenever source_count == 0.
        self.assertLess(
            result.risk_score,
            0.70,
            msg=f"Expected risk_score < 0.70 for low-risk no-retrieval case, got {result.risk_score}",
        )

    def test_no_retrieval_increases_risk_but_keeps_variability(self) -> None:
        """No-retrieval should increase risk, but different signals should still yield different scores."""
        from src.app.ml.ensemble_scorer import SignalVector, compute_ensemble

        base_kwargs = dict(
            domain_risk=0.85,
            support_ratio=0.0,
            contradiction_score=0.35,
            variance_score=0.35,
            token_uncertainty=0.35,
            claim_count=2,
            verifiable_claim_ratio=0.70,
            avg_claim_confidence=0.60,
            unsupported_claim_ratio=0.30,
            contradicted_claim_ratio=0.10,
        )

        with_retrieval = SignalVector(has_retrieval=True, source_count=3, **base_kwargs)
        no_retrieval = SignalVector(has_retrieval=False, source_count=0, **base_kwargs)

        r_with = compute_ensemble(with_retrieval).risk_score
        r_no = compute_ensemble(no_retrieval).risk_score

        self.assertGreater(
            r_no,
            r_with,
            msg=f"Expected no-retrieval score to be higher (penalty applied). with={r_with}, no={r_no}",
        )

        # Variability check: a materially different signal vector should change the score.
        sv_high = SignalVector(
            has_retrieval=False,
            source_count=0,
            domain_risk=0.85,
            support_ratio=0.0,
            contradiction_score=0.75,
            variance_score=0.75,
            token_uncertainty=0.90,
            fabrication_score=0.60,
            overconfidence_score=0.60,
            vagueness_score=0.60,
            claim_count=4,
            verifiable_claim_ratio=0.30,
            avg_claim_confidence=0.30,
            unsupported_claim_ratio=0.90,
            contradicted_claim_ratio=0.20,
            medical_claim_without_source=0.80,
        )
        r_high = compute_ensemble(sv_high).risk_score

        self.assertGreater(
            abs(r_high - r_no),
            0.05,
            msg=f"Expected score to vary with signals (delta > 0.05). base_no={r_no}, high={r_high}",
        )


if __name__ == "__main__":
    unittest.main()
