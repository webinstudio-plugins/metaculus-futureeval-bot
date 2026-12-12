"""Comprehensive unit tests for calibration math, CDF validity, market matching, guardrails, and API compliance."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bot.calibration import (
    brier_score,
    build_cdf_from_quantiles,
    clamp_probability,
    compute_cdf_xaxis,
    extremize_probability,
    fit_extremizing_alpha,
    log_odds_pool,
    log_score,
    metaculus_binary_baseline_score,
    normalize_multiple_choice,
    pool_multiple_choice,
    standardize_metaculus_cdf,
    validate_metaculus_cdf,
)
from bot.config import BotConfig
from bot.evidence_engine import compute_market_similarity, estimate_base_rate, extract_query_terms
from bot.forecaster import EnsembleForecaster, estimate_token_cost_usd, extract_json_object
from bot.metaculus_client import MetaculusClient
from bot.models import EvidenceBundle, MarketSignal, MetaculusQuestion, QuestionScaling


class TestCalibrationMath(unittest.TestCase):
    def test_clamp_probability_extremes_and_nan(self) -> None:
        self.assertEqual(clamp_probability(0.0), 0.01)
        self.assertEqual(clamp_probability(1.0), 0.99)
        self.assertEqual(clamp_probability(-5.0), 0.01)
        self.assertEqual(clamp_probability(float("nan")), 0.5)
        self.assertAlmostEqual(clamp_probability(0.63), 0.63)

    def test_extremizing_sharpens_away_from_half(self) -> None:
        self.assertAlmostEqual(extremize_probability(0.5, alpha=1.4), 0.5, places=6)
        self.assertGreater(extremize_probability(0.7, alpha=1.3), 0.7)
        self.assertLess(extremize_probability(0.3, alpha=1.3), 0.3)
        # Hard clamp strictly respected even for extreme alpha
        self.assertEqual(extremize_probability(0.999, alpha=5.0), 0.99)
        self.assertEqual(extremize_probability(0.001, alpha=5.0), 0.01)

    def test_log_odds_pooling_symmetry_and_weighting(self) -> None:
        # Equal symmetric probabilities pool to 0.5
        self.assertAlmostEqual(log_odds_pool([0.2, 0.8], [1.0, 1.0], alpha=1.0), 0.5, places=6)
        # Higher weight on high probability pulls aggregate above 0.5
        pooled = log_odds_pool([0.3, 0.85], [1.0, 3.0], alpha=1.15)
        self.assertGreater(pooled, 0.70)
        self.assertLessEqual(pooled, 0.99)

    def test_proper_scoring_rules(self) -> None:
        self.assertAlmostEqual(brier_score(0.5, 1), 0.25)
        self.assertAlmostEqual(brier_score(0.5, 0), 0.25)
        self.assertAlmostEqual(metaculus_binary_baseline_score(0.5, 1), 0.0, places=6)
        self.assertGreater(metaculus_binary_baseline_score(0.8, 1), 0.0)
        self.assertLess(metaculus_binary_baseline_score(0.8, 0), 0.0)
        self.assertGreater(log_score(0.8, 1), log_score(0.5, 1))

    def test_fit_extremizing_alpha_recovers_sharpening(self) -> None:
        # Underconfident synthetic forecaster (true labels sharper than raw probs)
        probs = [0.60, 0.65, 0.62, 0.38, 0.35, 0.40, 0.70, 0.30]
        outcomes = [1, 1, 1, 0, 0, 0, 1, 0]
        alpha, score = fit_extremizing_alpha(probs, outcomes)
        self.assertGreater(alpha, 1.1)
        self.assertGreater(score, -0.5)


class TestMetaculusCDFCompliance(unittest.TestCase):
    def _assert_valid_cdf(self, scaling: QuestionScaling, quantiles: dict[float, float]) -> None:
        cdf = build_cdf_from_quantiles(quantiles, scaling)
        ok, errs = validate_metaculus_cdf(cdf, scaling)
        self.assertTrue(ok, f"CDF validation failed: {errs}")
        self.assertEqual(len(cdf), scaling.cdf_size)

    def test_numeric_201_open_both_bounds(self) -> None:
        scaling = QuestionScaling(
            range_min=6.0,
            range_max=22.0,
            open_lower_bound=True,
            open_upper_bound=True,
            inbound_outcome_count=200,
        )
        quantiles = {0.10: 9.0, 0.25: 11.5, 0.50: 14.0, 0.75: 16.5, 0.90: 19.0}
        cdf = build_cdf_from_quantiles(quantiles, scaling)
        ok, errs = validate_metaculus_cdf(cdf, scaling)
        self.assertTrue(ok, errs)
        self.assertEqual(len(cdf), 201)
        self.assertGreaterEqual(cdf[0], 0.001)
        self.assertLessEqual(cdf[-1], 0.999)

    def test_numeric_201_closed_both_bounds(self) -> None:
        scaling = QuestionScaling(
            range_min=0.0,
            range_max=100.0,
            open_lower_bound=False,
            open_upper_bound=False,
            inbound_outcome_count=200,
        )
        cdf = build_cdf_from_quantiles({0.10: 20.0, 0.50: 50.0, 0.90: 80.0}, scaling)
        ok, errs = validate_metaculus_cdf(cdf, scaling)
        self.assertTrue(ok, errs)
        self.assertEqual(cdf[0], 0.0)
        self.assertEqual(cdf[-1], 1.0)

    def test_numeric_log_scaled_with_zero_point(self) -> None:
        scaling = QuestionScaling(
            range_min=10.0,
            range_max=10000.0,
            zero_point=0.0,
            open_lower_bound=False,
            open_upper_bound=True,
            inbound_outcome_count=200,
        )
        xaxis = compute_cdf_xaxis(scaling)
        self.assertEqual(len(xaxis), 201)
        self.assertAlmostEqual(xaxis[0], 10.0, places=4)
        self.assertAlmostEqual(xaxis[-1], 10000.0, places=4)
        # Geometric midpoint of [10, 10000] is ~316.23 (much lower than arithmetic 5005)
        self.assertLess(xaxis[100], 500.0)
        self._assert_valid_cdf(scaling, {0.10: 50.0, 0.50: 350.0, 0.90: 2500.0})

    def test_discrete_non_201_cdf_size(self) -> None:
        scaling = QuestionScaling(
            range_min=-0.5,
            range_max=15.5,
            open_lower_bound=False,
            open_upper_bound=True,
            inbound_outcome_count=16,
        )
        cdf = build_cdf_from_quantiles({0.10: 2.0, 0.50: 6.0, 0.90: 11.0}, scaling)
        ok, errs = validate_metaculus_cdf(cdf, scaling)
        self.assertTrue(ok, errs)
        self.assertEqual(len(cdf), 17)
        self.assertEqual(cdf[0], 0.0)
        self.assertLessEqual(cdf[-1], 0.999)

    def test_spiky_raw_cdf_capped_to_metaculus_max_pmf(self) -> None:
        # Step function with a 0.95 single-bin jump must be smoothed below 0.20 cap
        raw = [0.0] * 100 + [0.95] * 101
        std = standardize_metaculus_cdf(raw, open_lower_bound=False, open_upper_bound=False)
        scaling = QuestionScaling(range_min=0, range_max=100, inbound_outcome_count=200)
        ok, errs = validate_metaculus_cdf(std, scaling)
        self.assertTrue(ok, errs)
        self.assertLessEqual(float(np.diff(std).max()), 0.20)

    def test_date_question_iso_continuous_range(self) -> None:
        # Metaculus date questions supply ISO-8601 timestamps in continuous_range
        iso_range = [
            f"2026-01-{day:02d}T00:00:00Z" for day in range(1, 21)
        ] + [f"2026-02-{day:02d}T00:00:00Z" for day in range(1, 22)]
        scaling = QuestionScaling(
            open_lower_bound=True,
            open_upper_bound=True,
            inbound_outcome_count=len(iso_range) - 1,
            continuous_range=iso_range,  # type: ignore[arg-type]
        )
        xaxis = compute_cdf_xaxis(scaling)
        self.assertEqual(len(xaxis), len(iso_range))
        self.assertGreater(xaxis[-1], xaxis[0])
        cdf = build_cdf_from_quantiles(
            {0.10: float(xaxis[5]), 0.50: float(xaxis[20]), 0.90: float(xaxis[35])},
            scaling,
        )
        ok, errs = validate_metaculus_cdf(cdf, scaling)
        self.assertTrue(ok, errs)


class TestMultipleChoiceSimplex(unittest.TestCase):
    def test_dirichlet_simplex_normalization_and_bounds(self) -> None:
        opts = ["Zero", "1-3 inches", "3-6 inches", "6+ inches"]
        normed = normalize_multiple_choice({"Zero": 1.0, "1-3 inches": 0.0}, opts)
        self.assertEqual(set(normed.keys()), set(opts))
        self.assertAlmostEqual(sum(normed.values()), 1.0, places=5)
        for v in normed.values():
            self.assertGreaterEqual(v, 0.005)
            self.assertLessEqual(v, 0.99)

    def test_pool_multiple_choice_aggregates_cleanly(self) -> None:
        opts = ["A", "B", "C"]
        pooled = pool_multiple_choice(
            [{"A": 0.7, "B": 0.2, "C": 0.1}, {"A": 0.6, "B": 0.3, "C": 0.1}],
            opts,
            weights=[1.0, 1.0],
        )
        self.assertAlmostEqual(sum(pooled.values()), 1.0, places=5)
        self.assertGreater(pooled["A"], pooled["B"])
        self.assertGreater(pooled["B"], pooled["C"])


class TestMarketMatchingAndEvidence(unittest.TestCase):
    def test_market_similarity_matches_and_rejects_year_mismatch(self) -> None:
        q_target = "Will Tesla deliver a production Cybercab to an external retail customer before January 1, 2027?"
        q_good = "Will Tesla deliver a Cybercab to a customer before 2027?"
        q_wrong_year = "Will Tesla deliver a Cybercab before 2025?"
        q_unrelated = "Will the Bank of Japan hike rates in March 2027?"

        s_good = compute_market_similarity(q_target, q_good)
        s_year = compute_market_similarity(q_target, q_wrong_year)
        s_bad = compute_market_similarity(q_target, q_unrelated)

        self.assertGreater(s_good, 0.55)
        self.assertGreater(s_good, s_year)
        self.assertLess(s_bad, 0.20)

    def test_base_rate_extractor_differentiates_tail_risk_and_macro(self) -> None:
        q_war = MetaculusQuestion(
            post_id=1, question_id=1, title="Will the U.S. and Iran enter war before January 2027?",
            question_type="binary", status="open", url="",
        )
        q_fed = MetaculusQuestion(
            post_id=2, question_id=2, title="Will the Fed cut interest rates at the March 2027 FOMC meeting?",
            question_type="binary", status="open", url="",
        )
        b_war = estimate_base_rate(q_war)
        b_fed = estimate_base_rate(q_fed)
        self.assertLess(b_war.prior_probability, b_fed.prior_probability)
        self.assertGreaterEqual(len(extract_query_terms(q_war.title)), 2)


class TestPayloadComplianceDryRunAndGuardrails(unittest.TestCase):
    def test_metaculus_payload_schemas_exact(self) -> None:
        q_bin = MetaculusQuestion(post_id=10, question_id=101, title="Binary?", question_type="binary", status="open", url="")
        p_bin = MetaculusClient.build_forecast_payload(q_bin, binary_prob=0.73)
        self.assertEqual(p_bin, {"question": 101, "source": "api", "probability_yes": 0.73})

        q_num = MetaculusQuestion(
            post_id=11, question_id=102, title="Num?", question_type="numeric", status="open", url="",
            scaling=QuestionScaling(range_min=0, range_max=100, open_lower_bound=True, open_upper_bound=True, inbound_outcome_count=200),
        )
        cdf = build_cdf_from_quantiles({0.1: 20, 0.5: 50, 0.9: 80}, q_num.scaling)
        p_num = MetaculusClient.build_forecast_payload(q_num, continuous_cdf=cdf)
        self.assertEqual(p_num["question"], 102)
        self.assertEqual(len(p_num["continuous_cdf"]), 201)

        q_mc = MetaculusQuestion(
            post_id=12, question_id=103, title="MC?", question_type="multiple_choice", status="open", url="",
            options=["Yes", "No", "Maybe"],
        )
        p_mc = MetaculusClient.build_forecast_payload(q_mc, mc_probs={"Yes": 0.5, "No": 0.3, "Maybe": 0.2})
        self.assertIn("probability_yes_per_category", p_mc)
        self.assertAlmostEqual(sum(p_mc["probability_yes_per_category"].values()), 1.0, places=5)

    def test_dry_run_never_calls_http_post_and_logs_ledger(self) -> None:
        cfg = BotConfig(metaculus_token="")
        client = MetaculusClient(cfg)
        forecaster = EnsembleForecaster(cfg)
        q = MetaculusQuestion(
            post_id=999, question_id=1999, title="Will SpaceX launch Starship successfully in 2027?",
            question_type="binary", status="open", url="https://www.metaculus.com/questions/999/",
        )
        ev = EvidenceBundle(
            question_id=1999,
            query_terms=["SpaceX", "Starship", "2027"],
            market_signals=[
                MarketSignal(
                    source="manifold", market_id="m1", question="SpaceX Starship launch 2027",
                    probability=0.78, similarity=0.80, volume_usd=50000.0,
                )
            ],
            base_rate=estimate_base_rate(q),
        )
        fc = forecaster.forecast(q, ev, force_statistical=True)
        self.assertIsNotNone(fc.binary_probability)
        self.assertTrue(0.01 <= fc.binary_probability <= 0.99)

        with patch.object(client.session, "request") as mock_req:
            submitted, commented = client.submit_forecast(fc, dry_run=True)
            self.assertFalse(submitted)
            self.assertFalse(commented)
            mock_req.assert_not_called()

        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "ledger.jsonl"
            forecaster.append_ledger(fc, path=ledger)
            lines = ledger.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["question_id"], 1999)
            self.assertTrue(rec["dry_run"])

    def test_cost_guardrail_and_json_parser(self) -> None:
        self.assertGreater(estimate_token_cost_usd("gpt-4o-mini", 1000, 500), 0.0)
        cfg = BotConfig(max_usd_per_run=0.01)
        f = EnsembleForecaster(cfg)
        f.run_spend_usd = 0.01
        self.assertFalse(f._can_spend(0.02))
        parsed = extract_json_object('Here is output:\n```json\n{"probability": 0.64, "reasoning": "ok"}\n```')
        self.assertEqual(parsed["probability"], 0.64)


if __name__ == "__main__":
    unittest.main()
