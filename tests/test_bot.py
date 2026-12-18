"""Comprehensive unit tests for calibration math, CDF validity, market matching, guardrails, and API compliance."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests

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
from bot.evidence_engine import EvidenceEngine, compute_market_similarity, estimate_base_rate, extract_query_terms
from bot.financial_signals import FinancialSignalClient, SeriesSnapshot
from bot.forecaster import EnsembleForecaster, estimate_token_cost_usd, extract_json_object
from bot.market_consensus import (
    ExternalMarketConsensusClient,
    blend_prior_with_market_consensus,
    compute_market_consensus,
    evaluate_market_match,
    map_external_options_to_metaculus,
)
from bot.metaculus_client import MetaculusClient, MetaculusAPIError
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


class TestExternalMarketConsensus(unittest.TestCase):
    """High-precision external prediction market matching, consensus, timeout, and zero-leakage tests."""

    def test_exact_and_alias_semantic_matches_accepted(self) -> None:
        ev1 = evaluate_market_match(
            "Will the Federal Reserve cut interest rates in March 2027?",
            "Will the Fed cut interest rates at the March 2027 FOMC meeting?",
        )
        self.assertTrue(ev1.is_match, ev1)
        self.assertGreaterEqual(ev1.score, 0.60)
        self.assertIn("fed", ev1.shared_entities)

        # Boundary equivalence: "before January 1, 2027" == "by the end of 2026"
        ev2 = evaluate_market_match(
            "Will Tesla deliver a Cybercab to a retail customer before January 1, 2027?",
            "Will Tesla deliver a Cybercab to a retail customer by the end of 2026?",
        )
        self.assertTrue(ev2.is_match, ev2)
        self.assertGreaterEqual(ev2.score, 0.70)

        # Currency shorthand equivalence: "$150,000" == "$150k"
        ev3 = evaluate_market_match(
            "Will Bitcoin exceed $150,000 before December 31, 2026?",
            "Will BTC exceed $150k by December 31, 2026?",
        )
        self.assertTrue(ev3.is_match, ev3)
        self.assertGreaterEqual(ev3.score, 0.70)

    def test_false_positive_rejections(self) -> None:
        # 1. Completely unrelated topic
        ev_unrelated = evaluate_market_match(
            "Will OpenAI release GPT-5 before July 2026?",
            "Will the Bank of Japan hike interest rates in July 2026?",
        )
        self.assertFalse(ev_unrelated.is_match)

        # 2. Same entity & same year, completely different event (OpenAI GPT-5 vs OpenAI IPO)
        ev_same_ent = evaluate_market_match(
            "Will OpenAI release GPT-5 before July 2026?",
            "Will OpenAI go public via an IPO in 2026?",
        )
        self.assertFalse(ev_same_ent.is_match)
        self.assertIn(ev_same_ent.rejection_reason, ("insufficient_token_overlap", "low_similarity"))

        # 3. Same verb & year, completely different entities (SpaceX Starship vs Blue Origin New Glenn)
        ev_diff_ent = evaluate_market_match(
            "Will SpaceX launch Starship successfully in 2027?",
            "Will Blue Origin launch New Glenn successfully in 2027?",
        )
        self.assertFalse(ev_diff_ent.is_match)
        self.assertEqual(ev_diff_ent.rejection_reason, "entity_mismatch")

        # 4. Same entity & verb & year, mismatched numeric price threshold ($150k vs $100k)
        ev_thresh = evaluate_market_match(
            "Will Bitcoin exceed $150,000 before December 31, 2026?",
            "Will Bitcoin exceed $100,000 before December 31, 2026?",
        )
        self.assertFalse(ev_thresh.is_match)
        self.assertEqual(ev_thresh.rejection_reason, "threshold_mismatch")

    def test_negation_direction_and_year_month_mismatch_rejections(self) -> None:
        # Negation flip
        ev_neg = evaluate_market_match(
            "Will the Fed cut interest rates in March 2027?",
            "Will the Fed NOT cut interest rates in March 2027?",
        )
        self.assertFalse(ev_neg.is_match)
        self.assertEqual(ev_neg.rejection_reason, "negation_mismatch")

        # Directional antonym flip (cut vs hike)
        ev_dir = evaluate_market_match(
            "Will the Fed cut interest rates in March 2027?",
            "Will the Fed hike interest rates in March 2027?",
        )
        self.assertFalse(ev_dir.is_match)
        self.assertEqual(ev_dir.rejection_reason, "direction_mismatch")

        # Year mismatch (2027 vs 2025)
        ev_year = evaluate_market_match(
            "Will Tesla deliver a Cybercab before 2027?",
            "Will Tesla deliver a Cybercab before 2025?",
        )
        self.assertFalse(ev_year.is_match)
        self.assertEqual(ev_year.rejection_reason, "year_mismatch")

        # Calendar month mismatch within same year (March vs September FOMC)
        ev_month = evaluate_market_match(
            "Will the Fed cut interest rates at the March 2027 FOMC meeting?",
            "Will the Fed cut interest rates at the September 2027 FOMC meeting?",
        )
        self.assertFalse(ev_month.is_match)
        self.assertEqual(ev_month.rejection_reason, "deadline_month_mismatch")

    def test_liquidity_weighted_log_odds_consensus_and_adaptive_blend_cap(self) -> None:
        low_liq = MarketSignal(
            source="manifold",
            market_id="m_low",
            question="Will the Fed cut interest rates in March 2027?",
            probability=0.20,
            similarity=0.85,
            volume_usd=1000.0,
            liquidity=300.0,
            url="https://manifold.markets/example/fed-cut-mar-2027",
        )
        high_liq = MarketSignal(
            source="polymarket",
            market_id="p_high",
            question="Will the Fed cut interest rates at the March 2027 FOMC meeting?",
            probability=0.82,
            similarity=0.85,
            volume_usd=800_000.0,
            liquidity=250_000.0,
            url="https://polymarket.com/event/fed-cut-march-2027",
        )
        cons = compute_market_consensus([low_liq, high_liq], min_similarity=0.50, max_blend_weight=0.65)
        self.assertIsNotNone(cons.probability)
        # High-liquidity Polymarket (0.82) must heavily outweigh low-liquidity Manifold (0.20)
        self.assertGreater(cons.probability, 0.72)
        self.assertLessEqual(cons.probability, 0.99)
        self.assertGreaterEqual(cons.probability, 0.01)
        # Adaptive weight is strictly capped at <= 0.65 even with deep multi-source liquidity
        self.assertLessEqual(cons.adaptive_weight, 0.65)
        self.assertGreaterEqual(cons.adaptive_weight, 0.50)
        self.assertEqual(set(cons.sources_used), {"polymarket", "manifold"})

        # Lower similarity & lower liquidity -> meaningfully smaller adaptive blend weight
        mod_sig = MarketSignal(
            source="manifold",
            market_id="m_mod",
            question="Fed cut rates March 2027",
            probability=0.82,
            similarity=0.52,
            volume_usd=500.0,
            liquidity=220.0,
        )
        cons_mod = compute_market_consensus([mod_sig], min_similarity=0.50, max_blend_weight=0.65)
        self.assertLess(cons_mod.adaptive_weight, cons.adaptive_weight)

        # Verify genuine log-odds pooling (not linear average): equal-weight (0.20, 0.90) -> 0.600, not 0.550
        eq_a = MarketSignal(
            source="manifold", market_id="eq_a", question="Fed rate cut March 2027",
            probability=0.20, similarity=0.80, volume_usd=5000.0, liquidity=1000.0,
        )
        eq_b = MarketSignal(
            source="manifold", market_id="eq_b", question="Fed rate cut March 2027",
            probability=0.90, similarity=0.80, volume_usd=5000.0, liquidity=1000.0,
        )
        cons_eq = compute_market_consensus([eq_a, eq_b], min_similarity=0.50)
        self.assertAlmostEqual(cons_eq.probability, 0.60, places=3)

        # Blending extreme prior + extreme consensus stays strictly within [0.01, 0.99]
        extreme_sig = MarketSignal(
            source="polymarket", market_id="p_ext", question="Extreme match",
            probability=0.9999, similarity=0.98, volume_usd=5_000_000.0, liquidity=1_000_000.0,
        )
        cons_ext = compute_market_consensus([extreme_sig])
        blended_ext = blend_prior_with_market_consensus(0.999, cons_ext)
        self.assertLessEqual(blended_ext, 0.99)
        self.assertGreaterEqual(blended_ext, 0.01)

    def test_api_liquidity_volume_filters_and_outcome_validation(self) -> None:
        cfg = BotConfig(
            manifold_min_liquidity=200.0,
            polymarket_min_volume=5000.0,
            market_min_similarity=0.50,
            market_timeout_sec=5.0,
        )
        client = ExternalMarketConsensusClient(cfg)

        poly_payload = [
            # Valid high-volume Yes/No match
            {
                "id": "poly_good",
                "question": "Will the Fed cut interest rates in March 2027?",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0.76", "0.24"]',
                "volumeNum": 125000,
                "liquidityNum": 45000,
                "slug": "fed-cut-march-2027",
                "closed": False,
                "active": True,
            },
            # Rejected: volume below $5000 threshold
            {
                "id": "poly_low_vol",
                "question": "Will the Fed cut interest rates in March 2027?",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0.15", "0.85"]',
                "volumeNum": 1200,
                "liquidityNum": 400,
                "closed": False,
                "active": True,
            },
            # Rejected: non-Yes/No outcomes (e.g. sports matchup)
            {
                "id": "poly_non_binary",
                "question": "Will the Fed cut interest rates in March 2027?",
                "outcomes": '["Cut 25bps", "Hold"]',
                "outcomePrices": '["0.50", "0.50"]',
                "volumeNum": 90000,
                "liquidityNum": 20000,
                "closed": False,
                "active": True,
            },
        ]
        manifold_payload = [
            # Valid liquid match (liquidity >= 200)
            {
                "id": "mani_good",
                "question": "Will the Federal Reserve cut interest rates in March 2027?",
                "probability": 0.72,
                "totalLiquidity": 850.0,
                "volume": 9500.0,
                "outcomeType": "BINARY",
                "isResolved": False,
                "url": "https://manifold.markets/user/fed-cut-mar-2027",
            },
            # Rejected: low liquidity (< 200)
            {
                "id": "mani_illiquid",
                "question": "Will the Federal Reserve cut interest rates in March 2027?",
                "probability": 0.10,
                "totalLiquidity": 95.0,
                "volume": 300.0,
                "outcomeType": "BINARY",
                "isResolved": False,
            },
            # Rejected: already resolved (zero-leakage guard)
            {
                "id": "mani_resolved",
                "question": "Will the Federal Reserve cut interest rates in March 2027?",
                "probability": 0.99,
                "totalLiquidity": 2000.0,
                "volume": 20000.0,
                "outcomeType": "BINARY",
                "isResolved": True,
            },
            # Rejected: wrong year
            {
                "id": "mani_wrong_year",
                "question": "Will the Federal Reserve cut interest rates in March 2025?",
                "probability": 0.05,
                "totalLiquidity": 3000.0,
                "volume": 40000.0,
                "outcomeType": "BINARY",
                "isResolved": False,
            },
        ]

        def fake_get(url: str, params=None, timeout=None, **kwargs):
            # Enforce short timeout <= 6.0s on every external market request
            self.assertIsNotNone(timeout)
            self.assertLessEqual(float(timeout), 6.0)
            resp = MagicMock()
            resp.status_code = 200
            if "polymarket" in url:
                resp.json.return_value = poly_payload
            else:
                resp.json.return_value = manifold_payload
            return resp

        with patch.object(client.session, "get", side_effect=fake_get):
            cons = client.gather_consensus(
                question_text="Will the Fed cut interest rates at the March 2027 FOMC meeting?",
                query_terms=["Fed", "interest", "rates", "2027"],
            )

        self.assertEqual(len(cons.matched_signals), 2)
        self.assertEqual({s.market_id for s in cons.matched_signals}, {"poly_good", "mani_good"})
        self.assertIsNotNone(cons.probability)
        self.assertTrue(0.72 <= cons.probability <= 0.77)

    def test_graceful_timeout_and_http_error_handling(self) -> None:
        cfg = BotConfig(market_timeout_sec=4.0)
        engine = EvidenceEngine(cfg)
        q = MetaculusQuestion(
            post_id=77,
            question_id=777,
            title="Will the Fed cut interest rates in March 2027?",
            question_type="binary",
            status="open",
            url="",
        )

        # Simulate timeout on all external market APIs -> must never raise, returns empty signals
        with patch.object(engine.session, "get", side_effect=requests.Timeout("read timed out")):
            bundle = engine.gather(q, enable_markets=True, enable_web_context=False)
            self.assertEqual(bundle.market_signals, [])
            self.assertEqual(bundle.source_status["polymarket"], "unavailable_network")
            self.assertEqual(bundle.source_status["manifold"], "timeout")
            self.assertIsNone(bundle.market_consensus())

        # Simulate HTTP 429 rate-limit response -> graceful empty return
        rate_limited = MagicMock()
        rate_limited.status_code = 429
        engine2 = EvidenceEngine(cfg)
        with patch.object(engine2.session, "get", return_value=rate_limited):
            sigs_m, st_m = engine2.search_manifold(q.title, ["Fed", "2027"])
            self.assertEqual(sigs_m, [])
            self.assertEqual(st_m, "http_429")

    def test_forecaster_cites_external_markets_and_preserves_zero_leakage(self) -> None:
        cfg = BotConfig(
            openai_api_key="",
            anthropic_api_key="",
            gemini_api_key="",
            openrouter_api_key="",
            market_max_blend_weight=0.65,
        )
        forecaster = EnsembleForecaster(cfg)
        matched_title = "Will the Fed cut interest rates at the March 2027 FOMC meeting?"
        ev = EvidenceBundle(
            question_id=888,
            query_terms=["Fed", "interest", "rates", "2027"],
            market_signals=[
                MarketSignal(
                    source="polymarket",
                    market_id="pm_888",
                    question=matched_title,
                    probability=0.80,
                    similarity=0.90,
                    volume_usd=350_000.0,
                    liquidity=120_000.0,
                    url="https://polymarket.com/event/fed-cut-march-2027",
                ),
                # Forbidden source MUST be ignored by consensus engine (Metaculus rule compliance)
                MarketSignal(
                    source="metaculus",
                    market_id="mc_forbidden",
                    question=matched_title,
                    probability=0.05,
                    similarity=1.0,
                    volume_usd=999_999.0,
                    liquidity=999_999.0,
                ),
            ],
            base_rate=estimate_base_rate(
                MetaculusQuestion(
                    post_id=88, question_id=888, title=matched_title,
                    question_type="binary", status="open", url="",
                )
            ),
        )

        # Zero-leakage test: Metaculus community_prediction must have ZERO effect on forecast output
        q_none = MetaculusQuestion(
            post_id=88, question_id=888, title=matched_title,
            question_type="binary", status="open", url="", community_prediction=None,
        )
        q_high_cp = MetaculusQuestion(
            post_id=88, question_id=888, title=matched_title,
            question_type="binary", status="open", url="", community_prediction=0.99,
        )
        q_low_cp = MetaculusQuestion(
            post_id=88, question_id=888, title=matched_title,
            question_type="binary", status="open", url="", community_prediction=0.01,
        )

        fc_none = forecaster.forecast(q_none, ev)
        fc_high = forecaster.forecast(q_high_cp, ev)
        fc_low = forecaster.forecast(q_low_cp, ev)

        self.assertEqual(fc_none.binary_probability, fc_high.binary_probability)
        self.assertEqual(fc_none.binary_probability, fc_low.binary_probability)
        self.assertEqual(fc_none.total_cost_usd, 0.0)
        self.assertEqual(fc_none.mode, "statistical_fallback")
        # Polymarket 80% consensus should pull forecast well above 46% macro base rate (not dragged by forbidden metaculus 5%)
        self.assertGreater(fc_none.binary_probability, 0.65)
        self.assertLessEqual(fc_none.binary_probability, 0.99)

        # Verify transparent market title + odds citation in reasoning markdown
        self.assertIn(matched_title, fc_none.reasoning_markdown)
        self.assertIn("80.0%", fc_none.reasoning_markdown)
        self.assertIn("POLYMARKET", fc_none.reasoning_markdown)

        # Verify exclude_market_id strictly filters self-match in Manifold search (zero-leakage backtest guard)
        client = ExternalMarketConsensusClient(cfg)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = [
            {
                "id": "self_id",
                "question": matched_title,
                "probability": 0.91,
                "totalLiquidity": 1000.0,
                "volume": 5000.0,
                "outcomeType": "BINARY",
                "isResolved": False,
            }
        ]
        with patch.object(client.session, "get", return_value=mock_resp):
            sigs, st = client.fetch_manifold_signals(
                question_text=matched_title,
                query_terms=["Fed", "2027"],
                exclude_market_id="self_id",
            )
        self.assertEqual(st, "ok")
        self.assertEqual(sigs, [])

    def test_optional_llm_env_hooks_default_zero_cost_and_activate_cleanly(self) -> None:
        with patch.dict("os.environ", {"ENSEMBLE_MODELS": ""}, clear=False):
            cfg_zero = BotConfig(
                openai_api_key="",
                anthropic_api_key="",
                gemini_api_key="",
                openrouter_api_key="",
            )
            self.assertFalse(cfg_zero.has_llm_credentials)
            self.assertEqual(cfg_zero.configured_llm_specs(), [])

            cfg_gemini = BotConfig(
                openai_api_key="",
                anthropic_api_key="",
                gemini_api_key="test-gemini-key",
                openrouter_api_key="",
            )
            self.assertTrue(cfg_gemini.has_llm_credentials)
            self.assertEqual(cfg_gemini.configured_llm_specs(), [("gemini", cfg_gemini.gemini_model)])

            cfg_multi = BotConfig(
                openai_api_key="test-oa",
                anthropic_api_key="test-an",
                gemini_api_key="test-ge",
                openrouter_api_key="",
            )
            providers = [p for p, _ in cfg_multi.configured_llm_specs()]
            self.assertEqual(providers, ["openai", "anthropic", "gemini"])

            cfg_ghm = BotConfig(
                openai_api_key="",
                anthropic_api_key="",
                gemini_api_key="",
                openrouter_api_key="",
                github_models_token="ghs_test_token",
                github_models_ensemble="openai/gpt-4.1,openai/gpt-4o-mini",
            )
            self.assertTrue(cfg_ghm.has_llm_credentials)
            self.assertEqual(
                cfg_ghm.configured_llm_specs(),
                [("github_models", "openai/gpt-4.1"), ("github_models", "openai/gpt-4o-mini")],
            )


class TestPreFlightUpgrades(unittest.TestCase):
    """Tests for MiniBench dynamic discovery, Kalshi v2 schema, strict CDF math, quant signals, and MC markets."""

    def test_strict_cdf_compliance_across_extreme_discrete_bins(self) -> None:
        for bins in (3, 5, 11, 16, 101, 200, 301):
            for open_lo in (False, True):
                for open_hi in (False, True):
                    scaling = QuestionScaling(
                        range_min=0.0,
                        range_max=100.0,
                        open_lower_bound=open_lo,
                        open_upper_bound=open_hi,
                        inbound_outcome_count=bins,
                    )
                    # Extreme spiky step CDF stresses both min-step and max-PMF bounds
                    n = bins + 1
                    raw = [0.0] * (n // 2) + [0.99] * (n - n // 2)
                    cdf = standardize_metaculus_cdf(raw, open_lo, open_hi)
                    ok, errs = validate_metaculus_cdf(cdf, scaling)
                    self.assertTrue(ok, f"Failed bins={bins} open=({open_lo},{open_hi}): {errs}")
                    diffs = np.diff(cdf)
                    self.assertGreaterEqual(float(diffs.min()), (0.01 / bins) - 1e-9)
                    self.assertLessEqual(float(diffs.max()), 0.20 * (200.0 / bins) + 1e-7)

    def test_log_scaled_numeric_forecaster_does_not_dump_tail_mass(self) -> None:
        forecaster = EnsembleForecaster(BotConfig())
        q = MetaculusQuestion(
            post_id=501,
            question_id=5001,
            title="How many AI compute units will be deployed?",
            question_type="numeric",
            status="open",
            url="",
            scaling=QuestionScaling(
                range_min=10.0,
                range_max=10000.0,
                zero_point=0.0,
                open_lower_bound=True,
                open_upper_bound=True,
                inbound_outcome_count=200,
            ),
        )
        fc = forecaster.forecast(q, EvidenceBundle(question_id=5001, query_terms=[]), force_statistical=True)
        self.assertIsNotNone(fc.continuous_cdf)
        ok, errs = validate_metaculus_cdf(fc.continuous_cdf, q.scaling)
        self.assertTrue(ok, errs)
        # Properly centered in log space -> outer tail probabilities must stay modest (<10% each)
        self.assertLess(fc.continuous_cdf[0], 0.10)
        self.assertGreater(fc.continuous_cdf[-1], 0.90)

    def test_dynamic_minibench_discovery_and_rollover_fallback(self) -> None:
        client = MetaculusClient(BotConfig())
        now = datetime(2026, 12, 14, 0, 15, tzinfo=timezone.utc)

        # Case 1: Active minibench alias resolves directly to numeric id 33228
        with patch.object(
            client,
            "fetch_tournament_meta",
            return_value={
                "id": 33228,
                "slug": "minibench",
                "name": "MiniBench",
                "start_date": "2026-12-14T00:00:00Z",
                "forecasting_end_date": "2026-12-16T23:11:45Z",
                "prize_pool": "1000.00",
            },
        ):
            res = client.resolve_tournament_target("minibench", now_utc=now)
            self.assertEqual(res["id"], 33228)
            self.assertEqual(res["query_key"], 33228)
            self.assertEqual(res["resolved_via"], "direct_meta")

        # Case 2: If `minibench` alias is expired, automatically probes dated `minibench-2026-12-14`
        def fake_meta(slug_or_id):
            if str(slug_or_id) == "minibench":
                return {
                    "id": 33204,
                    "slug": "minibench-2026-11-30",
                    "forecasting_end_date": "2026-12-02T13:08:08Z",
                }
            if str(slug_or_id) == "minibench-2026-12-14":
                return {
                    "id": 33228,
                    "slug": "minibench-2026-12-14",
                    "name": "MiniBench - 2026-12-14",
                    "start_date": "2026-12-14T00:00:00Z",
                    "forecasting_end_date": "2026-12-16T23:11:45Z",
                }
            raise MetaculusAPIError("404 Not Found")

        with patch.object(client, "fetch_tournament_meta", side_effect=fake_meta):
            res2 = client.resolve_tournament_target("minibench", now_utc=now)
            self.assertEqual(res2["id"], 33228)
            self.assertEqual(res2["resolved_via"], "dated_minibench_probe")

    def test_lazy_hydration_skips_already_forecasted_posts(self) -> None:
        client = MetaculusClient(BotConfig())
        sample_posts = [
            {
                "id": 46014,
                "slug": "ust-10y",
                "title": "UST 10Y Yield",
                "status": "open",
                "question": {
                    "id": 46241,
                    "title": "UST 10Y Yield",
                    "type": "numeric",
                    "status": "open",
                    "scheduled_close_time": "2099-01-01T00:00:00Z",
                    "my_forecasts": {"latest": {"forecast_values": [0.0, 0.5, 1.0]}},
                },
            }
        ]
        with patch.object(client, "fetch_posts", return_value=sample_posts), patch.object(
            client, "fetch_post_detail"
        ) as mock_detail:
            qs = client.fetch_open_questions(
                tournament=33131,
                hydrate_details=True,
                skip_hydrate_if_forecasted=True,
            )
            self.assertEqual(len(qs), 1)
            self.assertTrue(qs[0].already_forecasted)
            mock_detail.assert_not_called()

    def test_kalshi_v2_fp_dollars_parser_and_mc_matching(self) -> None:
        engine = EvidenceEngine(BotConfig(kalshi_min_volume=500.0, market_min_similarity=0.50))
        kalshi_events_payload = {
            "events": [
                {
                    "event_ticker": "KXFED-27MAR",
                    "title": "Will the Fed cut interest rates in March 2027?",
                    "markets": [
                        {
                            "ticker": "KXFED-27MAR-YES",
                            "title": "Will the Fed cut interest rates in March 2027?",
                            "yes_sub_title": "Cut",
                            "status": "active",
                            "volume": None,
                            "volume_fp": "85420.50",
                            "open_interest_fp": "12500.00",
                            "liquidity": None,
                            "yes_bid_dollars": "0.6600",
                            "yes_ask_dollars": "0.6800",
                            "last_price_dollars": "0.6500",
                            "close_time": "2027-03-19T18:00:00Z",
                        }
                    ],
                },
                {
                    "event_ticker": "KXUNSG-26",
                    "title": "Who will be the next UN Secretary-General?",
                    "markets": [
                        {
                            "ticker": "KXUNSG-26-RG",
                            "title": "Who will be the next UN Secretary-General?",
                            "yes_sub_title": "Rafael Grossi",
                            "status": "active",
                            "volume_fp": "12000.00",
                            "open_interest_fp": "3000.00",
                            "yes_bid_dollars": "0.3800",
                            "yes_ask_dollars": "0.4200",
                            "close_time": "2026-12-31T00:00:00Z",
                        },
                        {
                            "ticker": "KXUNSG-26-MM",
                            "title": "Who will be the next UN Secretary-General?",
                            "yes_sub_title": "Mia Mottley",
                            "status": "active",
                            "volume_fp": "9500.00",
                            "open_interest_fp": "2500.00",
                            "yes_bid_dollars": "0.2800",
                            "yes_ask_dollars": "0.3200",
                            "close_time": "2026-12-31T00:00:00Z",
                        },
                    ],
                },
            ],
            "cursor": None,
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = kalshi_events_payload

        with patch.object(engine.session, "get", return_value=mock_resp):
            sigs, st = engine.search_kalshi("Will the Fed cut interest rates in March 2027?")
            self.assertEqual(st, "ok")
            self.assertEqual(len(sigs), 1)
            # Midpoint of bid 0.66 and ask 0.68 = 0.67
            self.assertAlmostEqual(sigs[0].probability, 0.67, places=4)
            self.assertGreater(sigs[0].volume_usd, 85000.0)
            self.assertGreater(sigs[0].liquidity, 12000.0)

            mc_probs, mc_src = engine.search_kalshi_mc(
                "Who will be the next UN Secretary-General?",
                ["Rafael Grossi", "Mia Mottley", "Other"],
            )
            self.assertIsNotNone(mc_probs)
            self.assertIn("kalshi_mc", mc_src)
            self.assertGreater(mc_probs["Rafael Grossi"], mc_probs["Mia Mottley"])

    def test_financial_quant_signals_binary_barrier_and_numeric_level(self) -> None:
        fclient = FinancialSignalClient(BotConfig())
        nasdaq_snap = SeriesSnapshot(
            symbol="^IXIC",
            source="yahoo_finance",
            spot=23500.0,
            closes=[23000.0 + i * 10.0 for i in range(51)],
            daily_log_vol=0.014,
            daily_abs_vol=320.0,
            rolling_mean=23250.0,
            as_of="2026-12-13",
        )
        oas_snap = SeriesSnapshot(
            symbol="BAMLH0A0HYM2",
            source="fred",
            spot=3.76,  # FRED reports in %, question range in bps [200, 600]
            closes=[3.5 + 0.01 * i for i in range(30)],
            daily_log_vol=0.015,
            daily_abs_vol=0.06,
            rolling_mean=3.65,
            as_of="2026-12-10",
        )

        # 1. Binary barrier question: NASDAQ close below 22,000 during December 2026
        q_bin = MetaculusQuestion(
            post_id=46828,
            question_id=47100,
            title="Will the NASDAQ close below 22,000 during December 2026?",
            question_type="binary",
            status="open",
            url="",
            scheduled_resolve_time="2026-12-31T21:00:00Z",
        )
        with patch.object(fclient, "fetch_asset", return_value=nasdaq_snap):
            sig_bin = fclient.analyze(q_bin)
        self.assertIsNotNone(sig_bin)
        self.assertIsNotNone(sig_bin.binary_prob)
        # Spot 23500 is ~6.4% above 22000; probability should be meaningful but well below 50%
        self.assertTrue(0.05 <= sig_bin.binary_prob <= 0.48, sig_bin)

        # 2. Numeric HY OAS in basis points (auto-converts FRED 3.76% -> 376 bps!)
        q_oas = MetaculusQuestion(
            post_id=46010,
            question_id=47222,
            title="What will be the ending value of the ICE BofA US High Yield Option-Adjusted Spread?",
            question_type="numeric",
            status="open",
            url="",
            unit="bps",
            scaling=QuestionScaling(range_min=200.0, range_max=600.0, open_lower_bound=True, open_upper_bound=True),
        )
        with patch.object(fclient, "fetch_asset", return_value=oas_snap):
            sig_oas = fclient.analyze(q_oas)
        self.assertIsNotNone(sig_oas)
        self.assertIsNotNone(sig_oas.numeric_quantiles)
        self.assertTrue(350.0 <= sig_oas.numeric_quantiles[0.50] <= 390.0, sig_oas)

        # 3. Disqualifier guard: BTC ETF net outflows must NOT trigger BTC spot price model
        q_etf = MetaculusQuestion(
            post_id=46888,
            question_id=47150,
            title="Will US spot bitcoin ETFs record more than $400 million in net outflows?",
            question_type="binary",
            status="open",
            url="",
        )
        self.assertIsNone(fclient.analyze(q_etf))

    def test_clean_numeric_anchor_extraction_strips_dates_and_durations(self) -> None:
        forecaster = EnsembleForecaster(BotConfig())
        q = MetaculusQuestion(
            post_id=601,
            question_id=6001,
            title="What will be the Japanese 10Y Bond Yield on December 30, 2026?",
            question_type="numeric",
            status="open",
            url="",
            unit="%",
            description=(
                "Over the past 2 weeks (December 12, 2026), analysts noted 3 policy meetings. "
                "As of December 11, 2026, the yield currently stands at 2.84%."
            ),
            scaling=QuestionScaling(range_min=2.0, range_max=3.5, open_lower_bound=True, open_upper_bound=True),
        )
        anchors = forecaster.fallback._extract_numeric_anchors(q, EvidenceBundle(question_id=6001, query_terms=[]))
        # "2 weeks" and "December 12" stripped; 2.84% must dominate!
        vals = [v for v, _ in anchors]
        self.assertIn(2.84, vals)
        self.assertNotIn(2.0, vals)
        w_med = forecaster.fallback._weighted_median(anchors)
        self.assertAlmostEqual(w_med, 2.84, places=2)

    def test_mc_external_option_mapping_and_forecaster_pooling(self) -> None:
        mapped = map_external_options_to_metaculus(
            {"Rafael Grossi": 0.42, "Mia Mottley": 0.30, "Rebecca Grynspan": 0.15},
            ["Rafael Grossi", "Mia Mottley", "Other"],
        )
        self.assertIsNotNone(mapped)
        self.assertAlmostEqual(mapped["Rafael Grossi"], 0.42, places=3)
        self.assertGreater(mapped["Other"], 0.10)

        forecaster = EnsembleForecaster(BotConfig())
        q_mc = MetaculusQuestion(
            post_id=701,
            question_id=7001,
            title="Who will be the next UN Secretary-General?",
            question_type="multiple_choice",
            status="open",
            url="",
            options=["Rafael Grossi", "Mia Mottley", "Other"],
        )
        ev = EvidenceBundle(
            question_id=7001,
            query_terms=["UN", "Secretary-General"],
            mc_market_probs=mapped,
            mc_market_source="kalshi_mc(event=KXUNSG-26)",
        )
        fc = forecaster.forecast(q_mc, ev, force_statistical=True)
        self.assertIsNotNone(fc.mc_probabilities)
        self.assertAlmostEqual(sum(fc.mc_probabilities.values()), 1.0, places=5)
        self.assertGreater(fc.mc_probabilities["Rafael Grossi"], fc.mc_probabilities["Mia Mottley"])
        self.assertIn("kalshi_mc", fc.reasoning_markdown)


class TestAccuracyV2AndLiveBugFixes(unittest.TestCase):
    """Regression tests for live MiniBench duplicate-skip fix, fat-tailed Student-t CDFs, and v2 signals."""

    def test_single_post_duplicate_skip_uses_bulk_forecaster_id_and_hydrates_unforecasted(self) -> None:
        client = MetaculusClient(BotConfig(metaculus_token="dummy-test-token"))
        # Realistic 2026 Metaculus /api/posts/ list response: description populated, my_forecasts omitted!
        list_posts = [
            {
                "id": 47098,
                "slug": "msp-snow",
                "title": "MSP White Christmas?",
                "status": "open",
                "question": {
                    "id": 47349,
                    "title": "MSP White Christmas?",
                    "type": "binary",
                    "status": "open",
                    "description": "Already populated in list view!",
                    "resolution_criteria": "NOAA station MSP.",
                    "scheduled_close_time": "2099-01-01T00:00:00Z",
                },
            },
            {
                "id": 47103,
                "slug": "missoula-snow",
                "title": "Missoula White Christmas?",
                "status": "open",
                "question": {
                    "id": 47354,
                    "title": "Missoula White Christmas?",
                    "type": "binary",
                    "status": "open",
                    "description": "Already populated in list view!",
                    "resolution_criteria": "NOAA station KMSO.",
                    "scheduled_close_time": "2099-01-01T00:00:00Z",
                },
            },
        ]
        detail_47103 = {
            "id": 47103,
            "slug": "missoula-snow",
            "title": "Missoula White Christmas?",
            "status": "open",
            "question": {
                "id": 47354,
                "title": "Missoula White Christmas?",
                "type": "binary",
                "status": "open",
                "description": "Already populated in list view!",
                "resolution_criteria": "NOAA station KMSO.",
                "scheduled_close_time": "2099-01-01T00:00:00Z",
                "my_forecasts": {"latest": None, "history": []},
            },
        }
        with patch.object(client, "fetch_posts", return_value=list_posts), patch.object(
            client, "fetch_forecasted_post_ids", return_value={47098}
        ), patch.object(client, "fetch_post_detail", return_value=detail_47103) as mock_detail:
            qs = client.fetch_open_questions(
                tournament=33228,
                hydrate_details=True,
                skip_hydrate_if_forecasted=True,
            )

        by_qid = {q.question_id: q for q in qs}
        # Post 47098 (q=47349) MUST be skipped via bulk forecaster_id with ZERO detail GET!
        self.assertTrue(by_qid[47349].already_forecasted)
        # Post 47103 (q=47354) was not in bulk set -> hydrated once to verify my_forecasts!
        self.assertFalse(by_qid[47354].already_forecasted)
        mock_detail.assert_called_once_with(47103)

    def test_group_question_inherits_non_empty_group_description(self) -> None:
        group_post = {
            "id": 46010,
            "slug": "hy-oas",
            "title": "ICE BofA HY OAS",
            "status": "open",
            "group_of_questions": {
                "description": "Group-level background text.",
                "resolution_criteria": "Resolves via FRED BAMLH0A0HYM2.",
                "fine_print": "Fine print here.",
                "questions": [
                    {
                        "id": 47222,
                        "title": "ICE BofA HY OAS",
                        "label": "Dec 21 - Jan 1",
                        "type": "numeric",
                        "status": "open",
                        "description": "",  # Empty string in list view must NOT block group inheritance!
                        "resolution_criteria": "",
                        "scheduled_close_time": "2099-01-01T00:00:00Z",
                        "my_forecasts": {"latest": {"forecast_values": [0.01, 0.5, 0.99]}},
                    }
                ],
            },
        }
        qs = MetaculusClient.parse_post_to_questions(group_post, tournament_slug="market-pulse-26q4")
        self.assertEqual(len(qs), 1)
        self.assertEqual(qs[0].description, "Group-level background text.")
        self.assertEqual(qs[0].resolution_criteria, "Resolves via FRED BAMLH0A0HYM2.")
        self.assertTrue(qs[0].already_forecasted)

    def test_fat_tailed_student_t_cdf_protects_open_tails_and_avoids_blowups(self) -> None:
        from bot.calibration import continuous_cdf_log_score

        scaling = QuestionScaling(
            range_min=0.0,
            range_max=100.0,
            open_lower_bound=True,
            open_upper_bound=True,
            inbound_outcome_count=200,
        )
        # Moderately confident quantiles centered at 50
        cdf = build_cdf_from_quantiles({0.10: 35.0, 0.25: 43.0, 0.50: 50.0, 0.75: 57.0, 0.90: 65.0}, scaling)
        ok, errs = validate_metaculus_cdf(cdf, scaling)
        self.assertTrue(ok, errs)
        # Open bounds must preserve healthy tail protection (>= 0.5%)
        self.assertGreaterEqual(cdf[0], 0.005)
        self.assertLessEqual(cdf[-1], 0.995)
        # Even at a 3.5-sigma surprise (x=92), fat-tailed Student-t + 3.5% safety floor avoids catastrophic <-3.5 loss
        surprise_score = continuous_cdf_log_score(cdf, scaling, 92.0)
        self.assertGreater(surprise_score, -3.2)

    def test_denominator_stripping_and_cumulative_monotonic_floor(self) -> None:
        forecaster = EnsembleForecaster(BotConfig())
        # 1. "9 regions" denominator must NOT pull median near 9!
        q_reg = MetaculusQuestion(
            post_id=46904,
            question_id=47162,
            title="How many regions in England will have Cold-Health Alerts on December 28, 2026?",
            question_type="discrete",
            status="open",
            url="",
            description="UKHSA issues alerts across England's 9 regions. Out of these 9 regions, alerts depend on weather.",
            scaling=QuestionScaling(
                range_min=-0.5, range_max=9.5, open_lower_bound=False, open_upper_bound=False, inbound_outcome_count=10
            ),
        )
        fc_reg = forecaster.forecast(q_reg, EvidenceBundle(question_id=47162, query_terms=[]), force_statistical=True)
        xaxis_reg = compute_cdf_xaxis(q_reg.scaling)
        med_reg = float(np.interp(0.50, fc_reg.continuous_cdf, xaxis_reg))
        self.assertTrue(3.0 <= med_reg <= 6.0, f"Denominator '9 regions' distorted median to {med_reg}")

        # 2. Cumulative outbreak cases currently at 14,100 must NOT pull median below 14,100!
        q_cum = MetaculusQuestion(
            post_id=47102,
            question_id=47353,
            title="How many cumulative confirmed Bundibugyo Ebola cases will the DRC report on Dec 23, 2026?",
            question_type="numeric",
            status="open",
            url="",
            unit="cases",
            description="As of December 12, 2026, cumulative cases stood at 14,100 (up from 13,950 earlier).",
            scaling=QuestionScaling(
                range_min=13600.0, range_max=14800.0, open_lower_bound=True, open_upper_bound=True, inbound_outcome_count=200
            ),
        )
        fc_cum = forecaster.forecast(q_cum, EvidenceBundle(question_id=47353, query_terms=[]), force_statistical=True)
        xaxis_cum = compute_cdf_xaxis(q_cum.scaling)
        med_cum = float(np.interp(0.50, fc_cum.continuous_cdf, xaxis_cum))
        self.assertGreaterEqual(med_cum, 14090.0)

    def test_signal_aware_extremizing_does_not_oversharpen_weak_base_rate(self) -> None:
        forecaster = EnsembleForecaster(BotConfig(extremize_alpha=1.25))
        q = MetaculusQuestion(
            post_id=901,
            question_id=9001,
            title="Will an unscheduled regional outage occur tomorrow?",
            question_type="binary",
            status="open",
            url="",
        )
        base = estimate_base_rate(q)
        ev_weak = EvidenceBundle(question_id=9001, query_terms=[], base_rate=base)
        fc_weak = forecaster.forecast(q, ev_weak, force_statistical=True)
        # Without informative external market/quant/LLM signal, must NOT extremize away from base rate!
        self.assertAlmostEqual(fc_weak.binary_probability, base.prior_probability, places=4)

    def test_holiday_aware_trading_days_moderna_and_polymarket_mc(self) -> None:
        from bot.financial_signals import _parse_period_window_trading_days

        q_mp = MetaculusQuestion(
            post_id=1,
            question_id=1,
            title="How much will Nvidia's stock price returns exceed Apple's in Q4 2026? (Dec 21 - Jan 1)",
            question_type="numeric",
            status="open",
            url="",
        )
        # Dec 21..Jan 1 2026/2027 has 10 weekdays minus Dec 25 & Jan 1 holidays = 8 trading sessions!
        td = _parse_period_window_trading_days(q_mp, now_utc=datetime(2026, 12, 15, tzinfo=timezone.utc))
        self.assertEqual(td, 8)

        # Moderna stock question must resolve to MRNA
        fclient = FinancialSignalClient(BotConfig())
        assets = fclient.detect_assets("What will Moderna's closing stock price be on December 31, 2026?")
        self.assertTrue(any(a.symbol == "MRNA" for a in assets))

        # Polymarket multi-outcome event matching
        mclient = ExternalMarketConsensusClient(BotConfig(polymarket_min_volume=5000.0))
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "events": [
                {
                    "id": "ev_pres",
                    "slug": "2028-us-presidential-election-winner",
                    "title": "Which party will win the 2028 US presidential election?",
                    "closed": False,
                    "endDate": "2028-11-08T00:00:00Z",
                    "markets": [
                        {
                            "groupItemTitle": "Democratic Party",
                            "outcomes": '["Yes", "No"]',
                            "outcomePrices": '["0.54", "0.46"]',
                            "volumeNum": 250000,
                            "closed": False,
                        },
                        {
                            "groupItemTitle": "Republican Party",
                            "outcomes": '["Yes", "No"]',
                            "outcomePrices": '["0.44", "0.56"]',
                            "volumeNum": 240000,
                            "closed": False,
                        },
                    ],
                }
            ]
        }
        with patch.object(mclient.session, "get", return_value=mock_resp):
            mc_probs, src = mclient.fetch_polymarket_mc_consensus(
                "Which party's nominee will win the 2028 US presidential election?",
                ["Democratic Party", "Republican Party", "Other"],
                ["party", "presidential", "election", "2028"],
            )
        self.assertIsNotNone(mc_probs)
        self.assertIn("polymarket_mc", src)
        self.assertGreater(mc_probs["Democratic Party"], mc_probs["Republican Party"])

    def test_gemini_v3_header_thought_filter_free_tier_and_retry(self) -> None:
        cfg = BotConfig(gemini_api_key="dummy-key", gemini_free_tier=True)
        forecaster = EnsembleForecaster(cfg)

        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.text = '{"error": {"code": 429, "message": "Rate limit exceeded per minute"}}'
        resp_429.headers = {}

        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "internal chain of thought {"},
                            {"text": '{"probability": 0.68, "reasoning": "Base rate + live evidence"}'},
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 40},
        }

        with (
            patch.object(forecaster.llm_router.session, "post", side_effect=[resp_429, resp_200]) as mock_post,
            patch("bot.forecaster.time.sleep") as mock_sleep,
        ):
            text, in_tok, out_tok, cost = forecaster.llm_router.call_json(
                provider="gemini",
                model="gemini-3-flash-preview",
                system_prompt="sys",
                user_prompt="usr",
            )

        self.assertEqual(mock_post.call_count, 2)
        mock_sleep.assert_called()
        call_kwargs = mock_post.call_args.kwargs
        self.assertEqual(call_kwargs["headers"]["x-goog-api-key"], "dummy-key")
        self.assertEqual(call_kwargs["json"]["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(in_tok, 120)
        self.assertEqual(out_tok, 40)
        self.assertEqual(cost, 0.0)
        parsed = extract_json_object(text)
        self.assertEqual(parsed["probability"], 0.68)


if __name__ == "__main__":
    unittest.main()
