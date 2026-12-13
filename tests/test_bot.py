"""Comprehensive unit tests for calibration math, CDF validity, market matching, guardrails, and API compliance."""

from __future__ import annotations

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
from bot.forecaster import EnsembleForecaster, estimate_token_cost_usd, extract_json_object
from bot.market_consensus import (
    ExternalMarketConsensusClient,
    blend_prior_with_market_consensus,
    compute_market_consensus,
    evaluate_market_match,
)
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


if __name__ == "__main__":
    unittest.main()
