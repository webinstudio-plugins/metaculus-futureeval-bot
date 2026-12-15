"""Production CLI runner for Metaculus FutureEval, MiniBench, and sandbox tournaments.

Safety by default:
- Runs in `--dry-run` mode unless `--live` is explicitly passed AND `METACULUS_TOKEN` is set.
- Enforces `MAX_USD_PER_RUN` cost guardrail.
- Logs every forecast + payload validation result to `data/forecast_ledger.jsonl`.

Examples:
    python -m bot.run_tournament --tournament bot-testing-area --dry-run --max-questions 6
    python -m bot.run_tournament --tournament fall-futureeval-2026 --tournament minibench --live
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import List, Optional

from .config import BotConfig, DEFAULT_ACTIVE_TOURNAMENTS, TOURNAMENTS
from .evidence_engine import EvidenceEngine
from .forecaster import EnsembleForecaster
from .metaculus_client import MetaculusClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_tournament")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Metaculus FutureEval & MiniBench Autonomous Forecasting Bot"
    )
    parser.add_argument(
        "--tournament",
        action="append",
        dest="tournaments",
        help="Tournament slug or ID (repeatable). Defaults to fall-futureeval-2026 + minibench.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Validate payloads locally without submitting HTTP POSTs (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Actually submit forecasts and reasoning comments to Metaculus (requires METACULUS_TOKEN).",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=25,
        help="Maximum questions to forecast per tournament in a single run.",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="Override MAX_USD_PER_RUN cost guardrail.",
    )
    parser.add_argument(
        "--statistical-only",
        action="store_true",
        default=False,
        help="Force zero-API-cost statistical + prediction-market calibration mode.",
    )
    parser.add_argument(
        "--skip-forecasted",
        action="store_true",
        default=True,
        help="Skip questions already forecasted by this bot account (default: True).",
    )
    parser.add_argument(
        "--force-refresh-tournament",
        action="append",
        dest="force_refresh_tournaments",
        default=[],
        help="Tournament slug/ID to re-forecast even if already forecasted (e.g. market-pulse-26q4 after model upgrade).",
    )
    parser.add_argument(
        "--no-comments",
        action="store_true",
        default=False,
        help="Disable posting private reasoning comments (WARNING: comments are required for FutureEval prizes).",
    )
    parser.add_argument(
        "--list-tournaments",
        action="store_true",
        help="Print verified active tournament registry and exit.",
    )
    parser.add_argument(
        "--check-apis",
        action="store_true",
        default=False,
        help="Run a lightweight read-only external API health check (Polymarket/Manifold/Kalshi/Yahoo/FRED) before forecasting.",
    )
    return parser.parse_args(argv)


def run_external_api_healthcheck(evidence_engine: EvidenceEngine) -> dict:
    """Quick, read-only health probe of $0 external market & macro data sources (never logs secrets)."""
    status = {}
    try:
        catalog = evidence_engine.market_client._load_polymarket_catalog(limit=200)
        status["polymarket_gamma"] = f"ok(markets={len(catalog)})" if catalog else "unavailable"
    except Exception as exc:
        status["polymarket_gamma"] = f"err:{type(exc).__name__}"

    try:
        _, m_st = evidence_engine.search_manifold("Will Bitcoin exceed $100,000 in 2026?", ["Bitcoin", "2026"], top_k=1)
        status["manifold_api"] = m_st
    except Exception as exc:
        status["manifold_api"] = f"err:{type(exc).__name__}"

    try:
        k_cat = evidence_engine._load_kalshi_catalog(limit=200, max_pages=1)
        status["kalshi_v2"] = f"ok(markets={len(k_cat)})" if k_cat else "unavailable"
    except Exception as exc:
        status["kalshi_v2"] = f"err:{type(exc).__name__}"

    try:
        snap = evidence_engine.financial_client.fetch_yahoo_series("^GSPC")
        status["yahoo_finance"] = f"ok(^GSPC={snap.spot:.2f})" if snap else "unavailable"
    except Exception as exc:
        status["yahoo_finance"] = f"err:{type(exc).__name__}"

    try:
        fsnap = evidence_engine.financial_client.fetch_fred_series("DGS10")
        status["fred_csv"] = f"ok(DGS10={fsnap.spot:.2f}%)" if fsnap else "unavailable"
    except Exception as exc:
        status["fred_csv"] = f"err:{type(exc).__name__}"

    return status


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.list_tournaments:
        print(json.dumps(TOURNAMENTS, indent=2))
        return 0

    config = BotConfig()
    if args.max_usd is not None:
        config.max_usd_per_run = float(args.max_usd)

    is_live = bool(args.live)
    dry_run = not is_live

    if is_live and not config.metaculus_token:
        logger.error("Refusing --live run: METACULUS_TOKEN environment variable is empty.")
        return 2

    tournaments = args.tournaments or list(DEFAULT_ACTIVE_TOURNAMENTS)
    client = MetaculusClient(config)
    evidence_engine = EvidenceEngine(config)
    forecaster = EnsembleForecaster(config)

    llm_specs = [] if args.statistical_only else config.configured_llm_specs()
    if llm_specs:
        logger.info(
            "Forecaster mode: LLM ensemble (%s) + external market consensus (max_w=%.2f, budget=$%.2f)",
            ", ".join(f"{p}:{m}" for p, m in llm_specs),
            config.market_max_blend_weight,
            config.max_usd_per_run,
        )
    else:
        logger.info(
            "Forecaster mode: $0 external market consensus (Polymarket/Manifold/Kalshi, max_w=%.2f) + statistical calibration",
            config.market_max_blend_weight,
        )

    summary = {
        "mode": "LIVE" if is_live else "DRY-RUN",
        "llm_providers": [p for p, _ in llm_specs],
        "tournaments": tournaments,
        "resolved_tournaments": [],
        "processed": 0,
        "submitted": 0,
        "comments_posted": 0,
        "skipped": 0,
        "errors": 0,
        "total_spend_usd": 0.0,
    }

    if args.check_apis:
        api_health = run_external_api_healthcheck(evidence_engine)
        summary["external_api_health"] = api_health
        logger.info("External $0 API health: %s", json.dumps(api_health))

    force_refresh_set = {s.strip().lower() for s in (args.force_refresh_tournaments or []) if s.strip()}

    for slug in tournaments:
        resolved = client.resolve_tournament_target(slug)
        query_key = resolved["query_key"]
        is_force_refresh = any(
            str(k or "").strip().lower() in force_refresh_set
            for k in (slug, resolved.get("slug"), resolved.get("id"))
        )
        skip_for_tournament = bool(args.skip_forecasted) and not is_force_refresh
        summary["resolved_tournaments"].append(
            {
                "requested": slug,
                "id": resolved.get("id"),
                "slug": resolved.get("slug"),
                "start_date": resolved.get("start_date"),
                "forecasting_end_date": resolved.get("forecasting_end_date"),
                "resolved_via": resolved.get("resolved_via"),
                "force_refresh": is_force_refresh,
            }
        )
        logger.info(
            "=== Fetching open questions for tournament: %s (resolved id=%s slug=%s via=%s fend=%s refresh=%s) ===",
            slug,
            resolved.get("id"),
            resolved.get("slug"),
            resolved.get("resolved_via"),
            resolved.get("forecasting_end_date"),
            is_force_refresh,
        )
        try:
            questions = client.fetch_open_questions(
                tournament=query_key,
                limit=args.max_questions,
                hydrate_details=True,
                skip_hydrate_if_forecasted=skip_for_tournament,
            )
        except Exception as exc:
            logger.error("Failed to fetch questions for %s (key=%s): %s", slug, query_key, exc)
            summary["errors"] += 1
            continue

        logger.info("Found %d forecastable open question(s) in %s (id=%s)", len(questions), slug, resolved.get("id"))
        for q in questions[: args.max_questions]:
            if skip_for_tournament and q.already_forecasted:
                logger.info("Skipping already-forecasted q=%s (%s)", q.question_id, q.title[:60])
                summary["skipped"] += 1
                continue

            try:
                evidence = evidence_engine.gather(q)
                forecast = forecaster.forecast(
                    q,
                    evidence,
                    force_statistical=args.statistical_only,
                )
                # Never spam duplicate reasoning comments when refreshing an already-forecasted question
                should_comment = (not args.no_comments) and (not q.already_forecasted)
                submitted, commented = client.submit_forecast(
                    forecast,
                    dry_run=dry_run,
                    post_comment=should_comment,
                    is_private_comment=True,
                )
                forecaster.append_ledger(forecast)
                summary["processed"] += 1
                summary["submitted"] += int(submitted)
                summary["comments_posted"] += int(commented)
                summary["total_spend_usd"] = round(forecaster.run_spend_usd, 6)

                if forecast.binary_probability is not None:
                    val_disp = f"P(Yes)={forecast.binary_probability:.2%}"
                elif forecast.continuous_cdf is not None:
                    val_disp = f"CDF({len(forecast.continuous_cdf)}pts, tail0={forecast.continuous_cdf[0]:.4f}, tail1={forecast.continuous_cdf[-1]:.4f})"
                else:
                    val_disp = f"MC({len(forecast.mc_probabilities or {})} opts)"
                mkt_cons = evidence.market_consensus(min_similarity=config.market_min_similarity)
                mkt_disp = f"mkt={mkt_cons:.1%}" if mkt_cons is not None else "mkt=none"
                q_disp = (
                    f"quant={evidence.quant_signal.symbol}:{evidence.quant_signal.spot:.4g}"
                    if evidence.quant_signal is not None
                    else "quant=none"
                )
                logger.info(
                    "[%s] post=%s q=%s (%s) -> %s | %s (n=%d) %s news=%d",
                    summary["mode"],
                    q.post_id,
                    q.question_id,
                    q.question_type,
                    val_disp,
                    mkt_disp,
                    len(evidence.market_signals),
                    q_disp,
                    len(evidence.context_snippets),
                )
            except Exception as exc:
                err_text = str(exc)
                err_low = err_text.lower()
                if any(
                    tok in err_low
                    for tok in (
                        "already closed to forecasting",
                        "not yet open",
                        "cannot be forecasted",
                        "http 405",
                    )
                ):
                    logger.info("Skipping unforecastable/closed question post=%s q=%s: %s", q.post_id, q.question_id, err_text)
                    summary["skipped"] += 1
                else:
                    logger.exception("Error processing post=%s q=%s: %s", q.post_id, q.question_id, exc)
                    summary["errors"] += 1

    print("\n=== RUN SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
