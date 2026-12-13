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
    return parser.parse_args(argv)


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
        "processed": 0,
        "submitted": 0,
        "comments_posted": 0,
        "skipped": 0,
        "errors": 0,
        "total_spend_usd": 0.0,
    }

    for slug in tournaments:
        logger.info("=== Fetching open questions for tournament: %s ===", slug)
        try:
            questions = client.fetch_open_questions(
                tournament=slug,
                limit=args.max_questions,
                hydrate_details=True,
            )
        except Exception as exc:
            logger.error("Failed to fetch questions for %s: %s", slug, exc)
            summary["errors"] += 1
            continue

        logger.info("Found %d forecastable open question(s) in %s", len(questions), slug)
        for q in questions[: args.max_questions]:
            if args.skip_forecasted and q.already_forecasted:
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
                submitted, commented = client.submit_forecast(
                    forecast,
                    dry_run=dry_run,
                    post_comment=not args.no_comments,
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
                logger.info(
                    "[%s] post=%s q=%s (%s) -> %s | %s (n=%d) news=%d",
                    summary["mode"],
                    q.post_id,
                    q.question_id,
                    q.question_type,
                    val_disp,
                    mkt_disp,
                    len(evidence.market_signals),
                    len(evidence.context_snippets),
                )
            except Exception as exc:
                err_text = str(exc)
                if "already closed to forecasting" in err_text or "HTTP 405" in err_text:
                    logger.info("Skipping closed question post=%s q=%s: %s", q.post_id, q.question_id, err_text)
                    summary["skipped"] += 1
                else:
                    logger.exception("Error processing post=%s q=%s: %s", q.post_id, q.question_id, exc)
                    summary["errors"] += 1

    print("\n=== RUN SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
