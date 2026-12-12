"""Central configuration, live tournament registry, and guardrail defaults.

All tournament IDs and API endpoints below were verified live against
https://www.metaculus.com/api/ on 2026-12-12.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
LEDGER_PATH = DATA_DIR / "forecast_ledger.jsonl"

# Verified live Metaculus API endpoints (Dec 2026)
METACULUS_API_BASE = os.getenv("METACULUS_API_BASE_URL", "https://www.metaculus.com/api").rstrip("/")

# Verified active & recent Metaculus tournament registry (Dec 12, 2026)
TOURNAMENTS: Dict[str, Dict[str, object]] = {
    "fall-futureeval-2026": {
        "id": 33121,
        "slug": "fall-futureeval-2026",
        "name": "Fall 2026 FutureEval Bot Tournament",
        "prize_pool_usd": 50000,
        "score_type": "spot_peer_tournament",
        "forecasting_end_date": "2027-01-06T00:00:00Z",
        "bot_prize_eligible": True,
        "comments_required": True,
    },
    "minibench": {
        "id": 33228,
        "slug": "minibench",
        "name": "MiniBench (Rolling Bi-Weekly Round)",
        "prize_pool_usd": 1000,
        "score_type": "spot_peer_tournament",
        "start_date": "2026-12-14T00:00:00Z",
        "forecasting_end_date": "2026-12-16T23:11:45Z",
        "bot_prize_eligible": True,
        "comments_required": True,
    },
    "market-pulse-26q4": {
        "id": 33131,
        "slug": "market-pulse-26q4",
        "name": "Market Pulse Challenge 26Q4",
        "prize_pool_usd": 7500,
        "score_type": "peer_tournament",
        "close_date": "2027-01-06T18:00:00Z",
        "bot_prize_eligible": True,
        "comments_required": False,
    },
    "bot-testing-area": {
        "id": 32977,
        "slug": "bot-testing-area",
        "name": "Bot Testing Area (Sandbox - All Question Types)",
        "prize_pool_usd": 0,
        "score_type": "peer_tournament",
        "bot_prize_eligible": False,
        "comments_required": False,
    },
    "metaculus-cup-fall-2026": {
        "id": 33108,
        "slug": "metaculus-cup-fall-2026",
        "name": "Metaculus Cup Fall 2026 (Human Benchmark)",
        "prize_pool_usd": 5000,
        "score_type": "peer_tournament",
        "bot_prize_eligible": False,
        "comments_required": False,
    },
    "summer-futureeval-2026": {
        "id": 33022,
        "slug": "summer-futureeval-2026",
        "name": "Summer 2026 FutureEval Bot Tournament (Completed)",
        "prize_pool_usd": 50000,
        "score_type": "spot_peer_tournament",
        "bot_prize_eligible": True,
        "comments_required": True,
    },
    "spring-aib-2026": {
        "id": 32916,
        "slug": "spring-aib-2026",
        "name": "Spring 2026 FutureEval Bot Tournament (Completed)",
        "prize_pool_usd": 50000,
        "score_type": "spot_peer_tournament",
        "bot_prize_eligible": True,
        "comments_required": True,
    },
}

DEFAULT_ACTIVE_TOURNAMENTS: List[str] = [
    "fall-futureeval-2026",
    "minibench",
]

# Official FutureEval participation & credit links (verified from Metaculus post #45615)
FUTUREEVAL_RESOURCES = {
    "participate_url": "https://www.metaculus.com/futureeval/participate/",
    "resources_notebook_url": "https://www.metaculus.com/notebooks/38928/futureeval-resources-page/#can-i-get-free-search-and-llm-services",
    "llm_credit_application_form": "https://forms.gle/aQdYMq9Pisrf1v7d8",
    "asknews_renewal_email": "contact@asknews.app",
    "announcement_post_id": 45615,
}

# Approximate per-1M token pricing (USD) for strict per-run cost guardrails
MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "o3-mini": {"input": 1.10, "output": 4.40},
    "claude-3-5-haiku-latest": {"input": 0.80, "output": 4.00},
    "claude-3-5-sonnet-latest": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "default": {"input": 1.50, "output": 6.00},
}


@dataclass
class BotConfig:
    """Runtime settings for the forecasting pipeline."""

    metaculus_token: str = field(default_factory=lambda: os.getenv("METACULUS_TOKEN", "").strip())
    metaculus_base_url: str = field(default_factory=lambda: METACULUS_API_BASE)
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "").strip())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip())

    # Calibration & scoring parameters
    extremize_alpha: float = field(default_factory=lambda: float(os.getenv("EXTREMIZE_ALPHA", "1.18")))
    min_binary_prob: float = field(default_factory=lambda: float(os.getenv("MIN_BINARY_PROB", "0.01")))
    max_binary_prob: float = field(default_factory=lambda: float(os.getenv("MAX_BINARY_PROB", "0.99")))
    dirichlet_smoothing: float = 0.04

    # Guardrails
    max_usd_per_run: float = field(default_factory=lambda: float(os.getenv("MAX_USD_PER_RUN", "2.00")))
    request_timeout_sec: float = 20.0
    metaculus_rate_limit_sec: float = 1.2
    max_retries: int = 3

    # Storage
    ledger_path: Path = field(default_factory=lambda: LEDGER_PATH)
    user_agent: str = "FutureEvalQuantBot/1.0 (+https://www.metaculus.com/futureeval/)"

    def configured_llm_specs(self) -> List[tuple[str, str]]:
        """Return enabled (provider, model_name) pairs from environment."""
        override = os.getenv("ENSEMBLE_MODELS", "").strip()
        if override:
            specs: List[tuple[str, str]] = []
            for item in override.split(","):
                item = item.strip()
                if ":" in item:
                    prov, mod = item.split(":", 1)
                    specs.append((prov.strip().lower(), mod.strip()))
            return specs

        specs = []
        if self.openai_api_key:
            specs.append(("openai", "gpt-4o-mini"))
        if self.anthropic_api_key:
            specs.append(("anthropic", "claude-3-5-sonnet-latest"))
        if self.gemini_api_key:
            specs.append(("gemini", "gemini-2.5-flash"))
        if self.openrouter_api_key and not specs:
            specs.append(("openrouter", "openai/gpt-4o-mini"))
        return specs
