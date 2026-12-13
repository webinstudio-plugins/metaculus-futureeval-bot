"""Typed data models for Metaculus questions, live evidence, forecasts, and audit ledger."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class QuestionScaling:
    """Scaling metadata for numeric, discrete, and date questions."""

    range_min: Optional[float] = None
    range_max: Optional[float] = None
    nominal_min: Optional[float] = None
    nominal_max: Optional[float] = None
    zero_point: Optional[float] = None
    open_lower_bound: bool = False
    open_upper_bound: bool = False
    inbound_outcome_count: int = 200
    continuous_range: Optional[List[float]] = None

    @property
    def cdf_size(self) -> int:
        count = self.inbound_outcome_count or 200
        return int(count) + 1


@dataclass
class MetaculusQuestion:
    """Normalized representation of a Metaculus forecastable question."""

    post_id: int
    question_id: int
    title: str
    question_type: str  # binary | numeric | discrete | date | multiple_choice
    status: str
    url: str
    description: str = ""
    resolution_criteria: str = ""
    fine_print: str = ""
    options: List[str] = field(default_factory=list)
    scaling: QuestionScaling = field(default_factory=QuestionScaling)
    open_time: Optional[str] = None
    scheduled_close_time: Optional[str] = None
    scheduled_resolve_time: Optional[str] = None
    actual_resolve_time: Optional[str] = None
    resolution: Optional[Any] = None
    community_prediction: Optional[float] = None
    forecasts_count: int = 0
    tournament_slug: Optional[str] = None
    unit: str = ""
    already_forecasted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MarketSignal:
    """A matched external prediction market contract."""

    source: str  # polymarket | kalshi | manifold
    market_id: str
    question: str
    probability: float  # in [0, 1]
    similarity: float  # in [0, 1]
    volume_usd: float = 0.0
    liquidity: float = 0.0
    url: str = ""
    is_closed: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextSnippet:
    """Public web/news/encyclopedia context item."""

    source: str  # google_news_rss | wikipedia | wikidata | asknews
    title: str
    snippet: str
    url: str = ""
    published_at: str = ""


@dataclass
class BaseRateEstimate:
    """Domain-level statistical base-rate prior extracted from question structure."""

    domain: str
    prior_probability: float
    confidence: float  # [0, 1] weight indicating reliability of the prior
    rationale: str


@dataclass
class EvidenceBundle:
    """All live external signals gathered for a question."""

    question_id: int
    query_terms: List[str]
    market_signals: List[MarketSignal] = field(default_factory=list)
    context_snippets: List[ContextSnippet] = field(default_factory=list)
    base_rate: Optional[BaseRateEstimate] = None
    quant_signal: Optional[Any] = None  # Optional QuantitativeSignal from live financial/macro data
    mc_market_probs: Optional[Dict[str, float]] = None  # Matched external MC option probabilities
    mc_market_source: str = ""
    source_status: Dict[str, str] = field(default_factory=dict)
    gathered_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def market_consensus(self, min_similarity: float = 0.50) -> Optional[float]:
        """Compute liquidity-weighted log-odds consensus probability across matched external markets."""
        if not self.market_signals:
            return None
        from .market_consensus import compute_market_consensus

        result = compute_market_consensus(
            self.market_signals,
            min_similarity=min_similarity,
        )
        return result.probability

    def to_prompt_context(self, max_snippets: int = 6) -> str:
        """Compact, structured prompt text for LLM forecasters and reasoning comments."""
        lines: List[str] = []
        if self.base_rate:
            lines.append(
                f"Base Rate Prior ({self.base_rate.domain}): "
                f"{self.base_rate.prior_probability:.1%} — {self.base_rate.rationale}"
            )
        if self.market_signals:
            from .market_consensus import compute_market_consensus

            cons = compute_market_consensus(self.market_signals)
            if cons.probability is not None:
                lines.append(
                    f"External Prediction Market Consensus (log-odds, liquidity-weighted): "
                    f"{cons.probability:.1%} (adaptive_w={cons.adaptive_weight:.2f}, "
                    f"sources={','.join(cons.sources_used)}, eff_liq={cons.total_effective_liquidity:,.0f})"
                )
            lines.append("Matched External Prediction Markets (Polymarket/Manifold/Kalshi):")
            for s in self.market_signals[:5]:
                lines.append(
                    f"  - [{s.source.upper()}] {s.probability:.1%} "
                    f"(sim={s.similarity:.2f}, liq={s.liquidity:,.0f}, vol={s.volume_usd:,.0f}): {s.question}"
                )
        if self.quant_signal is not None:
            lines.append(
                f"Live Quantitative Market/Macro Signal ({self.quant_signal.source}/{self.quant_signal.symbol}): "
                f"{self.quant_signal.reasoning}"
            )
        if self.mc_market_probs:
            mc_disp = ", ".join(f"{k}: {v:.1%}" for k, v in sorted(self.mc_market_probs.items(), key=lambda kv: kv[1], reverse=True)[:5])
            lines.append(f"External Multiple-Choice Market Odds ({self.mc_market_source}): {mc_disp}")
        if self.context_snippets:
            lines.append("Recent Public Context & News:")
            for c in self.context_snippets[:max_snippets]:
                pub = f" ({c.published_at})" if c.published_at else ""
                lines.append(f"  - [{c.source}] {c.title}{pub}: {c.snippet[:220]}")
        return "\n".join(lines) if lines else "No external signals retrieved."


@dataclass
class ComponentEstimate:
    """Individual forecaster output (LLM or statistical/market model) before aggregation."""

    provider: str
    model: str
    weight: float
    binary_prob: Optional[float] = None
    numeric_quantiles: Optional[Dict[float, float]] = None  # {0.10: x10, 0.25: x25, 0.50: x50, 0.75: x75, 0.90: x90}
    mc_probs: Optional[Dict[str, float]] = None
    reasoning: str = ""
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ForecastOutput:
    """Final calibrated forecast ready for Metaculus API submission."""

    post_id: int
    question_id: int
    question_type: str
    title: str
    api_payload: Dict[str, Any]
    reasoning_markdown: str
    binary_probability: Optional[float] = None
    continuous_cdf: Optional[List[float]] = None
    mc_probabilities: Optional[Dict[str, float]] = None
    components: List[ComponentEstimate] = field(default_factory=list)
    total_cost_usd: float = 0.0
    mode: str = "statistical_fallback"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    dry_run: bool = True
    submitted: bool = False
    comment_posted: bool = False
    error: Optional[str] = None

    def to_ledger_record(self) -> Dict[str, Any]:
        """Compact serializable record for JSONL audit log."""
        return {
            "timestamp": self.created_at,
            "post_id": self.post_id,
            "question_id": self.question_id,
            "question_type": self.question_type,
            "title": self.title,
            "mode": self.mode,
            "dry_run": self.dry_run,
            "submitted": self.submitted,
            "comment_posted": self.comment_posted,
            "binary_probability": self.binary_probability,
            "cdf_len": len(self.continuous_cdf) if self.continuous_cdf else None,
            "cdf_head_tail": (
                [self.continuous_cdf[0], self.continuous_cdf[len(self.continuous_cdf) // 2], self.continuous_cdf[-1]]
                if self.continuous_cdf
                else None
            ),
            "mc_probabilities": self.mc_probabilities,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "components": [
                {
                    "provider": c.provider,
                    "model": c.model,
                    "weight": c.weight,
                    "binary_prob": c.binary_prob,
                    "cost_usd": round(c.cost_usd, 6),
                }
                for c in self.components
            ],
            "error": self.error,
        }
