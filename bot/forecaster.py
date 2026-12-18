"""Multi-model LLM ensemble + zero-API-cost statistical/market calibration forecaster.

Features:
- Pluggable multi-provider LLM support (OpenAI, Anthropic, Gemini, OpenRouter) via lightweight HTTP
- Zero-API-cost statistical + prediction-market calibration fallback for instant local testing & backtesting
- Mathematical aggregation: log-odds pooling + Platt/Neyman extremizing + [0.01, 0.99] hard clamping
- Exact Metaculus 201-point / discrete CDF generation & Dirichlet-smoothed multiple-choice simplex
- Strict per-run USD cost guardrail (`MAX_USD_PER_RUN`) with automatic graceful degradation
- Structured JSONL audit ledger & FutureEval-compliant reasoning markdown
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from scipy.stats import norm, t as student_t

from .calibration import (
    build_cdf_from_quantiles,
    clamp_probability,
    compute_cdf_xaxis,
    log_odds_pool,
    normalize_multiple_choice,
    pool_multiple_choice,
    standardize_metaculus_cdf,
)
from .config import BotConfig, MODEL_PRICING_PER_1M
from .market_consensus import MarketConsensusResult, compute_market_consensus
from .metaculus_client import MetaculusClient
from .models import (
    ComponentEstimate,
    EvidenceBundle,
    ForecastOutput,
    MetaculusQuestion,
)


logger = logging.getLogger(__name__)


def estimate_token_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute conservative USD cost estimate for guardrail tracking."""
    key = model.split("/")[-1]
    rates = MODEL_PRICING_PER_1M.get(key, MODEL_PRICING_PER_1M["default"])
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000.0


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Robustly parse a JSON object from LLM text (handles markdown code fences)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class LLMProviderRouter:
    """Zero-dependency HTTP caller for OpenAI, Anthropic, Gemini, and OpenRouter."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config
        self.session = requests.Session()

    def call_json(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[str, int, int, float]:
        """Call a configured LLM and return `(text, input_tokens, output_tokens, cost_usd)`."""
        provider = provider.lower()
        if provider == "openai":
            return self._call_openai_compat(
                url=f"{self.config.openai_base_url}/chat/completions",
                api_key=self.config.openai_api_key,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        if provider == "openrouter":
            return self._call_openai_compat(
                url="https://openrouter.ai/api/v1/chat/completions",
                api_key=self.config.openrouter_api_key,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        if provider == "github_models":
            return self._call_github_models(model, system_prompt, user_prompt)
        if provider == "anthropic":
            return self._call_anthropic(model, system_prompt, user_prompt)
        if provider == "gemini":
            return self._call_gemini(model, system_prompt, user_prompt)
        raise ValueError(f"Unsupported LLM provider: {provider}")

    def _call_openai_compat(
        self,
        url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[str, int, int, float]:
        if not api_key:
            raise RuntimeError("Missing API key for OpenAI-compatible provider")
        resp = self.session.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.2,
                "max_tokens": 900,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or len(user_prompt) // 4)
        out_tok = int(usage.get("completion_tokens") or len(text) // 4)
        return text, in_tok, out_tok, estimate_token_cost_usd(model, in_tok, out_tok)

    def _call_github_models(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[str, int, int, float]:
        if not self.config.github_models_token:
            raise RuntimeError("Missing GITHUB_MODELS_TOKEN")
        url = f"{self.config.github_models_base_url}/chat/completions"
        resp = self.session.post(
            url,
            headers={
                "Authorization": f"Bearer {self.config.github_models_token}",
                "Content-Type": "application/json",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            json={
                "model": model,
                "temperature": 0.2,
                "max_tokens": 900,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or len(user_prompt) // 4)
        out_tok = int(usage.get("completion_tokens") or len(text) // 4)
        return text, in_tok, out_tok, 0.0

    def _call_anthropic(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[str, int, int, float]:
        if not self.config.anthropic_api_key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY")
        resp = self.session.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.config.anthropic_api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 900,
                "temperature": 0.2,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content") or []
        text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or len(user_prompt) // 4)
        out_tok = int(usage.get("output_tokens") or len(text) // 4)
        return text, in_tok, out_tok, estimate_token_cost_usd(model, in_tok, out_tok)

    def _call_github_models(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[str, int, int, float]:
        if not self.config.github_models_token:
            raise RuntimeError("Missing GITHUB_MODELS_TOKEN")
        url = f"{self.config.github_models_base_url}/chat/completions"
        resp = self.session.post(
            url,
            headers={
                "Authorization": f"Bearer {self.config.github_models_token}",
                "Content-Type": "application/json",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            json={
                "model": model,
                "temperature": 0.2,
                "max_tokens": 900,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or len(user_prompt) // 4)
        out_tok = int(usage.get("completion_tokens") or len(text) // 4)
        return text, in_tok, out_tok, 0.0

    def _call_gemini(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[str, int, int, float]:
        if not self.config.gemini_api_key:
            raise RuntimeError("Missing GEMINI_API_KEY")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        resp = self.session.post(
            url,
            params={"key": self.config.gemini_api_key},
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 900},
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "\n".join(p.get("text", "") for p in parts)
        meta = data.get("usageMetadata") or {}
        in_tok = int(meta.get("promptTokenCount") or len(user_prompt) // 4)
        out_tok = int(meta.get("candidatesTokenCount") or len(text) // 4)
        return text, in_tok, out_tok, estimate_token_cost_usd(model, in_tok, out_tok)

    def _call_github_models(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[str, int, int, float]:
        if not self.config.github_models_token:
            raise RuntimeError("Missing GITHUB_MODELS_TOKEN")
        url = f"{self.config.github_models_base_url}/chat/completions"
        resp = self.session.post(
            url,
            headers={
                "Authorization": f"Bearer {self.config.github_models_token}",
                "Content-Type": "application/json",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            json={
                "model": model,
                "temperature": 0.2,
                "max_tokens": 900,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or len(user_prompt) // 4)
        out_tok = int(usage.get("completion_tokens") or len(text) // 4)
        return text, in_tok, out_tok, 0.0


class StatisticalFallbackModel:
    """Zero-API-cost statistical + prediction-market calibration model.

    Produces calibrated forecasts across binary, numeric/discrete/date, and multiple-choice
    questions using live market priors, base rates, news momentum cues, and domain anchors.
    """

    POSITIVE_NEWS_CUES = (
        "confirmed", "approved", "passes", "passed", "launches", "launched", "announces",
        "announced", "record", "surge", "rises", "wins", "signed", "agrees", "deal",
    )
    NEGATIVE_NEWS_CUES = (
        "delays", "delayed", "halts", "halted", "cancels", "cancelled", "rejects",
        "rejected", "unlikely", "fails", "failed", "drops", "slump", "postpones",
    )

    def __init__(self, config: Optional[BotConfig] = None) -> None:
        self.config = config or BotConfig()

    def forecast_binary(
        self,
        question: MetaculusQuestion,
        evidence: EvidenceBundle,
    ) -> List[ComponentEstimate]:
        """Generate structured component estimates (calibrated base-rate/news prior + external market consensus)."""
        prior_components: List[ComponentEstimate] = []

        # 1. Structural base-rate component
        base_p = evidence.base_rate.prior_probability if evidence.base_rate else 0.42
        base_w = evidence.base_rate.confidence if evidence.base_rate else 0.25
        prior_components.append(
            ComponentEstimate(
                provider="statistical",
                model="domain_base_rate",
                weight=base_w,
                binary_prob=base_p,
                reasoning=evidence.base_rate.rationale if evidence.base_rate else "General prior",
            )
        )

        # 1b. Live quantitative financial/macro/crypto/FX threshold or barrier probability ($0)
        qsig = evidence.quant_signal
        if qsig is not None and qsig.binary_prob is not None:
            prior_components.append(
                ComponentEstimate(
                    provider="quant_market_data",
                    model=qsig.model_name,
                    weight=qsig.weight,
                    binary_prob=clamp_probability(qsig.binary_prob, 0.03, 0.97),
                    reasoning=qsig.reasoning,
                )
            )

        # 2. High-precision liquidity-weighted log-odds consensus across external prediction markets
        consensus: MarketConsensusResult = compute_market_consensus(
            evidence.market_signals,
            min_similarity=self.config.market_min_similarity,
            max_blend_weight=self.config.market_max_blend_weight,
            min_prob=self.config.min_binary_prob,
            max_prob=self.config.max_binary_prob,
        )

        # 3. News headline sentiment / directional nudge (small, bounded shift around prior)
        news_items = [c for c in evidence.context_snippets if c.source == "google_news_rss"]
        if news_items:
            pos_hits = 0
            neg_hits = 0
            for item in news_items:
                low = item.title.lower()
                pos_hits += sum(1 for w in self.POSITIVE_NEWS_CUES if w in low)
                neg_hits += sum(1 for w in self.NEGATIVE_NEWS_CUES if w in low)
            net = pos_hits - neg_hits
            if net != 0:
                anchor = consensus.probability if consensus.probability is not None else base_p
                shift = max(-0.06, min(0.06, 0.02 * net))
                news_p = clamp_probability(anchor + shift, 0.05, 0.95)
                prior_components.append(
                    ComponentEstimate(
                        provider="news_signal",
                        model="rss_headline_momentum",
                        weight=0.18,
                        binary_prob=news_p,
                        reasoning=f"Google News RSS directional cues (+{pos_hits}/-{neg_hits}) across {len(news_items)} recent headlines.",
                    )
                )

        # Normalize prior block weights so external market consensus gets exact adaptive_weight (<= 0.65)
        prior_sum = sum(c.weight for c in prior_components) or 1.0
        if consensus.probability is not None and consensus.adaptive_weight > 0.0:
            mkt_w = min(self.config.market_max_blend_weight, consensus.adaptive_weight)
            prior_target = max(0.01, 1.0 - mkt_w)
            for c in prior_components:
                c.weight = round(c.weight / prior_sum * prior_target, 4)

            top_sig = consensus.matched_signals[0]
            cited_markets = "; ".join(
                f"[{s.source.upper()}] '{s.question}' ({s.probability:.1%}, sim={s.similarity:.2f}, liq={s.liquidity:,.0f}, vol={s.volume_usd:,.0f})"
                for s in consensus.matched_signals[:3]
            )
            mkt_comp = ComponentEstimate(
                provider="prediction_markets",
                model="external_market_consensus",
                weight=round(mkt_w, 4),
                binary_prob=consensus.probability,
                reasoning=(
                    f"Liquidity-weighted log-odds consensus ({consensus.probability:.1%}, adaptive_w={mkt_w:.2f}) "
                    f"across {len(consensus.matched_signals)} matched external market(s) "
                    f"[sources={','.join(consensus.sources_used)}, eff_liq={consensus.total_effective_liquidity:,.0f}, "
                    f"top_sim={top_sig.similarity:.2f}]: {cited_markets}."
                ),
            )
            return prior_components + [mkt_comp]

        for c in prior_components:
            c.weight = round(c.weight / prior_sum, 4)
        return prior_components

    _DATE_STRIP_RE = re.compile(
        r"(?m)^\s*\d+[\.\)]\s+|"
        r"\b(?:"
        r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|"
        r"\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?(?:,?\s+\d{4})?|"
        r"20\d{2}-\d{2}-\d{2}|"
        r"q[1-4]\s*(?:fy)?20\d{2}|fy\s*20\d{2}|"
        r"\d+(?:\.\d+)?\s*[-]?\s*(?:days?|weeks?|months?|years?|hours?|minutes?|man|member|year-old|round|st|nd|rd|th|"
        r"regions?|states?|officials?|countries?|members?|seats?|teams?|candidates?|provinces?|districts?|mw|gw|kw)|"
        r"(?:top|first|last|next|out\s+of|of\s+these|of\s+the|at\s+least|at\s+most|more\s+than|less\s+than|fewer\s+than|"
        r"minimum\s+of|maximum\s+of|threshold\s+of)\s+\d+(?:,\d{3})*(?:\.\d+)?"
        r")\b",
        flags=re.IGNORECASE,
    )
    _CURRENT_CUE_RE = re.compile(
        r"\b(?:currently|as\s+of|latest|most\s+recent|recent(?:ly)?|stands?\s+at|stood\s+at|"
        r"trading\s+at|closed\s+at|was|reported|recorded|today|average[sd]?)\b",
        flags=re.IGNORECASE,
    )

    def _extract_numeric_anchors(
        self,
        question: MetaculusQuestion,
        evidence: EvidenceBundle,
    ) -> List[Tuple[float, float]]:
        """Extract weighted `(value, weight)` in-range numeric reference anchors, stripping dates/denominators/lists."""
        xaxis = compute_cdf_xaxis(question.scaling)
        rmin, rmax = float(xaxis[0]), float(xaxis[-1])
        span = max(1e-9, rmax - rmin)
        lo_guard = rmin - 0.10 * span
        hi_guard = rmax + 0.10 * span

        # Exclude noisy Google News RSS headlines from raw numeric scraping (prevents stray headline numbers)
        wiki_snips = [c.title + " " + c.snippet for c in evidence.context_snippets if c.source == "wikipedia"][:2]
        corpus = " . ".join([question.description, question.resolution_criteria] + wiki_snips)
        # Strip numbered lists, calendar dates, fiscal quarters, durations, denominators, and thresholds
        cleaned = self._DATE_STRIP_RE.sub(" ", corpus)

        # Exclude 4-digit calendar years (1990-2035) unless range actually covers years
        exclude_years = not (1950 <= rmin <= 2050 and 1950 <= rmax <= 2100)
        unit_sym = (question.unit or "").strip().lower()
        anchors: List[Tuple[float, float]] = []

        for m in re.finditer(r"(?<![A-Za-z0-9])(-?\d{1,3}(?:,\d{3})*(?:\.\d+)?)(?:\s*(%|percent))?(?![A-Za-z0-9])", cleaned):
            raw = m.group(1)
            has_pct = bool(m.group(2))
            try:
                val = float(raw.replace(",", ""))
            except ValueError:
                continue
            if exclude_years and 1990 <= val <= 2035 and abs(val - round(val)) < 1e-9:
                continue
            if not (lo_guard <= val <= hi_guard):
                continue

            # Contextual relevance weight: boost numbers near current-value phrasing or matching unit
            w = 1.0
            ctx_window = cleaned[max(0, m.start() - 55) : min(len(cleaned), m.end() + 25)]
            if self._CURRENT_CUE_RE.search(ctx_window):
                w *= 2.5
            if unit_sym in ("%", "percent") and has_pct:
                w *= 1.8
            elif "." in raw:
                # Non-integer decimals are far more likely to be real measurements than stray list numbers
                w *= 1.4
            anchors.append((val, w))
        return anchors

    @staticmethod
    def _weighted_median(pairs: Sequence[Tuple[float, float]]) -> float:
        ordered = sorted(pairs, key=lambda kv: kv[0])
        total_w = sum(w for _, w in ordered) or 1.0
        acc = 0.0
        for val, w in ordered:
            acc += w
            if acc >= 0.5 * total_w:
                return val
        return ordered[-1][0]

    def forecast_numeric(
        self,
        question: MetaculusQuestion,
        evidence: EvidenceBundle,
    ) -> List[ComponentEstimate]:
        """Build calibrated fat-tailed Student-t quantile component(s) for numeric, discrete, and date questions."""
        xaxis = compute_cdf_xaxis(question.scaling)
        rmin, rmax = float(xaxis[0]), float(xaxis[-1])
        span = max(1e-9, rmax - rmin)
        u_grid = np.linspace(0.0, 1.0, len(xaxis))
        is_log_scaled = question.scaling.zero_point is not None
        df = 6.0
        t_std_adj = math.sqrt(df / (df - 2.0))

        anchors = self._extract_numeric_anchors(question, evidence)
        strong_anchors = [(v, w) for v, w in anchors if w >= 2.0]
        is_cumulative = bool(re.search(r"\bcumulative\b", f"{question.title} {question.resolution_criteria}", flags=re.IGNORECASE))

        if is_log_scaled:
            # Operate in transformed CDF coordinate space u in [0, 1] so log-scaled ranges never dump mass out-of-bounds
            if strong_anchors:
                anchor_med = self._weighted_median(strong_anchors)
                u_anchor = float(np.interp(anchor_med, xaxis, u_grid))
                u_med = 0.55 * u_anchor + 0.45 * 0.50
                u_sigma = 0.22
                reason = (
                    f"Log-scaled Student-t CDF anchored on {len(strong_anchors)} contextual value(s) "
                    f"(w_med={anchor_med:.4g}, u={u_med:.2f})."
                )
            elif anchors:
                anchor_med = self._weighted_median(anchors)
                u_anchor = float(np.interp(anchor_med, xaxis, u_grid))
                u_med = 0.22 * u_anchor + 0.78 * 0.50
                u_sigma = 0.24
                reason = (
                    f"Log-scaled Student-t CDF with conservative shrinkage on {len(anchors)} weak reference(s) "
                    f"(w_med={anchor_med:.4g}, u={u_med:.2f})."
                )
            else:
                u_med = 0.50
                u_sigma = 0.24
                reason = f"Log-scaled domain-centered Student-t prior on [{rmin:.4g}, {rmax:.4g}] (zero_point={question.scaling.zero_point})."
            t_u_scale = u_sigma / t_std_adj
            quantiles = {
                q: float(np.interp(max(0.01, min(0.99, u_med + float(student_t.ppf(q, df=df)) * t_u_scale)), u_grid, xaxis))
                for q in (0.10, 0.25, 0.50, 0.75, 0.90)
            }
        elif strong_anchors:
            vals = [v for v, _ in strong_anchors]
            anchor_med = self._weighted_median(strong_anchors)
            mid = float(xaxis[len(xaxis) // 2])
            if is_cumulative:
                # Cumulative totals are non-decreasing: never pull median below latest confirmed count
                latest_anchor = max(vals) if len(vals) <= 4 else anchor_med
                med = max(latest_anchor, min(rmax - 0.12 * span, 0.65 * latest_anchor + 0.35 * mid + 0.04 * span))
            else:
                med = 0.55 * anchor_med + 0.45 * mid
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) >= 2 else 0.0
            sigma = max(0.20 * span, min(0.32 * span, 0.74 * iqr if iqr > 0 else 0.23 * span))
            t_scale = sigma / t_std_adj
            reason = (
                f"Student-t(df=6) CDF anchored on {len(strong_anchors)} contextual reference value(s) "
                f"(w_median={anchor_med:.4g}) blended with scale center ({mid:.4g})."
            )
            quantiles = {
                q: med + float(student_t.ppf(q, df=df)) * t_scale
                for q in (0.10, 0.25, 0.50, 0.75, 0.90)
            }
        elif anchors:
            # Weak/uncontextualized text numbers: heavy Bayesian shrinkage toward domain midpoint
            vals = [v for v, _ in anchors]
            anchor_med = self._weighted_median(anchors)
            mid = float(xaxis[len(xaxis) // 2])
            med = 0.20 * anchor_med + 0.80 * mid
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) >= 2 else 0.0
            sigma = max(0.23 * span, min(0.32 * span, 0.74 * iqr if iqr > 0 else 0.25 * span))
            t_scale = sigma / t_std_adj
            reason = (
                f"Conservative domain-shrunk Student-t(df=6) CDF ({len(anchors)} weak text ref(s), "
                f"median={med:.4g}, center={mid:.4g})."
            )
            quantiles = {
                q: med + float(student_t.ppf(q, df=df)) * t_scale
                for q in (0.10, 0.25, 0.50, 0.75, 0.90)
            }
        else:
            med = float(xaxis[len(xaxis) // 2])
            sigma = 0.24 * span
            t_scale = sigma / t_std_adj
            reason = f"Domain-centered Student-t(df=6) prior on [{rmin:.4g}, {rmax:.4g}] (median={med:.4g})."
            quantiles = {
                q: med + float(student_t.ppf(q, df=df)) * t_scale
                for q in (0.10, 0.25, 0.50, 0.75, 0.90)
            }

        has_quant = bool(evidence.quant_signal and evidence.quant_signal.numeric_quantiles)
        fallback_comp = ComponentEstimate(
            provider="statistical",
            model="anchored_parametric_cdf",
            weight=0.08 if has_quant else 1.0,
            numeric_quantiles=quantiles,
            reasoning=reason,
        )

        # If live quantitative financial/macro/crypto/FX data produced calibrated quantiles, prioritize it!
        qsig = evidence.quant_signal
        if has_quant and qsig is not None:
            quant_comp = ComponentEstimate(
                provider="quant_market_data",
                model=qsig.model_name,
                weight=qsig.weight,
                numeric_quantiles=qsig.numeric_quantiles,
                reasoning=qsig.reasoning,
            )
            return [quant_comp, fallback_comp]
        return [fallback_comp]

    def forecast_multiple_choice(
        self,
        question: MetaculusQuestion,
        evidence: EvidenceBundle,
    ) -> List[ComponentEstimate]:
        """Build calibrated multiple-choice probabilities using external markets + contextual prior."""
        opts = question.options
        k = len(opts)
        if k == 0:
            return [ComponentEstimate(provider="statistical", model="mc_fallback", weight=1.0, mc_probs={})]

        # Detect if options represent ordered numeric buckets (e.g., "0", "1", "2", ">=3" or snowfall ranges)
        bucket_nums = sum(1 for o in opts if re.search(r"\d", o))
        corpus = " ".join([question.description] + [c.title for c in evidence.context_snippets]).lower()

        raw_scores: Dict[str, float] = {}
        if bucket_nums >= max(2, k // 2):
            # Ordered numeric buckets: mildly bell-shaped prior centered slightly left-of-middle (count/weather skew)
            center = (k - 1) * 0.42
            spread = max(1.0, k * 0.30)
            for idx, opt in enumerate(opts):
                raw_scores[opt] = math.exp(-0.5 * ((idx - center) / spread) ** 2)
            reason = f"Ordered numeric-bucket unimodal prior across {k} categories."
        else:
            # Named categories: score by mention frequency in news/context + uniform smoothing
            for opt in opts:
                key_tokens = [t for t in re.findall(r"[a-z0-9]{3,}", opt.lower()) if t not in ("the", "and", "other", "none")]
                mentions = sum(corpus.count(tok) for tok in key_tokens)
                raw_scores[opt] = 1.0 + 0.45 * math.log1p(mentions)
            reason = f"Entity-mention + uniform Dirichlet prior across {k} named options."

        probs = normalize_multiple_choice(raw_scores, opts)
        prior_comp = ComponentEstimate(
            provider="statistical",
            model="mc_contextual_prior",
            weight=0.35 if evidence.mc_market_probs else 1.0,
            mc_probs=probs,
            reasoning=reason,
        )

        if evidence.mc_market_probs:
            mkt_probs = normalize_multiple_choice(evidence.mc_market_probs, opts, dirichlet_alpha=0.02)
            mkt_comp = ComponentEstimate(
                provider="prediction_markets",
                model="external_mc_consensus",
                weight=0.65,
                mc_probs=mkt_probs,
                reasoning=f"Matched external multi-outcome prediction market ({evidence.mc_market_source}).",
            )
            return [mkt_comp, prior_comp]
        return [prior_comp]


class EnsembleForecaster:
    """Orchestrates multi-model LLM + market/statistical calibration with strict budget guardrails."""

    SYSTEM_PROMPT = (
        "You are a superforecaster competing in the Metaculus FutureEval AI Forecasting Benchmark. "
        "Reason from outside-view base rates first, then update carefully on live prediction markets and "
        "recent evidence. Avoid overconfidence, respect resolution criteria and fine print strictly, and "
        "output ONLY valid JSON matching the requested schema."
    )

    def __init__(self, config: Optional[BotConfig] = None) -> None:
        self.config = config or BotConfig()
        self.llm_router = LLMProviderRouter(self.config)
        self.fallback = StatisticalFallbackModel(self.config)
        self.run_spend_usd: float = 0.0

    def _can_spend(self, estimated_next_usd: float = 0.03) -> bool:
        return (self.run_spend_usd + estimated_next_usd) <= self.config.max_usd_per_run

    def _build_llm_prompt(self, question: MetaculusQuestion, evidence: EvidenceBundle) -> str:
        header = (
            f"Question Title: {question.title}\n"
            f"Type: {question.question_type}\n"
            f"Close Time: {question.scheduled_close_time}\n"
            f"Resolve Time: {question.scheduled_resolve_time}\n"
            f"Description:\n{question.description[:1400]}\n\n"
            f"Resolution Criteria:\n{question.resolution_criteria[:1400]}\n\n"
            f"Fine Print:\n{question.fine_print[:800]}\n\n"
            f"Live Evidence Bundle:\n{evidence.to_prompt_context()}\n\n"
        )
        if question.question_type == "binary":
            return header + (
                'Respond ONLY as JSON: {"probability": <float in 0.01..0.99>, '
                '"reasoning": "<concise 3-5 sentence outside-view + inside-view analysis>"}'
            )
        if question.question_type in ("numeric", "discrete", "date"):
            s = question.scaling
            return header + (
                f"Numeric Range: [{s.range_min}, {s.range_max}] (unit: {question.unit or 'N/A'}, "
                f"open_lower={s.open_lower_bound}, open_upper={s.open_upper_bound}).\n"
                'Respond ONLY as JSON: {"quantiles": {"0.1": <num>, "0.25": <num>, "0.5": <num>, '
                '"0.75": <num>, "0.9": <num>}, "reasoning": "<concise rationale>"}'
            )
        return header + (
            f"Options (MUST use exact keys): {json.dumps(question.options)}\n"
            'Respond ONLY as JSON: {"probabilities": {<option>: <float>, ...}, '
            '"reasoning": "<concise rationale>"}'
        )

    def _query_llms(
        self,
        question: MetaculusQuestion,
        evidence: EvidenceBundle,
        force_statistical: bool = False,
    ) -> List[ComponentEstimate]:
        if force_statistical:
            return []
        specs = self.config.configured_llm_specs()
        if not specs:
            return []

        prompt = self._build_llm_prompt(question, evidence)
        estimates: List[ComponentEstimate] = []
        for provider, model in specs:
            if not self._can_spend():
                logger.warning(
                    "Cost guardrail reached ($%.4f / $%.2f); skipping remaining LLM calls.",
                    self.run_spend_usd,
                    self.config.max_usd_per_run,
                )
                break
            try:
                text, in_tok, out_tok, cost = self.llm_router.call_json(
                    provider=provider,
                    model=model,
                    system_prompt=self.SYSTEM_PROMPT,
                    user_prompt=prompt,
                )
                self.run_spend_usd += cost
                parsed = extract_json_object(text)
                if not parsed:
                    logger.warning("LLM %s:%s returned non-JSON response; skipping.", provider, model)
                    continue

                reasoning = str(parsed.get("reasoning") or "").strip()
                if question.question_type == "binary" and "probability" in parsed:
                    p = clamp_probability(float(parsed["probability"]), 0.01, 0.99)
                    estimates.append(
                        ComponentEstimate(
                            provider=provider,
                            model=model,
                            weight=1.25,
                            binary_prob=p,
                            reasoning=reasoning,
                            cost_usd=cost,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                        )
                    )
                elif question.question_type in ("numeric", "discrete", "date") and isinstance(parsed.get("quantiles"), dict):
                    qmap = {float(k): float(v) for k, v in parsed["quantiles"].items()}
                    estimates.append(
                        ComponentEstimate(
                            provider=provider,
                            model=model,
                            weight=1.25,
                            numeric_quantiles=qmap,
                            reasoning=reasoning,
                            cost_usd=cost,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                        )
                    )
                elif question.question_type == "multiple_choice" and isinstance(parsed.get("probabilities"), dict):
                    mc_map = {str(k): float(v) for k, v in parsed["probabilities"].items()}
                    estimates.append(
                        ComponentEstimate(
                            provider=provider,
                            model=model,
                            weight=1.25,
                            mc_probs=mc_map,
                            reasoning=reasoning,
                            cost_usd=cost,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                        )
                    )
            except Exception as exc:
                logger.warning("LLM call failed for %s:%s (%s); continuing.", provider, model, exc)
        return estimates

    def forecast(
        self,
        question: MetaculusQuestion,
        evidence: EvidenceBundle,
        force_statistical: bool = False,
    ) -> ForecastOutput:
        """Produce a fully calibrated, schema-validated ForecastOutput."""
        llm_components = self._query_llms(question, evidence, force_statistical=force_statistical)
        mode = "llm_ensemble" if llm_components else "statistical_fallback"

        if question.question_type == "binary":
            stat_components = self.fallback.forecast_binary(question, evidence)
            all_components = llm_components + stat_components
            probs = [c.binary_prob for c in all_components if c.binary_prob is not None]
            weights = [c.weight for c in all_components if c.binary_prob is not None]
            # Signal-aware extremizing: NEVER over-sharpen a standalone weak base-rate prior!
            informative_providers = {
                "openai", "anthropic", "gemini", "openrouter", "github_models",
                "prediction_markets", "quant_market_data",
            }
            n_informative = sum(
                1 for c in all_components if c.binary_prob is not None and c.provider in informative_providers
            )
            if n_informative == 0:
                eff_alpha = 1.0
            elif n_informative == 1:
                eff_alpha = min(self.config.extremize_alpha, 1.15)
            else:
                eff_alpha = self.config.extremize_alpha
            final_p = log_odds_pool(
                probs=probs,
                weights=weights,
                alpha=eff_alpha,
                min_p=self.config.min_binary_prob,
                max_p=self.config.max_binary_prob,
            )
            payload = MetaculusClient.build_forecast_payload(question, binary_prob=final_p)
            md = self._format_reasoning_markdown(question, evidence, all_components, mode, binary_prob=final_p)
            return ForecastOutput(
                post_id=question.post_id,
                question_id=question.question_id,
                question_type=question.question_type,
                title=question.title,
                api_payload=payload,
                reasoning_markdown=md,
                binary_probability=final_p,
                components=all_components,
                total_cost_usd=sum(c.cost_usd for c in all_components),
                mode=mode,
            )

        if question.question_type in ("numeric", "discrete", "date"):
            stat_comps = self.fallback.forecast_numeric(question, evidence)
            all_components = llm_components + stat_comps
            # Build each component CDF and aggregate via weighted linear mixture (preserves multi-modality), then standardize!
            cdfs: List[np.ndarray] = []
            weights: List[float] = []
            for comp in all_components:
                if comp.numeric_quantiles:
                    c = build_cdf_from_quantiles(comp.numeric_quantiles, question.scaling)
                    cdfs.append(np.array(c, dtype=float))
                    weights.append(comp.weight)
            w_arr = np.array(weights, dtype=float)
            w_arr = w_arr / w_arr.sum()
            blended_raw = np.sum([wi * ci for wi, ci in zip(w_arr, cdfs)], axis=0)
            final_cdf = standardize_metaculus_cdf(
                blended_raw.tolist(),
                open_lower_bound=question.scaling.open_lower_bound,
                open_upper_bound=question.scaling.open_upper_bound,
            )
            payload = MetaculusClient.build_forecast_payload(question, continuous_cdf=final_cdf)
            md = self._format_reasoning_markdown(question, evidence, all_components, mode, cdf=final_cdf)
            return ForecastOutput(
                post_id=question.post_id,
                question_id=question.question_id,
                question_type=question.question_type,
                title=question.title,
                api_payload=payload,
                reasoning_markdown=md,
                continuous_cdf=final_cdf,
                components=all_components,
                total_cost_usd=sum(c.cost_usd for c in all_components),
                mode=mode,
            )

        if question.question_type == "multiple_choice":
            stat_comps = self.fallback.forecast_multiple_choice(question, evidence)
            all_components = llm_components + stat_comps
            dists = [c.mc_probs for c in all_components if c.mc_probs]
            weights = [c.weight for c in all_components if c.mc_probs]
            final_mc = pool_multiple_choice(
                distributions=dists,
                options=question.options,
                weights=weights,
                alpha=min(1.15, self.config.extremize_alpha),
                dirichlet_alpha=self.config.dirichlet_smoothing,
            )
            payload = MetaculusClient.build_forecast_payload(question, mc_probs=final_mc)
            md = self._format_reasoning_markdown(question, evidence, all_components, mode, mc_probs=final_mc)
            return ForecastOutput(
                post_id=question.post_id,
                question_id=question.question_id,
                question_type=question.question_type,
                title=question.title,
                api_payload=payload,
                reasoning_markdown=md,
                mc_probabilities=final_mc,
                components=all_components,
                total_cost_usd=sum(c.cost_usd for c in all_components),
                mode=mode,
            )

        raise ValueError(f"Unsupported question type: {question.question_type}")

    @staticmethod
    def _format_reasoning_markdown(
        question: MetaculusQuestion,
        evidence: EvidenceBundle,
        components: Sequence[ComponentEstimate],
        mode: str,
        binary_prob: Optional[float] = None,
        cdf: Optional[List[float]] = None,
        mc_probs: Optional[Dict[str, float]] = None,
    ) -> str:
        """Render clean structured Markdown comment required by FutureEval prize rules."""
        lines = [
            f"### Automated Forecast Rationale (`{mode}`)",
            f"- **Question ID:** `{question.question_id}` | **Type:** `{question.question_type}`",
        ]
        if binary_prob is not None:
            lines.append(f"- **Final Calibrated Probability (Yes):** **{binary_prob:.2%}** (log-odds pooled + extremized, clamped `[1%, 99%]`)")
        elif cdf is not None:
            xaxis = compute_cdf_xaxis(question.scaling)
            q10 = float(np.interp(0.10, cdf, xaxis))
            q50 = float(np.interp(0.50, cdf, xaxis))
            q90 = float(np.interp(0.90, cdf, xaxis))
            lines.append(
                f"- **Final Calibrated CDF ({len(cdf)} points):** P10=`{q10:.4g}`, Median=`{q50:.4g}`, P90=`{q90:.4g}` "
                f"(lower tail=`{cdf[0]:.3%}`, upper tail=`{(1.0 - cdf[-1]):.3%}`)"
            )
        elif mc_probs is not None:
            top_items = sorted(mc_probs.items(), key=lambda kv: kv[1], reverse=True)
            summary = ", ".join(f"{k}: {v:.1%}" for k, v in top_items[:5])
            lines.append(f"- **Final Simplex Distribution:** {summary}")

        lines.append("\n#### Component Estimates")
        for c in components:
            val_str = f"{c.binary_prob:.1%}" if c.binary_prob is not None else "distribution"
            lines.append(f"- **{c.provider}/{c.model}** (w={c.weight:.2f}, est={val_str}): {c.reasoning}")

        if evidence.market_signals:
            cons = compute_market_consensus(evidence.market_signals)
            lines.append("\n#### External Prediction Market Consensus")
            if cons.probability is not None:
                lines.append(
                    f"- **Consensus Odds (Yes):** **{cons.probability:.1%}** "
                    f"(liquidity-weighted log-odds, adaptive weight=`{cons.adaptive_weight:.2f}`, "
                    f"sources=`{', '.join(cons.sources_used)}`, eff_liquidity=`{cons.total_effective_liquidity:,.0f}`)"
                )
                for m in cons.matched_signals[:5]:
                    title_disp = f"[{m.question}]({m.url})" if m.url else m.question
                    lines.append(
                        f"- **[{m.source.upper()}]** {m.probability:.1%} Yes "
                        f"(sim={m.similarity:.2f}, liq={m.liquidity:,.0f}, vol={m.volume_usd:,.0f}): {title_disp}"
                    )
            else:
                for m in evidence.market_signals[:3]:
                    title_disp = f"[{m.question}]({m.url})" if m.url else m.question
                    lines.append(
                        f"- **[{m.source.upper()}]** {m.probability:.1%} Yes "
                        f"(sim={m.similarity:.2f}, liq={m.liquidity:,.0f}, vol={m.volume_usd:,.0f}): {title_disp}"
                    )
            lines.append(
                "- *Compliance note: external independent prediction markets only (Polymarket/Manifold/Kalshi); "
                "Metaculus community predictions are never scraped or copied.*"
            )

        if evidence.quant_signal is not None:
            qs = evidence.quant_signal
            lines.append("\n#### Live Quantitative Market/Macro Data ($0 Public Feed)")
            lines.append(
                f"- **{qs.asset_name}** (`{qs.source}:{qs.symbol}`, spot=`{qs.spot:.4g}`, "
                f"horizon=`{qs.horizon_days:.0f}d`, model=`{qs.model_name}`): {qs.reasoning}"
            )

        if evidence.mc_market_probs:
            lines.append(f"\n#### External Multiple-Choice Market Odds (`{evidence.mc_market_source}`)")
            for opt, p_val in sorted(evidence.mc_market_probs.items(), key=lambda kv: kv[1], reverse=True)[:6]:
                lines.append(f"- `{opt}`: {p_val:.1%}")

        if evidence.context_snippets:
            lines.append("\n#### Recent Context Sources")
            for s in evidence.context_snippets[:4]:
                lines.append(f"- [{s.source}] {s.title} ({s.published_at})")

        return "\n".join(lines)

    def append_ledger(self, forecast: ForecastOutput, path: Optional[Path] = None) -> Path:
        """Append structured JSONL audit record for every forecast execution."""
        target = path or self.config.ledger_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(forecast.to_ledger_record(), ensure_ascii=False) + "\n")
        return target
