"""Automated live signal gatherer combining prediction markets, public news/encyclopedia, and base rates.

Sources integrated:
1. Polymarket Gamma API (gamma-api.polymarket.com) — real-money prediction markets (auto-graceful fallback if ISP-blocked)
2. Kalshi Public Trade API v2 (api.elections.kalshi.com) — CFTC-regulated event contracts (verified LIVE)
3. Manifold Markets API (api.manifold.markets/v0/search-markets) — broad crowd prediction markets (verified LIVE)
4. Wikipedia Action API + Wikidata Entity API — structured factual & base-rate context (verified LIVE)
5. Google News RSS — zero-cost real-time news headlines (verified LIVE)
6. Structural Base-Rate Extractor — domain, horizon, conjunction, and record-event priors
"""

from __future__ import annotations

import json
import logging
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote_plus

import requests

from .config import BotConfig
from .models import BaseRateEstimate, ContextSnippet, EvidenceBundle, MarketSignal, MetaculusQuestion


logger = logging.getLogger(__name__)

STOPWORDS = {
    "will", "the", "a", "an", "in", "on", "of", "to", "for", "by", "at", "be", "is", "are",
    "was", "were", "before", "after", "during", "between", "from", "with", "that", "this",
    "than", "more", "less", "least", "most", "any", "or", "and", "not", "no", "yes", "if",
    "what", "when", "who", "how", "many", "much", "which", "its", "their", "as", "into",
    "over", "under", "have", "has", "had", "do", "does", "did", "new", "first", "end",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "oct", "nov", "dec", "us", "u.s", "united", "states", "question", "resolves",
}


def tokenize_clean(text: str) -> List[str]:
    """Lowercase alphanumeric tokenization preserving years and ticker-like tokens."""
    cleaned = re.sub(r"[^a-zA-Z0-9%\.\-\s]", " ", text.lower())
    tokens = [t.strip(".-") for t in cleaned.split() if len(t.strip(".-")) >= 2]
    return [t for t in tokens if t not in STOPWORDS]


def extract_query_terms(title: str, max_terms: int = 6) -> List[str]:
    """Extract high-signal search keywords prioritizing proper nouns, years, and domain entities."""
    # Capture capitalized entities first
    proper = re.findall(r"\b[A-Z][a-zA-Z0-9\-\.]{2,}\b", title)
    years = re.findall(r"\b202\d\b", title)
    seen = set()
    ordered: List[str] = []
    for tok in proper + tokenize_clean(title) + years:
        low = tok.lower().strip(".,?!")
        if not low or low in STOPWORDS or low in seen or len(low) < 2:
            continue
        seen.add(low)
        ordered.append(tok.strip(".,?!"))
        if len(ordered) >= max_terms:
            break
    return ordered or title.split()[:4]


def compute_market_similarity(question_a: str, question_b: str) -> float:
    """Compute entity-aware lexical similarity in [0, 1] between two forecasting questions.

    Penalizes year mismatches (e.g., 2025 vs 2026) and negation flips so unrelated
    contracts do not pollute the calibration prior.
    """
    toks_a = set(tokenize_clean(question_a))
    toks_b = set(tokenize_clean(question_b))
    if not toks_a or not toks_b:
        return 0.0

    inter = toks_a & toks_b
    union = toks_a | toks_b
    jaccard = len(inter) / max(1, len(union))
    overlap_coef = len(inter) / max(1, min(len(toks_a), len(toks_b)))

    # Proper-noun bonus (key entities like Tesla, Fed, Ukraine, OpenAI, Trump)
    ent_a = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", question_a) if w.lower() not in STOPWORDS}
    ent_b = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", question_b) if w.lower() not in STOPWORDS}
    ent_score = (len(ent_a & ent_b) / max(1, len(ent_a))) if ent_a else 0.0

    score = 0.45 * jaccard + 0.35 * overlap_coef + 0.20 * ent_score

    # Year alignment check
    years_a = set(re.findall(r"\b20\d{2}\b", question_a))
    years_b = set(re.findall(r"\b20\d{2}\b", question_b))
    if years_a and years_b and not (years_a & years_b):
        score *= 0.45

    # Negation mismatch penalty ("will NOT" vs "will")
    neg_a = bool(re.search(r"\b(not|never|fail|no)\b", question_a.lower()))
    neg_b = bool(re.search(r"\b(not|never|fail|no)\b", question_b.lower()))
    if neg_a != neg_b:
        score *= 0.50

    return round(max(0.0, min(1.0, score)), 4)


def estimate_base_rate(question: MetaculusQuestion) -> BaseRateEstimate:
    """Estimate a domain- and structure-aware base-rate prior for binary questions.

    Empirical Metaculus base rate across binary questions is slightly below 50% (~38-42%)
    because many questions ask about rare tail events, ambitious deadlines, or multi-part
    conjunctions.
    """
    text = f"{question.title} {question.resolution_criteria}".lower()

    # Determine horizon in days if scheduled_resolve_time is known
    horizon_days: Optional[float] = None
    ts_str = question.scheduled_resolve_time or question.scheduled_close_time
    if ts_str:
        try:
            target = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            horizon_days = max(0.0, (target - now).total_seconds() / 86400.0)
        except ValueError:
            horizon_days = None

    domain = "general"
    prior = 0.42
    confidence = 0.25
    reasons: List[str] = ["Metaculus general binary base rate (~42%)"]

    if any(k in text for k in ["war", "invade", "nuclear", "coup", "assassination", "ebola", "pandemic"]):
        domain = "geopolitical_tail_risk"
        prior = 0.16
        confidence = 0.38
        reasons = ["High-severity geopolitical/bio tail-event base rate (~16%)"]
    elif any(k in text for k in ["record", "all-time high", "historic", "first ever", "first time"]):
        domain = "record_or_milestone"
        prior = 0.30
        confidence = 0.32
        reasons = ["Record/first-ever milestone base rate (~30%)"]
    elif any(k in text for k in ["tesla", "spacex", "launch", "deliver", "release", "agi", "gpt", "claude", "gemini", "model"]):
        domain = "tech_deadline"
        prior = 0.34
        confidence = 0.32
        reasons = ["Tech/AI product deadline base rate (~34%; corporate schedules frequently slip)"]
    elif any(k in text for k in ["fed", "fomc", "interest rate", "cpi", "inflation", "gdp", "jobs", "recession", "export", "tariff"]):
        domain = "macroeconomics"
        prior = 0.46
        confidence = 0.30
        reasons = ["Macroeconomic indicator base rate (~46%)"]
    elif any(k in text for k in ["election", "senate", "governor", "president", "parliament", "party", "concede", "nominee"]):
        domain = "politics_election"
        prior = 0.45
        confidence = 0.28
        reasons = ["Political/electoral event base rate (~45%)"]
    elif any(k in text for k in ["court", "lawsuit", "ftc", "monopoly", "verdict", "indict", "supreme court", "antitrust"]):
        domain = "legal_regulatory"
        prior = 0.35
        confidence = 0.30
        reasons = ["Legal/regulatory ruling base rate (~35%)"]

    # Conjunction penalty ("both X and Y" or "all of")
    if re.search(r"\b(both\s+\w+\s+and|all\s+of|at\s+least\s+[4-9]|at\s+least\s+\d{2,})\b", text):
        prior *= 0.78
        reasons.append("conjunction/high-threshold adjustment (x0.78)")

    # Short-horizon adjustment for "before <soon>" deadline questions
    if horizon_days is not None:
        if horizon_days <= 21 and any(k in text for k in ["before ", "deliver", "announce", "war", "launch", "concede"]):
            prior *= 0.80
            reasons.append(f"short remaining window ({horizon_days:.0f}d -> x0.80)")
        elif horizon_days >= 365 and domain in ("tech_deadline", "record_or_milestone"):
            prior = min(0.65, prior * 1.18)
            reasons.append(f"long horizon ({horizon_days:.0f}d -> x1.18)")

    prior = round(max(0.05, min(0.85, prior)), 4)
    return BaseRateEstimate(
        domain=domain,
        prior_probability=prior,
        confidence=confidence,
        rationale="; ".join(reasons),
    )


class EvidenceEngine:
    """Multi-source public prediction market + web/news/wiki evidence gatherer."""

    def __init__(self, config: Optional[BotConfig] = None) -> None:
        self.config = config or BotConfig()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.config.user_agent})
        # Cache bulk active Polymarket / Kalshi catalogs per run to minimize latency & rate limits
        self._polymarket_cache: Optional[List[Dict[str, Any]]] = None
        self._polymarket_unavailable: bool = False
        self._kalshi_cache: Optional[List[Dict[str, Any]]] = None

    # === 1. Polymarket Gamma API ===

    def _load_polymarket_catalog(self, limit: int = 120) -> List[Dict[str, Any]]:
        if self._polymarket_unavailable:
            return []
        if self._polymarket_cache is not None:
            return self._polymarket_cache
        url = "https://gamma-api.polymarket.com/markets"
        try:
            resp = self.session.get(
                url,
                params={"active": "true", "closed": "false", "limit": limit, "order": "volumeNum", "ascending": "false"},
                timeout=8.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                self._polymarket_cache = data if isinstance(data, list) else data.get("data", [])
                return self._polymarket_cache
            logger.debug("Polymarket Gamma HTTP %s", resp.status_code)
            self._polymarket_unavailable = True
        except Exception as exc:
            # Clean graceful degradation when Polymarket is blocked/reset by local ISP
            logger.info("Polymarket Gamma unavailable from current network (%s); continuing with Kalshi/Manifold.", type(exc).__name__)
            self._polymarket_unavailable = True
        return []

    def search_polymarket(self, question_text: str, top_k: int = 3) -> Tuple[List[MarketSignal], str]:
        """Match active Polymarket contracts against the target question."""
        catalog = self._load_polymarket_catalog()
        if self._polymarket_unavailable:
            return [], "unavailable_network"
        if not catalog:
            return [], "empty"

        scored: List[MarketSignal] = []
        for m in catalog:
            q_text = str(m.get("question") or "").strip()
            if not q_text:
                continue
            sim = compute_market_similarity(question_text, q_text)
            if sim < 0.22:
                continue

            # Parse Polymarket outcomePrices (JSON string or list, Yes is index 0)
            prob = None
            raw_prices = m.get("outcomePrices")
            if isinstance(raw_prices, str):
                try:
                    raw_prices = json.loads(raw_prices)
                except json.JSONDecodeError:
                    raw_prices = None
            if isinstance(raw_prices, list) and raw_prices:
                try:
                    prob = float(raw_prices[0])
                except (TypeError, ValueError):
                    prob = None
            if prob is None or not (0.0 <= prob <= 1.0):
                continue

            scored.append(
                MarketSignal(
                    source="polymarket",
                    market_id=str(m.get("id") or m.get("conditionId") or ""),
                    question=q_text,
                    probability=prob,
                    similarity=sim,
                    volume_usd=float(m.get("volumeNum") or m.get("volume") or 0.0),
                    liquidity=float(m.get("liquidityNum") or 0.0),
                    url=f"https://polymarket.com/event/{m.get('slug', '')}" if m.get("slug") else "",
                    is_closed=bool(m.get("closed", False)),
                )
            )
        scored.sort(key=lambda s: (s.similarity, math.log1p(max(0.0, s.volume_usd))), reverse=True)
        return scored[:top_k], "ok"

    # === 2. Kalshi Public Trade API v2 ===

    def _load_kalshi_catalog(self, limit: int = 200) -> List[Dict[str, Any]]:
        if self._kalshi_cache is not None:
            return self._kalshi_cache
        url = "https://api.elections.kalshi.com/trade-api/v2/events"
        try:
            resp = self.session.get(
                url,
                params={"status": "open", "with_nested_markets": "true", "limit": min(200, limit)},
                timeout=10.0,
            )
            if resp.status_code == 200:
                events = resp.json().get("events", [])
                markets: List[Dict[str, Any]] = []
                for ev in events:
                    ev_title = ev.get("title") or ""
                    for m in ev.get("markets") or []:
                        merged = dict(m)
                        merged["_event_title"] = ev_title
                        markets.append(merged)
                self._kalshi_cache = markets
                return markets
        except Exception as exc:
            logger.debug("Kalshi catalog error: %s", exc)
        self._kalshi_cache = []
        return []

    def search_kalshi(self, question_text: str, top_k: int = 3) -> Tuple[List[MarketSignal], str]:
        """Match open Kalshi CFTC-regulated markets against the target question."""
        catalog = self._load_kalshi_catalog()
        if not catalog:
            return [], "unavailable"
        scored: List[MarketSignal] = []
        for m in catalog:
            q_text = str(m.get("title") or m.get("_event_title") or "").strip()
            if not q_text:
                continue
            sim = compute_market_similarity(question_text, q_text)
            if sim < 0.24:
                continue
            # Kalshi prices are in cents (0-100) or dollars (`yes_bid_dollars`, `last_price_dollars`)
            prob = None
            if m.get("last_price_dollars") is not None:
                try:
                    prob = float(m["last_price_dollars"])
                except (TypeError, ValueError):
                    prob = None
            elif m.get("yes_bid") is not None and m.get("yes_ask") is not None:
                try:
                    bid = float(m["yes_bid"])
                    ask = float(m["yes_ask"])
                    if bid > 0 or ask > 0:
                        prob = 0.5 * (bid + ask) / 100.0
                except (TypeError, ValueError):
                    prob = None
            elif m.get("last_price") is not None:
                try:
                    prob = float(m["last_price"]) / 100.0
                except (TypeError, ValueError):
                    prob = None

            if prob is None or not (0.001 <= prob <= 0.999):
                continue

            ticker = str(m.get("ticker") or "")
            scored.append(
                MarketSignal(
                    source="kalshi",
                    market_id=ticker,
                    question=q_text,
                    probability=prob,
                    similarity=sim,
                    volume_usd=float(m.get("volume") or 0.0),
                    liquidity=float(m.get("liquidity") or 0.0),
                    url=f"https://kalshi.com/markets/{ticker.lower()}" if ticker else "",
                    is_closed=str(m.get("status", "")).lower() != "active",
                )
            )
        scored.sort(key=lambda s: (s.similarity, math.log1p(max(0.0, s.volume_usd))), reverse=True)
        return scored[:top_k], "ok"

    # === 3. Manifold Markets Public API ===

    def search_manifold(
        self,
        question_text: str,
        query_terms: Sequence[str],
        top_k: int = 4,
        exclude_market_id: Optional[str] = None,
        open_only: bool = True,
    ) -> Tuple[List[MarketSignal], str]:
        """Search Manifold Markets live public API for relevant binary contracts."""
        term = " ".join(query_terms[:4]).strip()
        if not term:
            return [], "empty_query"
        url = "https://api.manifold.markets/v0/search-markets"
        params: Dict[str, Any] = {
            "term": term,
            "contractType": "BINARY",
            "sort": "score",
            "limit": 15,
        }
        if open_only:
            params["filter"] = "open"
        try:
            resp = self.session.get(url, params=params, timeout=10.0)
            if resp.status_code != 200:
                return [], f"http_{resp.status_code}"
            markets = resp.json()
        except Exception as exc:
            return [], f"err:{type(exc).__name__}"

        scored: List[MarketSignal] = []
        for m in markets:
            mid = str(m.get("id") or "")
            if exclude_market_id and mid == exclude_market_id:
                continue
            q_text = str(m.get("question") or "").strip()
            prob = m.get("probability")
            if not q_text or prob is None:
                continue
            try:
                p_val = float(prob)
            except (TypeError, ValueError):
                continue
            if not (0.0 <= p_val <= 1.0):
                continue
            sim = compute_market_similarity(question_text, q_text)
            if sim < 0.22:
                continue
            scored.append(
                MarketSignal(
                    source="manifold",
                    market_id=mid,
                    question=q_text,
                    probability=p_val,
                    similarity=sim,
                    volume_usd=float(m.get("volume") or 0.0),
                    liquidity=float(m.get("totalLiquidity") or 0.0),
                    url=str(m.get("url") or ""),
                    is_closed=bool(m.get("isResolved", False)),
                )
            )
        scored.sort(key=lambda s: (s.similarity, math.log1p(max(0.0, s.volume_usd))), reverse=True)
        return scored[:top_k], "ok"

    # === 4. Wikipedia + Wikidata Public Context ===

    def search_wikipedia(self, query_terms: Sequence[str], limit: int = 2) -> Tuple[List[ContextSnippet], str]:
        """Fetch concise encyclopedic context from Wikipedia Action API."""
        term = " ".join(query_terms[:4]).strip()
        if not term:
            return [], "empty_query"
        url = "https://en.wikipedia.org/w/api.php"
        try:
            resp = self.session.get(
                url,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": term,
                    "format": "json",
                    "srlimit": limit,
                },
                timeout=8.0,
            )
            if resp.status_code != 200:
                return [], f"http_{resp.status_code}"
            hits = resp.json().get("query", {}).get("search", [])
        except Exception as exc:
            return [], f"err:{type(exc).__name__}"

        snippets: List[ContextSnippet] = []
        for h in hits:
            title = str(h.get("title") or "")
            raw_snip = re.sub(r"<[^>]+>", "", str(h.get("snippet") or ""))
            snippets.append(
                ContextSnippet(
                    source="wikipedia",
                    title=title,
                    snippet=raw_snip.strip(),
                    url=f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}",
                    published_at=str(h.get("timestamp") or "")[:10],
                )
            )
        return snippets, "ok"

    def search_wikidata(self, entity_term: str, limit: int = 2) -> Tuple[List[ContextSnippet], str]:
        """Fetch structured entity descriptions from Wikidata."""
        if not entity_term.strip():
            return [], "empty_query"
        try:
            resp = self.session.get(
                "https://www.wikidata.org/w/api.php",
                params={
                    "action": "wbsearchentities",
                    "search": entity_term,
                    "language": "en",
                    "format": "json",
                    "limit": limit,
                },
                timeout=8.0,
            )
            if resp.status_code != 200:
                return [], f"http_{resp.status_code}"
            hits = resp.json().get("search", [])
        except Exception as exc:
            return [], f"err:{type(exc).__name__}"

        out: List[ContextSnippet] = []
        for h in hits:
            desc = str(h.get("description") or "").strip()
            if not desc:
                continue
            out.append(
                ContextSnippet(
                    source="wikidata",
                    title=f"{h.get('label', '')} ({h.get('id', '')})",
                    snippet=desc,
                    url=str(h.get("concepturi") or ""),
                )
            )
        return out, "ok"

    # === 5. Google News RSS (Zero-Cost Live News) ===

    def search_google_news_rss(
        self,
        query_terms: Sequence[str],
        limit: int = 4,
    ) -> Tuple[List[ContextSnippet], str]:
        """Fetch fresh news headlines from Google News RSS without any API key."""
        term = " ".join(query_terms[:5]).strip()
        if not term:
            return [], "empty_query"
        url = f"https://news.google.com/rss/search?q={quote_plus(term)}&hl=en-US&gl=US&ceid=US:en"
        try:
            resp = self.session.get(url, timeout=10.0)
            if resp.status_code != 200:
                return [], f"http_{resp.status_code}"
            root = ET.fromstring(resp.content)
        except Exception as exc:
            return [], f"err:{type(exc).__name__}"

        snippets: List[ContextSnippet] = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            if title:
                snippets.append(
                    ContextSnippet(
                        source="google_news_rss",
                        title=title,
                        snippet=title,
                        url=link,
                        published_at=pub_date[:16],
                    )
                )
        return snippets, "ok"

    # === Unified Gatherer ===

    def gather(
        self,
        question: MetaculusQuestion,
        enable_markets: bool = True,
        enable_web_context: bool = True,
        exclude_manifold_id: Optional[str] = None,
    ) -> EvidenceBundle:
        """Collect live signals across prediction markets, news, Wikipedia/Wikidata, and base rates."""
        terms = extract_query_terms(question.title)
        bundle = EvidenceBundle(
            question_id=question.question_id,
            query_terms=terms,
            base_rate=estimate_base_rate(question),
        )

        if enable_markets:
            poly_sigs, poly_st = self.search_polymarket(question.title)
            kalshi_sigs, kalshi_st = self.search_kalshi(question.title)
            mani_sigs, mani_st = self.search_manifold(
                question.title,
                terms,
                exclude_market_id=exclude_manifold_id,
            )
            bundle.market_signals.extend(poly_sigs + kalshi_sigs + mani_sigs)
            bundle.market_signals.sort(
                key=lambda s: (s.similarity, math.log1p(max(0.0, s.volume_usd))),
                reverse=True,
            )
            bundle.source_status["polymarket"] = poly_st
            bundle.source_status["kalshi"] = kalshi_st
            bundle.source_status["manifold"] = mani_st

        if enable_web_context:
            news_snips, news_st = self.search_google_news_rss(terms, limit=4)
            wiki_snips, wiki_st = self.search_wikipedia(terms, limit=2)
            wd_snips, wd_st = self.search_wikidata(terms[0] if terms else "", limit=1)
            bundle.context_snippets.extend(news_snips + wiki_snips + wd_snips)
            bundle.source_status["google_news_rss"] = news_st
            bundle.source_status["wikipedia"] = wiki_st
            bundle.source_status["wikidata"] = wd_st

        return bundle
