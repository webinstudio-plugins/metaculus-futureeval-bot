"""Zero-cost External Prediction Market Consensus Engine (Polymarket Gamma + Manifold Markets).

Aggregates strictly independent, external public prediction markets (NEVER scraping or
copying Metaculus's own community prediction) using:
1. Polymarket Gamma public API (`gamma-api.polymarket.com/markets` + optional `public-search`)
2. Manifold Markets public API (`api.manifold.markets/v0/search-markets`)
3. High-precision semantic matching:
   - Domain-alias & possessive normalization + light pluralization folding
   - Jaccard + overlap coefficient on non-year content tokens (minimum 2 shared tokens)
   - Named-entity alignment gate (rejects different-entity false positives)
   - Explicit year & deadline-month alignment gate (rejects year/month mismatches)
   - Quantitative threshold gate (rejects mismatched price/percent targets like $100k vs $200k)
   - Negation & directional-polarity gate (rejects "will NOT" / "hike vs cut" inversions)
4. Strict liquidity/volume filters (`liquidity >= 200` on Manifold; `volume >= 5000` on Polymarket)
5. Liquidity-weighted log-odds consensus with adaptive prior blending (weight up to 0.65),
   strictly clipped to `[0.01, 0.99]`, and short HTTP timeouts (`<= 6.0s`) with graceful fallback.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests

from .calibration import clamp_probability, logit, sigmoid
from .config import BotConfig
from .models import MarketSignal


logger = logging.getLogger(__name__)

# Strictly allow external independent prediction markets only (Metaculus rule compliance)
ALLOWED_EXTERNAL_SOURCES = frozenset({"polymarket", "manifold", "kalshi"})

SOURCE_RELIABILITY_WEIGHTS: Dict[str, float] = {
    "polymarket": 1.35,  # Real-money order book
    "kalshi": 1.25,      # CFTC-regulated real-money contracts
    "manifold": 1.00,    # Broad crowd play-money markets
}

POLYMARKET_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
POLYMARKET_SEARCH_URL = "https://gamma-api.polymarket.com/public-search"
MANIFOLD_SEARCH_URL = "https://api.manifold.markets/v0/search-markets"
MANIFOLD_MARKET_DETAIL_URL = "https://api.manifold.markets/v0/market/{market_id}"

STOPWORDS: Set[str] = {
    "will", "the", "a", "an", "in", "on", "of", "to", "for", "by", "at", "be", "is", "are",
    "was", "were", "before", "after", "during", "between", "from", "with", "that", "this",
    "than", "more", "less", "least", "most", "any", "or", "and", "not", "no", "yes", "if",
    "what", "when", "who", "how", "many", "much", "which", "its", "their", "as", "into",
    "over", "under", "have", "has", "had", "do", "does", "did", "new", "first", "end",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "us", "u.s", "united", "states", "question",
    "resolves", "resolve", "happen", "occur", "there", "being", "been", "would", "could",
    "should", "can", "next", "time", "year", "month", "day", "week", "date", "through",
    "until", "prior", "within", "about", "around", "least", "total", "another", "other",
}

ENTITY_IGNORE: Set[str] = STOPWORDS | {
    "where", "why", "might", "must", "shall", "each", "every", "some", "both", "all",
    "none", "neither", "either", "whether", "market", "price", "value", "number", "rate",
    "percent", "percentage", "dollar", "dollars", "million", "billion", "trillion",
    "government", "president", "minister", "senate", "house", "congress", "court",
    "party", "election", "elections", "meeting", "quarter", "fiscal", "annual", "monthly",
    "daily", "weekly", "global", "world", "national", "international", "external", "retail",
    "production", "customer", "customers", "company", "companies", "official", "officials",
}

KNOWN_ACRONYMS: Set[str] = {
    "ai", "agi", "fed", "fomc", "gdp", "cpi", "pce", "btc", "eth", "scotus", "nato",
    "eu", "uk", "un", "imf", "ecb", "boj", "sec", "ftc", "fda", "ipo", "ceo", "sp500",
    "gop", "dnc", "rnc", "who", "cdc", "doj", "epa", "fcc", "opec", "vix", "etf",
}

# Ordered phrase normalization so equivalent phrasings align cleanly across platforms
DOMAIN_ALIASES: Tuple[Tuple[str, str], ...] = (
    (r"\bfederal\s+reserve\b", "fed"),
    (r"\bartificial\s+general\s+intelligence\b", "agi"),
    (r"\bsupreme\s+court(?:\s+of\s+the\s+united\s+states)?\b", "scotus"),
    (r"\bbank\s+of\s+japan\b", "boj"),
    (r"\beuropean\s+central\s+bank\b", "ecb"),
    (r"\bconsumer\s+price\s+index\b", "cpi"),
    (r"\bgross\s+domestic\s+product\b", "gdp"),
    (r"\bs\s*&\s*p\s*500\b|\bsp\s*500\b", "sp500"),
    (r"\binitial\s+public\s+offering\b", "ipo"),
    (r"\bcyber\s+cab\b", "cybercab"),
    (r"\bbitcoin\b|\bbtc\b", "bitcoin"),
    (r"\bethereum\b|\beth\b", "ethereum"),
    (r"\bu\.s\.a\.?\b|\bu\.s\.?\b|\bunited\s+states\b", "us"),
    (r"\binterest\s+rates\b", "interest rate"),
)

MONTH_MAP: Dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

# Explicit negation cues (excluding deadline idioms like "no later than")
NEGATION_RE = re.compile(
    r"\b(?:not|never|fail|fails|failed|failing|without|neither|nor|won't|wouldn't|"
    r"doesn't|don't|didn't|cannot|can't|avoid|avoids|prevent|prevents)\b|"
    r"\bno\b(?!\s+(?:later|earlier|more|less|fewer)\s+than)",
    flags=re.IGNORECASE,
)

UP_DIRECTION_CUES: Set[str] = {
    "hike", "hikes", "hiked", "raise", "raises", "raised", "increase", "increases",
    "increased", "rise", "rises", "rose", "above", "exceed", "exceeds", "exceeded",
    "surpass", "surpasses", "higher", "greater", "gain", "gains",
}

DOWN_DIRECTION_CUES: Set[str] = {
    "cut", "cuts", "lower", "lowers", "lowered", "decrease", "decreases", "decreased",
    "fall", "falls", "fell", "drop", "drops", "dropped", "below", "under", "decline",
    "declines", "declined", "fewer", "shrink", "shrinks",
}

BEFORE_JAN1_RE = re.compile(r"\bbefore\s+jan(?:uary)?\.?\s+1(?:st)?,?\s+(20\d{2})\b", flags=re.IGNORECASE)
END_OF_YEAR_RE = re.compile(
    r"(?:\b(?:by\s+(?:the\s+)?end\s+of|before\s+(?:the\s+)?end\s+of|end\s+of|in|during)\s+(20\d{2})\b|"
    r"\bdec(?:ember)?\.?\s+31(?:st)?,?\s+(20\d{2})\b)",
    flags=re.IGNORECASE,
)

MAGNITUDE_MULT: Dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "tn": 1e12,
    "trillion": 1e12,
}


@dataclass(frozen=True)
class MatchEvaluation:
    """Detailed semantic match decision between a target question and an external market."""

    score: float
    is_match: bool
    rejection_reason: Optional[str] = None
    token_jaccard: float = 0.0
    overlap_coef: float = 0.0
    entity_score: float = 0.0
    shared_tokens: Tuple[str, ...] = ()
    shared_entities: Tuple[str, ...] = ()


@dataclass
class MarketConsensusResult:
    """Aggregated liquidity-weighted log-odds consensus across matched external markets."""

    probability: Optional[float]
    adaptive_weight: float
    matched_signals: List[MarketSignal] = field(default_factory=list)
    total_effective_liquidity: float = 0.0
    top_similarity: float = 0.0
    sources_used: List[str] = field(default_factory=list)
    source_status: Dict[str, str] = field(default_factory=dict)
    rejected_count: int = 0


def _strip_possessives(text: str) -> str:
    return re.sub(r"(?:'s|’s)\b", "", text)


def _normalize_aliases(text: str) -> str:
    out = _strip_possessives(text)
    for pattern, repl in DOMAIN_ALIASES:
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out


def _light_singularize(tok: str) -> str:
    """Conservatively fold regular English plural/3rd-person suffixes for cleaner overlap."""
    if len(tok) < 4 or any(ch.isdigit() for ch in tok):
        return tok
    if tok.endswith(("ss", "us", "is", "as", "os", "ics")):
        return tok
    if re.search(r"(?:ch|sh|x|z)es$", tok) and len(tok) >= 5:
        return tok[:-2]
    if tok.endswith("s"):
        return tok[:-1]
    return tok


def tokenize_content(text: str, include_years: bool = False) -> List[str]:
    """Normalize and tokenize question text into high-signal content tokens."""
    norm = _normalize_aliases(text).lower()
    # Keep alphanumeric, hyphens (e.g. gpt-5), dots, percent signs
    cleaned = re.sub(r"[^a-z0-9%\.\-\s]", " ", norm)
    tokens: List[str] = []
    for raw in cleaned.split():
        tok = raw.strip(".-")
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        is_year = bool(re.fullmatch(r"20\d{2}", tok))
        if is_year and not include_years:
            continue
        if not is_year:
            tok = _light_singularize(tok)
        if tok and tok not in STOPWORDS:
            tokens.append(tok)
    return tokens


def extract_named_entities(text: str) -> Set[str]:
    """Extract normalized named entities (proper nouns, tickers, domain institutions)."""
    cleaned = _strip_possessives(text)
    entities: Set[str] = set()

    # Check domain-alias institutional entities first
    low = cleaned.lower()
    if re.search(r"\bfederal\s+reserve\b|\bfed\b|\bfomc\b", low):
        entities.add("fed")
    if re.search(r"\bsupreme\s+court\b|\bscotus\b", low):
        entities.add("scotus")
    if re.search(r"\bbank\s+of\s+japan\b|\bboj\b", low):
        entities.add("boj")
    if re.search(r"\beuropean\s+central\s+bank\b|\becb\b", low):
        entities.add("ecb")
    if re.search(r"\bbitcoin\b|\bbtc\b", low):
        entities.add("bitcoin")
    if re.search(r"\bethereum\b|\beth\b", low):
        entities.add("ethereum")
    if re.search(r"\bs\s*&\s*p\s*500\b|\bsp500\b", low):
        entities.add("sp500")
    if re.search(r"\bcyber\s*cab\b", low):
        entities.add("cybercab")

    # Extract capitalized proper nouns & CamelCase/alphanumeric model identifiers (e.g. OpenAI, GPT-5, SpaceX)
    for match in re.finditer(r"\b[A-Z][A-Za-z0-9\-]{1,}\b", cleaned):
        raw = match.group(0).strip("-")
        low_tok = _light_singularize(raw.lower())
        if len(low_tok) < 2:
            continue
        if low_tok in ENTITY_IGNORE:
            continue
        # Exclude plain calendar years or numeric-only tokens
        if re.fullmatch(r"\d+", low_tok):
            continue
        # Normalize common aliases on single token
        if low_tok == "btc":
            low_tok = "bitcoin"
        elif low_tok == "eth":
            low_tok = "ethereum"
        entities.add(low_tok)

    # Also catch lowercase references to well-known acronyms/tickers in content tokens
    for tok in tokenize_content(cleaned, include_years=False):
        if tok in KNOWN_ACRONYMS:
            entities.add(tok)

    return entities


def extract_years(text: str) -> Set[int]:
    """Extract explicit 4-digit calendar years (2000..2099) from question text."""
    return {int(y) for y in re.findall(r"\b(20\d{2})\b", text)}


def _extract_year_from_timestamp(ts: Optional[Any]) -> Optional[int]:
    """Extract UTC year from an ISO-8601 string or epoch timestamp (s or ms)."""
    if ts is None or ts == "":
        return None
    if isinstance(ts, (int, float)):
        sec = float(ts) / 1000.0 if float(ts) > 1e11 else float(ts)
        try:
            return datetime.fromtimestamp(sec, tz=timezone.utc).year
        except (OverflowError, OSError, ValueError):
            return None
    s = str(ts).strip()
    m = re.match(r"^(20\d{2})", s)
    if m:
        return int(m.group(1))
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.year
    except ValueError:
        return None


def extract_months(text: str) -> Set[int]:
    """Extract explicit calendar months (1..12), avoiding modal verb 'may'."""
    months: Set[int] = set()
    # Non-ambiguous months
    for m in re.finditer(
        r"\b(january|jan|february|feb|march|mar|april|apr|june|jun|july|jul|"
        r"august|aug|september|sept|sep|october|oct|november|nov|december|dec)\.?\b",
        text,
        flags=re.IGNORECASE,
    ):
        months.add(MONTH_MAP[m.group(1).lower()])

    # Ambiguous 'May': require calendar context (preposition + May, or May + day/year, or mid-sentence capitalized May)
    if re.search(
        r"(?:\b(?:in|by|before|after|of|during|through|until)\s+may\b|\bmay\s+(?:\d{1,2}\b|20\d{2}\b))",
        text,
        flags=re.IGNORECASE,
    ):
        months.add(5)
    elif re.search(r"(?<=\s)May\b", text):
        months.add(5)
    return months


def _is_jan1_end_of_year_equivalent(text_a: str, text_b: str) -> bool:
    """Return True if one text says 'before Jan 1, Y' and the other says 'by end of / Dec 31 / in (Y-1)'."""
    for first, second in ((text_a, text_b), (text_b, text_a)):
        m_jan = BEFORE_JAN1_RE.search(first)
        if not m_jan:
            continue
        jan_year = int(m_jan.group(1))
        for m_end in END_OF_YEAR_RE.finditer(second):
            y_str = m_end.group(1) or m_end.group(2)
            if y_str and int(y_str) == jan_year - 1:
                return True
    return False


def extract_quantitative_thresholds(text: str) -> Dict[str, List[float]]:
    """Extract normalized currency and percentage thresholds (excluding years & calendar dates)."""
    thresholds: Dict[str, List[float]] = {"currency": [], "percent": []}

    # Currency targets like $100,000 / $150k / $1.5 trillion
    for m in re.finditer(
        r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k|m|mn|b|bn|t|tn|thousand|million|billion|trillion)?\b",
        text,
        flags=re.IGNORECASE,
    ):
        try:
            val = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        mult = MAGNITUDE_MULT.get((m.group(2) or "").lower(), 1.0)
        thresholds["currency"].append(val * mult)

    # Percentage targets like 5% / 4.25% / 2.5 percent
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent\b)", text, flags=re.IGNORECASE):
        try:
            thresholds["percent"].append(float(m.group(1)))
        except ValueError:
            continue

    return thresholds


def _thresholds_conflict(text_a: str, text_b: str, rel_tol: float = 0.05) -> bool:
    """Return True if both questions state numeric currency/percent targets with no close match."""
    th_a = extract_quantitative_thresholds(text_a)
    th_b = extract_quantitative_thresholds(text_b)
    for kind in ("currency", "percent"):
        vals_a = th_a[kind]
        vals_b = th_b[kind]
        if vals_a and vals_b:
            matched = False
            for va in vals_a:
                for vb in vals_b:
                    denom = max(abs(va), abs(vb), 1e-9)
                    if abs(va - vb) / denom <= rel_tol:
                        matched = True
                        break
                if matched:
                    break
            if not matched:
                return True
    return False


def _has_negation(text: str) -> bool:
    return bool(NEGATION_RE.search(text))


def _direction_polarity(text: str) -> Optional[str]:
    """Classify strictly directional cues ('up' vs 'down'), returning None if neutral or mixed."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    has_up = bool(words & UP_DIRECTION_CUES)
    has_down = bool(words & DOWN_DIRECTION_CUES)
    if has_up and not has_down:
        return "up"
    if has_down and not has_up:
        return "down"
    return None


def evaluate_market_match(
    target_question: str,
    candidate_question: str,
    min_similarity: float = 0.50,
    min_jaccard: float = 0.22,
    target_resolve_time: Optional[Any] = None,
    candidate_end_time: Optional[Any] = None,
) -> MatchEvaluation:
    """Evaluate semantic equivalence between a Metaculus question and an external market.

    Enforces strict precision gates so unrelated, wrong-year, wrong-direction, wrong-entity,
    or wrong-threshold external markets are NEVER falsely matched.
    """
    toks_a = set(tokenize_content(target_question, include_years=False))
    toks_b = set(tokenize_content(candidate_question, include_years=False))
    if not toks_a or not toks_b:
        return MatchEvaluation(score=0.0, is_match=False, rejection_reason="empty_tokens")

    inter = toks_a & toks_b
    union = toks_a | toks_b
    jaccard = len(inter) / max(1, len(union))
    overlap_coef = len(inter) / max(1, min(len(toks_a), len(toks_b)))

    ent_a = extract_named_entities(target_question)
    ent_b = extract_named_entities(candidate_question)
    ent_inter = ent_a & ent_b
    if ent_a and ent_b:
        ent_union = ent_a | ent_b
        entity_score = 0.5 * (len(ent_inter) / len(ent_union)) + 0.5 * (
            len(ent_inter) / min(len(ent_a), len(ent_b))
        )
    elif not ent_a and not ent_b:
        entity_score = jaccard
    else:
        entity_score = 0.25 * jaccard

    raw_score = 0.35 * jaccard + 0.35 * overlap_coef + 0.30 * entity_score

    years_a = extract_years(target_question)
    years_b = extract_years(candidate_question)
    jan1_equiv = _is_jan1_end_of_year_equivalent(target_question, candidate_question)
    if years_a and years_b and (years_a & years_b or jan1_equiv):
        raw_score = min(1.0, raw_score + 0.05)

    # Gate 1: Negation polarity mismatch ("will NOT" vs "will")
    if _has_negation(target_question) != _has_negation(candidate_question):
        return MatchEvaluation(
            score=round(raw_score * 0.20, 4),
            is_match=False,
            rejection_reason="negation_mismatch",
            token_jaccard=round(jaccard, 4),
            overlap_coef=round(overlap_coef, 4),
            entity_score=round(entity_score, 4),
            shared_tokens=tuple(sorted(inter)),
            shared_entities=tuple(sorted(ent_inter)),
        )

    # Gate 2: Directional antonym conflict ("cut rates" vs "hike rates", "above" vs "below")
    dir_a = _direction_polarity(target_question)
    dir_b = _direction_polarity(candidate_question)
    if dir_a and dir_b and dir_a != dir_b:
        return MatchEvaluation(
            score=round(raw_score * 0.20, 4),
            is_match=False,
            rejection_reason="direction_mismatch",
            token_jaccard=round(jaccard, 4),
            overlap_coef=round(overlap_coef, 4),
            entity_score=round(entity_score, 4),
            shared_tokens=tuple(sorted(inter)),
            shared_entities=tuple(sorted(ent_inter)),
        )

    # Gate 3: Year & deadline alignment
    year_mismatch = False
    if years_a and years_b:
        if not (years_a & years_b) and not jan1_equiv:
            year_mismatch = True
    else:
        meta_y_a = _extract_year_from_timestamp(target_resolve_time)
        meta_y_b = _extract_year_from_timestamp(candidate_end_time)
        eff_a = years_a or ({meta_y_a} if meta_y_a is not None else set())
        eff_b = years_b or ({meta_y_b} if meta_y_b is not None else set())
        if eff_a and eff_b and not (eff_a & eff_b) and not jan1_equiv:
            # Allow 1-year boundary tolerance only when comparing text year against metadata close/resolve timestamp
            min_gap = min(abs(ya - yb) for ya in eff_a for yb in eff_b)
            if min_gap > 1:
                year_mismatch = True

    if year_mismatch:
        return MatchEvaluation(
            score=round(raw_score * 0.25, 4),
            is_match=False,
            rejection_reason="year_mismatch",
            token_jaccard=round(jaccard, 4),
            overlap_coef=round(overlap_coef, 4),
            entity_score=round(entity_score, 4),
            shared_tokens=tuple(sorted(inter)),
            shared_entities=tuple(sorted(ent_inter)),
        )

    # Explicit calendar month mismatch (e.g., March 2027 vs September 2027 FOMC)
    months_a = extract_months(target_question)
    months_b = extract_months(candidate_question)
    if months_a and months_b and not (months_a & months_b) and not jan1_equiv:
        return MatchEvaluation(
            score=round(raw_score * 0.35, 4),
            is_match=False,
            rejection_reason="deadline_month_mismatch",
            token_jaccard=round(jaccard, 4),
            overlap_coef=round(overlap_coef, 4),
            entity_score=round(entity_score, 4),
            shared_tokens=tuple(sorted(inter)),
            shared_entities=tuple(sorted(ent_inter)),
        )

    # Gate 4: Quantitative threshold alignment ($100k vs $200k, 3% vs 5%)
    if _thresholds_conflict(target_question, candidate_question):
        return MatchEvaluation(
            score=round(raw_score * 0.30, 4),
            is_match=False,
            rejection_reason="threshold_mismatch",
            token_jaccard=round(jaccard, 4),
            overlap_coef=round(overlap_coef, 4),
            entity_score=round(entity_score, 4),
            shared_tokens=tuple(sorted(inter)),
            shared_entities=tuple(sorted(ent_inter)),
        )

    # Gate 5: Named-entity alignment (if both specify named entities, they must share at least one)
    if ent_a and ent_b and not ent_inter:
        return MatchEvaluation(
            score=round(raw_score * 0.35, 4),
            is_match=False,
            rejection_reason="entity_mismatch",
            token_jaccard=round(jaccard, 4),
            overlap_coef=round(overlap_coef, 4),
            entity_score=0.0,
            shared_tokens=tuple(sorted(inter)),
            shared_entities=(),
        )

    # Gate 6: Minimum non-year content token overlap + Jaccard + combined score threshold
    if len(inter) < 2:
        return MatchEvaluation(
            score=round(min(raw_score, 0.35), 4),
            is_match=False,
            rejection_reason="insufficient_token_overlap",
            token_jaccard=round(jaccard, 4),
            overlap_coef=round(overlap_coef, 4),
            entity_score=round(entity_score, 4),
            shared_tokens=tuple(sorted(inter)),
            shared_entities=tuple(sorted(ent_inter)),
        )

    final_score = round(max(0.0, min(1.0, raw_score)), 4)
    # Allow slightly lower Jaccard when a concise external contract is a high-overlap entity subset of a verbose Metaculus title
    eff_min_jaccard = 0.16 if (overlap_coef >= 0.65 and entity_score >= 0.60) else min_jaccard
    if jaccard < eff_min_jaccard or final_score < min_similarity:
        return MatchEvaluation(
            score=final_score,
            is_match=False,
            rejection_reason="low_similarity",
            token_jaccard=round(jaccard, 4),
            overlap_coef=round(overlap_coef, 4),
            entity_score=round(entity_score, 4),
            shared_tokens=tuple(sorted(inter)),
            shared_entities=tuple(sorted(ent_inter)),
        )

    return MatchEvaluation(
        score=final_score,
        is_match=True,
        rejection_reason=None,
        token_jaccard=round(jaccard, 4),
        overlap_coef=round(overlap_coef, 4),
        entity_score=round(entity_score, 4),
        shared_tokens=tuple(sorted(inter)),
        shared_entities=tuple(sorted(ent_inter)),
    )


def compute_market_similarity(question_a: str, question_b: str) -> float:
    """Compute entity-, year-, and negation-aware similarity score in [0, 1]."""
    return evaluate_market_match(question_a, question_b).score


def compute_effective_liquidity(signal: MarketSignal) -> float:
    """Standardize effective market depth across Polymarket, Kalshi, and Manifold."""
    src = (signal.source or "").lower()
    liq = max(0.0, float(signal.liquidity or 0.0))
    vol = max(0.0, float(signal.volume_usd or 0.0))
    if src == "polymarket":
        return max(liq, 0.25 * vol)
    if src == "kalshi":
        return max(liq, 0.50 * vol)
    # Manifold: prefer totalLiquidity; fall back to scaled volume if synthetic test only sets volume_usd
    return liq if liq > 0.0 else 0.15 * vol


def compute_market_consensus(
    signals: Sequence[MarketSignal],
    min_similarity: float = 0.50,
    max_blend_weight: float = 0.65,
    min_prob: float = 0.01,
    max_prob: float = 0.99,
) -> MarketConsensusResult:
    """Compute liquidity-weighted log-odds consensus and adaptive prior blend weight.

    Rules enforced:
    - Only external independent prediction markets (`polymarket`, `manifold`, `kalshi`) are accepted.
    - Closed/resolved markets and below-threshold matches are strictly excluded.
    - Pooling happens in log-odds space weighted by `similarity^2 * effective_liquidity^0.30 * source_mult`.
    - Adaptive blend weight is bounded strictly in `[0.15, max_blend_weight]` (<= 0.65).
    - Output consensus probability is strictly clipped to `[min_prob, max_prob]` (`[0.01, 0.99]`).
    """
    max_w = min(0.65, max(0.0, float(max_blend_weight)))
    dedup: Dict[Tuple[str, str], MarketSignal] = {}
    rejected = 0

    for sig in signals:
        src = (sig.source or "").strip().lower()
        if src not in ALLOWED_EXTERNAL_SOURCES:
            rejected += 1
            continue
        if sig.is_closed:
            rejected += 1
            continue
        if sig.similarity < min_similarity:
            rejected += 1
            continue
        p = float(sig.probability)
        if math.isnan(p) or math.isinf(p) or not (0.0 <= p <= 1.0):
            rejected += 1
            continue
        eff_liq = compute_effective_liquidity(sig)
        if eff_liq <= 0.0:
            rejected += 1
            continue

        key = (src, str(sig.market_id or sig.question))
        prev = dedup.get(key)
        if prev is None or sig.similarity > prev.similarity:
            dedup[key] = sig

    qualified = sorted(
        dedup.values(),
        key=lambda s: (s.similarity, compute_effective_liquidity(s), s.volume_usd),
        reverse=True,
    )
    if not qualified:
        return MarketConsensusResult(
            probability=None,
            adaptive_weight=0.0,
            matched_signals=[],
            total_effective_liquidity=0.0,
            top_similarity=0.0,
            sources_used=[],
            rejected_count=rejected,
        )

    weighted_logit = 0.0
    total_w = 0.0
    total_eff_liq = 0.0
    sources_seen: List[str] = []

    for sig in qualified:
        src = sig.source.strip().lower()
        if src not in sources_seen:
            sources_seen.append(src)
        eff_liq = compute_effective_liquidity(sig)
        total_eff_liq += eff_liq

        p_safe = clamp_probability(sig.probability, min_p=min_prob, max_p=max_prob)
        source_mult = SOURCE_RELIABILITY_WEIGHTS.get(src, 1.0)
        w = (sig.similarity ** 2) * (max(1.0, eff_liq) ** 0.30) * source_mult
        weighted_logit += w * logit(p_safe)
        total_w += w

    if total_w <= 0.0:
        return MarketConsensusResult(
            probability=None,
            adaptive_weight=0.0,
            matched_signals=[],
            rejected_count=rejected,
        )

    consensus_prob = clamp_probability(
        sigmoid(weighted_logit / total_w),
        min_p=min_prob,
        max_p=max_prob,
    )

    # Adaptive blend weight in [0.15, max_blend_weight] (strictly <= 0.65)
    top_sim = qualified[0].similarity
    sim_strength = min(1.0, max(0.0, (top_sim - 0.30) / 0.65))
    liq_strength = min(1.0, max(0.0, math.log1p(total_eff_liq) / math.log1p(250_000.0)))
    multi_source_bonus = 0.05 if len(sources_seen) >= 2 else 0.0
    raw_weight = max_w * (0.55 * sim_strength + 0.45 * liq_strength) + multi_source_bonus
    adaptive_weight = round(min(max_w, max(0.15, raw_weight)), 4) if max_w > 0 else 0.0

    return MarketConsensusResult(
        probability=round(consensus_prob, 6),
        adaptive_weight=adaptive_weight,
        matched_signals=qualified,
        total_effective_liquidity=round(total_eff_liq, 2),
        top_similarity=round(top_sim, 4),
        sources_used=sources_seen,
        rejected_count=rejected,
    )


def blend_prior_with_market_consensus(
    prior_prob: float,
    consensus: MarketConsensusResult,
    min_prob: float = 0.01,
    max_prob: float = 0.99,
) -> float:
    """Blend calibrated base-rate/evidence prior with external market consensus in log-odds space."""
    p_prior = clamp_probability(prior_prob, min_p=min_prob, max_p=max_prob)
    if consensus.probability is None or consensus.adaptive_weight <= 0.0:
        return p_prior
    w_mkt = min(0.65, max(0.0, float(consensus.adaptive_weight)))
    p_mkt = clamp_probability(consensus.probability, min_p=min_prob, max_p=max_prob)
    blended_logit = (1.0 - w_mkt) * logit(p_prior) + w_mkt * logit(p_mkt)
    return round(clamp_probability(sigmoid(blended_logit), min_p=min_prob, max_p=max_prob), 6)


def _extract_polymarket_yes_prob(market: Dict[str, Any]) -> Optional[float]:
    """Extract Yes probability from a Polymarket Gamma market dict, verifying Yes/No binary outcomes."""
    # Verify binary Yes/No outcomes if provided (rejects non-binary sports/team-vs-team contracts)
    raw_outcomes = market.get("outcomes")
    if isinstance(raw_outcomes, str):
        try:
            raw_outcomes = json.loads(raw_outcomes)
        except json.JSONDecodeError:
            raw_outcomes = None

    yes_index = 0
    if isinstance(raw_outcomes, list) and raw_outcomes:
        norm_outcomes = [str(o).strip().lower() for o in raw_outcomes]
        if len(norm_outcomes) != 2 or set(norm_outcomes) != {"yes", "no"}:
            return None
        yes_index = norm_outcomes.index("yes")

    raw_prices = market.get("outcomePrices")
    if isinstance(raw_prices, str):
        try:
            raw_prices = json.loads(raw_prices)
        except json.JSONDecodeError:
            raw_prices = None
    if not isinstance(raw_prices, list) or len(raw_prices) <= yes_index:
        return None

    try:
        prob = float(raw_prices[yes_index])
    except (TypeError, ValueError):
        return None
    if math.isnan(prob) or math.isinf(prob) or not (0.0 <= prob <= 1.0):
        return None
    return prob


class ExternalMarketConsensusClient:
    """Zero-cost HTTP client querying Polymarket Gamma & Manifold Markets public APIs."""

    def __init__(
        self,
        config: Optional[BotConfig] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.config = config or BotConfig()
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", self.config.user_agent)
        self.timeout_sec: float = min(6.0, max(1.0, float(self.config.market_timeout_sec)))
        self._polymarket_cache: Optional[List[Dict[str, Any]]] = None
        self._polymarket_unavailable: bool = False
        self._polymarket_search_disabled: bool = False

    def _load_polymarket_catalog(self, limit: int = 300) -> List[Dict[str, Any]]:
        """Fetch top active Polymarket binary markets by volume (cached once per run)."""
        if self._polymarket_unavailable:
            return []
        if self._polymarket_cache is not None:
            return self._polymarket_cache
        try:
            resp = self.session.get(
                POLYMARKET_MARKETS_URL,
                params={
                    "active": "true",
                    "closed": "false",
                    "limit": limit,
                    "order": "volumeNum",
                    "ascending": "false",
                },
                timeout=self.timeout_sec,
            )
            if resp.status_code == 200:
                data = resp.json()
                self._polymarket_cache = data if isinstance(data, list) else list(data.get("data", []))
                return self._polymarket_cache
            logger.debug("Polymarket Gamma HTTP %s", resp.status_code)
            if resp.status_code in (403, 429, 500, 502, 503, 504):
                self._polymarket_unavailable = True
            return []
        except requests.Timeout:
            logger.info("Polymarket Gamma timed out (>%.1fs); gracefully degrading.", self.timeout_sec)
            self._polymarket_unavailable = True
            return []
        except Exception as exc:
            logger.info(
                "Polymarket Gamma unavailable (%s); continuing with remaining sources.",
                type(exc).__name__,
            )
            self._polymarket_unavailable = True
            return []

    def _search_polymarket_events(self, term: str) -> List[Dict[str, Any]]:
        """Optional keyword lookup via Polymarket Gamma public-search endpoint (graceful fallback)."""
        if self._polymarket_unavailable or self._polymarket_search_disabled or not term.strip():
            return []
        try:
            resp = self.session.get(
                POLYMARKET_SEARCH_URL,
                params={"q": term},
                timeout=self.timeout_sec,
            )
            if resp.status_code == 404:
                self._polymarket_search_disabled = True
                return []
            if resp.status_code != 200:
                return []
            payload = resp.json()
            markets: List[Dict[str, Any]] = []
            if isinstance(payload, list):
                markets.extend(m for m in payload if isinstance(m, dict))
            elif isinstance(payload, dict):
                if isinstance(payload.get("markets"), list):
                    markets.extend(m for m in payload["markets"] if isinstance(m, dict))
                for ev in payload.get("events") or []:
                    if isinstance(ev, dict) and isinstance(ev.get("markets"), list):
                        ev_slug = ev.get("slug") or ""
                        for m in ev["markets"]:
                            if isinstance(m, dict):
                                item = dict(m)
                                item.setdefault("slug", ev_slug)
                                markets.append(item)
            return markets
        except Exception:
            return []

    def fetch_polymarket_signals(
        self,
        question_text: str,
        query_terms: Optional[Sequence[str]] = None,
        top_k: int = 3,
        target_resolve_time: Optional[Any] = None,
    ) -> Tuple[List[MarketSignal], str]:
        """Query Polymarket Gamma API and return strictly matched high-volume binary signals."""
        catalog = self._load_polymarket_catalog(limit=300)
        if self._polymarket_unavailable:
            return [], "unavailable_network"

        candidates: List[Dict[str, Any]] = list(catalog)
        seen_ids: Set[str] = {str(m.get("id") or m.get("conditionId") or "") for m in candidates}

        def score_markets(raw_markets: Sequence[Dict[str, Any]]) -> List[MarketSignal]:
            out: List[MarketSignal] = []
            for m in raw_markets:
                if bool(m.get("closed", False)):
                    continue
                if m.get("active") is False:
                    continue
                q_text = str(m.get("question") or "").strip()
                if not q_text:
                    continue

                vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
                liq = float(m.get("liquidityNum") or m.get("liquidity") or 0.0)
                if vol < self.config.polymarket_min_volume:
                    continue

                prob = _extract_polymarket_yes_prob(m)
                if prob is None:
                    continue

                ev = evaluate_market_match(
                    question_text,
                    q_text,
                    min_similarity=self.config.market_min_similarity,
                    target_resolve_time=target_resolve_time,
                    candidate_end_time=m.get("endDate") or m.get("endDateIso"),
                )
                if not ev.is_match:
                    continue

                slug = str(m.get("slug") or "")
                out.append(
                    MarketSignal(
                        source="polymarket",
                        market_id=str(m.get("id") or m.get("conditionId") or ""),
                        question=q_text,
                        probability=prob,
                        similarity=ev.score,
                        volume_usd=vol,
                        liquidity=liq,
                        url=f"https://polymarket.com/event/{slug}" if slug else "",
                        is_closed=False,
                        metadata={
                            "token_jaccard": ev.token_jaccard,
                            "entity_score": ev.entity_score,
                            "shared_entities": list(ev.shared_entities),
                            "end_date": str(m.get("endDate") or m.get("endDateIso") or ""),
                        },
                    )
                )
            return out

        scored = score_markets(candidates)

        # If catalog lacked a near-exact match, try public-search with entity-focused & keyword queries
        if (query_terms or question_text) and (not scored or scored[0].similarity < 0.72):
            search_queries: List[str] = []
            if query_terms:
                q_full = " ".join(query_terms[:4]).strip()
                if q_full:
                    search_queries.append(q_full)
                if len(query_terms) >= 2:
                    short_q = " ".join(query_terms[:2]).strip()
                    if short_q and short_q not in search_queries:
                        search_queries.append(short_q)
            ents = sorted(extract_named_entities(question_text))
            if ents:
                ent_q = " ".join(ents[:2]).strip()
                if ent_q and ent_q.lower() not in {s.lower() for s in search_queries}:
                    search_queries.append(ent_q)
            for term in search_queries[:3]:
                extra = []
                for m in self._search_polymarket_events(term):
                    mid = str(m.get("id") or m.get("conditionId") or "")
                    if mid and mid not in seen_ids:
                        seen_ids.add(mid)
                        extra.append(m)
                if extra:
                    scored.extend(score_markets(extra))
                if scored and max(s.similarity for s in scored) >= 0.72:
                    break

        scored.sort(
            key=lambda s: (s.similarity, compute_effective_liquidity(s), s.volume_usd),
            reverse=True,
        )
        return scored[:top_k], "ok"

    def fetch_polymarket_mc_consensus(
        self,
        question_text: str,
        options: Sequence[str],
        query_terms: Sequence[str],
        target_resolve_time: Optional[Any] = None,
    ) -> Tuple[Optional[Dict[str, float]], str]:
        """Match a multi-market Polymarket Gamma event onto Metaculus multiple-choice options."""
        if not options or len(options) < 2:
            return None, "no_options"
        if self._polymarket_unavailable or self._polymarket_search_disabled:
            return None, "unavailable_network"
        term = " ".join(query_terms[:3]).strip()
        if not term:
            return None, "empty_query"
        try:
            resp = self.session.get(
                POLYMARKET_SEARCH_URL,
                params={"q": term},
                timeout=self.timeout_sec,
            )
            if resp.status_code == 404:
                self._polymarket_search_disabled = True
                return None, "search_disabled"
            if resp.status_code != 200:
                return None, f"http_{resp.status_code}"
            payload = resp.json()
        except Exception as exc:
            return None, f"err:{type(exc).__name__}"

        events = payload.get("events") if isinstance(payload, dict) else []
        if not isinstance(events, list) or not events:
            return None, "no_match"

        best: Optional[Tuple[float, float, Dict[str, Any]]] = None
        for ev in events:
            if not isinstance(ev, dict) or bool(ev.get("closed", False)):
                continue
            ev_markets = ev.get("markets") or []
            if len(ev_markets) < 2:
                continue
            ev_title = str(ev.get("title") or "").strip()
            if not ev_title:
                continue
            match = evaluate_market_match(
                question_text,
                ev_title,
                min_similarity=self.config.market_min_similarity,
                target_resolve_time=target_resolve_time,
                candidate_end_time=ev.get("endDate"),
            )
            if not match.is_match:
                continue
            total_vol = sum(float(m.get("volumeNum") or m.get("volume") or 0.0) for m in ev_markets if isinstance(m, dict))
            if total_vol < self.config.polymarket_min_volume:
                continue
            cand = (match.score, total_vol, ev)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand

        if best is None:
            return None, "no_match"

        score, total_vol, ev = best
        ext_map: Dict[str, float] = {}
        for m in ev.get("markets") or []:
            if not isinstance(m, dict) or bool(m.get("closed", False)):
                continue
            prob = _extract_polymarket_yes_prob(m)
            if prob is None:
                continue
            label = str(m.get("groupItemTitle") or m.get("question") or "").strip()
            if label:
                ext_map[label] = prob

        mapped = map_external_options_to_metaculus(ext_map, options)
        if not mapped:
            return None, "options_unaligned"
        slug = str(ev.get("slug") or ev.get("id") or "")
        return mapped, f"polymarket_mc(event={slug},sim={score:.2f},vol={total_vol:.0f})"

    def fetch_manifold_signals(
        self,
        question_text: str,
        query_terms: Sequence[str],
        top_k: int = 4,
        exclude_market_id: Optional[str] = None,
        open_only: bool = True,
        target_resolve_time: Optional[Any] = None,
    ) -> Tuple[List[MarketSignal], str]:
        """Query Manifold Markets public API (relevance-first + concise entity fallback) for liquid binary signals."""
        term_primary = " ".join(query_terms[:4]).strip()
        if not term_primary:
            return [], "empty_query"

        search_terms: List[str] = [term_primary]
        if len(query_terms) >= 3:
            term_short = " ".join(query_terms[:2]).strip()
            if term_short and term_short.lower() != term_primary.lower():
                search_terms.append(term_short)

        scored: List[MarketSignal] = []
        seen_ids: Set[str] = set()
        last_status = "ok"

        for idx, term in enumerate(search_terms):
            if idx > 0 and scored:
                break
            params: Dict[str, Any] = {
                "term": term,
                "sort": "score",
                "limit": 15,
                "contractType": "BINARY",
            }
            if open_only:
                params["filter"] = "open"

            try:
                resp = self.session.get(
                    MANIFOLD_SEARCH_URL,
                    params=params,
                    timeout=self.timeout_sec,
                )
                if resp.status_code != 200:
                    last_status = f"http_{resp.status_code}"
                    if idx == 0:
                        return [], last_status
                    break
                markets = resp.json()
                if not isinstance(markets, list):
                    last_status = "invalid_payload"
                    if idx == 0:
                        return [], last_status
                    break
            except requests.Timeout:
                logger.info("Manifold API timed out (>%.1fs); returning empty matches.", self.timeout_sec)
                return [], "timeout"
            except Exception as exc:
                return [], f"err:{type(exc).__name__}"

            for m in markets:
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("id") or "")
                if not mid or mid in seen_ids:
                    continue
                if exclude_market_id and mid == exclude_market_id:
                    continue
                if open_only and bool(m.get("isResolved", False)):
                    continue
                outcome_type = str(m.get("outcomeType") or "BINARY").upper()
                if outcome_type != "BINARY":
                    continue

                liquidity = float(m.get("totalLiquidity") or 0.0)
                if liquidity < self.config.manifold_min_liquidity:
                    continue

                q_text = str(m.get("question") or "").strip()
                prob = m.get("probability")
                if not q_text or prob is None:
                    continue
                try:
                    p_val = float(prob)
                except (TypeError, ValueError):
                    continue
                if math.isnan(p_val) or math.isinf(p_val) or not (0.0 <= p_val <= 1.0):
                    continue

                ev = evaluate_market_match(
                    question_text,
                    q_text,
                    min_similarity=self.config.market_min_similarity,
                    target_resolve_time=target_resolve_time,
                    candidate_end_time=m.get("closeTime"),
                )
                if not ev.is_match:
                    continue

                seen_ids.add(mid)
                scored.append(
                    MarketSignal(
                        source="manifold",
                        market_id=mid,
                        question=q_text,
                        probability=p_val,
                        similarity=ev.score,
                        volume_usd=float(m.get("volume") or 0.0),
                        liquidity=liquidity,
                        url=str(m.get("url") or ""),
                        is_closed=bool(m.get("isResolved", False)),
                        metadata={
                            "token_jaccard": ev.token_jaccard,
                            "entity_score": ev.entity_score,
                            "shared_entities": list(ev.shared_entities),
                        },
                    )
                )

        scored.sort(
            key=lambda s: (s.similarity, s.liquidity, s.volume_usd),
            reverse=True,
        )
        return scored[:top_k], last_status

    def gather_consensus(
        self,
        question_text: str,
        query_terms: Sequence[str],
        exclude_manifold_id: Optional[str] = None,
        target_resolve_time: Optional[Any] = None,
        extra_signals: Optional[Sequence[MarketSignal]] = None,
    ) -> MarketConsensusResult:
        """Query Polymarket & Manifold, merge optional extra signals, and compute consensus."""
        poly_sigs, poly_st = self.fetch_polymarket_signals(
            question_text=question_text,
            query_terms=query_terms,
            target_resolve_time=target_resolve_time,
        )
        mani_sigs, mani_st = self.fetch_manifold_signals(
            question_text=question_text,
            query_terms=query_terms,
            exclude_market_id=exclude_manifold_id,
            target_resolve_time=target_resolve_time,
        )

        combined: List[MarketSignal] = list(poly_sigs) + list(mani_sigs)
        if extra_signals:
            combined.extend(extra_signals)

        res = compute_market_consensus(
            combined,
            min_similarity=self.config.market_min_similarity,
            max_blend_weight=self.config.market_max_blend_weight,
            min_prob=self.config.min_binary_prob,
            max_prob=self.config.max_binary_prob,
        )
        res.source_status = {"polymarket": poly_st, "manifold": mani_st}
        return res

    def fetch_manifold_mc_consensus(
        self,
        question_text: str,
        options: Sequence[str],
        query_terms: Sequence[str],
        target_resolve_time: Optional[Any] = None,
    ) -> Tuple[Optional[Dict[str, float]], str]:
        """Match an open Manifold MULTIPLE_CHOICE market and map its answer probabilities to options."""
        if not options or len(options) < 2:
            return None, "no_options"
        term = " ".join(query_terms[:4]).strip()
        if not term:
            return None, "empty_query"
        try:
            resp = self.session.get(
                MANIFOLD_SEARCH_URL,
                params={
                    "term": term,
                    "filter": "open",
                    "sort": "liquidity",
                    "limit": 6,
                    "contractType": "MULTIPLE_CHOICE",
                },
                timeout=self.timeout_sec,
            )
            if resp.status_code != 200:
                return None, f"http_{resp.status_code}"
            markets = resp.json()
            if not isinstance(markets, list):
                return None, "invalid_payload"
        except Exception as exc:
            return None, f"err:{type(exc).__name__}"

        best_market: Optional[Tuple[float, float, Dict[str, Any]]] = None
        for m in markets:
            if not isinstance(m, dict) or bool(m.get("isResolved", False)):
                continue
            liq = float(m.get("totalLiquidity") or 0.0)
            if liq < self.config.manifold_min_liquidity:
                continue
            q_text = str(m.get("question") or "").strip()
            ev = evaluate_market_match(
                question_text,
                q_text,
                min_similarity=self.config.market_min_similarity,
                target_resolve_time=target_resolve_time,
                candidate_end_time=m.get("closeTime"),
            )
            if not ev.is_match:
                continue
            cand = (ev.score, liq, m)
            if best_market is None or (cand[0], cand[1]) > (best_market[0], best_market[1]):
                best_market = cand

        if best_market is None:
            return None, "no_match"

        score, liq, market_meta = best_market
        mid = str(market_meta.get("id") or "")
        if not mid:
            return None, "missing_id"

        try:
            detail_resp = self.session.get(
                MANIFOLD_MARKET_DETAIL_URL.format(market_id=mid),
                timeout=self.timeout_sec,
            )
            if detail_resp.status_code != 200:
                return None, f"detail_http_{detail_resp.status_code}"
            detail = detail_resp.json()
        except Exception as exc:
            return None, f"detail_err:{type(exc).__name__}"

        answers = detail.get("answers") or []
        ext_map: Dict[str, float] = {}
        for ans in answers:
            if not isinstance(ans, dict):
                continue
            label = str(ans.get("text") or "").strip()
            prob = ans.get("probability")
            if not label or prob is None:
                continue
            try:
                p_f = float(prob)
            except (TypeError, ValueError):
                continue
            if 0.0 <= p_f <= 1.0 and math.isfinite(p_f):
                ext_map[label] = p_f

        mapped = map_external_options_to_metaculus(ext_map, options)
        if not mapped:
            return None, "options_unaligned"
        return mapped, f"manifold_mc(id={mid},sim={score:.2f},liq={liq:.0f})"


def _normalize_option_tokens(label: str) -> Set[str]:
    cleaned = re.sub(r"[^a-z0-9\+\-\.\s]", " ", label.lower())
    return {t.strip(".-") for t in cleaned.split() if len(t.strip(".-")) >= 1}


def map_external_options_to_metaculus(
    external_probs: Dict[str, float],
    metaculus_options: Sequence[str],
) -> Optional[Dict[str, float]]:
    """Strictly align external multi-outcome probabilities onto Metaculus multiple-choice options."""
    if not external_probs or len(metaculus_options) < 2:
        return None

    ext_items = [(k.strip(), float(v), _normalize_option_tokens(k)) for k, v in external_probs.items() if k.strip()]
    matched: Dict[str, float] = {}
    used_ext: Set[str] = set()
    other_opt: Optional[str] = None

    for opt in metaculus_options:
        opt_low = opt.strip().lower()
        if opt_low in ("other", "someone else", "none of the above", "none"):
            other_opt = opt
            continue

        opt_toks = _normalize_option_tokens(opt)
        best_key: Optional[str] = None
        best_prob: float = 0.0
        best_score: float = 0.0

        for ek, ev, etoks in ext_items:
            if ek in used_ext:
                continue
            ek_low = ek.lower()
            if opt_low == ek_low:
                score = 1.0
            elif opt_low in ek_low or ek_low in opt_low:
                if len(min(opt_low, ek_low, key=len)) >= 4:
                    score = 0.85
                else:
                    score = 0.0
            elif opt_toks and etoks:
                inter = opt_toks & etoks
                if not inter:
                    score = 0.0
                else:
                    jac = len(inter) / len(opt_toks | etoks)
                    ov = len(inter) / min(len(opt_toks), len(etoks))
                    score = 0.55 * jac + 0.45 * ov
            else:
                score = 0.0

            if score > best_score:
                best_score = score
                best_key = ek
                best_prob = ev

        if best_key is not None and best_score >= 0.55:
            matched[opt] = max(0.005, min(0.995, best_prob))
            used_ext.add(best_key)

    min_required = max(2, math.ceil(len(metaculus_options) * 0.5))
    if len(matched) < min_required:
        return None
    matched_sum = sum(matched.values())
    if matched_sum < 0.25:
        return None

    # Fill any unmatched "Other" bucket with residual probability mass
    if other_opt is not None and other_opt not in matched:
        matched[other_opt] = max(0.01, min(0.80, 1.0 - matched_sum))

    # Fill any remaining unmatched options with a conservative residual floor
    unmatched = [o for o in metaculus_options if o not in matched]
    if unmatched:
        rem = max(0.02 * len(unmatched), 1.0 - sum(matched.values()))
        each = max(0.005, rem / len(unmatched))
        for o in unmatched:
            matched[o] = each

    return matched
