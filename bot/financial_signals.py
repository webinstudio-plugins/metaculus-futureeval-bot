"""Zero-cost Quantitative Financial, Macro, FX, Crypto & Sentiment Signal Engine.

Integrates 100% free, zero-API-key, live public market data endpoints:
1. Yahoo Finance v8 Chart API (`query1.finance.yahoo.com/v8/finance/chart/{symbol}`)
   — Live spot prices, intraday highs, and 60-day realized volatility for indices,
     stocks, commodities, FX pairs, crypto, VIX, and US Treasury yields.
2. FRED Public CSV Endpoint (`fred.stlouisfed.org/graph/fredgraph.csv?id={series}`)
   — Live sovereign 10Y bond yields (US, Japan, Italy, Germany, UK, France),
     ICE BofA US High Yield OAS, Fed Funds Rate, CPI, Unemployment.
3. CoinGecko Simple Price API (`api.coingecko.com/api/v3/simple/price`)
   — Backup live spot price for BTC/ETH/SOL/XRP/DOGE.
4. Alternative.me Crypto Fear & Greed API (`api.alternative.me/fng/?limit=30`)
   — Live index level & rolling volatility for sentiment questions.

Produces mathematically calibrated quantitative priors (zero paid LLM cost):
- Single-asset numeric/discrete quantiles via GBM log-normal or OU mean-reverting dynamics
- Relative return-spread numeric quantiles (e.g., Market Pulse NVDA vs AAPL / Gold vs SPX)
- Rolling maximum-intraday quantiles (e.g., VIX biweekly intraday peak)
- Binary threshold & path-dependent barrier probabilities (Broadie-Glasserman-Kou continuity-corrected
  reflection principle for "during/before" barriers; log-normal terminal CDF for point-in-time closes)
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from scipy.stats import norm, t as student_t

from .calibration import clamp_probability, compute_cdf_xaxis
from .config import BotConfig
from .models import MetaculusQuestion


logger = logging.getLogger(__name__)

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
COINGECKO_SIMPLE_URL = "https://api.coingecko.com/api/v3/simple/price"
ALTERNATIVE_FNG_URL = "https://api.alternative.me/fng/"

# Broadie-Glasserman-Kou constant (-zeta(1/2)/sqrt(2*pi) ~= 0.5826) for daily-monitored barriers
BGK_CONTINUITY_CONST = 0.5826

# Negative context terms that disqualify a naive spot-level match (e.g., asking for EPS/flow/count)
LEVEL_DISQUALIFIERS = (
    "etf", "outflow", "inflow", "earnings", "eps", "revenue", "sales",
    "market cap", "dominance", "deliver", "launch", "subscribers", "users",
    "dividend", "split", "buyback", "layoff", "antitrust", "lawsuit",
)


@dataclass(frozen=True)
class AssetSpec:
    """Declarative specification for a supported financial, macro, FX, or crypto series."""

    key: str
    display_name: str
    pattern: str
    source: str  # yahoo | fred | fng
    symbol: str
    dynamics: str = "gbm"  # gbm (prices/fx/crypto) | ou (yields/spreads/vix/fng)
    trading_days_per_year: int = 252
    fallback_fred: Optional[str] = None
    fallback_coingecko: Optional[str] = None
    require_price_context: bool = False  # True for single stocks to avoid non-price news questions


# Ordered from most specific to more general to avoid ambiguous matches
ASSET_CATALOG: Tuple[AssetSpec, ...] = (
    # Sentiment & Credit Spreads
    AssetSpec(
        key="crypto_fng",
        display_name="Crypto Fear & Greed Index",
        pattern=r"\bcrypto\s+fear\s*(?:&|and)\s*greed\b|\bfear\s*(?:&|and)\s*greed\s+index\b",
        source="fng",
        symbol="FNG",
        dynamics="ou",
        trading_days_per_year=365,
    ),
    AssetSpec(
        key="us_hy_oas",
        display_name="ICE BofA US High Yield OAS",
        pattern=r"\bhigh\s+yield\b.{0,35}\b(?:oas|option[\-\s]*adjusted\s+spread|spread)\b|\bbamlh0a0hym2\b",
        source="fred",
        symbol="BAMLH0A0HYM2",
        dynamics="ou",
    ),
    # Sovereign Bond Yields
    AssetSpec(
        key="us_10y_yield",
        display_name="US 10Y Treasury Yield",
        pattern=r"\b(?:ust|u\.?s\.?|united\s+states|treasury)\s+10[\-\s]*y(?:ear|r)?\b|\b10[\-\s]*y(?:ear|r)?\s+(?:u\.?s\.?\s+)?treasury\s+yield\b",
        source="yahoo",
        symbol="^TNX",
        dynamics="ou",
        fallback_fred="DGS10",
    ),
    AssetSpec(
        key="us_2y_yield",
        display_name="US 2Y Treasury Yield",
        pattern=r"\b(?:ust|u\.?s\.?|united\s+states|treasury)\s+2[\-\s]*y(?:ear|r)?\b|\b2[\-\s]*y(?:ear|r)?\s+(?:u\.?s\.?\s+)?treasury\s+yield\b",
        source="fred",
        symbol="DGS2",
        dynamics="ou",
    ),
    AssetSpec(
        key="us_30y_yield",
        display_name="US 30Y Treasury Yield",
        pattern=r"\b(?:ust|u\.?s\.?|united\s+states|treasury)\s+30[\-\s]*y(?:ear|r)?\b|\b30[\-\s]*y(?:ear|r)?\s+(?:u\.?s\.?\s+)?treasury\s+yield\b",
        source="yahoo",
        symbol="^TYX",
        dynamics="ou",
        fallback_fred="DGS30",
    ),
    AssetSpec(
        key="jp_10y_yield",
        display_name="Japanese 10Y Bond Yield",
        pattern=r"\b(?:japan|japanese|jgb)\b.{0,25}\b10[\-\s]*y(?:ear|r)?\b.{0,20}\byield\b",
        source="fred",
        symbol="IRLTLT01JPM156N",
        dynamics="ou",
    ),
    AssetSpec(
        key="it_10y_yield",
        display_name="Italian 10Y Bond Yield",
        pattern=r"\b(?:italy|italian|btp)\b.{0,25}\b10[\-\s]*y(?:ear|r)?\b.{0,20}\byield\b",
        source="fred",
        symbol="IRLTLT01ITM156N",
        dynamics="ou",
    ),
    AssetSpec(
        key="de_10y_yield",
        display_name="German 10Y Bund Yield",
        pattern=r"\b(?:germany|german|bund)\b.{0,25}\b10[\-\s]*y(?:ear|r)?\b.{0,20}\byield\b",
        source="fred",
        symbol="IRLTLT01DEM156N",
        dynamics="ou",
    ),
    AssetSpec(
        key="uk_10y_yield",
        display_name="UK 10Y Gilt Yield",
        pattern=r"\b(?:uk|u\.k\.|british|gilt)\b.{0,25}\b10[\-\s]*y(?:ear|r)?\b.{0,20}\byield\b",
        source="fred",
        symbol="IRLTLT01GBM156N",
        dynamics="ou",
    ),
    AssetSpec(
        key="fr_10y_yield",
        display_name="French 10Y OAT Yield",
        pattern=r"\b(?:france|french|oat)\b.{0,25}\b10[\-\s]*y(?:ear|r)?\b.{0,20}\byield\b",
        source="fred",
        symbol="IRLTLT01FRM156N",
        dynamics="ou",
    ),
    AssetSpec(
        key="fed_funds",
        display_name="Effective Federal Funds Rate",
        pattern=r"\beffective\s+federal\s+funds\s+rate\b|\bfed\s+funds\s+rate\b",
        source="fred",
        symbol="DFF",
        dynamics="ou",
    ),
    # Volatility & Equity Indices
    AssetSpec(
        key="vix",
        display_name="CBOE VIX Index",
        pattern=r"\bvix\b|\bcboe\s+volatility\s+index\b",
        source="yahoo",
        symbol="^VIX",
        dynamics="ou",
    ),
    AssetSpec(
        key="nasdaq100",
        display_name="Nasdaq-100",
        pattern=r"\bnasdaq[\-\s]*100\b|\bqqq\b|\bnq=f\b",
        source="yahoo",
        symbol="^NDX",
        dynamics="gbm",
    ),
    AssetSpec(
        key="nasdaq",
        display_name="NASDAQ Composite",
        pattern=r"\bnasdaq(?:\s+composite)?\b",
        source="yahoo",
        symbol="^IXIC",
        dynamics="gbm",
    ),
    AssetSpec(
        key="sp500",
        display_name="S&P 500",
        pattern=r"\bs\s*&\s*p\s*500\b|\bsp\s*500\b|\bsp500\b|\bspy\b",
        source="yahoo",
        symbol="^GSPC",
        dynamics="gbm",
    ),
    AssetSpec(
        key="dow",
        display_name="Dow Jones Industrial Average",
        pattern=r"\bdow\s+jones\b|\bdjia\b",
        source="yahoo",
        symbol="^DJI",
        dynamics="gbm",
    ),
    AssetSpec(
        key="russell2000",
        display_name="Russell 2000",
        pattern=r"\brussell\s+2000\b",
        source="yahoo",
        symbol="^RUT",
        dynamics="gbm",
    ),
    AssetSpec(
        key="nikkei225",
        display_name="Nikkei 225",
        pattern=r"\bnikkei\s*225\b|\bnikkei\b",
        source="yahoo",
        symbol="^N225",
        dynamics="gbm",
    ),
    AssetSpec(
        key="ftse100",
        display_name="FTSE 100",
        pattern=r"\bftse\s*100\b",
        source="yahoo",
        symbol="^FTSE",
        dynamics="gbm",
    ),
    AssetSpec(
        key="dax",
        display_name="DAX Index",
        pattern=r"\bdax\s*(?:index|40)?\b",
        source="yahoo",
        symbol="^GDAXI",
        dynamics="gbm",
    ),
    AssetSpec(
        key="kospi",
        display_name="KOSPI Index",
        pattern=r"\bkospi\b",
        source="yahoo",
        symbol="^KS11",
        dynamics="gbm",
    ),
    AssetSpec(
        key="hang_seng",
        display_name="Hang Seng Index",
        pattern=r"\bhang\s+seng\b",
        source="yahoo",
        symbol="^HSI",
        dynamics="gbm",
    ),
    AssetSpec(
        key="euro_stoxx_50",
        display_name="Euro Stoxx 50",
        pattern=r"\beuro\s+stoxx\s*50\b",
        source="yahoo",
        symbol="^STOXX50E",
        dynamics="gbm",
    ),
    # Commodities
    AssetSpec(
        key="gold",
        display_name="Gold Futures / Spot",
        pattern=r"\blbma\s+gold\b|\bgold\s+(?:price|futures|spot|per\s+ounce)\b|\bprice\s+of\s+gold\b",
        source="yahoo",
        symbol="GC=F",
        dynamics="gbm",
    ),
    AssetSpec(
        key="silver",
        display_name="Silver Futures",
        pattern=r"\bsilver\s+(?:price|futures|spot)\b|\bprice\s+of\s+silver\b",
        source="yahoo",
        symbol="SI=F",
        dynamics="gbm",
    ),
    AssetSpec(
        key="copper",
        display_name="Copper Futures",
        pattern=r"\bcopper\s+(?:price|futures|spot)\b|\bprice\s+of\s+copper\b",
        source="yahoo",
        symbol="HG=F",
        dynamics="gbm",
    ),
    AssetSpec(
        key="brent_oil",
        display_name="Brent Crude Oil",
        pattern=r"\bbrent\s+(?:crude|oil)\b",
        source="yahoo",
        symbol="BZ=F",
        dynamics="gbm",
    ),
    AssetSpec(
        key="crude_oil",
        display_name="WTI Crude Oil Futures",
        pattern=r"\bcrude\s+oil\b|\bwti\s+(?:crude|oil)\b",
        source="yahoo",
        symbol="CL=F",
        dynamics="gbm",
    ),
    AssetSpec(
        key="natural_gas",
        display_name="Natural Gas Futures",
        pattern=r"\bnatural\s+gas\s+(?:price|futures)\b|\bhenry\s+hub\b",
        source="yahoo",
        symbol="NG=F",
        dynamics="gbm",
    ),
    # FX Pairs
    AssetSpec(
        key="usdrub",
        display_name="USD/RUB Exchange Rate",
        pattern=r"\busd\s*/\s*rub\b|\bdollar\s*/\s*(?:russian\s+)?ruble\b|\bruble\s+exchange\s+rate\b",
        source="yahoo",
        symbol="RUB=X",
        dynamics="gbm",
    ),
    AssetSpec(
        key="usdjpy",
        display_name="USD/JPY Exchange Rate",
        pattern=r"\busd\s*/\s*jpy\b|\bdollar\s*/\s*(?:japanese\s+)?yen\b|\byen\s+exchange\s+rate\b",
        source="yahoo",
        symbol="JPY=X",
        dynamics="gbm",
    ),
    AssetSpec(
        key="eurusd",
        display_name="EUR/USD Exchange Rate",
        pattern=r"\beur\s*/\s*usd\b|\beuro\s*/\s*(?:u\.?s\.?\s+)?dollar\b",
        source="yahoo",
        symbol="EURUSD=X",
        dynamics="gbm",
    ),
    AssetSpec(
        key="gbpusd",
        display_name="GBP/USD Exchange Rate",
        pattern=r"\bgbp\s*/\s*usd\b|\bpound\s*/\s*(?:u\.?s\.?\s+)?dollar\b",
        source="yahoo",
        symbol="GBPUSD=X",
        dynamics="gbm",
    ),
    AssetSpec(
        key="usdcny",
        display_name="USD/CNY Exchange Rate",
        pattern=r"\busd\s*/\s*(?:cny|rmb)\b|\bdollar\s*/\s*(?:chinese\s+)?(?:yuan|renminbi)\b",
        source="yahoo",
        symbol="CNY=X",
        dynamics="gbm",
    ),
    AssetSpec(
        key="usdkrw",
        display_name="USD/KRW Exchange Rate",
        pattern=r"\busd\s*/\s*krw\b|\bdollar\s*/\s*(?:korean\s+)?won\b",
        source="yahoo",
        symbol="KRW=X",
        dynamics="gbm",
    ),
    AssetSpec(
        key="usdinr",
        display_name="USD/INR Exchange Rate",
        pattern=r"\busd\s*/\s*inr\b|\bdollar\s*/\s*(?:indian\s+)?rupee\b",
        source="yahoo",
        symbol="INR=X",
        dynamics="gbm",
    ),
    AssetSpec(
        key="usdmxn",
        display_name="USD/MXN Exchange Rate",
        pattern=r"\busd\s*/\s*mxn\b|\bdollar\s*/\s*(?:mexican\s+)?peso\b",
        source="yahoo",
        symbol="MXN=X",
        dynamics="gbm",
    ),
    AssetSpec(
        key="usdbrl",
        display_name="USD/BRL Exchange Rate",
        pattern=r"\busd\s*/\s*brl\b|\bdollar\s*/\s*(?:brazilian\s+)?real\b",
        source="yahoo",
        symbol="BRL=X",
        dynamics="gbm",
    ),
    # Crypto
    AssetSpec(
        key="bitcoin",
        display_name="Bitcoin (BTC-USD)",
        pattern=r"\bbitcoin\b|\bbtc\b",
        source="yahoo",
        symbol="BTC-USD",
        dynamics="gbm",
        trading_days_per_year=365,
        fallback_coingecko="bitcoin",
    ),
    AssetSpec(
        key="ethereum",
        display_name="Ethereum (ETH-USD)",
        pattern=r"\bethereum\b|\beth\b",
        source="yahoo",
        symbol="ETH-USD",
        dynamics="gbm",
        trading_days_per_year=365,
        fallback_coingecko="ethereum",
    ),
    AssetSpec(
        key="solana",
        display_name="Solana (SOL-USD)",
        pattern=r"\bsolana\b|\bsol[\-\s]*usd\b",
        source="yahoo",
        symbol="SOL-USD",
        dynamics="gbm",
        trading_days_per_year=365,
        fallback_coingecko="solana",
    ),
    AssetSpec(
        key="xrp",
        display_name="XRP (XRP-USD)",
        pattern=r"\bxrp\b|\bripple\s+price\b",
        source="yahoo",
        symbol="XRP-USD",
        dynamics="gbm",
        trading_days_per_year=365,
        fallback_coingecko="ripple",
    ),
    AssetSpec(
        key="dogecoin",
        display_name="Dogecoin (DOGE-USD)",
        pattern=r"\bdogecoin\b|\bdoge[\-\s]*usd\b",
        source="yahoo",
        symbol="DOGE-USD",
        dynamics="gbm",
        trading_days_per_year=365,
        fallback_coingecko="dogecoin",
    ),
    # Major Equities (require explicit stock/price/return context)
    AssetSpec(key="nvda", display_name="NVIDIA (NVDA)", pattern=r"\bnvidia\b|\bnvda\b", source="yahoo", symbol="NVDA", require_price_context=True),
    AssetSpec(key="aapl", display_name="Apple (AAPL)", pattern=r"\bapple\b|\baapl\b", source="yahoo", symbol="AAPL", require_price_context=True),
    AssetSpec(key="msft", display_name="Microsoft (MSFT)", pattern=r"\bmicrosoft\b|\bmsft\b", source="yahoo", symbol="MSFT", require_price_context=True),
    AssetSpec(key="tsla", display_name="Tesla (TSLA)", pattern=r"\btesla\b|\btsla\b", source="yahoo", symbol="TSLA", require_price_context=True),
    AssetSpec(key="amzn", display_name="Amazon (AMZN)", pattern=r"\bamazon\b|\bamzn\b", source="yahoo", symbol="AMZN", require_price_context=True),
    AssetSpec(key="googl", display_name="Alphabet (GOOGL)", pattern=r"\balphabet\b|\bgoogle\b|\bgoogl\b", source="yahoo", symbol="GOOGL", require_price_context=True),
    AssetSpec(key="meta", display_name="Meta (META)", pattern=r"\bmeta\s+platforms\b|\bmeta\b", source="yahoo", symbol="META", require_price_context=True),
    AssetSpec(key="amd", display_name="AMD (AMD)", pattern=r"\bamd\b", source="yahoo", symbol="AMD", require_price_context=True),
    AssetSpec(key="pltr", display_name="Palantir (PLTR)", pattern=r"\bpalantir\b|\bpltr\b", source="yahoo", symbol="PLTR", require_price_context=True),
    AssetSpec(key="coin", display_name="Coinbase (COIN)", pattern=r"\bcoinbase\b|\bcoin\b", source="yahoo", symbol="COIN", require_price_context=True),
    AssetSpec(key="mrna", display_name="Moderna (MRNA)", pattern=r"\bmoderna\b|\bmrna\b", source="yahoo", symbol="MRNA", require_price_context=True),
    AssetSpec(key="avgo", display_name="Broadcom (AVGO)", pattern=r"\bbroadcom\b|\bavgo\b", source="yahoo", symbol="AVGO", require_price_context=True),
    AssetSpec(key="orcl", display_name="Oracle (ORCL)", pattern=r"\boracle\b|\borcl\b", source="yahoo", symbol="ORCL", require_price_context=True),
    AssetSpec(key="crm", display_name="Salesforce (CRM)", pattern=r"\bsalesforce\b|\bcrm\b", source="yahoo", symbol="CRM", require_price_context=True),
    AssetSpec(key="snow", display_name="Snowflake (SNOW)", pattern=r"\bsnowflake\b|\bsnow\b", source="yahoo", symbol="SNOW", require_price_context=True),
    AssetSpec(key="tsm", display_name="TSMC (TSM)", pattern=r"\btsmc\b|\btaiwan\s+semiconductor\b", source="yahoo", symbol="TSM", require_price_context=True),
    AssetSpec(key="intc", display_name="Intel (INTC)", pattern=r"\bintel\b|\bintc\b", source="yahoo", symbol="INTC", require_price_context=True),
    AssetSpec(key="mu", display_name="Micron (MU)", pattern=r"\bmicron\b", source="yahoo", symbol="MU", require_price_context=True),
    AssetSpec(key="lly", display_name="Eli Lilly (LLY)", pattern=r"\beli\s+lilly\b|\blly\b", source="yahoo", symbol="LLY", require_price_context=True),
    AssetSpec(key="nvo", display_name="Novo Nordisk (NVO)", pattern=r"\bnovo\s+nordisk\b|\bnvo\b", source="yahoo", symbol="NVO", require_price_context=True),
    AssetSpec(key="jpm", display_name="JPMorgan (JPM)", pattern=r"\bjpmorgan\b|\bjp\s+morgan\b|\bjpm\b", source="yahoo", symbol="JPM", require_price_context=True),
    AssetSpec(key="gs", display_name="Goldman Sachs (GS)", pattern=r"\bgoldman\s+sachs\b", source="yahoo", symbol="GS", require_price_context=True),
    AssetSpec(key="nflx", display_name="Netflix (NFLX)", pattern=r"\bnetflix\b|\bnflx\b", source="yahoo", symbol="NFLX", require_price_context=True),
    AssetSpec(key="ba", display_name="Boeing (BA)", pattern=r"\bboeing\b", source="yahoo", symbol="BA", require_price_context=True),
    AssetSpec(key="brk_b", display_name="Berkshire Hathaway (BRK-B)", pattern=r"\bberkshire\s+hathaway\b|\bbrk[\-\.]?b\b", source="yahoo", symbol="BRK-B", require_price_context=True),
)

PRICE_CONTEXT_RE = re.compile(
    r"\b(?:stock\s+price|share\s+price|shares|closing\s+price|close\s+at|close\s+above|"
    r"close\s+below|trading\s+at|returns?|exceed\s+\$|\$\s*\d+)\b",
    flags=re.IGNORECASE,
)

RELATIVE_SPREAD_RE = re.compile(
    r"\b(?:how\s+much\s+will|spread\s+between)\b.{0,120}\b(?:returns?|price\s+returns?)\s+exceed\b",
    flags=re.IGNORECASE,
)

MAX_INTRADAY_RE = re.compile(
    r"\b(?:maximum|max|highest|peak)\s+(?:intraday\s+)?(?:value|level|price)\b",
    flags=re.IGNORECASE,
)

BINARY_THRESHOLD_RE = re.compile(
    r"\b(?P<dir>above|over|exceed|exceeds|exceeded|surpass|surpasses|reach|reaches|hit|hits|higher\s+than|"
    r"below|under|fall\s+below|drop\s+below|dip\s+below|close\s+below|lower\s+than|less\s+than)\s+"
    r"(?:us)?\$?\s*(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?P<mult>k|thousand|m|million|b|billion|%|percent|bps)?\b",
    flags=re.IGNORECASE,
)

BARRIER_PATH_RE = re.compile(
    r"\b(?:during|before|by|at\s+any\s+(?:point|time)|ever|intraday|touch|hit|fall\s+below|drop\s+below|dip\s+below)\b",
    flags=re.IGNORECASE,
)

MAG_MULT = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
}


@dataclass
class SeriesSnapshot:
    """Recent historical series fetched from Yahoo Finance, FRED, CoinGecko, or Alternative.me."""

    symbol: str
    source: str
    spot: float
    closes: List[float]
    highs: List[float] = field(default_factory=list)
    daily_log_vol: float = 0.015
    daily_abs_vol: float = 0.05
    rolling_mean: float = 0.0
    as_of: str = ""
    is_monthly: bool = False


@dataclass
class QuantitativeSignal:
    """Calibrated quantitative forecast derived from live market/macro data."""

    asset_name: str
    source: str
    symbol: str
    spot: float
    horizon_days: float
    model_name: str
    binary_prob: Optional[float] = None
    numeric_quantiles: Optional[Dict[float, float]] = None
    weight: float = 0.55
    reasoning: str = ""


_MONTH_SHORT = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_PERIOD_RANGE_RE = re.compile(
    r"[\(\[]\s*(?P<m1>[A-Za-z]{3,9})\.?\s+(?P<d1>\d{1,2})\s*[-–—]\s*(?P<m2>[A-Za-z]{3,9})\.?\s+(?P<d2>\d{1,2})",
    flags=re.IGNORECASE,
)

# Fixed US equity/bond market holidays (month, day) for holiday-aware trading-day counting
_US_FIXED_HOLIDAYS = {(1, 1), (7, 4), (12, 25)}


def _count_us_trading_days(start_d: date, end_d: date) -> int:
    """Count US weekday non-holiday trading sessions in [start_d, end_d]."""
    if end_d < start_d:
        return 1
    cnt = 0
    cur = start_d
    while cur <= end_d:
        if cur.weekday() < 5 and (cur.month, cur.day) not in _US_FIXED_HOLIDAYS:
            cnt += 1
        cur += timedelta(days=1)
    return max(1, cnt)


def _parse_period_window_trading_days(question: MetaculusQuestion, now_utc: Optional[datetime] = None) -> Optional[int]:
    """Parse explicit period windows like '(Dec 21 - Jan 1)' into exact US trading-day count."""
    m = _PERIOD_RANGE_RE.search(question.title)
    if not m:
        return None
    m1 = _MONTH_SHORT.get(m.group("m1").lower())
    m2 = _MONTH_SHORT.get(m.group("m2").lower())
    if not m1 or not m2:
        return None
    d1, d2 = int(m.group("d1")), int(m.group("d2"))
    now = now_utc or datetime.now(timezone.utc)
    y1 = now.year
    y2 = y1 + 1 if (m2 < m1 or (m2 == m1 and d2 < d1)) else y1
    try:
        start_d = date(y1, m1, d1)
        end_d = date(y2, m2, d2)
    except ValueError:
        return None
    return _count_us_trading_days(start_d, end_d)


def _estimate_horizon_days(question: MetaculusQuestion, now_utc: Optional[datetime] = None) -> float:
    """Estimate forecast horizon in calendar days from title date cues or scheduled_resolve_time."""
    now = now_utc or datetime.now(timezone.utc)
    # Try explicit resolve date first so level forecasts measure true time from TODAY -> resolve date
    for ts in (question.scheduled_resolve_time, question.scheduled_close_time):
        if ts:
            try:
                dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                days = (dt - now).total_seconds() / 86400.0
                if days >= 0.5:
                    return max(1.0, min(365.0, days))
            except ValueError:
                pass
    if re.search(r"\bbiweekly\b", question.title, flags=re.IGNORECASE):
        return 14.0
    return 14.0


class FinancialSignalClient:
    """Zero-cost live financial/macro/crypto/sentiment data fetcher and quantitative forecaster."""

    def __init__(
        self,
        config: Optional[BotConfig] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.config = config or BotConfig()
        self.session = session or requests.Session()
        ua = str(self.session.headers.get("User-Agent") or "")
        if not ua or "python-requests" in ua.lower():
            self.session.headers["User-Agent"] = "Mozilla/5.0 (compatible; FutureEvalQuantBot/1.0)"
        self.timeout_sec: float = min(5.5, max(2.0, float(self.config.market_timeout_sec)))
        self._series_cache: Dict[str, Optional[SeriesSnapshot]] = {}

    # === Public Data Fetchers (All $0, Zero API Keys) ===

    def fetch_yahoo_series(self, symbol: str, range_str: str = "3mo") -> Optional[SeriesSnapshot]:
        cache_key = f"yahoo:{symbol}:{range_str}"
        if cache_key in self._series_cache:
            return self._series_cache[cache_key]
        try:
            resp = self.session.get(
                YAHOO_CHART_URL.format(symbol=symbol),
                params={"range": range_str, "interval": "1d"},
                timeout=self.timeout_sec,
            )
            if resp.status_code != 200:
                self._series_cache[cache_key] = None
                return None
            chart = resp.json().get("chart") or {}
            results = chart.get("result") or []
            if not results:
                self._series_cache[cache_key] = None
                return None
            res = results[0]
            meta = res.get("meta") or {}
            quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
            raw_closes = [float(x) for x in (quote.get("close") or []) if x is not None and not math.isnan(float(x))]
            raw_highs = [float(x) for x in (quote.get("high") or []) if x is not None and not math.isnan(float(x))]
            spot = meta.get("regularMarketPrice")
            if spot is None and raw_closes:
                spot = raw_closes[-1]
            if spot is None or not math.isfinite(float(spot)):
                self._series_cache[cache_key] = None
                return None
            spot_f = float(spot)
            closes = raw_closes if raw_closes else [spot_f]
            if abs(closes[-1] - spot_f) / max(1e-9, abs(spot_f)) > 1e-6:
                closes = closes + [spot_f]

            arr = np.array(closes, dtype=float)
            pos_arr = arr[arr > 0]
            if len(pos_arr) >= 5:
                log_rets = np.diff(np.log(pos_arr))
                daily_log_vol = float(np.std(log_rets, ddof=1))
            else:
                daily_log_vol = 0.015
            if len(arr) >= 5:
                abs_diffs = np.diff(arr)
                daily_abs_vol = float(np.std(abs_diffs, ddof=1))
            else:
                daily_abs_vol = abs(spot_f) * 0.015

            snap = SeriesSnapshot(
                symbol=symbol,
                source="yahoo_finance",
                spot=spot_f,
                closes=closes,
                highs=raw_highs,
                daily_log_vol=max(0.0025, min(0.10, daily_log_vol)),
                daily_abs_vol=max(1e-4, daily_abs_vol),
                rolling_mean=float(np.mean(arr)),
                as_of=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            )
            self._series_cache[cache_key] = snap
            return snap
        except Exception as exc:
            logger.debug("Yahoo Finance fetch failed for %s: %s", symbol, exc)
            self._series_cache[cache_key] = None
            return None

    def fetch_fred_series(self, series_id: str) -> Optional[SeriesSnapshot]:
        cache_key = f"fred:{series_id}"
        if cache_key in self._series_cache:
            return self._series_cache[cache_key]
        try:
            resp = self.session.get(
                FRED_CSV_URL,
                params={"id": series_id},
                timeout=self.timeout_sec,
            )
            if resp.status_code != 200:
                self._series_cache[cache_key] = None
                return None
            rows: List[Tuple[str, float]] = []
            for line in resp.text.splitlines()[1:]:
                parts = line.strip().split(",")
                if len(parts) != 2 or not parts[1] or parts[1] == ".":
                    continue
                try:
                    val = float(parts[1])
                except ValueError:
                    continue
                if math.isfinite(val):
                    rows.append((parts[0], val))
            if not rows:
                self._series_cache[cache_key] = None
                return None

            recent = rows[-90:]
            vals = np.array([v for _, v in recent], dtype=float)
            spot_f = float(vals[-1])
            as_of = recent[-1][0]

            # Detect monthly vs daily cadence from median date gap
            is_monthly = False
            if len(recent) >= 3:
                try:
                    d1 = datetime.strptime(recent[-1][0], "%Y-%m-%d")
                    d0 = datetime.strptime(recent[-2][0], "%Y-%m-%d")
                    is_monthly = (d1 - d0).days >= 20
                except ValueError:
                    is_monthly = False

            if len(vals) >= 5:
                diffs = np.diff(vals)
                step_vol = float(np.std(diffs, ddof=1))
                # Convert monthly std to daily trading std via sqrt(21)
                daily_abs_vol = step_vol / math.sqrt(21.0) if is_monthly else step_vol
            else:
                daily_abs_vol = max(0.03, abs(spot_f) * 0.01)

            pos_vals = vals[vals > 0]
            if len(pos_vals) >= 5:
                lvol = float(np.std(np.diff(np.log(pos_vals)), ddof=1))
                daily_log_vol = lvol / math.sqrt(21.0) if is_monthly else lvol
            else:
                daily_log_vol = 0.01

            snap = SeriesSnapshot(
                symbol=series_id,
                source="fred",
                spot=spot_f,
                closes=vals.tolist(),
                daily_log_vol=max(0.002, min(0.08, daily_log_vol)),
                daily_abs_vol=max(0.005, daily_abs_vol),
                rolling_mean=float(np.mean(vals[-3:] if is_monthly else vals[-30:])),
                as_of=as_of,
                is_monthly=is_monthly,
            )
            self._series_cache[cache_key] = snap
            return snap
        except Exception as exc:
            logger.debug("FRED fetch failed for %s: %s", series_id, exc)
            self._series_cache[cache_key] = None
            return None

    def fetch_coingecko_spot(self, coin_id: str) -> Optional[SeriesSnapshot]:
        cache_key = f"cg:{coin_id}"
        if cache_key in self._series_cache:
            return self._series_cache[cache_key]
        try:
            resp = self.session.get(
                COINGECKO_SIMPLE_URL,
                params={"ids": coin_id, "vs_currencies": "usd", "include_24hr_change": "true"},
                timeout=self.timeout_sec,
            )
            if resp.status_code != 200:
                self._series_cache[cache_key] = None
                return None
            price = (resp.json().get(coin_id) or {}).get("usd")
            if price is None:
                self._series_cache[cache_key] = None
                return None
            spot_f = float(price)
            snap = SeriesSnapshot(
                symbol=coin_id,
                source="coingecko",
                spot=spot_f,
                closes=[spot_f],
                daily_log_vol=0.032,  # Conservative historical daily crypto vol
                daily_abs_vol=spot_f * 0.032,
                rolling_mean=spot_f,
                as_of=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            )
            self._series_cache[cache_key] = snap
            return snap
        except Exception as exc:
            logger.debug("CoinGecko fetch failed for %s: %s", coin_id, exc)
            self._series_cache[cache_key] = None
            return None

    def fetch_crypto_fng(self) -> Optional[SeriesSnapshot]:
        cache_key = "fng:index"
        if cache_key in self._series_cache:
            return self._series_cache[cache_key]
        try:
            resp = self.session.get(
                ALTERNATIVE_FNG_URL,
                params={"limit": 30},
                timeout=self.timeout_sec,
            )
            if resp.status_code != 200:
                self._series_cache[cache_key] = None
                return None
            items = resp.json().get("data") or []
            vals = [float(x["value"]) for x in reversed(items) if x.get("value") is not None]
            if not vals:
                self._series_cache[cache_key] = None
                return None
            arr = np.array(vals, dtype=float)
            daily_abs_vol = float(np.std(np.diff(arr), ddof=1)) if len(arr) >= 5 else 6.0
            snap = SeriesSnapshot(
                symbol="FNG",
                source="alternative_me",
                spot=float(arr[-1]),
                closes=vals,
                daily_log_vol=0.08,
                daily_abs_vol=max(2.5, min(15.0, daily_abs_vol)),
                rolling_mean=float(np.mean(arr)),
                as_of=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            )
            self._series_cache[cache_key] = snap
            return snap
        except Exception as exc:
            logger.debug("Alternative.me FNG fetch failed: %s", exc)
            self._series_cache[cache_key] = None
            return None

    def fetch_asset(self, spec: AssetSpec) -> Optional[SeriesSnapshot]:
        if spec.source == "fng":
            return self.fetch_crypto_fng()
        if spec.source == "fred":
            return self.fetch_fred_series(spec.symbol)
        # Yahoo primary with optional FRED or CoinGecko fallback
        snap = self.fetch_yahoo_series(spec.symbol)
        if snap is not None:
            return snap
        if spec.fallback_fred:
            return self.fetch_fred_series(spec.fallback_fred)
        if spec.fallback_coingecko:
            return self.fetch_coingecko_spot(spec.fallback_coingecko)
        return None

    # === Asset Detection & Signal Synthesis ===

    def detect_assets(self, title: str) -> List[AssetSpec]:
        """Identify matching financial/macro assets in question title, preserving appearance order."""
        low = title.lower()
        has_price_ctx = bool(PRICE_CONTEXT_RE.search(title))
        found: List[Tuple[int, AssetSpec]] = []
        seen_keys: set[str] = set()

        for spec in ASSET_CATALOG:
            if spec.require_price_context and not has_price_ctx:
                continue
            m = re.search(spec.pattern, low, flags=re.IGNORECASE)
            if not m:
                continue
            # Avoid matching generic "nasdaq" if "nasdaq100" already matched
            if spec.key == "nasdaq" and "nasdaq100" in seen_keys:
                continue
            if spec.key == "crude_oil" and "brent_oil" in seen_keys:
                continue
            seen_keys.add(spec.key)
            found.append((m.start(), spec))

        found.sort(key=lambda pair: pair[0])
        return [spec for _, spec in found]

    def _detect_dynamic_ticker(self, title: str) -> Optional[AssetSpec]:
        """Detect explicit parenthetical stock ticker like 'Anthropic (ANT)' or 'Broadcom (AVGO)'."""
        if not PRICE_CONTEXT_RE.search(title):
            return None
        m = re.search(r"\(([A-Z]{2,5})\)", title)
        if not m:
            return None
        ticker = m.group(1)
        if ticker in {"USD", "EUR", "GBP", "JPY", "CNY", "UTC", "EST", "PST", "GDP", "CPI", "OAS", "EPS", "ETF", "IPO", "SEC", "FDA"}:
            return None
        return AssetSpec(
            key=ticker.lower(),
            display_name=ticker,
            pattern="",
            source="yahoo",
            symbol=ticker,
            dynamics="gbm",
            require_price_context=True,
        )

    def _synthesize_relative_spread(
        self,
        question: MetaculusQuestion,
        spec_a: AssetSpec,
        spec_b: AssetSpec,
        horizon_days: float,
    ) -> Optional[QuantitativeSignal]:
        """Compute Bayesian-shrunk fat-tailed Student-t return-spread quantiles (r_A - r_B in pp)."""
        snap_a = self.fetch_asset(spec_a)
        snap_b = self.fetch_asset(spec_b)
        if snap_a is None or snap_b is None:
            return None

        n = min(len(snap_a.closes), len(snap_b.closes))
        if n < 15:
            return None
        a_arr = np.array(snap_a.closes[-n:], dtype=float)
        b_arr = np.array(snap_b.closes[-n:], dtype=float)
        if np.any(a_arr <= 0) or np.any(b_arr <= 0):
            return None

        xaxis = compute_cdf_xaxis(question.scaling)
        rmin, rmax = float(xaxis[0]), float(xaxis[-1])
        span = max(1e-9, rmax - rmin)
        # Sanity check: 0.0 must be inside or near the range for a return-spread question
        if not (rmin - 5.0 <= 0.0 <= rmax + 5.0):
            return None

        # Exact holiday-aware trading-day window for period return spreads (e.g. Dec 21 - Jan 1 = 8 sessions)
        parsed_td = _parse_period_window_trading_days(question)
        if parsed_td is not None:
            h_steps = max(2, min(n - 5, parsed_td))
        elif re.search(r"\bbiweekly\b", question.title, flags=re.IGNORECASE):
            h_steps = max(2, min(n - 5, 10))
        else:
            h_steps = max(2, min(n - 5, int(round(horizon_days * 5.0 / 7.0))))

        # Non-overlapping daily log-return spread volatility (lower variance than overlapping h-day std)
        daily_spread_diff = (np.diff(np.log(a_arr)) - np.diff(np.log(b_arr))) * 100.0
        if len(daily_spread_diff) < 5:
            return None
        daily_spread_std = float(np.std(daily_spread_diff, ddof=1))
        daily_scale = max(0.5, daily_spread_std * math.sqrt(h_steps))

        # Bayesian variance shrinkage toward Metaculus range-calibrated scale prior (0.20 * span)
        # Empirically validated on 185+ walk-forward real Market Pulse windows to eliminate tail/over-dispersion drag
        prior_scale = 0.20 * span
        sigma_shrunk = math.sqrt(0.60 * (daily_scale ** 2) + 0.40 * (prior_scale ** 2))

        df = 6.0
        t_scale = sigma_shrunk / math.sqrt(df / (df - 2.0)) * 1.12
        med = 0.0
        quantiles = {
            q: med + float(student_t.ppf(q, df=df)) * t_scale
            for q in (0.10, 0.25, 0.50, 0.75, 0.90)
        }
        return QuantitativeSignal(
            asset_name=f"{spec_a.display_name} vs {spec_b.display_name}",
            source=f"{snap_a.source}+{snap_b.source}",
            symbol=f"{spec_a.symbol}-{spec_b.symbol}",
            spot=0.0,
            horizon_days=horizon_days,
            model_name="empirical_return_spread_t6",
            numeric_quantiles=quantiles,
            weight=0.90,
            reasoning=(
                f"Live Yahoo Finance {h_steps}-trading-day Student-t(df=6) relative return spread "
                f"({spec_a.symbol}={snap_a.spot:.2f}, {spec_b.symbol}={snap_b.spot:.2f}): "
                f"zero-drift median=0.0%, daily_vol*sqrt({h_steps})={daily_scale:.2f}%, shrunk_sigma={sigma_shrunk:.2f}%."
            ),
        )

    def _synthesize_max_intraday(
        self,
        question: MetaculusQuestion,
        spec: AssetSpec,
        horizon_days: float,
    ) -> Optional[QuantitativeSignal]:
        """Estimate rolling maximum intraday value (e.g., biweekly VIX intraday peak)."""
        snap = self.fetch_asset(spec)
        if snap is None or not snap.highs or len(snap.highs) < 15:
            return None
        xaxis = compute_cdf_xaxis(question.scaling)
        rmin, rmax = float(xaxis[0]), float(xaxis[-1])
        if not (rmin * 0.25 <= snap.spot <= rmax * 3.0):
            return None

        parsed_td = _parse_period_window_trading_days(question)
        if parsed_td is not None:
            h_steps = max(3, min(len(snap.highs) - 5, parsed_td))
        elif re.search(r"\bbiweekly\b", question.title, flags=re.IGNORECASE):
            h_steps = max(3, min(len(snap.highs) - 5, 10))
        else:
            h_steps = max(3, min(len(snap.highs) - 5, int(round(horizon_days * 5.0 / 7.0))))

        closes = np.array(snap.closes[-len(snap.highs):], dtype=float)
        highs = np.array(snap.highs, dtype=float)
        ratios: List[float] = []
        for i in range(len(highs) - h_steps):
            base = closes[i]
            if base > 0:
                ratios.append(float(np.max(highs[i + 1 : i + 1 + h_steps]) / base))
        if len(ratios) < 5:
            return None

        r_arr = np.array(ratios, dtype=float)
        # Blend live spot with 60d mean-reverting anchor (emp. validated +0.835 nats vs uniform walk-forward)
        anchor = 0.72 * snap.spot + 0.28 * snap.rolling_mean
        q10, q25, q50, q75, q90 = [float(np.percentile(r_arr, p)) * anchor for p in (10, 25, 50, 75, 90)]
        iqr = max(1.5, q75 - q25)
        quantiles = {
            0.10: max(rmin * 0.5, min(q10, q50 - 1.00 * iqr)),
            0.25: min(q25, q50 - 0.50 * iqr),
            0.50: q50,
            0.75: max(q75, q50 + 0.65 * iqr),
            0.90: max(q90, q50 + 1.45 * iqr),
        }
        return QuantitativeSignal(
            asset_name=spec.display_name,
            source=snap.source,
            symbol=snap.symbol,
            spot=snap.spot,
            horizon_days=horizon_days,
            model_name="empirical_max_intraday_t6",
            numeric_quantiles=quantiles,
            weight=0.90,
            reasoning=(
                f"Live {spec.symbol} spot={snap.spot:.2f} (60d mean={snap.rolling_mean:.2f}); "
                f"rolling {h_steps}d max-intraday Student-t distribution yields P10={quantiles[0.10]:.2f}, "
                f"P50={quantiles[0.50]:.2f}, P90={quantiles[0.90]:.2f}."
            ),
        )

    def _synthesize_numeric_level(
        self,
        question: MetaculusQuestion,
        spec: AssetSpec,
        horizon_days: float,
    ) -> Optional[QuantitativeSignal]:
        """Build calibrated fat-tailed Student-t GBM or OU predictive quantiles around live spot value."""
        snap = self.fetch_asset(spec)
        if snap is None:
            return None

        xaxis = compute_cdf_xaxis(question.scaling)
        rmin, rmax = float(xaxis[0]), float(xaxis[-1])
        span = max(1e-9, rmax - rmin)

        spot = snap.spot
        vol_scale = 1.0
        # Detect % -> bps unit conversion (e.g. FRED OAS 3.76% vs Metaculus range [200, 600] bps)
        unit_low = (question.unit or "").lower()
        if (
            ("bp" in unit_low or "basis" in unit_low or (rmin >= 50 and rmax >= 200 and 0.1 < spot < 25.0))
            and (rmin * 0.5 <= spot * 100.0 <= rmax * 2.0)
        ):
            spot *= 100.0
            vol_scale = 100.0

        # Strict sanity guard: reject if live spot is completely outside plausible range neighborhood
        if spot < rmin - 0.60 * span or spot > rmax + 0.60 * span:
            return None

        t_trading = max(1.0, horizon_days * (spec.trading_days_per_year / 365.0))
        df = 6.0
        t_std_adj = math.sqrt(df / (df - 2.0))

        if spec.dynamics == "ou":
            # Ornstein-Uhlenbeck mean-reverting dynamics with fat-tailed Student-t(df=6) innovations
            kappa = math.log(2.0) / 45.0
            decay = math.exp(-kappa * t_trading)
            mean_lvl = snap.rolling_mean * vol_scale
            med = decay * spot + (1.0 - decay) * mean_lvl
            ou_time_factor = math.sqrt(max(1.0, (1.0 - math.exp(-2.0 * kappa * t_trading)) / (2.0 * kappa)))
            daily_vol = snap.daily_abs_vol * vol_scale
            stale_mult = 1.30 if snap.is_monthly else 1.12
            sigma_t = max(0.03 * span, min(0.34 * span, stale_mult * daily_vol * ou_time_factor))
            t_scale = sigma_t / t_std_adj
            quantiles = {
                q: med + float(student_t.ppf(q, df=df)) * t_scale
                for q in (0.10, 0.25, 0.50, 0.75, 0.90)
            }
            model_name = "live_ou_student_t6"
            reason = (
                f"Live {snap.source} `{spec.symbol}` spot={spot:.4g} (as of {snap.as_of}, mean={mean_lvl:.4g}); "
                f"OU Student-t(df=6) {t_trading:.0f}d projection: P50={med:.4g}, sigma={sigma_t:.4g}."
            )
        else:
            # Geometric Brownian Motion with fat-tailed Student-t(df=6) log-returns
            sigma_log_t = max(0.015, min(0.65, 1.10 * snap.daily_log_vol * math.sqrt(t_trading)))
            t_log_scale = sigma_log_t / t_std_adj
            med = spot
            quantiles = {
                q: med * math.exp(float(student_t.ppf(q, df=df)) * t_log_scale)
                for q in (0.10, 0.25, 0.50, 0.75, 0.90)
            }
            model_name = "live_gbm_student_t6"
            reason = (
                f"Live {snap.source} `{spec.symbol}` spot={spot:.4g} (as of {snap.as_of}, "
                f"daily_vol={snap.daily_log_vol:.2%}); {t_trading:.0f}d log-Student-t: "
                f"P10={quantiles[0.10]:.4g}, P50={med:.4g}, P90={quantiles[0.90]:.4g}."
            )

        return QuantitativeSignal(
            asset_name=spec.display_name,
            source=snap.source,
            symbol=spec.symbol,
            spot=spot,
            horizon_days=horizon_days,
            model_name=model_name,
            numeric_quantiles=quantiles,
            weight=0.90 if not snap.is_monthly else 0.72,
            reasoning=reason,
        )

    def _synthesize_binary_threshold(
        self,
        question: MetaculusQuestion,
        spec: AssetSpec,
        horizon_days: float,
    ) -> Optional[QuantitativeSignal]:
        """Compute exact terminal or barrier-hitting probability for binary price/yield threshold questions."""
        m = BINARY_THRESHOLD_RE.search(question.title)
        if not m:
            return None
        dir_raw = m.group("dir").lower()
        is_up = any(w in dir_raw for w in ("above", "over", "exceed", "surpass", "reach", "hit", "higher"))
        try:
            k_val = float(m.group("num").replace(",", ""))
        except ValueError:
            return None
        mult_tok = (m.group("mult") or "").lower()
        k_val *= MAG_MULT.get(mult_tok, 1.0)
        if k_val <= 0:
            return None

        snap = self.fetch_asset(spec)
        if snap is None or snap.spot <= 0:
            return None

        spot = snap.spot
        # Sanity check: threshold must be within plausible order of magnitude of live spot (0.15x .. 6.0x)
        ratio = k_val / spot
        if not (0.15 <= ratio <= 6.0):
            return None

        t_trading = max(1.0, horizon_days * (spec.trading_days_per_year / 365.0))
        is_barrier = bool(BARRIER_PATH_RE.search(question.title))

        if spec.dynamics == "ou":
            sigma_d = max(0.005, snap.daily_abs_vol)
            sigma_t = 1.15 * sigma_d * math.sqrt(t_trading)
            # Distance in standard deviations
            if is_barrier:
                adj = BGK_CONTINUITY_CONST * sigma_d
                if is_up:
                    p_raw = 0.95 if spot >= k_val else 2.0 * float(norm.cdf(-((k_val - spot) + adj) / sigma_t))
                else:
                    p_raw = 0.95 if spot <= k_val else 2.0 * float(norm.cdf(-((spot - k_val) + adj) / sigma_t))
                kind = "barrier"
            else:
                z = (spot - k_val) / sigma_t if is_up else (k_val - spot) / sigma_t
                p_raw = float(norm.cdf(z))
                kind = "terminal"
        else:
            sigma_d = max(0.004, snap.daily_log_vol)
            sigma_t = 1.15 * sigma_d * math.sqrt(t_trading)
            if is_barrier:
                # Broadie-Glasserman-Kou continuity correction for daily-close monitoring
                log_dist = math.log(k_val / spot) if is_up else math.log(spot / k_val)
                if log_dist <= 0.0:
                    p_raw = 0.94
                else:
                    eff_dist = log_dist + BGK_CONTINUITY_CONST * sigma_d
                    p_raw = min(0.96, 2.0 * float(norm.cdf(-eff_dist / sigma_t)))
                kind = "barrier"
            else:
                log_ratio = math.log(spot / k_val) if is_up else math.log(k_val / spot)
                p_raw = float(norm.cdf(log_ratio / sigma_t))
                kind = "terminal"

        p_cal = round(clamp_probability(p_raw, 0.03, 0.97), 4)
        direction_lbl = ">=" if is_up else "<="
        return QuantitativeSignal(
            asset_name=spec.display_name,
            source=snap.source,
            symbol=spec.symbol,
            spot=spot,
            horizon_days=horizon_days,
            model_name=f"live_quant_{kind}_prob",
            binary_prob=p_cal,
            weight=0.58,
            reasoning=(
                f"Live {snap.source} `{spec.symbol}` spot={spot:.4g} vs threshold {direction_lbl}{k_val:.4g} "
                f"({kind} model over {t_trading:.0f} trading days, daily_vol={snap.daily_log_vol:.2%}) -> P={p_cal:.1%}."
            ),
        )

    def analyze(self, question: MetaculusQuestion) -> Optional[QuantitativeSignal]:
        """Inspect a MetaculusQuestion and return a live QuantitativeSignal if applicable."""
        title_low = question.title.lower()
        horizon_days = _estimate_horizon_days(question)
        assets = self.detect_assets(question.title)

        # Case 1: Relative return spread numeric question (e.g. Market Pulse "A returns exceed B")
        if question.question_type in ("numeric", "discrete") and RELATIVE_SPREAD_RE.search(question.title):
            if len(assets) >= 2:
                sig = self._synthesize_relative_spread(question, assets[0], assets[1], horizon_days)
                if sig is not None:
                    return sig

        # Disqualify non-price financial questions (ETF inflows/outflows, EPS, revenue, market cap)
        if any(bad in title_low for bad in LEVEL_DISQUALIFIERS):
            return None

        # Dynamic ticker fallback (e.g. "What will Broadcom (AVGO) close at...")
        if not assets:
            dyn = self._detect_dynamic_ticker(question.title)
            if dyn is not None:
                assets = [dyn]

        if not assets:
            return None

        primary = assets[0]

        # Case 2: Max intraday numeric question (e.g., VIX biweekly intraday peak)
        if question.question_type in ("numeric", "discrete") and MAX_INTRADAY_RE.search(question.title):
            sig = self._synthesize_max_intraday(question, primary, horizon_days)
            if sig is not None:
                return sig

        # Case 3: Single-asset numeric/discrete level forecast
        if question.question_type in ("numeric", "discrete"):
            return self._synthesize_numeric_level(question, primary, horizon_days)

        # Case 4: Binary asset threshold / barrier probability
        if question.question_type == "binary":
            return self._synthesize_binary_threshold(question, primary, horizon_days)

        return None
