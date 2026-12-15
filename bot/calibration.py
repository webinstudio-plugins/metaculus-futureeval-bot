"""Mathematical calibration, aggregation, Metaculus CDF standardization, and proper scoring rules.

Implements:
1. Log-odds pooling (geometric pooling of odds, proven superior to linear averaging under proper log scores)
2. Platt / Neyman extremizing: p* = sigmoid(alpha * logit(p) + beta)
3. Hard clamping [0.01, 0.99] to prevent catastrophic log-loss blowups
4. Exact Metaculus-compliant Continuous/Discrete CDF construction & standardization:
   - Supports linear and log-scaled (`zero_point != None`) domains
   - Respects open vs closed lower/upper bounds
   - Enforces strict monotonicity with minimum step >= 0.01 / inbound_outcome_count
   - Enforces maximum bin PMF cap <= 0.2 * (200 / inbound_outcome_count) * 0.95
5. Dirichlet-smoothed Multiple-Choice simplex normalization
6. Brier Score, Log Score, and Metaculus Binary Baseline Score evaluators
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm, t as student_t

from .models import QuestionScaling


DEFAULT_MIN_PROB = 0.01
DEFAULT_MAX_PROB = 0.99
METACULUS_DEFAULT_INBOUND_BINS = 200
METACULUS_MAX_PMF_AT_200 = 0.20


def clamp_probability(
    p: float,
    min_p: float = DEFAULT_MIN_PROB,
    max_p: float = DEFAULT_MAX_PROB,
) -> float:
    """Strictly clamp probability to [min_p, max_p] to avoid catastrophic log-loss."""
    if math.isnan(p) or math.isinf(p):
        return 0.5
    return float(max(min_p, min(max_p, p)))


def logit(p: float, eps: float = 1e-6) -> float:
    """Natural log-odds transform."""
    p_safe = max(eps, min(1.0 - eps, float(p)))
    return math.log(p_safe / (1.0 - p_safe))


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0:
        z = math.exp(-min(x, 500.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -500.0))
    return z / (1.0 + z)


def extremize_probability(
    p: float,
    alpha: float = 1.18,
    beta: float = 0.0,
    min_p: float = DEFAULT_MIN_PROB,
    max_p: float = DEFAULT_MAX_PROB,
) -> float:
    """Platt/Neyman extremizing in log-odds space: p* = sigmoid(alpha * logit(p) + beta).

    For independent forecasters sharing common noise or under-confident aggregates,
    alpha > 1 sharpens forecasts away from 0.5, improving both Brier and Log scores.
    """
    raw = sigmoid(alpha * logit(p) + beta)
    return clamp_probability(raw, min_p=min_p, max_p=max_p)


def log_odds_pool(
    probs: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    alpha: float = 1.18,
    beta: float = 0.0,
    min_p: float = DEFAULT_MIN_PROB,
    max_p: float = DEFAULT_MAX_PROB,
) -> float:
    """Aggregate multiple probability forecasts in log-odds space and apply extremizing.

    Log-odds pooling satisfies external Bayesianity and dominates linear pooling
    when forecasters observe partially independent evidence signals.
    """
    if not probs:
        return 0.5
    if weights is None:
        w = np.ones(len(probs), dtype=float)
    else:
        if len(weights) != len(probs):
            raise ValueError("weights and probs must have equal length")
        w = np.array([max(0.0, float(x)) for x in weights], dtype=float)
    if float(w.sum()) <= 0.0:
        w = np.ones(len(probs), dtype=float)
    w = w / w.sum()

    pooled_logit = float(sum(wi * logit(pi) for wi, pi in zip(w, probs)))
    return clamp_probability(sigmoid(alpha * pooled_logit + beta), min_p=min_p, max_p=max_p)


def normalize_multiple_choice(
    option_probs: Dict[str, float],
    options: Sequence[str],
    dirichlet_alpha: float = 0.04,
    min_prob: float = 0.005,
    max_prob: float = 0.99,
) -> Dict[str, float]:
    """Dirichlet-smoothed simplex normalization for Metaculus Multiple-Choice questions.

    Guarantees:
    - Exact key match to `options`
    - Every option in [min_prob, max_prob]
    - Exact sum to 1.0 (within 1e-9, compliant with Metaculus server checks)
    """
    if not options:
        raise ValueError("options list must be non-empty")
    k = len(options)
    if k == 1:
        return {options[0]: 1.0}

    # Build lookup with case-insensitive fallback
    lower_map = {str(key).strip().lower(): float(val) for key, val in option_probs.items()}
    raw = np.zeros(k, dtype=float)
    for i, opt in enumerate(options):
        if opt in option_probs:
            v = float(option_probs[opt])
        elif opt.strip().lower() in lower_map:
            v = lower_map[opt.strip().lower()]
        else:
            v = 1.0 / k
        raw[i] = max(0.0, 0.0 if (math.isnan(v) or math.isinf(v)) else v)

    total = float(raw.sum())
    if total <= 0.0:
        raw = np.full(k, 1.0 / k, dtype=float)
    else:
        raw = raw / total

    # Dirichlet smoothing toward uniform prior to prevent zero-probability blowups
    smooth = (1.0 - dirichlet_alpha) * raw + dirichlet_alpha * (1.0 / k)

    # Effective bounds respecting feasibility (k * eff_min <= 1)
    eff_min = min(min_prob, 0.5 / k)
    eff_max = min(max_prob, 1.0 - (k - 1) * eff_min)
    probs = np.clip(smooth, eff_min, eff_max)

    # Iterative projection onto the bounded probability simplex
    for _ in range(30):
        diff = 1.0 - float(probs.sum())
        if abs(diff) < 1e-12:
            break
        if diff > 0:
            slack = eff_max - probs
        else:
            slack = probs - eff_min
        slack_sum = float(slack.sum())
        if slack_sum <= 1e-15:
            break
        probs = np.clip(probs + diff * (slack / slack_sum), eff_min, eff_max)

    # Round cleanly and absorb tiny rounding residual on the largest component
    rounded = [round(float(x), 6) for x in probs]
    residual = round(1.0 - sum(rounded), 6)
    max_idx = int(np.argmax(rounded))
    rounded[max_idx] = round(rounded[max_idx] + residual, 6)
    return {opt: val for opt, val in zip(options, rounded)}


def pool_multiple_choice(
    distributions: Sequence[Dict[str, float]],
    options: Sequence[str],
    weights: Optional[Sequence[float]] = None,
    alpha: float = 1.10,
    dirichlet_alpha: float = 0.04,
) -> Dict[str, float]:
    """Log-linear (geometric) pooling for multiple-choice distributions with extremizing."""
    if not distributions:
        return normalize_multiple_choice({}, options, dirichlet_alpha=dirichlet_alpha)
    k = len(options)
    n = len(distributions)
    w = np.ones(n, dtype=float) if weights is None else np.array([max(0.0, float(x)) for x in weights], dtype=float)
    w = (np.ones(n) / n) if w.sum() <= 0 else (w / w.sum())

    log_scores = np.zeros(k, dtype=float)
    for wi, dist in zip(w, distributions):
        normed = normalize_multiple_choice(dist, options, dirichlet_alpha=0.01)
        for j, opt in enumerate(options):
            log_scores[j] += wi * math.log(max(1e-6, normed[opt]))

    # Temperature / extremizing in log-probability space
    scaled = alpha * log_scores
    scaled -= float(np.max(scaled))
    exp_s = np.exp(scaled)
    pooled = {opt: float(exp_s[j] / exp_s.sum()) for j, opt in enumerate(options)}
    return normalize_multiple_choice(pooled, options, dirichlet_alpha=dirichlet_alpha)


def _coerce_numeric_or_timestamp(value: object) -> float:
    """Convert numeric values or ISO-8601 date strings (from Metaculus `date` questions) to float."""
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    try:
        return float(s)
    except ValueError:
        from datetime import datetime

        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return float(dt.timestamp())


def compute_cdf_xaxis(scaling: QuestionScaling) -> np.ndarray:
    """Compute the exact Metaculus x-axis grid for numeric, discrete, or date questions."""
    if scaling.continuous_range and len(scaling.continuous_range) >= 3:
        return np.array([_coerce_numeric_or_timestamp(v) for v in scaling.continuous_range], dtype=float)

    cdf_size = scaling.cdf_size
    rmin = _coerce_numeric_or_timestamp(scaling.range_min) if scaling.range_min is not None else 0.0
    rmax = _coerce_numeric_or_timestamp(scaling.range_max) if scaling.range_max is not None else 100.0
    if rmax <= rmin:
        rmax = rmin + 1.0

    u = np.linspace(0.0, 1.0, cdf_size)
    zp = _coerce_numeric_or_timestamp(scaling.zero_point) if scaling.zero_point is not None else None
    if zp is None:
        return rmin + (rmax - rmin) * u

    # Exact Metaculus log-scaling formula verified from official forecasting-tools
    deriv_ratio = (rmax - zp) / (rmin - zp)
    if deriv_ratio <= 0 or abs(deriv_ratio - 1.0) < 1e-12:
        return rmin + (rmax - rmin) * u
    return rmin + (rmax - rmin) * (np.power(deriv_ratio, u) - 1.0) / (deriv_ratio - 1.0)


def get_max_pmf_cap(cdf_size: int, include_wiggle_room: bool = True) -> float:
    """Metaculus maximum PMF mass allowed in any single inbound bin."""
    inbound_bins = max(1, cdf_size - 1)
    cap = METACULUS_MAX_PMF_AT_200 * (METACULUS_DEFAULT_INBOUND_BINS / inbound_bins)
    return cap * 0.95 if include_wiggle_room else cap


def standardize_metaculus_cdf(
    raw_cdf: Sequence[float],
    open_lower_bound: bool,
    open_upper_bound: bool,
    uniform_floor: float = 0.035,
    open_margin: float = 0.005,
) -> List[float]:
    """Enforce ALL Metaculus API CDF validation constraints (2026 spec).

    Constraints guaranteed with strict safety margins:
    1. Length preserved (201 for numeric/date; inbound_outcome_count + 1 for discrete)
    2. Closed lower bound -> cdf[0] == 0.0; Open lower bound -> cdf[0] >= 0.001 (margin >= 0.005)
    3. Closed upper bound -> cdf[-1] == 1.0; Open upper bound -> cdf[-1] <= 0.999 (margin <= 0.995)
    4. Strictly increasing with min step >= 0.01 / inbound_bins (enforced with 1.05x safety margin)
    5. Maximum single-bin jump <= 0.20 * (200 / inbound_bins) (enforced with 0.95x safety margin)
    """
    cdf = np.array(raw_cdf, dtype=float)
    n = len(cdf)
    if n < 3:
        raise ValueError(f"CDF must have at least 3 points, got {n}")
    if np.any(np.isnan(cdf)) or np.any(np.isinf(cdf)):
        cdf = np.linspace(0.05 if open_lower_bound else 0.0, 0.95 if open_upper_bound else 1.0, n)

    cdf = np.clip(cdf, 0.0, 1.0)
    # Enforce monotonicity before rescaling
    cdf = np.maximum.accumulate(cdf)

    scale_lower = 0.0 if open_lower_bound else float(cdf[0])
    scale_upper = 1.0 if open_upper_bound else float(cdf[-1])
    inbound_mass = scale_upper - scale_lower

    locations = np.linspace(0.0, 1.0, n)
    if inbound_mass <= 1e-9:
        rescaled = locations.copy()
    else:
        rescaled = np.clip((cdf - scale_lower) / inbound_mass, 0.0, 1.0)

    # Mix with calibrated uniform interior safety floor + open-bound tail protection
    open_margin = max(0.0015, min(0.05, float(open_margin)))
    unif_floor = max(0.015, min(0.25, float(uniform_floor)))
    if open_lower_bound and open_upper_bound:
        scale_w = 1.0 - unif_floor - 2.0 * open_margin
        mixed = scale_w * rescaled + unif_floor * locations + open_margin
    elif open_lower_bound:
        scale_w = 1.0 - unif_floor - open_margin
        mixed = scale_w * rescaled + unif_floor * locations + open_margin
    elif open_upper_bound:
        scale_w = 1.0 - unif_floor - open_margin
        mixed = scale_w * rescaled + unif_floor * locations
    else:
        scale_w = 1.0 - unif_floor
        mixed = scale_w * rescaled + unif_floor * locations

    # Clamp outer tail probabilities so inbound mass always has room for min-step requirements
    lower_tail = 0.0 if not open_lower_bound else max(open_margin, min(0.95, float(mixed[0])))
    upper_cdf = 1.0 if not open_upper_bound else min(1.0 - open_margin, max(lower_tail + 0.02, float(mixed[-1])))
    if upper_cdf - lower_tail < 0.02:
        if open_lower_bound and open_upper_bound:
            mid_tail = min(0.97, max(0.03, 0.5 * (lower_tail + upper_cdf)))
            lower_tail = max(open_margin, mid_tail - 0.015)
            upper_cdf = min(1.0 - open_margin, lower_tail + 0.03)
        elif open_lower_bound:
            lower_tail = min(lower_tail, 0.98)
            upper_cdf = 1.0
        elif open_upper_bound:
            lower_tail = 0.0
            upper_cdf = max(upper_cdf, 0.02)

    inbound_target = upper_cdf - lower_tail
    inbound_bins = n - 1

    # Box-constrained multiplicative projection in PMF space:
    # Guarantees lo_bin <= p_i <= hi_bin for every bin AND sum(p_i) == inbound_target
    lo_bin = (0.01 / inbound_bins) * 1.05
    hi_bin = min(inbound_target, get_max_pmf_cap(n, include_wiggle_room=True))
    if inbound_bins * hi_bin < inbound_target:
        hi_bin = max(hi_bin, (inbound_target / inbound_bins) * 1.05)

    raw_in_pmf = np.maximum(np.diff(mixed), 1e-12)

    def proj_pmf(scale: float) -> np.ndarray:
        return np.clip(scale * raw_in_pmf, lo_bin, hi_bin)

    s_lo, s_hi = 0.0, 1.0
    for _ in range(100):
        if float(proj_pmf(s_hi).sum()) >= inbound_target:
            break
        s_hi *= 2.0
    for _ in range(80):
        s_mid = 0.5 * (s_lo + s_hi)
        if float(proj_pmf(s_mid).sum()) < inbound_target:
            s_lo = s_mid
        else:
            s_hi = s_mid
        if (s_hi - s_lo) <= 1e-12 * max(1.0, s_hi):
            break

    in_pmf = proj_pmf(0.5 * (s_lo + s_hi))
    # Absorb tiny floating-point residual into bins strictly inside (lo_bin, hi_bin)
    residual = inbound_target - float(in_pmf.sum())
    if abs(residual) > 1e-12:
        slack = (hi_bin - in_pmf) if residual > 0 else (in_pmf - lo_bin)
        slack = np.maximum(slack, 0.0)
        slack_sum = float(slack.sum())
        if slack_sum > 1e-15:
            in_pmf = np.clip(in_pmf + residual * (slack / slack_sum), lo_bin, hi_bin)

    out_cdf = np.empty(n, dtype=float)
    out_cdf[0] = lower_tail
    out_cdf[1:] = lower_tail + np.cumsum(in_pmf)
    out_cdf = np.round(out_cdf, 8)

    # Exact closed boundary enforcement after rounding
    if not open_lower_bound:
        out_cdf[0] = 0.0
    else:
        out_cdf[0] = max(0.001, float(out_cdf[0]))
    if not open_upper_bound:
        out_cdf[-1] = 1.0
    else:
        out_cdf[-1] = min(0.999, float(out_cdf[-1]))

    # Final strict-step polish against any 8-decimal rounding boundary tie
    strict_min_step = (0.01 / inbound_bins) * 1.01
    for i in range(1, n - 1):
        if out_cdf[i] - out_cdf[i - 1] < strict_min_step:
            out_cdf[i] = round(out_cdf[i - 1] + strict_min_step, 8)
    for i in range(n - 2, 0, -1):
        if out_cdf[i + 1] - out_cdf[i] < strict_min_step:
            out_cdf[i] = round(out_cdf[i + 1] - strict_min_step, 8)

    return [round(float(x), 8) for x in out_cdf]


def build_cdf_from_quantiles(
    quantiles: Dict[float, float],
    scaling: QuestionScaling,
    tail_df: float = 6.0,
    uniform_floor: float = 0.035,
) -> List[float]:
    """Generate a smooth, monotonic, fat-tailed Metaculus-valid CDF from declared quantiles.

    Uses monotone cubic Hermite (PCHIP) interpolation in the interior combined with
    fat-tailed Student-t (`df=tail_df`) tails anchored continuously at the outer quantiles
    to prevent catastrophic log-loss blowups from tail surprises or parameter uncertainty.
    """
    xaxis = compute_cdf_xaxis(scaling)
    n = len(xaxis)
    rmin, rmax = float(xaxis[0]), float(xaxis[-1])
    span = max(1e-9, rmax - rmin)
    df = max(2.5, float(tail_df))

    # Clean and sort quantile pairs
    pairs: List[Tuple[float, float]] = sorted(
        (float(q), float(v))
        for q, v in quantiles.items()
        if 0.0 < float(q) < 1.0 and not math.isnan(float(v)) and not math.isinf(float(v))
    )
    if len(pairs) < 2:
        # Fallback: fat-tailed Student-t bell centered in transformed CDF grid space (respects log scaling!)
        u = np.linspace(0.0, 1.0, n)
        raw = student_t.cdf(u, df=df, loc=0.5, scale=0.22)
        return standardize_metaculus_cdf(
            raw.tolist(),
            open_lower_bound=scaling.open_lower_bound,
            open_upper_bound=scaling.open_upper_bound,
            uniform_floor=uniform_floor,
        )

    # Enforce strictly increasing quantile values (break ties smoothly)
    qs: List[float] = []
    vs: List[float] = []
    for q, v in pairs:
        if qs and q <= qs[-1] + 1e-6:
            continue
        if vs and v <= vs[-1]:
            v = vs[-1] + span * 1e-4
        qs.append(q)
        vs.append(v)

    if len(qs) < 2:
        mu = vs[0]
        scale = 0.22 * span
        raw = student_t.cdf(xaxis, df=df, loc=mu, scale=scale)
        return standardize_metaculus_cdf(
            raw.tolist(),
            open_lower_bound=scaling.open_lower_bound,
            open_upper_bound=scaling.open_upper_bound,
            uniform_floor=uniform_floor,
        )

    # Estimate tail scales from outer quantiles for smooth fat-tailed Student-t extrapolation
    med = float(np.interp(0.5, qs, vs))
    low_q, low_v = qs[0], vs[0]
    high_q, high_v = qs[-1], vs[-1]
    t_low = float(student_t.ppf(low_q, df=df))
    t_high = float(student_t.ppf(high_q, df=df))
    scale_low = max(span * 0.025, (med - low_v) / max(0.25, abs(t_low)))
    scale_high = max(span * 0.025, (high_v - med) / max(0.25, abs(t_high)))

    # Construct PCHIP monotone interpolator inside [low_v, high_v]
    interp = PchipInterpolator(np.array(vs), np.array(qs))
    raw = np.zeros(n, dtype=float)
    for i, x in enumerate(xaxis):
        if x < low_v:
            # Smooth fat-tailed Student-t left tail anchored continuously at (low_v, low_q)
            raw[i] = float(student_t.cdf(t_low - (low_v - x) / scale_low, df=df))
        elif x > high_v:
            # Smooth fat-tailed Student-t right tail anchored continuously at (high_v, high_q)
            raw[i] = float(student_t.cdf(t_high + (x - high_v) / scale_high, df=df))
        else:
            raw[i] = float(interp(x))

    return standardize_metaculus_cdf(
        raw.tolist(),
        open_lower_bound=scaling.open_lower_bound,
        open_upper_bound=scaling.open_upper_bound,
        uniform_floor=uniform_floor,
    )


def validate_metaculus_cdf(
    cdf: Sequence[float],
    scaling: QuestionScaling,
) -> Tuple[bool, List[str]]:
    """Verify every Metaculus server-side CDF constraint before submission."""
    errors: List[str] = []
    expected_len = scaling.cdf_size
    if len(cdf) != expected_len:
        errors.append(f"Expected length {expected_len}, got {len(cdf)}")
        return False, errors

    arr = np.array(cdf, dtype=float)
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        errors.append("CDF contains NaN or Inf")
    if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        errors.append(f"CDF out of [0,1]: min={arr.min()}, max={arr.max()}")

    if not scaling.open_lower_bound and abs(float(arr[0]) - 0.0) > 1e-6:
        errors.append(f"Closed lower bound requires cdf[0]==0.0, got {arr[0]}")
    if scaling.open_lower_bound and float(arr[0]) < 0.00099:
        errors.append(f"Open lower bound requires cdf[0]>=0.001, got {arr[0]}")

    if not scaling.open_upper_bound and abs(float(arr[-1]) - 1.0) > 1e-6:
        errors.append(f"Closed upper bound requires cdf[-1]==1.0, got {arr[-1]}")
    if scaling.open_upper_bound and float(arr[-1]) > 0.99901:
        errors.append(f"Open upper bound requires cdf[-1]<=0.999, got {arr[-1]}")

    diffs = np.diff(arr)
    inbound_bins = max(1, expected_len - 1)
    min_allowed_step = 0.01 / inbound_bins
    if float(diffs.min()) <= 0.0:
        errors.append(f"CDF not strictly increasing: min diff = {diffs.min()}")
    elif float(diffs.min()) < min_allowed_step - 1e-9:
        errors.append(
            f"CDF min step {diffs.min():.8f} below Metaculus minimum {min_allowed_step:.8f}"
        )

    max_allowed_pmf = get_max_pmf_cap(expected_len, include_wiggle_room=False)
    if float(diffs.max()) > max_allowed_pmf + 1e-7:
        errors.append(f"CDF max step {diffs.max():.6f} exceeds Metaculus cap {max_allowed_pmf:.6f}")

    return len(errors) == 0, errors


# === Proper Scoring Rules (Used for Backtesting & Empirical Validation) ===


def brier_score(prob: float, outcome: int) -> float:
    """Brier score: (p - y)^2. Lower is better (0.0 perfect, 0.25 naive 50/50)."""
    y = 1.0 if outcome else 0.0
    return float((prob - y) ** 2)


def log_score(prob: float, outcome: int, eps: float = 1e-6) -> float:
    """Natural log score: ln(p) if y=1 else ln(1-p). Higher (less negative) is better."""
    p = max(eps, min(1.0 - eps, float(prob)))
    return math.log(p) if outcome else math.log(1.0 - p)


def metaculus_binary_baseline_score(prob: float, outcome: int) -> float:
    """Official Metaculus Binary Baseline Score: 100 * (log2(p_outcome) - log2(0.5)) = 100 * (1 + log2(p_outcome)).

    - Predicting 50% scores exactly 0.0
    - Predicting 100% on the true outcome approaches +100.0
    - Wrong confident predictions score heavily negative
    """
    p = max(1e-6, min(1.0 - 1e-6, float(prob)))
    p_true = p if outcome else (1.0 - p)
    return 100.0 * (math.log2(p_true) + 1.0)


def continuous_cdf_log_score(
    cdf: Sequence[float],
    scaling: QuestionScaling,
    true_value: float,
) -> float:
    """Approximate Metaculus continuous baseline log score against a uniform prior."""
    xaxis = compute_cdf_xaxis(scaling)
    arr = np.array(cdf, dtype=float)
    n_bins = len(arr) - 1
    if true_value < xaxis[0]:
        p_bin = max(1e-6, float(arr[0]))
        return math.log(p_bin) - math.log(0.05)
    if true_value > xaxis[-1]:
        p_bin = max(1e-6, 1.0 - float(arr[-1]))
        return math.log(p_bin) - math.log(0.05)

    idx = int(np.searchsorted(xaxis, true_value, side="right")) - 1
    idx = max(0, min(n_bins - 1, idx))
    pmf_bin = max(1e-6, float(arr[idx + 1] - arr[idx]))
    uniform_bin = 1.0 / n_bins
    return math.log(pmf_bin / uniform_bin)


def fit_extremizing_alpha(
    probs: Sequence[float],
    outcomes: Sequence[int],
    alpha_grid: Optional[Iterable[float]] = None,
) -> Tuple[float, float]:
    """Grid-search optimal Platt/Neyman extremizing alpha maximizing mean log score."""
    if alpha_grid is None:
        alpha_grid = np.linspace(0.60, 2.40, 91)
    best_alpha = 1.0
    best_score = -1e18
    for a in alpha_grid:
        score = float(
            np.mean(
                [
                    log_score(extremize_probability(p, alpha=float(a)), y)
                    for p, y in zip(probs, outcomes)
                ]
            )
        )
        if score > best_score:
            best_score = score
            best_alpha = float(a)
    return round(best_alpha, 4), round(best_score, 6)
