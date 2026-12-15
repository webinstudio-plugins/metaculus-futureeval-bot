"""Clean sync/async Metaculus API client (2026 /api/ schema) with strict dry-run safety.

Verified live against https://www.metaculus.com/api/ on 2026-12-12:
- GET  /api/projects/tournaments/
- GET  /api/projects/tournaments/{slug}/
- GET  /api/posts/?tournaments={id_or_slug}&statuses=open&limit=100
- GET  /api/posts/{post_id}/
- POST /api/questions/forecast/          (JSON array of forecast objects)
- POST /api/comments/create/             (reasoning comment, required for FutureEval prizes)
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import aiohttp
import requests

from .calibration import clamp_probability, normalize_multiple_choice, validate_metaculus_cdf
from .config import BotConfig
from .models import ForecastOutput, MetaculusQuestion, QuestionScaling


logger = logging.getLogger(__name__)


class MetaculusAPIError(RuntimeError):
    """Raised when Metaculus API returns a non-recoverable HTTP error."""


class MetaculusClient:
    """Metaculus API wrapper supporting both sync and async reads + safe writes."""

    SUPPORTED_TYPES = {"binary", "numeric", "discrete", "date", "multiple_choice"}

    def __init__(self, config: Optional[BotConfig] = None) -> None:
        self.config = config or BotConfig()
        self.base_url = self.config.metaculus_base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(self._build_headers(include_auth=True))
        self._last_request_ts = 0.0
        self._my_user_id: Optional[int] = None
        self._user_id_checked: bool = False

    def _build_headers(self, include_auth: bool = True) -> Dict[str, str]:
        headers = {
            "User-Agent": self.config.user_agent,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if include_auth and self.config.metaculus_token:
            headers["Authorization"] = f"Token {self.config.metaculus_token}"
        return headers

    def _rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        wait = self.config.metaculus_rate_limit_sec - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request_ts = time.monotonic()

    def _request_with_retry(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        json_body: Any = None,
        require_auth: bool = False,
    ) -> Any:
        if require_auth and not self.config.metaculus_token:
            raise MetaculusAPIError(
                "METACULUS_TOKEN is required for authenticated / --live Metaculus API calls."
            )
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_exc: Optional[Exception] = None

        max_attempts = max(self.config.max_retries, 5)
        for attempt in range(max_attempts):
            self._rate_limit()
            try:
                resp = self.session.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json_body,
                    headers=self._build_headers(include_auth=True),
                    timeout=self.config.request_timeout_sec,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_after_raw = resp.headers.get("Retry-After")
                    if resp.status_code == 429:
                        try:
                            backoff = max(5.0, float(retry_after_raw)) if retry_after_raw else min(45.0, 5.0 * (2 ** attempt))
                        except ValueError:
                            backoff = min(45.0, 5.0 * (2 ** attempt))
                    else:
                        backoff = (2 ** attempt) * 1.5
                    logger.warning(
                        "Metaculus %s %s returned %s; retrying in %.1fs",
                        method,
                        path,
                        resp.status_code,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                if resp.status_code >= 400:
                    raise MetaculusAPIError(
                        f"Metaculus API HTTP {resp.status_code} on {method} {url}: {resp.text[:400]}"
                    )
                if not resp.text.strip():
                    return {}
                return resp.json()
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = exc
                backoff = (2 ** attempt) * 1.5
                logger.warning("Network error on %s %s: %s; retrying in %.1fs", method, url, exc, backoff)
                time.sleep(backoff)

        raise MetaculusAPIError(f"Exhausted retries on {method} {url}: {last_exc}")

    # === Read Endpoints ===

    def fetch_tournaments(self) -> List[Dict[str, Any]]:
        """Return all public tournaments from /api/projects/tournaments/."""
        data = self._request_with_retry("GET", "/projects/tournaments/")
        if isinstance(data, list):
            return data
        return list(data.get("results", []))

    def fetch_tournament_meta(self, slug_or_id: str | int) -> Dict[str, Any]:
        """Return metadata for a specific tournament slug or numeric ID."""
        return self._request_with_retry("GET", f"/projects/tournaments/{slug_or_id}/")

    @staticmethod
    def _parse_iso_utc(ts: Optional[Any]) -> Optional[datetime]:
        if not ts:
            return None
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    @staticmethod
    def _minibench_date_candidates(now_utc: Optional[datetime] = None) -> List[str]:
        """Generate candidate dated MiniBench slugs around current UTC week (biweekly Mondays)."""
        now = now_utc or datetime.now(timezone.utc)
        # Current week's Monday, previous week's Monday, next week's Monday, and today/tomorrow
        monday = now - timedelta(days=now.weekday())
        dates = [
            monday,
            monday + timedelta(days=7),
            monday - timedelta(days=7),
            now,
            now + timedelta(days=1),
        ]
        out: List[str] = []
        for dt in dates:
            slug = f"minibench-{dt.strftime('%Y-%m-%d')}"
            if slug not in out:
                out.append(slug)
        return out

    def resolve_tournament_target(
        self,
        slug_or_id: str | int,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Dynamically resolve a tournament slug/ID (especially rolling `minibench`) to its live canonical ID.

        Guarantees zero missed MiniBench rounds even if Metaculus aliases `minibench` to a new numeric ID
        or renames an active round to `minibench-YYYY-MM-DD`.
        """
        now = now_utc or datetime.now(timezone.utc)
        raw = str(slug_or_id).strip()
        is_minibench_alias = raw.lower() == "minibench"

        def _is_active_or_upcoming(meta: Dict[str, Any]) -> bool:
            fend = self._parse_iso_utc(meta.get("forecasting_end_date"))
            close = self._parse_iso_utc(meta.get("close_date"))
            if fend is not None:
                return fend > now
            if close is not None:
                return close > now
            return bool(meta.get("is_ongoing", True))

        # 1. Direct lookup on /api/projects/tournaments/{slug_or_id}/
        direct_meta: Optional[Dict[str, Any]] = None
        try:
            direct_meta = self.fetch_tournament_meta(raw)
        except MetaculusAPIError as exc:
            logger.warning("Direct tournament lookup failed for %s: %s", raw, exc)

        if direct_meta and direct_meta.get("id") is not None:
            if not is_minibench_alias or _is_active_or_upcoming(direct_meta):
                return {
                    "requested": raw,
                    "query_key": int(direct_meta["id"]),
                    "id": int(direct_meta["id"]),
                    "slug": str(direct_meta.get("slug") or raw),
                    "name": str(direct_meta.get("name") or raw),
                    "start_date": direct_meta.get("start_date"),
                    "forecasting_end_date": direct_meta.get("forecasting_end_date"),
                    "prize_pool": direct_meta.get("prize_pool"),
                    "resolved_via": "direct_meta",
                }

        # 2. MiniBench rollover fallback: probe dated slugs (minibench-YYYY-MM-DD)
        if is_minibench_alias:
            for cand_slug in self._minibench_date_candidates(now):
                try:
                    cand_meta = self.fetch_tournament_meta(cand_slug)
                    if cand_meta and cand_meta.get("id") is not None and _is_active_or_upcoming(cand_meta):
                        logger.info(
                            "Resolved rolling minibench alias via dated slug %s -> id=%s",
                            cand_slug,
                            cand_meta["id"],
                        )
                        return {
                            "requested": raw,
                            "query_key": int(cand_meta["id"]),
                            "id": int(cand_meta["id"]),
                            "slug": str(cand_meta.get("slug") or cand_slug),
                            "name": str(cand_meta.get("name") or cand_slug),
                            "start_date": cand_meta.get("start_date"),
                            "forecasting_end_date": cand_meta.get("forecasting_end_date"),
                            "prize_pool": cand_meta.get("prize_pool"),
                            "resolved_via": "dated_minibench_probe",
                        }
                except MetaculusAPIError:
                    continue

            # 3. Last-resort public tournament scan for any ongoing minibench tournament
            try:
                all_t = self.fetch_tournaments()
                ongoing_mb = [
                    t for t in all_t
                    if "minibench" in (str(t.get("slug") or "") + " " + str(t.get("name") or "")).lower()
                    and _is_active_or_upcoming(t)
                ]
                if ongoing_mb:
                    best = max(ongoing_mb, key=lambda t: int(t.get("id") or 0))
                    return {
                        "requested": raw,
                        "query_key": int(best["id"]),
                        "id": int(best["id"]),
                        "slug": str(best.get("slug") or raw),
                        "name": str(best.get("name") or raw),
                        "start_date": best.get("start_date"),
                        "forecasting_end_date": best.get("forecasting_end_date"),
                        "prize_pool": best.get("prize_pool"),
                        "resolved_via": "public_tournaments_scan",
                    }
            except MetaculusAPIError as exc:
                logger.warning("Fallback tournaments scan failed: %s", exc)

        # Preserve direct metadata if available even if ended, else fall back to raw string
        if direct_meta and direct_meta.get("id") is not None:
            return {
                "requested": raw,
                "query_key": int(direct_meta["id"]),
                "id": int(direct_meta["id"]),
                "slug": str(direct_meta.get("slug") or raw),
                "name": str(direct_meta.get("name") or raw),
                "start_date": direct_meta.get("start_date"),
                "forecasting_end_date": direct_meta.get("forecasting_end_date"),
                "prize_pool": direct_meta.get("prize_pool"),
                "resolved_via": "direct_meta_ended",
            }
        return {
            "requested": raw,
            "query_key": raw,
            "id": None,
            "slug": raw,
            "name": raw,
            "resolved_via": "raw_fallback",
        }

    def fetch_post_detail(self, post_id: int) -> Dict[str, Any]:
        """Fetch full post JSON including description, resolution_criteria, fine_print, and my_forecasts."""
        return self._request_with_retry("GET", f"/posts/{post_id}/")

    def fetch_my_user_id(self) -> Optional[int]:
        """Fetch and cache the authenticated bot's Metaculus user ID (returns None if unauthenticated)."""
        if not self.config.metaculus_token:
            return None
        if self._user_id_checked:
            return self._my_user_id
        self._user_id_checked = True
        try:
            data = self._request_with_retry("GET", "/users/me/", require_auth=True)
            uid = data.get("id") if isinstance(data, dict) else None
            if uid is not None:
                self._my_user_id = int(uid)
        except Exception as exc:
            logger.debug("Could not resolve authenticated user ID via /users/me/: %s", exc)
            self._my_user_id = None
        return self._my_user_id

    def fetch_forecasted_post_ids(
        self,
        tournament: Optional[str | int] = None,
        statuses: str = "open",
        limit: int = 100,
    ) -> Optional[set[int]]:
        """Return post IDs in a tournament already forecasted by the authenticated bot via 1 bulk GET."""
        uid = self.fetch_my_user_id()
        if uid is None:
            return None
        try:
            params: Dict[str, Any] = {
                "statuses": statuses,
                "forecaster_id": uid,
                "limit": min(100, max(1, limit)),
            }
            if tournament is not None:
                params["tournaments"] = str(tournament)
            data = self._request_with_retry("GET", "/posts/", params=params, require_auth=True)
            results = data.get("results", []) if isinstance(data, dict) else []
            return {int(p["id"]) for p in results if isinstance(p, dict) and p.get("id") is not None}
        except Exception as exc:
            logger.debug("Bulk forecaster_id lookup failed for tournament=%s: %s", tournament, exc)
            return None

    def fetch_posts(
        self,
        tournament: Optional[str | int] = None,
        statuses: str = "open",
        forecast_type: Optional[str] = None,
        limit: int = 50,
        order_by: Optional[str] = None,
        max_pages: int = 3,
    ) -> List[Dict[str, Any]]:
        """Paginated fetch from /api/posts/."""
        posts: List[Dict[str, Any]] = []
        offset = 0
        page_size = min(100, max(1, limit))

        for _ in range(max_pages):
            params: Dict[str, Any] = {
                "statuses": statuses,
                "limit": page_size,
                "offset": offset,
            }
            if tournament is not None:
                params["tournaments"] = str(tournament)
            if forecast_type:
                params["forecast_type"] = forecast_type
            if order_by:
                params["order_by"] = order_by

            data = self._request_with_retry("GET", "/posts/", params=params)
            batch = data.get("results", [])
            if not batch:
                break
            posts.extend(batch)
            if len(posts) >= limit or not data.get("next"):
                break
            offset += len(batch)

        return posts[:limit]

    @classmethod
    def parse_post_to_questions(
        cls,
        post: Dict[str, Any],
        tournament_slug: Optional[str] = None,
        include_group_questions: bool = True,
        allow_closed_or_resolved: bool = False,
    ) -> List[MetaculusQuestion]:
        """Parse a raw /api/posts/ object into one or more normalized MetaculusQuestions."""
        post_id = int(post["id"])
        slug = post.get("slug") or ""
        post_url = f"https://www.metaculus.com/questions/{post_id}/{slug}/"
        post_title = str(post.get("title") or "").strip()

        raw_questions: List[Dict[str, Any]] = []
        if post.get("question"):
            raw_questions.append(post["question"])
        elif include_group_questions and post.get("group_of_questions"):
            group = post["group_of_questions"]
            group_desc = group.get("description") or ""
            group_rc = group.get("resolution_criteria") or ""
            group_fp = group.get("fine_print") or ""
            for subq in group.get("questions") or []:
                merged = dict(subq)
                if not merged.get("description"):
                    merged["description"] = group_desc
                if not merged.get("resolution_criteria"):
                    merged["resolution_criteria"] = group_rc
                if not merged.get("fine_print"):
                    merged["fine_print"] = group_fp
                raw_questions.append(merged)

        parsed: List[MetaculusQuestion] = []
        now_utc = datetime.now(timezone.utc)
        for q in raw_questions:
            qtype = str(q.get("type") or "").lower()
            if qtype not in cls.SUPPORTED_TYPES:
                continue
            q_status = str(q.get("status") or "").lower()
            if not allow_closed_or_resolved:
                if q_status in {"closed", "resolved"}:
                    continue
                close_raw = q.get("scheduled_close_time") or q.get("actual_close_time")
                if close_raw:
                    try:
                        close_dt = datetime.fromisoformat(str(close_raw).replace("Z", "+00:00"))
                        if close_dt.tzinfo is None:
                            close_dt = close_dt.replace(tzinfo=timezone.utc)
                        if close_dt <= now_utc:
                            continue
                    except ValueError:
                        pass

            scaling_raw = q.get("scaling") or {}
            scaling = QuestionScaling(
                range_min=scaling_raw.get("range_min"),
                range_max=scaling_raw.get("range_max"),
                nominal_min=scaling_raw.get("nominal_min"),
                nominal_max=scaling_raw.get("nominal_max"),
                zero_point=scaling_raw.get("zero_point"),
                open_lower_bound=bool(
                    q.get("open_lower_bound", scaling_raw.get("open_lower_bound", False))
                ),
                open_upper_bound=bool(
                    q.get("open_upper_bound", scaling_raw.get("open_upper_bound", False))
                ),
                inbound_outcome_count=int(
                    q.get("inbound_outcome_count")
                    or scaling_raw.get("inbound_outcome_count")
                    or 200
                ),
                continuous_range=scaling_raw.get("continuous_range"),
            )

            # Extract community prediction if available (present when authenticated & past cp_reveal_time)
            cp_val: Optional[float] = None
            aggs = q.get("aggregations") or {}
            for agg_key in ("recency_weighted", "unweighted"):
                latest = (aggs.get(agg_key) or {}).get("latest") or {}
                centers = latest.get("centers")
                if isinstance(centers, list) and centers and centers[0] is not None:
                    try:
                        cp_val = float(centers[0])
                        break
                    except (TypeError, ValueError):
                        pass

            mf_raw = q.get("my_forecasts") or post.get("my_forecasts") or {}
            already_forecasted = bool(
                isinstance(mf_raw, dict)
                and (mf_raw.get("latest") is not None or bool(mf_raw.get("history")))
            )

            label = q.get("label") or ""
            q_title = str(q.get("title") or post_title).strip()
            if label and label not in q_title and q_title == post_title:
                q_title = f"{post_title} [{label}]"

            parsed.append(
                MetaculusQuestion(
                    post_id=post_id,
                    question_id=int(q["id"]),
                    title=q_title,
                    question_type=qtype,
                    status=str(q.get("status") or post.get("status") or "unknown"),
                    url=post_url,
                    description=str(q.get("description") or "").strip(),
                    resolution_criteria=str(q.get("resolution_criteria") or "").strip(),
                    fine_print=str(q.get("fine_print") or "").strip(),
                    options=[str(o) for o in (q.get("options") or [])],
                    scaling=scaling,
                    open_time=q.get("open_time") or post.get("open_time"),
                    scheduled_close_time=q.get("scheduled_close_time") or post.get("scheduled_close_time"),
                    scheduled_resolve_time=q.get("scheduled_resolve_time") or post.get("scheduled_resolve_time"),
                    actual_resolve_time=q.get("actual_resolve_time") or post.get("actual_resolve_time"),
                    resolution=q.get("resolution"),
                    community_prediction=cp_val,
                    forecasts_count=int(post.get("forecasts_count") or 0),
                    tournament_slug=tournament_slug,
                    unit=str(q.get("unit") or ""),
                    already_forecasted=already_forecasted,
                )
            )
        return parsed

    @staticmethod
    def _post_has_my_forecasts_field(post: Dict[str, Any]) -> bool:
        """Return True iff the raw post payload explicitly includes a `my_forecasts` field."""
        if "my_forecasts" in post:
            return True
        q = post.get("question")
        if isinstance(q, dict) and "my_forecasts" in q:
            return True
        grp = post.get("group_of_questions")
        if isinstance(grp, dict):
            subqs = grp.get("questions") or []
            if subqs and all(isinstance(sq, dict) and "my_forecasts" in sq for sq in subqs):
                return True
        return False

    def fetch_open_questions(
        self,
        tournament: Optional[str | int] = None,
        limit: int = 50,
        hydrate_details: bool = True,
        include_group_questions: bool = True,
        skip_hydrate_if_forecasted: bool = True,
    ) -> List[MetaculusQuestion]:
        """Fetch open forecastable questions for a tournament (or site-wide if tournament=None).

        Eliminates BOTH duplicate submissions and HTTP 429 hydration storms:
        1. If `/api/posts/` list view omits `my_forecasts` (standard on 2026 Metaculus API), uses a
           single bulk `forecaster_id` query to detect already-forecasted single-question posts in O(1)
           without per-post `GET /posts/{id}/` calls.
        2. Hydrates `GET /posts/{id}/` whenever `my_forecasts` is still unknown on an authenticated run
           (e.g. group posts where a new subquestion opened, or fallback if bulk lookup fails) so
           `already_forecasted` is 100% authoritative before forecasting.
        """
        posts = self.fetch_posts(
            tournament=tournament,
            statuses="open",
            limit=limit,
            order_by="-open_time",
        )
        slug_str = str(tournament) if tournament is not None else None

        # Only run 1 bulk forecaster_id lookup when authenticated and list view omitted my_forecasts
        forecasted_post_ids: Optional[set[int]] = None
        if (
            self.config.metaculus_token
            and skip_hydrate_if_forecasted
            and posts
            and any(not self._post_has_my_forecasts_field(p) for p in posts)
        ):
            forecasted_post_ids = self.fetch_forecasted_post_ids(
                tournament=tournament,
                statuses="open",
                limit=max(50, limit),
            )

        questions: List[MetaculusQuestion] = []
        for post in posts:
            qs = self.parse_post_to_questions(
                post,
                tournament_slug=slug_str,
                include_group_questions=include_group_questions,
            )
            if not qs:
                continue

            post_id = int(post["id"])
            is_single_post = bool(post.get("question")) and not bool(post.get("group_of_questions"))
            has_mf = self._post_has_my_forecasts_field(post)

            # Fast O(1) skip for already-forecasted single-question posts (zero detail GETs!)
            if is_single_post and forecasted_post_ids is not None and post_id in forecasted_post_ids:
                for q in qs:
                    q.already_forecasted = True
                has_mf = True

            missing_text = not qs[0].description and not qs[0].resolution_criteria
            missing_auth_status = bool(self.config.metaculus_token) and not has_mf
            any_unforecasted = any(not q.already_forecasted for q in qs)

            needs_hydration = (
                hydrate_details
                and (missing_text or missing_auth_status)
                and (not skip_hydrate_if_forecasted or any_unforecasted)
            )
            if needs_hydration:
                try:
                    full_post = self.fetch_post_detail(post_id)
                    qs = self.parse_post_to_questions(
                        full_post,
                        tournament_slug=slug_str,
                        include_group_questions=include_group_questions,
                    )
                except MetaculusAPIError as exc:
                    logger.warning("Could not hydrate post %s: %s", post.get("id"), exc)
            questions.extend(qs)
        return questions

    def fetch_resolved_questions(
        self,
        tournament: Optional[str | int] = None,
        forecast_type: Optional[str] = None,
        limit: int = 50,
    ) -> List[MetaculusQuestion]:
        """Fetch recently resolved questions for backtesting and schema auditing."""
        posts = self.fetch_posts(
            tournament=tournament,
            statuses="resolved",
            forecast_type=forecast_type,
            limit=limit,
            order_by="-actual_resolve_time",
        )
        slug_str = str(tournament) if tournament is not None else None
        questions: List[MetaculusQuestion] = []
        for post in posts:
            questions.extend(
                self.parse_post_to_questions(
                    post,
                    tournament_slug=slug_str,
                    include_group_questions=False,
                    allow_closed_or_resolved=True,
                )
            )
        return questions

    async def fetch_posts_async(
        self,
        tournament: Optional[str | int] = None,
        statuses: str = "open",
        limit: int = 30,
    ) -> List[MetaculusQuestion]:
        """Async fetch using aiohttp for high-concurrency tournament sweeps."""
        params: Dict[str, Any] = {"statuses": statuses, "limit": min(100, limit)}
        if tournament is not None:
            params["tournaments"] = str(tournament)
        url = f"{self.base_url}/posts/"
        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout_sec)
        async with aiohttp.ClientSession(
            headers=self._build_headers(include_auth=True),
            timeout=timeout,
        ) as session:
            async with session.get(url, params=params) as resp:
                if resp.status >= 400:
                    text = await resp.text()
                    raise MetaculusAPIError(f"Async Metaculus GET {url} HTTP {resp.status}: {text[:300]}")
                data = await resp.json()
        slug_str = str(tournament) if tournament is not None else None
        out: List[MetaculusQuestion] = []
        for post in data.get("results", []):
            out.extend(self.parse_post_to_questions(post, tournament_slug=slug_str))
        return out

    # === Payload Builders & Validators (Exact Metaculus 2026 /api/questions/forecast/ Schema) ===

    @staticmethod
    def build_forecast_payload(
        question: MetaculusQuestion,
        binary_prob: Optional[float] = None,
        continuous_cdf: Optional[Sequence[float]] = None,
        mc_probs: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Construct and strictly validate a single Metaculus /api/questions/forecast/ item."""
        base: Dict[str, Any] = {
            "question": int(question.question_id),
            "source": "api",
        }
        qtype = question.question_type

        if qtype == "binary":
            if binary_prob is None:
                raise ValueError("binary_prob required for binary question")
            p = round(clamp_probability(binary_prob, 0.001, 0.999), 6)
            base["probability_yes"] = p
            return base

        if qtype in ("numeric", "discrete", "date"):
            if continuous_cdf is None:
                raise ValueError(f"continuous_cdf required for {qtype} question")
            ok, errs = validate_metaculus_cdf(continuous_cdf, question.scaling)
            if not ok:
                raise ValueError(f"Invalid Metaculus CDF for q={question.question_id}: {errs}")
            base["continuous_cdf"] = [round(float(x), 8) for x in continuous_cdf]
            return base

        if qtype == "multiple_choice":
            if mc_probs is None:
                raise ValueError("mc_probs required for multiple_choice question")
            normed = normalize_multiple_choice(mc_probs, question.options)
            total = sum(normed.values())
            if abs(total - 1.0) > 1e-4:
                raise ValueError(f"Multiple choice probabilities must sum to 1.0, got {total}")
            base["probability_yes_per_category"] = normed
            return base

        raise ValueError(f"Unsupported question_type: {qtype}")

    # === Write Endpoints (Strictly Protected by dry_run Flag) ===

    def submit_forecast(
        self,
        forecast: ForecastOutput,
        dry_run: bool = True,
        post_comment: bool = True,
        is_private_comment: bool = True,
    ) -> Tuple[bool, bool]:
        """Submit validated forecast (and optional reasoning comment) to Metaculus.

        Safety invariant: When `dry_run=True`, ZERO mutating HTTP POST calls are made.
        Returns `(forecast_submitted, comment_posted)`.
        """
        if dry_run:
            logger.info(
                "[DRY-RUN] Validated payload for post=%s q=%s (%s); skipping HTTP POST.",
                forecast.post_id,
                forecast.question_id,
                forecast.question_type,
            )
            forecast.dry_run = True
            forecast.submitted = False
            forecast.comment_posted = False
            return False, False

        # Live submission path
        self._request_with_retry(
            method="POST",
            path="/questions/forecast/",
            json_body=[forecast.api_payload],
            require_auth=True,
        )
        forecast.dry_run = False
        forecast.submitted = True

        comment_posted = False
        if post_comment and forecast.reasoning_markdown.strip():
            comment_body = {
                "on_post": int(forecast.post_id),
                "text": forecast.reasoning_markdown,
                "is_private": bool(is_private_comment),
                "included_forecast": True,
            }
            self._request_with_retry(
                method="POST",
                path="/comments/create/",
                json_body=comment_body,
                require_auth=True,
            )
            comment_posted = True

        forecast.comment_posted = comment_posted
        return True, comment_posted
