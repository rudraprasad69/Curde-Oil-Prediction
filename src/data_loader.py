"""EIA API v2 physical-market data loader with local SQLite caching.

Fetches U.S. commercial crude stocks (``WCESTUS1``), Cushing, OK hub
inventories (``W_EPC0_SAX_YCUOK_MBBL``), Strategic Petroleum Reserve levels
(``WCSSTUS1``), and official monthly Short-Term Energy Outlook WTI crude
forecasts (``WTIPUUS``), computes 5-year seasonal inventory z-scores and SPR
weekly/monthly deltas, and benchmarks ``forecasted_price`` from
``/api/get_predictions`` against the EIA STEO consensus.
"""

from __future__ import annotations

import io
import json
import math
import os
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
DEFAULT_CACHE_DB = os.path.join(_PROJECT_ROOT, "data", "eia_cache.db")
DEFAULT_CACHE_TTL_SECONDS = 6 * 3600  # 6 hours

EIA_WSTK_URL = "https://api.eia.gov/v2/petroleum/stoc/wstk/data/"
EIA_STEO_URL = "https://api.eia.gov/v2/steo/data/"

SERIES_COMMERCIAL = "WCESTUS1"
SERIES_CUSHING = "W_EPC0_SAX_YCUOK_MBBL"
SERIES_SPR = "WCSSTUS1"
SERIES_STEO_WTI = "WTIPUUS"

HttpJsonFetcher = Callable[[str, float], Dict[str, Any]]


class EiaServiceError(RuntimeError):
    """Raised when live EIA API v2 data cannot be fetched and no fallback is permitted."""


def _default_http_json_fetcher(url: str, timeout: float = 12.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "CrudeOilForecast/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise EiaServiceError(f"EIA API HTTP {exc.code}: {detail[:200]}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise EiaServiceError(f"EIA API request failed: {exc}") from exc

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise EiaServiceError("EIA API returned invalid JSON.") from exc

    if not isinstance(parsed, dict):
        raise EiaServiceError("Unexpected EIA API response shape.")
    if "error" in parsed:
        raise EiaServiceError(f"EIA API error: {parsed['error']}")
    return parsed


class EiaCacheStore:
    """Lightweight SQLite key-value cache for EIA API v2 JSON responses."""

    def __init__(self, db_path: str = DEFAULT_CACHE_DB) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS eia_cache (
                        cache_key TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        fetched_at REAL NOT NULL
                    )
                    """
                )

    def get(
        self, key: str, ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Return ``(payload, is_fresh)`` from cache, or ``(None, False)``."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT payload_json, fetched_at FROM eia_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None, False
        payload_json, fetched_at = row
        is_fresh = (time.time() - float(fetched_at)) <= ttl_seconds
        try:
            return json.loads(payload_json), is_fresh
        except json.JSONDecodeError:
            return None, False

    def set(self, key: str, payload: Mapping[str, Any]) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO eia_cache (cache_key, payload_json, fetched_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        fetched_at = excluded.fetched_at
                    """,
                    (key, json.dumps(payload), time.time()),
                )


def _build_weekly_stock_url(series_id: str, api_key: str, length: int = 330) -> str:
    params = [
        ("api_key", api_key),
        ("frequency", "weekly"),
        ("data[0]", "value"),
        ("facets[series][]", series_id),
        ("sort[0][column]", "period"),
        ("sort[0][direction]", "desc"),
        ("offset", "0"),
        ("length", str(length)),
    ]
    return f"{EIA_WSTK_URL}?{urllib.parse.urlencode(params)}"


def _build_steo_url(api_key: str, length: int = 48) -> str:
    params = [
        ("api_key", api_key),
        ("frequency", "monthly"),
        ("data[0]", "value"),
        ("facets[seriesId][]", SERIES_STEO_WTI),
        ("sort[0][column]", "period"),
        ("sort[0][direction]", "desc"),
        ("offset", "0"),
        ("length", str(length)),
    ]
    return f"{EIA_STEO_URL}?{urllib.parse.urlencode(params)}"


def _parse_eia_rows(payload: Mapping[str, Any]) -> List[Tuple[str, float]]:
    """Extract sorted ascending ``(period, float_value)`` records from EIA v2 payload."""
    rows = payload.get("response", {}).get("data", [])
    parsed: List[Tuple[str, float]] = []
    for item in rows:
        if not isinstance(item, Mapping):
            continue
        period = str(item.get("period") or "").strip()
        raw_val = item.get("value")
        if not period or raw_val is None or raw_val == "":
            continue
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            parsed.append((period, fval))
    parsed.sort(key=lambda x: x[0])
    return parsed


def _week_distance(w1: int, w2: int) -> int:
    diff = abs(w1 - w2)
    return min(diff, 52 - diff)


def _compute_weekly_inventory_stats(
    series_id: str,
    records: Sequence[Tuple[str, float]],
) -> Dict[str, Any]:
    """Compute level, weekly/monthly deltas, and 5-year seasonal z-score."""
    if not records:
        raise ValueError(f"No inventory observations for {series_id}.")

    latest_period, latest_val = records[-1]
    prev_1w_val = records[-2][1] if len(records) >= 2 else latest_val
    prev_4w_val = records[-5][1] if len(records) >= 5 else records[0][1]

    weekly_change = latest_val - prev_1w_val
    monthly_change = latest_val - prev_4w_val

    latest_dt = date.fromisoformat(latest_period[:10])
    latest_week = latest_dt.isocalendar().week

    # Collect prior 5-year observations in the matching seasonal week (+/- 1 week)
    seasonal_vals: List[float] = []
    for period, val in records[:-1]:
        try:
            obs_dt = date.fromisoformat(period[:10])
        except ValueError:
            continue
        days_ago = (latest_dt - obs_dt).days
        if 180 <= days_ago <= 5 * 366 and _week_distance(obs_dt.isocalendar().week, latest_week) <= 1:
            seasonal_vals.append(val)

    if len(seasonal_vals) < 3:
        seasonal_vals = [
            val
            for period, val in records[:-1]
            if 180 <= (latest_dt - date.fromisoformat(period[:10])).days <= 5 * 366
        ]
    if not seasonal_vals:
        seasonal_vals = [val for _, val in records[:-1]] or [latest_val]

    mean_5y = sum(seasonal_vals) / len(seasonal_vals)
    if len(seasonal_vals) >= 2:
        var_5y = sum((x - mean_5y) ** 2 for x in seasonal_vals) / (len(seasonal_vals) - 1)
        std_5y = math.sqrt(max(0.0, var_5y))
    else:
        std_5y = 0.0

    diff_5y = latest_val - mean_5y
    diff_5y_pct = (diff_5y / mean_5y * 100.0) if mean_5y != 0 else 0.0
    z_score = (diff_5y / std_5y) if std_5y > 1e-9 else 0.0

    if z_score > 0.5:
        seasonal_status = "surplus"
    elif z_score < -0.5:
        seasonal_status = "deficit"
    else:
        seasonal_status = "balanced"

    return {
        "series_id": series_id,
        "period": latest_period[:10],
        "level_mbbl": round(latest_val, 2),
        "level_mmbbl": round(latest_val / 1000.0, 2),
        "weekly_change_mbbl": round(weekly_change, 2),
        "monthly_change_mbbl": round(monthly_change, 2),
        "seasonal_5y_mean_mbbl": round(mean_5y, 2),
        "seasonal_5y_diff_mbbl": round(diff_5y, 2),
        "seasonal_5y_diff_pct": round(diff_5y_pct, 2),
        "seasonal_z_score": round(z_score, 4),
        "seasonal_status": seasonal_status,
        "seasonal_sample_count": len(seasonal_vals),
    }


def _cushing_storage_signal(cushing_stats: Mapping[str, Any]) -> str:
    wk = float(cushing_stats["weekly_change_mbbl"])
    z = float(cushing_stats["seasonal_z_score"])
    if wk < 0:
        return "Bullish Draw (Deficit)" if z < -0.5 else "Bullish Draw"
    if wk > 0:
        return "Bearish Build (Surplus)" if z > 0.5 else "Bearish Build"
    return "Neutral / Unchanged"


def _build_fallback_snapshot(target_month: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Build deterministic reference EIA-shaped series when live API is offline."""
    end_dt = date(2025, 7, 25)
    weeks = 315

    def make_weekly(base: float, amp: float, drift_per_week: float, latest_delta: float) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for i in range(weeks):
            dt = end_dt - timedelta(days=7 * (weeks - 1 - i))
            seasonal = amp * math.sin(2.0 * math.pi * (dt.timetuple().tm_yday / 365.25))
            val = base + seasonal + drift_per_week * i
            if i == weeks - 1:
                val = (base + seasonal + drift_per_week * (i - 1)) + latest_delta
            rows.append({"period": dt.isoformat(), "value": round(val, 1)})
        rows.reverse()
        return rows

    steo_month = target_month or "2025-08"
    return {
        SERIES_COMMERCIAL: {"response": {"data": make_weekly(432000.0, 14000.0, -35.0, -3200.0)}},
        SERIES_CUSHING: {"response": {"data": make_weekly(33500.0, 3500.0, -32.0, -1150.0)}},
        SERIES_SPR: {"response": {"data": make_weekly(385000.0, 200.0, 60.0, 450.0)}},
        SERIES_STEO_WTI: {
            "response": {
                "data": [
                    {"period": steo_month, "value": 66.50},
                    {"period": "2025-07", "value": 67.20},
                    {"period": "2025-06", "value": 65.80},
                ]
            }
        },
    }


def _fetch_series_cached(
    cache_key: str,
    url: str,
    cache: EiaCacheStore,
    fetcher: HttpJsonFetcher,
    ttl_seconds: float,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Fetch an EIA JSON payload with fresh cache hit or stale fallback on failure."""
    cached_payload, is_fresh = cache.get(cache_key, ttl_seconds=ttl_seconds)
    if cached_payload is not None and is_fresh:
        return cached_payload, "cache_hit"

    try:
        live_payload = fetcher(url, 12.0)
        cache.set(cache_key, live_payload)
        return live_payload, "live_fetched"
    except EiaServiceError:
        if cached_payload is not None:
            return cached_payload, "stale_cache_fallback"
        return None, "unavailable"


def get_eia_fundamentals(
    forecasted_price: float,
    *,
    next_forecast_date: Optional[str] = None,
    api_key: Optional[str] = None,
    cache_db_path: str = DEFAULT_CACHE_DB,
    ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    http_fetcher: Optional[HttpJsonFetcher] = None,
    allow_fallback: bool = True,
) -> Dict[str, Any]:
    """Load EIA physical-market data, compute seasonal z-scores, and compare vs LSTM."""
    lstm_price = float(forecasted_price)
    if not math.isfinite(lstm_price):
        raise ValueError(f"'forecasted_price' must be finite, got {forecasted_price!r}")

    key = api_key or os.environ.get("EIA_API_KEY") or "DEMO_KEY"
    fetcher = http_fetcher or _default_http_json_fetcher
    cache = EiaCacheStore(db_path=cache_db_path)

    target_month = next_forecast_date[:7] if next_forecast_date else None
    series_urls = {
        SERIES_COMMERCIAL: _build_weekly_stock_url(SERIES_COMMERCIAL, key),
        SERIES_CUSHING: _build_weekly_stock_url(SERIES_CUSHING, key),
        SERIES_SPR: _build_weekly_stock_url(SERIES_SPR, key),
        SERIES_STEO_WTI: _build_steo_url(key),
    }

    raw_payloads: Dict[str, Dict[str, Any]] = {}
    statuses: Dict[str, str] = {}
    missing_series: List[str] = []

    for sid, url in series_urls.items():
        payload, st = _fetch_series_cached(
            f"eia_v2:{sid}", url, cache, fetcher, ttl_seconds
        )
        statuses[sid] = st
        if payload is None:
            missing_series.append(sid)
        else:
            raw_payloads[sid] = payload

    is_live = not missing_series and any(
        st in {"live_fetched", "cache_hit"} for st in statuses.values()
    )
    notice: Optional[str] = None

    if missing_series:
        if not allow_fallback:
            raise EiaServiceError(
                f"Failed to retrieve live EIA series ({', '.join(missing_series)}) and fallback is disabled."
            )
        fallback = _build_fallback_snapshot(target_month=target_month)
        for sid in missing_series:
            raw_payloads[sid] = fallback[sid]
            statuses[sid] = "reference_fallback"
        is_live = False
        notice = (
            "Live EIA API v2 unavailable or rate-limited; displaying reference snapshot. "
            "Set EIA_API_KEY for live updates."
        )

    commercial_stats = _compute_weekly_inventory_stats(
        SERIES_COMMERCIAL, _parse_eia_rows(raw_payloads[SERIES_COMMERCIAL])
    )
    cushing_stats = _compute_weekly_inventory_stats(
        SERIES_CUSHING, _parse_eia_rows(raw_payloads[SERIES_CUSHING])
    )
    cushing_stats["storage_signal"] = _cushing_storage_signal(cushing_stats)

    spr_records = _parse_eia_rows(raw_payloads[SERIES_SPR])
    if not spr_records:
        raise ValueError("No SPR observations returned by EIA.")
    spr_period, spr_level = spr_records[-1]
    spr_prev_1w = spr_records[-2][1] if len(spr_records) >= 2 else spr_level
    spr_prev_4w = spr_records[-5][1] if len(spr_records) >= 5 else spr_records[0][1]
    spr_delta = {
        "series_id": SERIES_SPR,
        "period": spr_period[:10],
        "level_mbbl": round(spr_level, 2),
        "level_mmbbl": round(spr_level / 1000.0, 2),
        "weekly_delta_mbbl": round(spr_level - spr_prev_1w, 2),
        "monthly_delta_mbbl": round(spr_level - spr_prev_4w, 2),
    }

    steo_records = _parse_eia_rows(raw_payloads[SERIES_STEO_WTI])
    if not steo_records:
        raise ValueError("No STEO WTI forecast observations returned by EIA.")

    selected_steo = steo_records[-1]
    if target_month:
        exact = [rec for rec in steo_records if rec[0][:7] == target_month]
        if exact:
            selected_steo = exact[-1]

    steo_period, steo_price = selected_steo
    spread_usd = lstm_price - steo_price
    spread_pct = (spread_usd / steo_price * 100.0) if steo_price != 0 else 0.0
    if spread_pct > 2.0:
        spread_signal = "Bullish vs. EIA STEO"
    elif spread_pct < -2.0:
        spread_signal = "Bearish vs. EIA STEO"
    else:
        spread_signal = "Aligned with EIA STEO"

    lstm_vs_steo_spread = {
        "lstm_forecast_usd": round(lstm_price, 4),
        "steo_forecast_usd": round(steo_price, 4),
        "spread_usd": round(spread_usd, 4),
        "spread_pct": round(spread_pct, 2),
        "signal": spread_signal,
        "steo_period": steo_period,
        "target_period": target_month or steo_period,
    }

    return {
        "us_commercial_crude": commercial_stats,
        "cushing_ok": cushing_stats,
        "spr": spr_delta,
        "eia_steo": {
            "series_id": SERIES_STEO_WTI,
            "period": steo_period,
            "wti_forecast_usd": round(steo_price, 4),
        },
        "lstm_vs_steo_spread": lstm_vs_steo_spread,
        # Top-level summary fields matching endpoint contract
        "inventory_levels": {
            "us_commercial_mbbl": commercial_stats["level_mbbl"],
            "cushing_ok_mbbl": cushing_stats["level_mbbl"],
            "spr_mbbl": spr_delta["level_mbbl"],
        },
        "seasonal_deviation": {
            "us_commercial_z_score": commercial_stats["seasonal_z_score"],
            "us_commercial_diff_pct": commercial_stats["seasonal_5y_diff_pct"],
            "cushing_ok_z_score": cushing_stats["seasonal_z_score"],
            "cushing_ok_diff_pct": cushing_stats["seasonal_5y_diff_pct"],
        },
        "spr_delta": {
            "weekly_mbbl": spr_delta["weekly_delta_mbbl"],
            "monthly_mbbl": spr_delta["monthly_delta_mbbl"],
        },
        "cache_info": {
            "is_live": is_live,
            "data_source": "live_eia_v2" if is_live else "eia_reference_fallback",
            "series_statuses": statuses,
            "cache_db_path": cache_db_path,
            "notice": notice,
        },
    }


YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=5d&interval=1d"
_NYMEX_MONTH_CODES = "FGHJKMNQUVXZ"
MARKET_CACHE_TTL_SECONDS = 1800  # 30 minutes


class MarketDataError(EiaServiceError):
    """Raised when live commodity futures quotes cannot be fetched and fallback is disabled."""


def get_deferred_wti_symbol(ref_date: Optional[date] = None, months_ahead: int = 6) -> str:
    """Build the NYMEX 6-month deferred WTI ticker symbol (e.g., ``CLM27.NYM``)."""
    base_dt = ref_date or date.today()
    total_months = (base_dt.year * 12 + (base_dt.month - 1)) + months_ahead
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    code = _NYMEX_MONTH_CODES[target_month - 1]
    return f"CL{code}{target_year % 100:02d}.NYM"


def _default_market_http_fetcher(url: str, timeout: float = 8.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise MarketDataError(f"Market quote HTTP {exc.code}: {detail[:200]}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MarketDataError(f"Market quote request failed: {exc}") from exc

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise MarketDataError("Market quote endpoint returned invalid JSON.") from exc
    if not isinstance(parsed, dict) or not parsed.get("chart", {}).get("result"):
        raise MarketDataError("Unexpected market quote response shape.")
    return parsed


def _extract_yahoo_price(payload: Mapping[str, Any], symbol: str) -> Dict[str, Any]:
    results = payload.get("chart", {}).get("result") or []
    if not results:
        raise MarketDataError(f"Empty chart result for {symbol}")
    res = results[0]
    meta = res.get("meta") or {}
    price = meta.get("regularMarketPrice")
    if price is None:
        closes = (res.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
        valid_closes = [float(c) for c in closes if c is not None]
        if not valid_closes:
            raise MarketDataError(f"No valid price for {symbol}")
        price = valid_closes[-1]
    prev_close = meta.get("chartPreviousClose") or meta.get("previousClose") or price
    return {
        "symbol": symbol,
        "price": round(float(price), 4),
        "prev_close": round(float(prev_close), 4),
        "currency": meta.get("currency", "USD"),
    }


def fetch_commodity_quotes(
    *,
    ref_date: Optional[date] = None,
    cache_db_path: str = DEFAULT_CACHE_DB,
    ttl_seconds: float = MARKET_CACHE_TTL_SECONDS,
    http_fetcher: Optional[HttpJsonFetcher] = None,
    allow_fallback: bool = True,
    fallback_wti: float = 68.0,
) -> Dict[str, Any]:
    """Fetch WTI, Brent, RBOB gasoline, ULSD diesel, and 6-month deferred WTI quotes."""
    deferred_symbol = get_deferred_wti_symbol(ref_date=ref_date, months_ahead=6)
    tickers = {
        "wti": "CL=F",
        "brent": "BZ=F",
        "rbob": "RB=F",
        "ulsd": "HO=F",
        "deferred_6m": deferred_symbol,
    }

    fetcher = http_fetcher or _default_market_http_fetcher
    cache = EiaCacheStore(db_path=cache_db_path)

    quotes: Dict[str, Dict[str, Any]] = {}
    statuses: Dict[str, str] = {}
    missing: List[str] = []

    for key, sym in tickers.items():
        cache_key = f"market_v8:{sym}"
        cached, is_fresh = cache.get(cache_key, ttl_seconds=ttl_seconds)
        if cached is not None and is_fresh:
            try:
                quotes[key] = _extract_yahoo_price(cached, sym)
                statuses[key] = "cache_hit"
                continue
            except MarketDataError:
                pass

        url = YAHOO_CHART_URL.format(symbol=urllib.parse.quote(sym, safe="="))
        try:
            live = fetcher(url, 8.0)
            extracted = _extract_yahoo_price(live, sym)
            cache.set(cache_key, live)
            quotes[key] = extracted
            statuses[key] = "live_fetched"
        except (MarketDataError, EiaServiceError):
            if cached is not None:
                try:
                    quotes[key] = _extract_yahoo_price(cached, sym)
                    statuses[key] = "stale_cache_fallback"
                    continue
                except MarketDataError:
                    pass
            missing.append(key)

    is_live = not missing and all(
        s in {"live_fetched", "cache_hit"} for s in statuses.values()
    )
    notice: Optional[str] = None

    if missing:
        if not allow_fallback:
            raise MarketDataError(
                f"Failed to retrieve live commodity quotes ({', '.join(missing)}) and fallback is disabled."
            )
        wti_ref = float(quotes["wti"]["price"]) if "wti" in quotes else float(fallback_wti)
        defaults = {
            "wti": {"symbol": "CL=F", "price": round(wti_ref, 4), "prev_close": round(wti_ref, 4), "currency": "USD"},
            "brent": {"symbol": "BZ=F", "price": round(wti_ref + 3.85, 4), "prev_close": round(wti_ref + 3.85, 4), "currency": "USD"},
            "rbob": {"symbol": "RB=F", "price": round((wti_ref + 22.0) / 42.0, 4), "prev_close": round((wti_ref + 22.0) / 42.0, 4), "currency": "USD"},
            "ulsd": {"symbol": "HO=F", "price": round((wti_ref + 26.0) / 42.0, 4), "prev_close": round((wti_ref + 26.0) / 42.0, 4), "currency": "USD"},
            "deferred_6m": {"symbol": deferred_symbol, "price": round(wti_ref - 1.45, 4), "prev_close": round(wti_ref - 1.45, 4), "currency": "USD"},
        }
        for key in missing:
            quotes[key] = defaults[key]
            statuses[key] = "reference_fallback"
        is_live = False
        notice = "Live market futures feed unavailable; displaying reference curve."

    return {
        "quotes": quotes,
        "cache_info": {
            "is_live": is_live,
            "data_source": "live_market_futures" if is_live else "reference_curve_fallback",
            "series_statuses": statuses,
            "cache_db_path": cache_db_path,
            "notice": notice,
        },
    }


GPR_EXPORT_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
YAHOO_MACRO_SERIES_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=5y&interval=1mo"
)
GPR_CACHE_TTL_SECONDS = 24 * 3600  # 24 hours
MACRO_CACHE_TTL_SECONDS = 3600  # 1 hour

BinaryOrParsedFetcher = Callable[[str, float], Any]


class MacroRiskDataError(EiaServiceError):
    """Raised when live GPR or DXY/OVX series cannot be fetched and fallback is disabled."""


def _default_binary_fetcher(url: str, timeout: float = 15.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise MacroRiskDataError(f"GPR HTTP {exc.code}: {detail[:200]}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MacroRiskDataError(f"GPR request failed: {exc}") from exc


def _parse_gpr_payload(raw_or_parsed: Any) -> List[Dict[str, Any]]:
    """Parse raw Caldara-Iacoviello `.xls` bytes or pre-parsed dict into monthly records."""
    if isinstance(raw_or_parsed, Mapping) and isinstance(raw_or_parsed.get("records"), list):
        records: List[Dict[str, Any]] = []
        for row in raw_or_parsed["records"]:
            if not isinstance(row, Mapping):
                continue
            month_val = str(row.get("month", "")).strip()[:7]
            try:
                gpr = float(row["gpr"])
                gprt = float(row["gprt"])
                gpra = float(row["gpra"])
            except (KeyError, TypeError, ValueError):
                continue
            if month_val and all(math.isfinite(x) for x in (gpr, gprt, gpra)):
                records.append(
                    {
                        "month": month_val,
                        "gpr": round(gpr, 4),
                        "gprt": round(gprt, 4),
                        "gpra": round(gpra, 4),
                    }
                )
        records.sort(key=lambda r: r["month"])
        if not records:
            raise MacroRiskDataError("GPR payload contained no valid monthly records.")
        return records

    if not isinstance(raw_or_parsed, (bytes, bytearray)):
        raise MacroRiskDataError("Unexpected GPR payload type; expected bytes or records dict.")

    try:
        import pandas as pd  # noqa: PLC0415

        df = pd.read_excel(io.BytesIO(bytes(raw_or_parsed)))
    except Exception as exc:
        raise MacroRiskDataError(f"Failed to parse GPR Excel workbook: {exc}") from exc

    required_cols = {"month", "GPR", "GPRT", "GPRA"}
    if not required_cols.issubset(set(df.columns)):
        raise MacroRiskDataError(
            f"GPR workbook missing expected columns {sorted(required_cols)}."
        )

    sub = df[["month", "GPR", "GPRT", "GPRA"]].dropna()
    records = []
    for _, row in sub.iterrows():
        m_raw = row["month"]
        if hasattr(m_raw, "strftime"):
            month_str = m_raw.strftime("%Y-%m")
        else:
            month_str = str(m_raw).strip()[:7]
        try:
            gpr = float(row["GPR"])
            gprt = float(row["GPRT"])
            gpra = float(row["GPRA"])
        except (TypeError, ValueError):
            continue
        if month_str and all(math.isfinite(x) for x in (gpr, gprt, gpra)):
            records.append(
                {
                    "month": month_str,
                    "gpr": round(gpr, 4),
                    "gprt": round(gprt, 4),
                    "gpra": round(gpra, 4),
                }
            )
    records.sort(key=lambda r: r["month"])
    if not records:
        raise MacroRiskDataError("No valid monthly rows extracted from GPR workbook.")
    return records


def _extract_yahoo_monthly_series(payload: Mapping[str, Any], symbol: str) -> List[Dict[str, Any]]:
    results = payload.get("chart", {}).get("result") or []
    if not results:
        raise MacroRiskDataError(f"Empty chart series for {symbol}")
    res = results[0]
    timestamps = res.get("timestamp") or []
    closes = (res.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
    if not timestamps or not closes or len(timestamps) != len(closes):
        raise MacroRiskDataError(f"Missing monthly timestamps/closes for {symbol}")

    by_month: Dict[str, float] = {}
    for ts, close in zip(timestamps, closes):
        if ts is None or close is None:
            continue
        try:
            fv = float(close)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv) or fv <= 0:
            continue
        dt_str = datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m")
        by_month[dt_str] = round(fv, 4)

    series = [{"month": m, "close": by_month[m]} for m in sorted(by_month.keys())]
    if len(series) < 3:
        raise MacroRiskDataError(f"Insufficient valid monthly points for {symbol}")
    return series


def _fallback_gpr_series() -> List[Dict[str, Any]]:
    """Deterministic fallback monthly GPR series (1985-present) for offline resilience."""
    records: List[Dict[str, Any]] = []
    # 480 baseline months anchored around historical Caldara-Iacoviello mean ~98
    year, month = 1985, 1
    for idx in range(480):
        ym = f"{year:04d}-{month:02d}"
        cyc = 18.0 * math.sin(idx * 0.17) + 10.0 * math.cos(idx * 0.07)
        spike = 0.0
        if ym in {"1990-08", "1991-01", "2001-09", "2003-03", "2022-03"}:
            spike = 135.0
        gpr = max(45.0, 96.0 + cyc + spike)
        gprt = max(45.0, 102.0 + cyc * 1.05 + spike * 1.1)
        gpra = max(40.0, 88.0 + cyc * 0.95 + spike * 0.9)
        records.append(
            {
                "month": ym,
                "gpr": round(gpr, 4),
                "gprt": round(gprt, 4),
                "gpra": round(gpra, 4),
            }
        )
        month += 1
        if month > 12:
            month = 1
            year += 1
    # Recent tail aligned with late-2025/2026 Caldara-Iacoviello readings
    recent = [
        ("2025-08", 132.4, 145.1, 118.2),
        ("2025-09", 141.0, 156.2, 124.5),
        ("2025-10", 148.5, 162.8, 133.0),
        ("2025-11", 129.8, 139.4, 117.6),
        ("2025-12", 124.5, 135.2, 112.1),
        ("2026-07", 168.69, 192.28, 181.62),
        ("2026-08", 125.75, 139.01, 127.29),
        ("2026-09", 156.37, 181.97, 154.82),
        ("2026-10", 159.20, 165.46, 173.76),
        ("2026-11", 119.04, 133.37, 113.27),
    ]
    by_m = {r["month"]: r for r in records}
    for ym, gpr, gprt, gpra in recent:
        by_m[ym] = {"month": ym, "gpr": gpr, "gprt": gprt, "gpra": gpra}
    return [by_m[k] for k in sorted(by_m.keys())]


def _fallback_macro_series() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic fallback monthly DXY & OVX series spanning 2022-2026 for offline tests."""
    dxy: List[Dict[str, Any]] = []
    ovx: List[Dict[str, Any]] = []
    year, month = 2022, 1
    for idx in range(59):
        ym = f"{year:04d}-{month:02d}"
        dxy_val = 103.2 + 2.6 * math.sin(idx * 0.23) + 0.04 * idx
        ovx_val = 37.5 + 6.5 * math.cos(idx * 0.31) + (5.0 if idx % 11 == 0 else 0.0)
        dxy.append({"month": ym, "close": round(dxy_val, 4)})
        ovx.append({"month": ym, "close": round(ovx_val, 4)})
        month += 1
        if month > 12:
            month = 1
            year += 1
    return dxy, ovx


def fetch_macro_risk_inputs(
    *,
    cache_db_path: str = DEFAULT_CACHE_DB,
    gpr_ttl_seconds: float = GPR_CACHE_TTL_SECONDS,
    macro_ttl_seconds: float = MACRO_CACHE_TTL_SECONDS,
    gpr_fetcher: Optional[BinaryOrParsedFetcher] = None,
    macro_fetcher: Optional[HttpJsonFetcher] = None,
    allow_fallback: bool = True,
) -> Dict[str, Any]:
    """Fetch Caldara-Iacoviello GPR (1985+) plus Yahoo DXY and OVX monthly series."""
    cache = EiaCacheStore(db_path=cache_db_path)
    statuses: Dict[str, str] = {}

    # 1. GPR Monthly Index (GPR, GPRT, GPRA)
    gpr_cache_key = "gpr_monthly_v1"
    gpr_cached, gpr_fresh = cache.get(gpr_cache_key, ttl_seconds=gpr_ttl_seconds)
    gpr_records: Optional[List[Dict[str, Any]]] = None
    if gpr_cached is not None and gpr_fresh:
        try:
            gpr_records = _parse_gpr_payload(gpr_cached)
            statuses["gpr"] = "cache_hit"
        except MacroRiskDataError:
            gpr_records = None

    if gpr_records is None:
        g_fetch = gpr_fetcher or _default_binary_fetcher
        try:
            raw_gpr = g_fetch(GPR_EXPORT_URL, 15.0)
            gpr_records = _parse_gpr_payload(raw_gpr)
            cache.set(gpr_cache_key, {"records": gpr_records})
            statuses["gpr"] = "live_fetched"
        except (MacroRiskDataError, EiaServiceError):
            if gpr_cached is not None:
                try:
                    gpr_records = _parse_gpr_payload(gpr_cached)
                    statuses["gpr"] = "stale_cache_fallback"
                except MacroRiskDataError:
                    gpr_records = None
            if gpr_records is None:
                if not allow_fallback:
                    raise MacroRiskDataError(
                        "Failed to retrieve Caldara-Iacoviello GPR index and fallback is disabled."
                    )
                gpr_records = _fallback_gpr_series()
                statuses["gpr"] = "reference_fallback"

    # 2. Yahoo DXY & OVX Monthly Series
    m_fetch = macro_fetcher or _default_market_http_fetcher
    macro_tickers = {"dxy": "DX-Y.NYB", "ovx": "^OVX"}
    macro_series: Dict[str, List[Dict[str, Any]]] = {}
    fallback_dxy, fallback_ovx = _fallback_macro_series()
    fallback_map = {"dxy": fallback_dxy, "ovx": fallback_ovx}

    for key, sym in macro_tickers.items():
        ckey = f"macro_v8:{sym}"
        cached, is_fresh = cache.get(ckey, ttl_seconds=macro_ttl_seconds)
        parsed_series: Optional[List[Dict[str, Any]]] = None
        if cached is not None and is_fresh:
            try:
                parsed_series = _extract_yahoo_monthly_series(cached, sym)
                statuses[key] = "cache_hit"
            except MacroRiskDataError:
                parsed_series = None

        if parsed_series is None:
            url = YAHOO_MACRO_SERIES_URL.format(symbol=urllib.parse.quote(sym, safe="=-"))
            try:
                live = m_fetch(url, 8.0)
                parsed_series = _extract_yahoo_monthly_series(live, sym)
                cache.set(ckey, live)
                statuses[key] = "live_fetched"
            except (MacroRiskDataError, MarketDataError, EiaServiceError):
                if cached is not None:
                    try:
                        parsed_series = _extract_yahoo_monthly_series(cached, sym)
                        statuses[key] = "stale_cache_fallback"
                    except MacroRiskDataError:
                        parsed_series = None
                if parsed_series is None:
                    if not allow_fallback:
                        raise MacroRiskDataError(
                            f"Failed to retrieve live {sym} monthly series and fallback is disabled."
                        )
                    parsed_series = fallback_map[key]
                    statuses[key] = "reference_fallback"

        macro_series[key] = parsed_series

    is_live = all(s in {"live_fetched", "cache_hit"} for s in statuses.values())
    notice = (
        None
        if is_live
        else "One or more macro/GPR feeds used cached or reference snapshots."
    )

    return {
        "gpr": gpr_records,
        "dxy": macro_series["dxy"],
        "ovx": macro_series["ovx"],
        "cache_info": {
            "is_live": is_live,
            "data_source": "live_gpr_macro" if is_live else "macro_risk_fallback",
            "series_statuses": statuses,
            "cache_db_path": cache_db_path,
            "notice": notice,
        },
    }


