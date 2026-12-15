"""Volatility-adjusted conformal prediction for crude oil price forecasts.

Consumes read-only outputs from ``/api/get_predictions`` (historical prices,
in-sample/out-of-sample model predictions, and the next-step point forecast)
and produces calibrated asymmetric uncertainty bounds without retraining or
modifying the underlying LSTM model.
"""

from __future__ import annotations

import json
import math
import os
from datetime import date, timedelta
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _to_float_list(values: Iterable[Any], name: str) -> List[float]:
    if values is None:
        raise ValueError(f"'{name}' must not be None.")
    result: List[float] = []
    for idx, v in enumerate(values):
        try:
            fv = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric value in '{name}' at index {idx}: {v!r}") from exc
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value in '{name}' at index {idx}: {v!r}")
        result.append(fv)
    return result


def _sample_std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(max(0.0, var))


def _population_var(values: Sequence[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    mean = sum(values) / n
    return sum((x - mean) ** 2 for x in values) / n


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Compute linear-interpolated empirical quantile (0 <= q <= 1)."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence.")
    if n == 1:
        return sorted_vals[0]
    if q <= 0.0:
        return sorted_vals[0]
    if q >= 1.0:
        return sorted_vals[-1]

    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _align_series(
    historical_prices: Sequence[float],
    predictions: Sequence[float],
    historical_dates: Optional[Sequence[str]] = None,
    prediction_dates: Optional[Sequence[str]] = None,
) -> Tuple[List[float], List[float], List[int]]:
    """Align actual prices and model predictions, returning (actuals, preds, hist_indices)."""
    if not historical_prices or not predictions:
        raise ValueError("Both 'historical_prices' and 'predictions' must be non-empty.")

    if (
        historical_dates is not None
        and prediction_dates is not None
        and len(historical_dates) == len(historical_prices)
        and len(prediction_dates) == len(predictions)
    ):
        date_index: Dict[str, int] = {d: i for i, d in enumerate(historical_dates)}
        aligned_actuals: List[float] = []
        aligned_preds: List[float] = []
        hist_indices: List[int] = []
        for pred_date, pred_val in zip(prediction_dates, predictions):
            idx = date_index.get(pred_date)
            if idx is not None:
                aligned_actuals.append(historical_prices[idx])
                aligned_preds.append(pred_val)
                hist_indices.append(idx)
        if aligned_actuals:
            return aligned_actuals, aligned_preds, hist_indices

    n_hist = len(historical_prices)
    n_pred = len(predictions)
    if n_hist >= n_pred:
        offset = n_hist - n_pred
        return (
            list(historical_prices[offset:]),
            list(predictions),
            list(range(offset, n_hist)),
        )

    # Fallback if more predictions than historical prices were provided
    offset = n_pred - n_hist
    return (
        list(historical_prices),
        list(predictions[offset:]),
        list(range(n_hist)),
    )


def _compute_rolling_vol_series(
    historical_prices: Sequence[float],
    hist_indices: Sequence[int],
    window: int = 6,
) -> Tuple[List[float], float]:
    """Compute 6-month rolling std of price changes aligned to ``hist_indices``."""
    diffs = [0.0] + [
        historical_prices[i] - historical_prices[i - 1]
        for i in range(1, len(historical_prices))
    ]
    global_diff_std = _sample_std(diffs[1:]) if len(diffs) > 2 else 0.0

    rolling_aligned: List[float] = []
    for idx in hist_indices:
        start = max(1, idx - window + 1)
        win = diffs[start : idx + 1]
        vol = _sample_std(win) if len(win) >= 2 else global_diff_std
        rolling_aligned.append(vol)

    latest_start = max(1, len(diffs) - window)
    latest_win = diffs[latest_start:]
    latest_rolling = _sample_std(latest_win) if len(latest_win) >= 2 else global_diff_std
    return rolling_aligned, latest_rolling


def _compute_garch11_vol_series(
    residuals: Sequence[float],
    alpha: float = 0.12,
    beta: float = 0.83,
) -> Tuple[List[float], float]:
    """Compute additive GARCH(1,1) conditional std estimates on residuals."""
    base_var = _population_var(residuals)
    if base_var <= 0.0:
        return [0.0 for _ in residuals], 0.0

    persistence = alpha + beta
    if persistence >= 1.0:
        # Clamp to strictly stationary parameters if caller passes invalid weights
        scale = 0.95 / persistence
        alpha *= scale
        beta *= scale
        persistence = alpha + beta

    omega = (1.0 - persistence) * base_var
    sigma2 = base_var
    vols: List[float] = []

    for r in residuals:
        vols.append(math.sqrt(max(0.0, sigma2)))
        sigma2 = omega + alpha * (r * r) + beta * sigma2

    next_sigma = math.sqrt(max(0.0, sigma2))
    return vols, next_sigma


def _infer_next_date(historical_dates: Optional[Sequence[str]]) -> Optional[str]:
    """Infer the next step ISO date from historical dates (monthly or median delta)."""
    if not historical_dates:
        return None
    try:
        parsed = [date.fromisoformat(d[:10]) for d in historical_dates[-6:]]
    except ValueError:
        return None

    last_dt = parsed[-1]
    if len(parsed) >= 2:
        deltas = sorted((parsed[i] - parsed[i - 1]).days for i in range(1, len(parsed)))
        median_delta = deltas[len(deltas) // 2]
        if 27 <= median_delta <= 32:
            year = last_dt.year + (1 if last_dt.month == 12 else 0)
            month = 1 if last_dt.month == 12 else last_dt.month + 1
            day = min(last_dt.day, 28)
            return date(year, month, day).isoformat()
        return (last_dt + timedelta(days=max(1, median_delta))).isoformat()

    year = last_dt.year + (1 if last_dt.month == 12 else 0)
    month = 1 if last_dt.month == 12 else last_dt.month + 1
    return date(year, month, min(last_dt.day, 28)).isoformat()


def _classify_volatility_regime(current_vol: float, historical_vols: Sequence[float]) -> str:
    """Classify current volatility relative to historical realized volatility."""
    if not historical_vols:
        return "normal"
    rank = sum(1 for v in historical_vols if v <= current_vol) / len(historical_vols)
    if rank < 0.25:
        return "low"
    if rank < 0.75:
        return "normal"
    if rank < 0.90:
        return "elevated"
    return "high"


def compute_uncertainty_bounds(
    historical_prices: Iterable[Any],
    predictions: Iterable[Any],
    forecasted_price: float,
    *,
    historical_dates: Optional[Sequence[str]] = None,
    prediction_dates: Optional[Sequence[str]] = None,
    latest_price: Optional[float] = None,
    window: int = 6,
    vol_method: str = "hybrid",
) -> Dict[str, Any]:
    """Compute volatility-adjusted conformal uncertainty bounds around a point forecast.

    Parameters
    ----------
    historical_prices:
        Historical actual prices from ``/api/get_predictions``.
    predictions:
        Model predictions from ``/api/get_predictions``.
    forecasted_price:
        Next-step LSTM point forecast from ``/api/get_predictions``.
    historical_dates, prediction_dates:
        Optional ISO date strings used for exact alignment and next-date inference.
    latest_price:
        Optional latest observed price (defaults to ``historical_prices[-1]``).
    window:
        Lookback window in periods for rolling realized volatility (default 6 months).
    vol_method:
        ``"hybrid"`` (default: average of 6-month rolling std and GARCH(1,1) std),
        ``"rolling"``, or ``"garch"``.
    """
    hist_list = _to_float_list(historical_prices, "historical_prices")
    pred_list = _to_float_list(predictions, "predictions")
    point_forecast = float(forecasted_price)
    if not math.isfinite(point_forecast):
        raise ValueError(f"'forecasted_price' must be finite, got {forecasted_price!r}")

    if window < 2:
        raise ValueError(f"'window' must be >= 2, got {window}")
    if vol_method not in {"hybrid", "rolling", "garch"}:
        raise ValueError(f"Unsupported vol_method: {vol_method!r}")

    actuals, preds, hist_indices = _align_series(
        hist_list,
        pred_list,
        historical_dates=historical_dates,
        prediction_dates=prediction_dates,
    )

    # Signed historical residuals (actual - predicted) preserve fat-tail asymmetry
    residuals = [a - p for a, p in zip(actuals, preds)]
    rolling_vols, latest_rolling_vol = _compute_rolling_vol_series(
        hist_list, hist_indices, window=window
    )
    garch_vols, next_garch_vol = _compute_garch11_vol_series(residuals)

    if vol_method == "rolling":
        raw_scales = rolling_vols
        raw_next_scale = latest_rolling_vol
    elif vol_method == "garch":
        raw_scales = garch_vols
        raw_next_scale = next_garch_vol
    else:
        raw_scales = [0.5 * r + 0.5 * g for r, g in zip(rolling_vols, garch_vols)]
        raw_next_scale = 0.5 * latest_rolling_vol + 0.5 * next_garch_vol

    mean_abs_resid = sum(abs(r) for r in residuals) / len(residuals)
    eps = max(1e-6, 0.01 * mean_abs_resid, 1e-4 * abs(point_forecast))

    scales = [max(eps, s) for s in raw_scales]
    next_scale = max(eps, raw_next_scale)

    # Volatility-normalized signed conformal scores
    norm_scores = sorted(r / s for r, s in zip(residuals, scales))

    def bound(q: float) -> float:
        val = point_forecast + _linear_quantile(norm_scores, q) * next_scale
        return round(max(0.0, val), 4)

    p02_5 = bound(0.025)
    p10 = bound(0.10)
    p25 = bound(0.25)
    p50 = bound(0.50)
    p75 = bound(0.75)
    p90 = bound(0.90)
    p97_5 = bound(0.975)

    upside_risk_usd = round(max(0.0, p90 - point_forecast), 4)
    downside_var_usd = round(max(0.0, point_forecast - p10), 4)
    volatility_regime = _classify_volatility_regime(next_scale, scales)

    observed_latest = float(latest_price) if latest_price is not None else hist_list[-1]

    return {
        "p10": p10,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p90": p90,
        "upside_risk_usd": upside_risk_usd,
        "downside_var_usd": downside_var_usd,
        "volatility_regime": volatility_regime,
        # Calibrated 95% outer bounds and supporting context
        "p02_5": p02_5,
        "p97_5": p97_5,
        "forecasted_price": round(point_forecast, 4),
        "latest_price": round(observed_latest, 4),
        "latest_date": historical_dates[-1] if historical_dates else None,
        "next_forecast_date": _infer_next_date(historical_dates),
        "rolling_vol_6m": round(latest_rolling_vol, 4),
        "garch_vol": round(next_garch_vol, 4),
        "volatility_scale": round(next_scale, 4),
        "sample_count": len(residuals),
    }


def compute_uncertainty_from_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Convenience wrapper accepting the JSON payload from ``/api/get_predictions``."""
    return compute_uncertainty_bounds(
        historical_prices=payload["historical_prices"],
        predictions=payload["predictions"],
        forecasted_price=payload["forecasted_price"],
        historical_dates=payload.get("historical_dates"),
        prediction_dates=payload.get("prediction_dates"),
        latest_price=payload.get("latest_price"),
    )


# ---------------------------------------------------------------------------
# Feature 7: Gemini-Powered "Energy Desk Brief" Prompt Orchestrator
# ---------------------------------------------------------------------------

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
DESK_BRIEF_CACHE_TTL_SECONDS = 30 * 24 * 3600  # 30 days keyed by observation date

GeminiBriefCaller = Callable[
    [str, str, Dict[str, Any], str],
    Dict[str, Any],
]


class DeskBriefError(RuntimeError):
    """Raised when live Gemini brief generation fails and fallback is disabled."""


DESK_BRIEF_SYSTEM_INSTRUCTION = (
    "You are an institutional crude oil energy desk strategist writing a concise, "
    "high-conviction monthly trader memo.\n"
    "STRICT GROUNDING RULES:\n"
    "1. Cite ONLY exact numbers, dates, labels, and statuses explicitly present in the "
    "OBSERVED_METRICS_JSON input.\n"
    "2. NEVER invent, estimate, interpolate, or alter any price, dollar spread, z-score, "
    "percentile, RMSE, correlation, barrel volume, or percentage not directly provided.\n"
    "3. If a metric or analytics section is missing or null in the input, explicitly note "
    "it as unavailable rather than guessing.\n"
    "4. Produce exactly four focused trader memo sections plus a single-line headline:\n"
    "   - directional_signal: Latest observed WTI price vs. next-step LSTM forecast, "
    "implied dollar/percent move, model accuracy, and structural curve/margin confirmation.\n"
    "   - physical_macro_alignment: Physical storage balance (Cushing, U.S. commercial stocks, "
    "SPR, EIA STEO benchmark spread), 3:2:1 crack/Brent-WTI/curve slope, and GPR/DXY/OVX.\n"
    "   - asymmetric_risk_bounds: Calibrated P10/P50/P90 (and P2.5/P97.5) conformal bounds, "
    "upside risk vs. downside VaR, volatility regime, and producer hedging/stress implications.\n"
    "   - model_caveat: Univariate LSTM structural blind spots, divergence alerts, calm vs. "
    "crisis HMM regime accuracy, and any fallback/stale-feed caveat.\n"
    "5. Keep each section tight (2-4 sentences, bulleted or compact Markdown prose) with zero fluff."
)


DESK_BRIEF_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {
            "type": "string",
            "description": "Concise one-line executive desk headline grounded in the metrics.",
        },
        "directional_signal": {
            "type": "string",
            "description": "Section 1: Directional Signal (latest vs forecast, delta, structure alignment).",
        },
        "physical_macro_alignment": {
            "type": "string",
            "description": "Section 2: Physical & Macro Alignment (EIA stocks/STEO, crack/curve spreads, GPR/DXY/OVX).",
        },
        "asymmetric_risk_bounds": {
            "type": "string",
            "description": "Section 3: Asymmetric Risk Bounds (P10-P90, upside/VaR, vol regime, stress-test delta).",
        },
        "model_caveat": {
            "type": "string",
            "description": "Section 4: Model Caveat (calm vs crisis regime accuracy, divergence alert, data caveats).",
        },
    },
    "required": [
        "headline",
        "directional_signal",
        "physical_macro_alignment",
        "asymmetric_risk_bounds",
        "model_caveat",
    ],
}


def extract_observation_date(core_payload: Mapping[str, Any]) -> str:
    """Extract the latest dataset observation date (``YYYY-MM-DD``) for cache keying."""
    hist_dates = core_payload.get("historical_dates")
    if isinstance(hist_dates, Sequence) and not isinstance(hist_dates, (str, bytes)) and hist_dates:
        raw = str(hist_dates[-1]).strip()
        if raw:
            return raw[:10]
    pred_dates = core_payload.get("prediction_dates")
    if isinstance(pred_dates, Sequence) and not isinstance(pred_dates, (str, bytes)) and pred_dates:
        raw = str(pred_dates[-1]).strip()
        if raw:
            return raw[:10]
    return "unknown"


def build_desk_brief_snapshot(
    core_payload: Mapping[str, Any],
    *,
    uncertainty: Optional[Mapping[str, Any]] = None,
    regimes: Optional[Mapping[str, Any]] = None,
    stress_test: Optional[Mapping[str, Any]] = None,
    fundamentals: Optional[Mapping[str, Any]] = None,
    spreads: Optional[Mapping[str, Any]] = None,
    risk: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a compact, strictly numerical snapshot from `/api/get_predictions` and Features 1-6."""
    latest_price = float(core_payload["latest_price"])
    forecasted_price = float(core_payload["forecasted_price"])
    delta_usd = forecasted_price - latest_price
    delta_pct = (delta_usd / latest_price * 100.0) if latest_price else 0.0
    obs_date = extract_observation_date(core_payload)
    next_date = (
        uncertainty.get("next_forecast_date")
        if isinstance(uncertainty, Mapping) and uncertainty.get("next_forecast_date")
        else _infer_next_date(core_payload.get("historical_dates"))
    )

    active_features: List[str] = []
    snapshot: Dict[str, Any] = {
        "observation_date": obs_date,
        "next_forecast_date": next_date,
        "core_forecast": {
            "latest_price_usd": round(latest_price, 2),
            "forecasted_price_usd": round(forecasted_price, 2),
            "implied_delta_usd": round(delta_usd, 2),
            "implied_delta_pct": round(delta_pct, 2),
            "model_accuracy_pct": round(float(core_payload.get("accuracy", 0.0)), 2),
        },
    }

    if isinstance(uncertainty, Mapping) and "p10" in uncertainty and "p90" in uncertainty:
        active_features.append("uncertainty")
        snapshot["uncertainty_cones"] = {
            "p02_5": uncertainty.get("p02_5"),
            "p10": uncertainty.get("p10"),
            "p50": uncertainty.get("p50"),
            "p90": uncertainty.get("p90"),
            "p97_5": uncertainty.get("p97_5"),
            "upside_risk_usd": uncertainty.get("upside_risk_usd"),
            "downside_var_usd": uncertainty.get("downside_var_usd"),
            "volatility_regime": uncertainty.get("volatility_regime"),
            "rolling_vol_6m": uncertainty.get("rolling_vol_6m"),
            "garch_vol": uncertainty.get("garch_vol"),
        }

    if isinstance(regimes, Mapping) and "calm_vs_crisis" in regimes:
        active_features.append("regimes")
        cvc = regimes.get("calm_vs_crisis") or {}
        snapshot["regime_performance"] = {
            "current_regime": regimes.get("current_regime"),
            "calm_accuracy_pct": (cvc.get("calm") or {}).get("accuracy_pct"),
            "calm_rmse": (cvc.get("calm") or {}).get("rmse"),
            "crisis_accuracy_pct": (cvc.get("crisis") or {}).get("accuracy_pct"),
            "crisis_rmse": (cvc.get("crisis") or {}).get("rmse"),
        }

    if isinstance(stress_test, Mapping) and "baseline" in stress_test:
        active_features.append("stress_test")
        base = stress_test.get("baseline") or {}
        scenarios = stress_test.get("shock_scenarios") or []
        worst_shock = min(
            scenarios,
            key=lambda s: float(s.get("hedged_pnl_delta", 0.0)),
            default=None,
        )
        inputs_dict = stress_test.get("inputs") or {}
        snapshot["hedging_stress_test"] = {
            "persona": stress_test.get("persona_label") or stress_test.get("persona"),
            "volume_bbl": inputs_dict.get("volume_bbl"),
            "hedge_ratio": inputs_dict.get("hedge_ratio"),
            "baseline_unhedged_cf_usd": base.get("unhedged_cash_flow"),
            "baseline_hedged_cf_usd": base.get("hedged_cash_flow"),
            "breakeven_unhedged_usd": base.get("breakeven_unhedged_usd"),
            "worst_shock_label": worst_shock.get("label") if worst_shock else None,
            "worst_shock_hedged_pnl_delta_usd": (
                worst_shock.get("hedged_pnl_delta") if worst_shock else None
            ),
        }

    if isinstance(fundamentals, Mapping) and "cushing_ok" in fundamentals:
        active_features.append("fundamentals")
        cush = fundamentals.get("cushing_ok") or {}
        comm = fundamentals.get("us_commercial_crude") or {}
        spr = fundamentals.get("spr") or {}
        steo = fundamentals.get("lstm_vs_steo_spread") or {}
        snapshot["eia_fundamentals"] = {
            "is_live": (fundamentals.get("cache_info") or {}).get("is_live"),
            "cushing_mmbbl": cush.get("level_mmbbl"),
            "cushing_weekly_change_mbbl": cush.get("weekly_change_mbbl"),
            "cushing_z_score": cush.get("seasonal_z_score"),
            "cushing_signal": cush.get("storage_signal"),
            "commercial_mmbbl": comm.get("level_mmbbl"),
            "commercial_z_score": comm.get("seasonal_z_score"),
            "spr_weekly_delta_mbbl": spr.get("weekly_delta_mbbl"),
            "steo_forecast_usd": steo.get("steo_forecast_usd"),
            "lstm_vs_steo_spread_usd": steo.get("spread_usd"),
            "lstm_vs_steo_signal": steo.get("signal"),
        }

    if isinstance(spreads, Mapping) and "crack_spread_321" in spreads:
        active_features.append("spreads")
        snapshot["commodity_structure"] = {
            "is_live": (spreads.get("cache_info") or {}).get("is_live"),
            "crack_spread_321_usd": (spreads.get("crack_spread_321") or {}).get("value_usd"),
            "crack_bias": (spreads.get("crack_spread_321") or {}).get("bias"),
            "brent_wti_diff_usd": (spreads.get("brent_wti_diff") or {}).get("value_usd"),
            "forward_curve_slope_usd": (spreads.get("forward_curve_slope") or {}).get("value_usd"),
            "curve_state": spreads.get("curve_state"),
            "signal_alignment": spreads.get("signal_alignment"),
        }

    if isinstance(risk, Mapping) and "gpr" in risk:
        active_features.append("risk")
        gpr = risk.get("gpr") or {}
        gprt = risk.get("gprt") or {}
        gpra = risk.get("gpra") or {}
        dxy = risk.get("dxy") or {}
        ovx = risk.get("ovx") or {}
        corr = risk.get("correlations") or {}
        snapshot["macro_risk_radar"] = {
            "is_live": (risk.get("cache_info") or {}).get("is_live"),
            "gpr_percentile": gpr.get("percentile"),
            "gprt_percentile": gprt.get("percentile"),
            "gpra_percentile": gpra.get("percentile"),
            "dxy_latest": dxy.get("latest_value"),
            "dxy_regime": dxy.get("regime_label"),
            "crude_dxy_12m_corr": (corr.get("crude_vs_dxy") or {}).get("rolling_12m_corr"),
            "ovx_latest": ovx.get("latest_value"),
            "ovx_is_spike": ovx.get("is_spike"),
            "crude_ovx_12m_corr": (corr.get("crude_vs_ovx") or {}).get("rolling_12m_corr"),
            "divergence_alert": risk.get("divergence_alert"),
            "alert_summary": risk.get("alert_summary"),
        }

    snapshot["active_features"] = active_features
    return snapshot


def _format_brief_markdown(headline: str, sections: Sequence[Mapping[str, str]]) -> str:
    lines = [f"# Energy Desk Brief — {headline}", ""]
    for sec in sections:
        lines.append(f"## {sec['title']}")
        lines.append(sec["body"])
        lines.append("")
    return "\n".join(lines).strip()


def _normalize_brief_payload(
    raw_sections: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    *,
    model_name: str,
    is_live_llm: bool,
    notice: Optional[str] = None,
) -> Dict[str, Any]:
    required_keys = (
        "headline",
        "directional_signal",
        "physical_macro_alignment",
        "asymmetric_risk_bounds",
        "model_caveat",
    )
    cleaned: Dict[str, str] = {}
    for k in required_keys:
        val = str(raw_sections.get(k, "")).strip()
        if not val:
            raise DeskBriefError(f"Brief output missing non-empty field '{k}'.")
        cleaned[k] = val

    sections_list = [
        {"id": "directional_signal", "title": "Directional Signal", "body": cleaned["directional_signal"]},
        {"id": "physical_macro_alignment", "title": "Physical & Macro Alignment", "body": cleaned["physical_macro_alignment"]},
        {"id": "asymmetric_risk_bounds", "title": "Asymmetric Risk Bounds", "body": cleaned["asymmetric_risk_bounds"]},
        {"id": "model_caveat", "title": "Model Caveat", "body": cleaned["model_caveat"]},
    ]
    markdown = _format_brief_markdown(cleaned["headline"], sections_list)
    return {
        "observation_date": snapshot["observation_date"],
        "next_forecast_date": snapshot.get("next_forecast_date"),
        "headline": cleaned["headline"],
        "blocks": {
            "directional_signal": cleaned["directional_signal"],
            "physical_macro_alignment": cleaned["physical_macro_alignment"],
            "asymmetric_risk_bounds": cleaned["asymmetric_risk_bounds"],
            "model_caveat": cleaned["model_caveat"],
        },
        "sections": sections_list,
        "markdown": markdown,
        "model": model_name,
        "is_live_llm": is_live_llm,
        "active_features": list(snapshot.get("active_features", [])),
        "notice": notice,
        "grounded_snapshot": dict(snapshot),
    }


def _build_grounded_desk_brief_fallback(snapshot: Mapping[str, Any]) -> Dict[str, str]:
    """Build a strictly grounded 4-part memo when Gemini API is unreachable or unconfigured."""
    core = snapshot["core_forecast"]
    obs_date = snapshot["observation_date"]
    next_date = snapshot.get("next_forecast_date") or "next month"
    delta_usd = core["implied_delta_usd"]
    delta_pct = core["implied_delta_pct"]
    move_word = "higher" if delta_usd > 0 else ("lower" if delta_usd < 0 else "flat")
    sign = "+" if delta_usd >= 0 else ""

    headline = (
        f"WTI LSTM projects ${core['forecasted_price_usd']:.2f}/bbl ({sign}{delta_pct:.2f}%) "
        f"for {next_date} vs. ${core['latest_price_usd']:.2f} spot ({obs_date})"
    )

    struct = snapshot.get("commodity_structure")
    struct_clause = (
        f" Market structure is `{struct['signal_alignment']}` with the curve in "
        f"{struct['curve_state']} (${struct['forward_curve_slope_usd']:+.2f}/bbl) and a "
        f"${struct['crack_spread_321_usd']:.2f}/bbl 3:2:1 crack spread."
        if struct
        else " Market structure spreads were unavailable."
    )
    directional_signal = (
        f"As of {obs_date}, WTI sits at **${core['latest_price_usd']:.2f}/bbl** and the univariate "
        f"LSTM targets **${core['forecasted_price_usd']:.2f}/bbl** ({sign}${delta_usd:.2f} / "
        f"{sign}{delta_pct:.2f}%, {move_word}) with **{core['model_accuracy_pct']:.2f}%** historical accuracy."
        f"{struct_clause}"
    )

    phys_parts: List[str] = []
    eia = snapshot.get("eia_fundamentals")
    if eia:
        phys_parts.append(
            f"Cushing hub inventories stand at **{eia['cushing_mmbbl']:.2f} MMbbl** "
            f"({eia['cushing_signal']}, 5y Z {eia['cushing_z_score']:+.2f}), while U.S. commercial stocks "
            f"hold {eia['commercial_mmbbl']:.1f} MMbbl (5y Z {eia['commercial_z_score']:+.2f}); the LSTM "
            f"trades at a {eia['lstm_vs_steo_spread_usd']:+.2f}/bbl spread to the EIA STEO "
            f"${eia['steo_forecast_usd']:.2f}/bbl benchmark ({eia['lstm_vs_steo_signal']})."
        )
    if struct:
        phys_parts.append(
            f"Refining and seaborne spreads show Brent–WTI at {struct['brent_wti_diff_usd']:+.2f}/bbl and "
            f"a {struct['crack_spread_321_usd']:.2f}/bbl 3:2:1 crack ({struct['crack_bias']} bias)."
        )
    risk = snapshot.get("macro_risk_radar")
    if risk:
        phys_parts.append(
            f"On macro risk, Caldara–Iacoviello GPR sits at the **{risk['gpr_percentile']:.1f}th** percentile "
            f"(GPRT {risk['gprt_percentile']:.1f}th / GPRA {risk['gpra_percentile']:.1f}th), DXY reads "
            f"**{risk['dxy_latest']:.2f}** ({risk['dxy_regime']}), and OVX is **{risk['ovx_latest']:.2f}**."
        )
    physical_macro_alignment = (
        " ".join(phys_parts)
        if phys_parts
        else "Physical EIA inventory and macro-risk feeds were unavailable for this snapshot."
    )

    unc = snapshot.get("uncertainty_cones")
    stress = snapshot.get("hedging_stress_test")
    if unc:
        risk_parts = [
            f"Conformal volatility-adjusted cones frame an 80% range of **${unc['p10']:.2f}–${unc['p90']:.2f}/bbl** "
            f"(median P50 ${unc['p50']:.2f}; 95% outer bounds ${unc['p02_5']:.2f}–${unc['p97_5']:.2f}) under a "
            f"**{unc['volatility_regime']}** volatility regime, implying +${unc['upside_risk_usd']:.2f} upside "
            f"risk and -${unc['downside_var_usd']:.2f} P10 downside VaR."
        ]
        if stress and stress.get("worst_shock_label") and stress.get("volume_bbl") is not None:
            hedge_pct = float(stress.get("hedge_ratio") or 0.5) * 100.0
            risk_parts.append(
                f"For a {hedge_pct:.0f}%-hedged {stress['persona']} ({int(stress['volume_bbl']):,} bbl), "
                f"baseline hedged cash flow is ${stress['baseline_hedged_cf_usd']:,.0f}, with worst preset "
                f"shock ({stress['worst_shock_label']}) shifting hedged P&L by "
                f"${stress['worst_shock_hedged_pnl_delta_usd']:+,.0f}."
            )
        asymmetric_risk_bounds = " ".join(risk_parts)
    else:
        asymmetric_risk_bounds = "Conformal P10–P90 uncertainty bounds were unavailable."

    caveat_parts: List[str] = [
        "The core LSTM consumes only univariate monthly price history and cannot directly observe sudden supply "
        "disruptions, OPEC+ policy shifts, or USD liquidity shocks."
    ]
    reg = snapshot.get("regime_performance")
    if reg and reg.get("calm_accuracy_pct") is not None and reg.get("crisis_accuracy_pct") is not None:
        caveat_parts.append(
            f"HMM stratification highlights an accuracy gap between calm regimes "
            f"({reg['calm_accuracy_pct']:.2f}% accuracy, RMSE ${reg['calm_rmse']:.2f}) and crisis regimes "
            f"({reg['crisis_accuracy_pct']:.2f}% accuracy, RMSE ${reg['crisis_rmse']:.2f}); current regime "
            f"is {reg.get('current_regime')}."
        )
    if risk and risk.get("divergence_alert"):
        caveat_parts.append(f"ACTIVE BLIND-SPOT ALERT: {risk.get('alert_summary')}")
    model_caveat = " ".join(caveat_parts)

    return {
        "headline": headline,
        "directional_signal": directional_signal,
        "physical_macro_alignment": physical_macro_alignment,
        "asymmetric_risk_bounds": asymmetric_risk_bounds,
        "model_caveat": model_caveat,
    }


def _default_gemini_caller(
    system_instruction: str,
    user_prompt: str,
    schema: Dict[str, Any],
    model: str,
) -> Dict[str, Any]:
    """Call Google Gemini Interactions API via ``google-genai`` with strict JSON schema."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise DeskBriefError("GEMINI_API_KEY is not configured in environment.")

    try:
        from google import genai  # noqa: PLC0415
    except ImportError as exc:
        raise DeskBriefError("google-genai SDK is not installed.") from exc

    try:
        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=model,
            system_instruction=system_instruction,
            input=user_prompt,
            store=False,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
            },
        )
        raw_text = getattr(interaction, "output_text", None) or ""
        if not raw_text:
            raise DeskBriefError("Gemini API returned empty output_text.")
        parsed = json.loads(raw_text)
    except DeskBriefError:
        raise
    except Exception as exc:
        raise DeskBriefError(f"Gemini API call failed: {exc}") from exc

    if not isinstance(parsed, Mapping):
        raise DeskBriefError("Gemini API structured output was not a JSON object.")
    return dict(parsed)


def generate_energy_desk_brief(
    core_payload: Mapping[str, Any],
    *,
    uncertainty: Optional[Mapping[str, Any]] = None,
    regimes: Optional[Mapping[str, Any]] = None,
    stress_test: Optional[Mapping[str, Any]] = None,
    fundamentals: Optional[Mapping[str, Any]] = None,
    spreads: Optional[Mapping[str, Any]] = None,
    risk: Optional[Mapping[str, Any]] = None,
    cache_store: Optional[Any] = None,
    cache_ttl_seconds: float = DESK_BRIEF_CACHE_TTL_SECONDS,
    force_refresh: bool = False,
    allow_fallback: bool = True,
    gemini_caller: Optional[GeminiBriefCaller] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate and cache a grounded 4-part Energy Desk Brief via Gemini Interactions API."""
    target_model = model or DEFAULT_GEMINI_MODEL
    snapshot = build_desk_brief_snapshot(
        core_payload,
        uncertainty=uncertainty,
        regimes=regimes,
        stress_test=stress_test,
        fundamentals=fundamentals,
        spreads=spreads,
        risk=risk,
    )
    obs_date = snapshot["observation_date"]
    cache_key = f"desk_brief_v1:{obs_date}"

    if cache_store is not None and not force_refresh:
        cached, is_fresh = cache_store.get(cache_key, ttl_seconds=cache_ttl_seconds)
        if isinstance(cached, dict) and is_fresh:
            if allow_fallback or cached.get("is_live_llm"):
                cached_out = dict(cached)
                cached_out["cache_info"] = {
                    "cache_hit": True,
                    "cache_key": cache_key,
                    "observation_date": obs_date,
                }
                return cached_out

    user_prompt = (
        "Generate the 4-part monthly crude oil Energy Desk Brief strictly from "
        "this OBSERVED_METRICS_JSON snapshot:\n\n"
        f"{json.dumps(snapshot, indent=2, sort_keys=True)}"
    )

    caller = gemini_caller or _default_gemini_caller
    try:
        raw_sections = caller(
            DESK_BRIEF_SYSTEM_INSTRUCTION,
            user_prompt,
            DESK_BRIEF_RESPONSE_SCHEMA,
            target_model,
        )
        result = _normalize_brief_payload(
            raw_sections,
            snapshot,
            model_name=target_model,
            is_live_llm=True,
            notice=None,
        )
    except DeskBriefError as exc:
        if not allow_fallback:
            raise
        fallback_sections = _build_grounded_desk_brief_fallback(snapshot)
        result = _normalize_brief_payload(
            fallback_sections,
            snapshot,
            model_name="grounded-deterministic-fallback",
            is_live_llm=False,
            notice=f"Live Gemini synthesis unavailable ({exc}); displaying strictly grounded numerical brief.",
        )

    result["cache_info"] = {
        "cache_hit": False,
        "cache_key": cache_key,
        "observation_date": obs_date,
    }
    if cache_store is not None:
        cache_store.set(cache_key, result)
    return result
