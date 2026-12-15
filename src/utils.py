"""Deterministic stakeholder hedging & oil shock stress-test P&L engine.

Consumes read-only ``latest_price`` and ``forecasted_price`` from
``/api/get_predictions`` alongside calibrated ``p10``/``p90`` bounds from
``src/predict.py`` to evaluate unhedged vs. hedged monthly cash flows,
breakeven barrel prices, and geopolitical/macro shock P&L deltas across
three industry personas: ``upstream_producer``, ``airline_buyer``, and
``refiner``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PERSONA_LABELS: Dict[str, str] = {
    "upstream_producer": "Upstream Producer",
    "airline_buyer": "Airline / Fuel Buyer",
    "refiner": "Refiner",
}

SHOCK_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "opec_cut_1_5m",
        "label": "OPEC+ 1.5M bpd Cut",
        "multiplier": 1.14,
        "description": "Coordinated OPEC+ supply restraint tightening prompt balances (+14%).",
    },
    {
        "id": "hormuz_disruption",
        "label": "Strait of Hormuz Disruption",
        "multiplier": 1.35,
        "description": "Severe maritime chokepoint disruption triggering acute supply-risk premium (+35%).",
    },
    {
        "id": "global_recession",
        "label": "Global Recession Demand Drop",
        "multiplier": 0.72,
        "description": "Synchronized macroeconomic contraction depressing global fuel demand (-28%).",
    },
]

_SHOCK_LOOKUP: Dict[str, Dict[str, Any]] = {s["id"]: s for s in SHOCK_PRESETS}


def _validate_positive_float(val: Any, name: str, *, allow_zero: bool = False) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be numeric, got {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"'{name}' must be finite, got {val!r}")
    if allow_zero and fv < 0.0:
        raise ValueError(f"'{name}' must be >= 0, got {fv}")
    if not allow_zero and fv <= 0.0:
        raise ValueError(f"'{name}' must be > 0, got {fv}")
    return fv


def _hedge_payoff_per_bbl(
    spot: float,
    persona: str,
    instrument: str,
    swap_strike: float,
    put_strike: float,
    call_strike: float,
) -> float:
    """Compute per-barrel derivative payoff before hedge-ratio scaling."""
    is_producer = persona == "upstream_producer"

    if instrument == "swap":
        return (swap_strike - spot) if is_producer else (spot - swap_strike)

    # Collar payoff
    if is_producer:
        # Long put floor at put_strike, short call cap at call_strike
        return max(0.0, put_strike - spot) - max(0.0, spot - call_strike)

    # Buyer / Refiner (short crude): long call cap at call_strike, short put floor at put_strike
    return max(0.0, spot - call_strike) - max(0.0, put_strike - spot)


def _persona_cash_flow(
    spot: float,
    *,
    persona: str,
    volume_bbl: float,
    hedge_ratio: float,
    instrument: str,
    swap_strike: float,
    put_strike: float,
    call_strike: float,
    latest_price: float,
    cost_basis_usd: Optional[float],
    crack_spread_usd: float,
    pass_through: float,
) -> Dict[str, float]:
    """Compute unhedged and hedged monthly cash flow (USD) at a given spot price."""
    if persona == "upstream_producer":
        basis = cost_basis_usd if cost_basis_usd is not None else 0.0
        unhedged_per_bbl = spot - basis
    elif persona == "airline_buyer":
        unhedged_per_bbl = -spot
    elif persona == "refiner":
        # Margin expands modestly when crude falls and compresses on acute spikes
        unhedged_per_bbl = crack_spread_usd + (pass_through - 1.0) * (spot - latest_price)
    else:
        raise ValueError(f"Unsupported persona: {persona!r}")

    payoff_per_bbl = _hedge_payoff_per_bbl(
        spot, persona, instrument, swap_strike, put_strike, call_strike
    )
    hedged_per_bbl = unhedged_per_bbl + hedge_ratio * payoff_per_bbl

    unhedged_cf = unhedged_per_bbl * volume_bbl
    hedged_cf = hedged_per_bbl * volume_bbl
    hedge_payoff_total = hedge_ratio * payoff_per_bbl * volume_bbl

    return {
        "spot_price": round(spot, 4),
        "unhedged_cash_flow": round(unhedged_cf, 2),
        "hedged_cash_flow": round(hedged_cf, 2),
        "hedge_payoff_usd": round(hedge_payoff_total, 2),
        "hedge_benefit_usd": round(hedged_cf - unhedged_cf, 2),
        "unhedged_per_bbl": round(unhedged_per_bbl, 4),
        "hedged_per_bbl": round(hedged_per_bbl, 4),
    }


def _solve_breakeven_prices(
    *,
    persona: str,
    hedge_ratio: float,
    instrument: str,
    swap_strike: float,
    put_strike: float,
    call_strike: float,
    latest_price: float,
    cost_basis_usd: Optional[float],
    crack_spread_usd: float,
    pass_through: float,
) -> Dict[str, Optional[float]]:
    """Compute unhedged and hedged breakeven barrel prices.

    - Upstream Producer: spot price where cash flow meets target
      (``cost_basis_usd`` if specified, else ``latest_price``).
    - Airline / Fuel Buyer: spot price where net fuel cost matches baseline
      outflow at ``latest_price`` (i.e., ``-latest_price`` per barrel).
    - Refiner: crude spot price where refining margin reaches $0/bbl.
    """
    if persona == "upstream_producer":
        target_cf_per_bbl = 0.0 if cost_basis_usd is not None else latest_price
        unhedged_be = cost_basis_usd if cost_basis_usd is not None else latest_price
    elif persona == "airline_buyer":
        target_cf_per_bbl = -latest_price
        unhedged_be = latest_price
    else:
        # Refiner: crack_spread + (pass_through - 1) * (S - latest_price) == 0
        target_cf_per_bbl = 0.0
        denom = 1.0 - pass_through
        unhedged_be = (latest_price + crack_spread_usd / denom) if denom > 1e-6 else None

    def hedged_per_bbl(spot: float) -> float:
        return _persona_cash_flow(
            spot,
            persona=persona,
            volume_bbl=1.0,
            hedge_ratio=hedge_ratio,
            instrument=instrument,
            swap_strike=swap_strike,
            put_strike=put_strike,
            call_strike=call_strike,
            latest_price=latest_price,
            cost_basis_usd=cost_basis_usd,
            crack_spread_usd=crack_spread_usd,
            pass_through=pass_through,
        )["hedged_per_bbl"]

    # Analytical / bisection root over physically plausible spot prices [0, 500]
    if hedge_ratio == 0.0:
        hedged_be = unhedged_be
    elif instrument == "swap" and hedge_ratio >= 1.0 - 1e-9:
        # Fully swapped cash flow is constant with respect to spot (except refiner pass-through)
        if persona == "refiner":
            pass
        else:
            hedged_be = None
            return {
                "breakeven_unhedged_usd": round(unhedged_be, 4) if unhedged_be is not None else None,
                "breakeven_hedged_usd": hedged_be,
            }

    lo, hi = 0.0, 500.0
    f_lo = hedged_per_bbl(lo) - target_cf_per_bbl
    f_hi = hedged_per_bbl(hi) - target_cf_per_bbl

    hedged_be: Optional[float] = None
    if abs(f_lo) < 1e-6:
        hedged_be = lo
    elif abs(f_hi) < 1e-6:
        hedged_be = hi
    elif (f_lo < 0 < f_hi) or (f_hi < 0 < f_lo):
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            f_mid = hedged_per_bbl(mid) - target_cf_per_bbl
            if abs(f_mid) < 1e-7:
                lo = hi = mid
                break
            if (f_lo < 0 and f_mid < 0) or (f_lo > 0 and f_mid > 0):
                lo, f_lo = mid, f_mid
            else:
                hi = mid
        hedged_be = round(0.5 * (lo + hi), 4)

    return {
        "breakeven_unhedged_usd": round(unhedged_be, 4) if unhedged_be is not None else None,
        "breakeven_hedged_usd": hedged_be,
    }


def run_stress_test(
    *,
    latest_price: float,
    forecasted_price: float,
    p10: float,
    p90: float,
    params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run deterministic hedging and shock stress-test P&L analysis."""
    cfg = dict(params or {})

    persona = str(cfg.get("persona", "upstream_producer")).strip().lower()
    if persona not in PERSONA_LABELS:
        raise ValueError(
            f"Unsupported persona {persona!r}. Must be one of {sorted(PERSONA_LABELS)}."
        )

    latest = _validate_positive_float(latest_price, "latest_price")
    forecast = _validate_positive_float(forecasted_price, "forecasted_price")
    p10_val = _validate_positive_float(p10, "p10", allow_zero=True)
    p90_val = _validate_positive_float(p90, "p90", allow_zero=True)

    volume_bbl = _validate_positive_float(cfg.get("volume_bbl", 100_000), "volume_bbl")
    hedge_ratio = _validate_positive_float(
        cfg.get("hedge_ratio", 0.5), "hedge_ratio", allow_zero=True
    )
    if hedge_ratio > 1.0:
        raise ValueError(f"'hedge_ratio' must be between 0 and 1, got {hedge_ratio}")

    instrument = str(cfg.get("instrument", "swap")).strip().lower()
    if instrument not in {"swap", "collar"}:
        raise ValueError(f"Unsupported instrument {instrument!r}. Must be 'swap' or 'collar'.")

    swap_strike = _validate_positive_float(
        cfg.get("swap_strike") if cfg.get("swap_strike") is not None else latest,
        "swap_strike",
    )
    default_put = round(min(latest * 0.92, p10_val if p10_val > 0 else latest * 0.92), 2)
    default_call = round(max(latest * 1.08, p90_val if p90_val > 0 else latest * 1.08), 2)
    put_strike = _validate_positive_float(
        cfg.get("put_strike") if cfg.get("put_strike") is not None else default_put,
        "put_strike",
    )
    call_strike = _validate_positive_float(
        cfg.get("call_strike") if cfg.get("call_strike") is not None else default_call,
        "call_strike",
    )
    if put_strike > call_strike:
        raise ValueError(
            f"'put_strike' ({put_strike}) must be <= 'call_strike' ({call_strike})."
        )

    raw_cost_basis = cfg.get("cost_basis_usd")
    cost_basis_usd = (
        _validate_positive_float(raw_cost_basis, "cost_basis_usd", allow_zero=True)
        if raw_cost_basis is not None and raw_cost_basis != ""
        else None
    )
    crack_spread_usd = _validate_positive_float(
        cfg.get("crack_spread_usd", 18.0), "crack_spread_usd", allow_zero=True
    )
    pass_through = _validate_positive_float(
        cfg.get("pass_through", 0.70), "pass_through", allow_zero=True
    )
    if pass_through > 1.0:
        raise ValueError(f"'pass_through' must be <= 1.0, got {pass_through}")

    shock_preset = cfg.get("shock_preset")
    if shock_preset is not None and str(shock_preset).strip() != "":
        shock_preset = str(shock_preset).strip().lower()
        if shock_preset not in _SHOCK_LOOKUP and shock_preset != "baseline":
            raise ValueError(
                f"Unknown shock_preset {shock_preset!r}. Valid presets: {sorted(_SHOCK_LOOKUP)}"
            )
    else:
        shock_preset = "baseline"

    custom_mult = cfg.get("custom_multiplier")
    if custom_mult is not None and custom_mult != "":
        custom_mult_val = _validate_positive_float(custom_mult, "custom_multiplier")
    else:
        custom_mult_val = None

    def eval_spot(spot: float) -> Dict[str, float]:
        return _persona_cash_flow(
            spot,
            persona=persona,
            volume_bbl=volume_bbl,
            hedge_ratio=hedge_ratio,
            instrument=instrument,
            swap_strike=swap_strike,
            put_strike=put_strike,
            call_strike=call_strike,
            latest_price=latest,
            cost_basis_usd=cost_basis_usd,
            crack_spread_usd=crack_spread_usd,
            pass_through=pass_through,
        )

    baseline = eval_spot(forecast)
    breakevens = _solve_breakeven_prices(
        persona=persona,
        hedge_ratio=hedge_ratio,
        instrument=instrument,
        swap_strike=swap_strike,
        put_strike=put_strike,
        call_strike=call_strike,
        latest_price=latest,
        cost_basis_usd=cost_basis_usd,
        crack_spread_usd=crack_spread_usd,
        pass_through=pass_through,
    )
    baseline.update(breakevens)

    def with_deltas(res: Dict[str, float]) -> Dict[str, float]:
        out = dict(res)
        out["unhedged_pnl_delta"] = round(
            res["unhedged_cash_flow"] - baseline["unhedged_cash_flow"], 2
        )
        out["hedged_pnl_delta"] = round(
            res["hedged_cash_flow"] - baseline["hedged_cash_flow"], 2
        )
        return out

    p10_outcome = with_deltas(eval_spot(p10_val))
    p90_outcome = with_deltas(eval_spot(p90_val))

    scenarios_to_run = list(SHOCK_PRESETS)
    if custom_mult_val is not None:
        scenarios_to_run.append(
            {
                "id": "custom",
                "label": f"Custom Shock ({custom_mult_val:.2f}x)",
                "multiplier": custom_mult_val,
                "description": "User-supplied forecast multiplier.",
            }
        )

    shock_scenarios: List[Dict[str, Any]] = []
    selected_shock: Optional[Dict[str, Any]] = None
    for sc in scenarios_to_run:
        shocked_spot = forecast * float(sc["multiplier"])
        sc_res = with_deltas(eval_spot(shocked_spot))
        entry = {
            "id": sc["id"],
            "label": sc["label"],
            "multiplier": sc["multiplier"],
            "description": sc["description"],
            "shocked_price": round(shocked_spot, 4),
            **sc_res,
        }
        shock_scenarios.append(entry)
        if sc["id"] == shock_preset:
            selected_shock = entry

    if shock_preset == "baseline":
        selected_shock = {
            "id": "baseline",
            "label": "Baseline LSTM Forecast",
            "multiplier": 1.0,
            "description": "Unshocked baseline forecast.",
            "shocked_price": round(forecast, 4),
            **with_deltas(baseline),
        }

    return {
        "persona": persona,
        "persona_label": PERSONA_LABELS[persona],
        "inputs": {
            "volume_bbl": round(volume_bbl, 2),
            "hedge_ratio": round(hedge_ratio, 4),
            "instrument": instrument,
            "swap_strike": round(swap_strike, 4),
            "put_strike": round(put_strike, 4),
            "call_strike": round(call_strike, 4),
            "shock_preset": shock_preset,
            "cost_basis_usd": round(cost_basis_usd, 4) if cost_basis_usd is not None else None,
            "crack_spread_usd": round(crack_spread_usd, 4),
            "pass_through": round(pass_through, 4),
        },
        "market_context": {
            "latest_price": round(latest, 4),
            "forecasted_price": round(forecast, 4),
            "p10": round(p10_val, 4),
            "p90": round(p90_val, 4),
        },
        "baseline": baseline,
        "p10_outcome": p10_outcome,
        "p90_outcome": p90_outcome,
        "selected_shock": selected_shock,
        "shock_scenarios": shock_scenarios,
    }


def _extract_quote_price(quotes: Mapping[str, Any], key: str) -> float:
    raw = quotes.get(key)
    if isinstance(raw, Mapping):
        raw = raw.get("price")
    return _validate_positive_float(raw, key)


def compute_commodity_spreads(
    quotes: Mapping[str, Any],
    latest_price: float,
    forecasted_price: float,
) -> Dict[str, Any]:
    """Compute 3:2:1 crack spread, Brent-WTI diff, forward curve slope, and alignment."""
    wti = _extract_quote_price(quotes, "wti")
    brent = _extract_quote_price(quotes, "brent")
    rbob = _extract_quote_price(quotes, "rbob")
    ulsd = _extract_quote_price(quotes, "ulsd")
    deferred_6m = _extract_quote_price(quotes, "deferred_6m")

    latest = _validate_positive_float(latest_price, "latest_price")
    forecast = _validate_positive_float(forecasted_price, "forecasted_price")

    # 1. Canonical 3:2:1 Crack Spread ($/bbl)
    crack_321 = ((2.0 * rbob + 1.0 * ulsd) * 42.0 - (3.0 * wti)) / 3.0

    # 2. Brent-WTI Differential ($/bbl)
    brent_wti = brent - wti

    # 3. Forward Curve Slope ($/bbl): front-month minus 6-month deferred
    curve_slope = wti - deferred_6m
    if curve_slope > 0.25:
        curve_state = "Backwardation"
    elif curve_slope < -0.25:
        curve_state = "Contango"
    else:
        curve_state = "Flat"

    # Rule-based structural signals (+1 bullish, -1 bearish, 0 neutral)
    if curve_state == "Backwardation":
        curve_vote = 1
        curve_bias = "bullish"
    elif curve_state == "Contango":
        curve_vote = -1
        curve_bias = "bearish"
    else:
        curve_vote = 0
        curve_bias = "neutral"

    if crack_321 >= 20.0:
        crack_vote = 1
        crack_bias = "bullish"
    elif crack_321 < 12.0:
        crack_vote = -1
        crack_bias = "bearish"
    else:
        crack_vote = 0
        crack_bias = "neutral"

    if brent_wti >= 2.5:
        bw_vote = 1
        bw_bias = "bullish"
    elif brent_wti <= 0.5:
        bw_vote = -1
        bw_bias = "bearish"
    else:
        bw_vote = 0
        bw_bias = "neutral"

    votes = [curve_vote, crack_vote, bw_vote]
    structure_score = sum(votes)

    lstm_delta = forecast - latest
    if lstm_delta > 0.05:
        lstm_direction = "bullish"
    elif lstm_delta < -0.05:
        lstm_direction = "bearish"
    else:
        lstm_direction = "neutral"

    if lstm_direction == "bullish":
        supporting = sum(1 for v in votes if v > 0)
        opposing = sum(1 for v in votes if v < 0)
        if supporting >= 2 and opposing == 0:
            signal_alignment = "Confirmed"
        elif opposing >= 2 or structure_score <= -1:
            signal_alignment = "Divergent"
        else:
            signal_alignment = "Mixed"
    elif lstm_direction == "bearish":
        supporting = sum(1 for v in votes if v < 0)
        opposing = sum(1 for v in votes if v > 0)
        if supporting >= 2 and opposing == 0:
            signal_alignment = "Confirmed"
        elif opposing >= 2 or structure_score >= 1:
            signal_alignment = "Divergent"
        else:
            signal_alignment = "Mixed"
    else:
        signal_alignment = "Confirmed" if abs(structure_score) <= 1 else "Mixed"

    return {
        "crack_spread_321": {
            "value_usd": round(crack_321, 4),
            "bias": crack_bias,
            "formula": "((2 * RBOB + 1 * ULSD) * 42 - 3 * WTI) / 3",
        },
        "brent_wti_diff": {
            "value_usd": round(brent_wti, 4),
            "bias": bw_bias,
            "interpretation": "Global seaborne tightness" if brent_wti >= 2.5 else (
                "Narrow / domestic tightness" if brent_wti <= 0.5 else "Balanced Atlantic basin"
            ),
        },
        "forward_curve_slope": {
            "value_usd": round(curve_slope, 4),
            "curve_state": curve_state,
            "bias": curve_bias,
        },
        "curve_state": curve_state,
        "signal_alignment": signal_alignment,
        "confirmation_score": structure_score,
        "lstm_direction": {
            "direction": lstm_direction,
            "delta_usd": round(lstm_delta, 4),
            "latest_price": round(latest, 4),
            "forecasted_price": round(forecast, 4),
        },
        "quotes": {
            "wti": round(wti, 4),
            "brent": round(brent, 4),
            "rbob": round(rbob, 4),
            "ulsd": round(ulsd, 4),
            "deferred_6m": round(deferred_6m, 4),
        },
    }


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute quantile of empty sequence.")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _empirical_percentile(values: Sequence[float], target: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile of empty sequence.")
    count_le = sum(1 for v in values if v <= target)
    return (count_le / len(values)) * 100.0


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs)
    den_y = sum((y - mean_y) ** 2 for y in ys)
    if den_x <= 1e-12 or den_y <= 1e-12:
        return None
    return max(-1.0, min(1.0, num / math.sqrt(den_x * den_y)))


def _monthly_returns_by_ym(months: Sequence[str], prices: Sequence[float]) -> Dict[str, float]:
    by_m: Dict[str, float] = {}
    for m_raw, p_raw in zip(months, prices):
        ym = str(m_raw).strip()[:7]
        try:
            fv = float(p_raw)
        except (TypeError, ValueError):
            continue
        if ym and math.isfinite(fv) and fv > 0.0:
            by_m[ym] = fv

    ordered = sorted(by_m.items(), key=lambda kv: kv[0])
    returns: Dict[str, float] = {}
    for i in range(1, len(ordered)):
        prev_val = ordered[i - 1][1]
        cur_ym, cur_val = ordered[i]
        if prev_val > 0.0:
            returns[cur_ym] = (cur_val - prev_val) / prev_val
    return returns


def _rolling_correlation_summary(
    crude_returns: Mapping[str, float],
    factor_returns: Mapping[str, float],
    *,
    window: int = 12,
) -> Dict[str, Any]:
    common_months = sorted(set(crude_returns.keys()) & set(factor_returns.keys()))
    if len(common_months) < 3:
        return {
            "rolling_12m_corr": None,
            "trailing_avg_corr": None,
            "window_months": window,
            "overlap_months": len(common_months),
            "as_of_month": common_months[-1] if common_months else None,
        }

    eff_window = min(window, len(common_months))
    rolling_vals: List[float] = []
    for end_idx in range(eff_window, len(common_months) + 1):
        sub_months = common_months[end_idx - eff_window : end_idx]
        xs = [crude_returns[m] for m in sub_months]
        ys = [factor_returns[m] for m in sub_months]
        c = _pearson_corr(xs, ys)
        if c is not None:
            rolling_vals.append(c)

    latest_corr = rolling_vals[-1] if rolling_vals else None
    avg_corr = (sum(rolling_vals) / len(rolling_vals)) if rolling_vals else None
    return {
        "rolling_12m_corr": round(latest_corr, 4) if latest_corr is not None else None,
        "trailing_avg_corr": round(avg_corr, 4) if avg_corr is not None else None,
        "window_months": eff_window,
        "overlap_months": len(common_months),
        "as_of_month": common_months[-1],
    }


def _summarize_gpr_component(
    records: Sequence[Mapping[str, Any]], field: str, label: str
) -> Dict[str, Any]:
    vals: List[float] = []
    months: List[str] = []
    for row in records:
        try:
            fv = float(row[field])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(fv):
            vals.append(fv)
            months.append(str(row.get("month", ""))[:7])
    if not vals:
        raise ValueError(f"No valid observations for GPR field '{field}'.")

    latest_val = vals[-1]
    latest_month = months[-1]
    sorted_vals = sorted(vals)
    pct = _empirical_percentile(vals, latest_val)
    p90 = _quantile_sorted(sorted_vals, 0.90)
    mean_val = sum(vals) / len(vals)
    return {
        "label": label,
        "month": latest_month,
        "latest_value": round(latest_val, 2),
        "historical_mean": round(mean_val, 2),
        "historical_p90": round(p90, 2),
        "percentile": round(pct, 2),
        "is_above_p90": bool(pct >= 90.0),
        "sample_months": len(vals),
    }


def compute_macro_risk_radar(
    *,
    gpr_series: Sequence[Mapping[str, Any]],
    dxy_series: Sequence[Mapping[str, Any]],
    ovx_series: Sequence[Mapping[str, Any]],
    historical_dates: Sequence[str],
    historical_prices: Sequence[float],
    latest_price: float,
    forecasted_price: float,
    corr_window: int = 12,
) -> Dict[str, Any]:
    """Compute GPRT/GPRA percentiles, 12M DXY/OVX correlations, and divergence alerts."""
    if not gpr_series:
        raise ValueError("'gpr_series' cannot be empty.")
    if len(dxy_series) < 3:
        raise ValueError("'dxy_series' must contain at least 3 monthly points.")
    if len(ovx_series) < 3:
        raise ValueError("'ovx_series' must contain at least 3 monthly points.")
    if len(historical_dates) != len(historical_prices) or len(historical_dates) < 3:
        raise ValueError("'historical_dates' and 'historical_prices' must match and have >= 3 points.")

    latest = _validate_positive_float(latest_price, "latest_price")
    forecast = _validate_positive_float(forecasted_price, "forecasted_price")

    # 1. Caldara-Iacoviello GPR historical percentiles (1985-present)
    gpr_sorted = sorted(gpr_series, key=lambda r: str(r.get("month", "")))
    gpr_summary = _summarize_gpr_component(gpr_sorted, "gpr", "Composite GPR")
    gprt_summary = _summarize_gpr_component(gpr_sorted, "gprt", "Geopolitical Threats (GPRT)")
    gpra_summary = _summarize_gpr_component(gpr_sorted, "gpra", "Geopolitical Acts (GPRA)")

    # 2. DXY & OVX level/spike summaries
    dxy_sorted = sorted(dxy_series, key=lambda r: str(r["month"]))
    dxy_vals = [_validate_positive_float(r["close"], "dxy.close") for r in dxy_sorted]
    dxy_months = [str(r["month"])[:7] for r in dxy_sorted]
    dxy_latest = dxy_vals[-1]
    dxy_prev = dxy_vals[-2]
    dxy_3m_base = dxy_vals[-4] if len(dxy_vals) >= 4 else dxy_vals[0]
    dxy_mom_pct = ((dxy_latest - dxy_prev) / dxy_prev) * 100.0
    dxy_3m_pct = ((dxy_latest - dxy_3m_base) / dxy_3m_base) * 100.0
    dxy_pct = _empirical_percentile(dxy_vals, dxy_latest)
    usd_headwind = bool(dxy_latest >= 104.0 or dxy_3m_pct >= 2.0)
    if usd_headwind:
        dxy_regime = "Strong USD Headwind"
    elif dxy_latest <= 98.0 or dxy_3m_pct <= -2.0:
        dxy_regime = "Weak USD Tailwind"
    else:
        dxy_regime = "Neutral USD"

    ovx_sorted = sorted(ovx_series, key=lambda r: str(r["month"]))
    ovx_vals = [_validate_positive_float(r["close"], "ovx.close") for r in ovx_sorted]
    ovx_months = [str(r["month"])[:7] for r in ovx_sorted]
    ovx_latest = ovx_vals[-1]
    ovx_prev = ovx_vals[-2]
    ovx_mom_pct = ((ovx_latest - ovx_prev) / ovx_prev) * 100.0
    ovx_mean = sum(ovx_vals) / len(ovx_vals)
    ovx_var = sum((v - ovx_mean) ** 2 for v in ovx_vals) / max(1, len(ovx_vals) - 1)
    ovx_std = math.sqrt(ovx_var)
    ovx_z = (ovx_latest - ovx_mean) / ovx_std if ovx_std > 1e-9 else 0.0
    ovx_pct = _empirical_percentile(ovx_vals, ovx_latest)

    ovx_reasons: List[str] = []
    if ovx_latest >= 45.0:
        ovx_reasons.append(f"OVX at {ovx_latest:.1f} (>= 45 stress threshold)")
    if ovx_pct >= 85.0:
        ovx_reasons.append(f"OVX at {ovx_pct:.1f}th percentile (>= 85th)")
    if ovx_mom_pct >= 20.0:
        ovx_reasons.append(f"OVX jumped +{ovx_mom_pct:.1f}% MoM (>= +20%)")
    ovx_spike = len(ovx_reasons) > 0

    # 3. Rolling 12-month correlations between crude monthly returns and DXY / OVX
    crude_returns = _monthly_returns_by_ym(historical_dates, historical_prices)
    dxy_returns = _monthly_returns_by_ym(dxy_months, dxy_vals)
    ovx_returns = _monthly_returns_by_ym(ovx_months, ovx_vals)

    dxy_corr = _rolling_correlation_summary(crude_returns, dxy_returns, window=corr_window)
    ovx_corr = _rolling_correlation_summary(crude_returns, ovx_returns, window=corr_window)

    # 4. LSTM forecast posture & deterministic divergence alert
    lstm_delta_usd = forecast - latest
    lstm_delta_pct = (lstm_delta_usd / latest) * 100.0
    if lstm_delta_pct < -0.25:
        lstm_direction = "declining"
    elif lstm_delta_pct <= 0.5:
        lstm_direction = "flat"
    else:
        lstm_direction = "bullish"
    lstm_flat_or_declining = lstm_delta_pct <= 0.5

    gpr_high_stress = (
        gpr_summary["is_above_p90"]
        or gprt_summary["is_above_p90"]
        or gpra_summary["is_above_p90"]
    )
    divergence_alert = bool((gpr_high_stress or ovx_spike) and lstm_flat_or_declining)

    active_warnings: List[Dict[str, str]] = []
    if divergence_alert:
        triggers: List[str] = []
        if gpr_high_stress:
            peak_p = max(
                gpr_summary["percentile"],
                gprt_summary["percentile"],
                gpra_summary["percentile"],
            )
            triggers.append(f"Geopolitical risk at {peak_p:.1f}th percentile (>= 90th)")
        if ovx_spike:
            triggers.append("; ".join(ovx_reasons))
        active_warnings.append(
            {
                "code": "DIVERGENCE_ALERT",
                "severity": "high",
                "title": "Geopolitical / Volatility Divergence Alert",
                "detail": (
                    f"{' and '.join(triggers)} while univariate LSTM projects a "
                    f"{lstm_direction} move ({lstm_delta_pct:+.2f}%)."
                ),
            }
        )
    if gpr_high_stress:
        active_warnings.append(
            {
                "code": "GPR_ABOVE_P90",
                "severity": "elevated",
                "title": "Elevated Geopolitical Risk Regime",
                "detail": (
                    f"GPR {gpr_summary['percentile']:.1f}th pct | "
                    f"Threats {gprt_summary['percentile']:.1f}th pct | "
                    f"Acts {gpra_summary['percentile']:.1f}th pct."
                ),
            }
        )
    if ovx_spike:
        active_warnings.append(
            {
                "code": "OVX_SPIKE",
                "severity": "elevated",
                "title": "Crude Implied Volatility Spike",
                "detail": "; ".join(ovx_reasons),
            }
        )
    if usd_headwind:
        active_warnings.append(
            {
                "code": "USD_HEADWIND",
                "severity": "moderate",
                "title": "Strong USD Macro Headwind",
                "detail": (
                    f"DXY at {dxy_latest:.2f} ({dxy_3m_pct:+.2f}% 3M), "
                    f"12M crude–DXY corr {dxy_corr['rolling_12m_corr'] if dxy_corr['rolling_12m_corr'] is not None else 'n/a'}."
                ),
            }
        )

    alert_summary = (
        active_warnings[0]["detail"]
        if divergence_alert and active_warnings
        else "No geopolitical/OVX blind-spot divergence triggered against the LSTM forecast."
    )

    return {
        "gpr": gpr_summary,
        "gprt": gprt_summary,
        "gpra": gpra_summary,
        "dxy": {
            "month": dxy_months[-1],
            "latest_value": round(dxy_latest, 2),
            "mom_change_pct": round(dxy_mom_pct, 2),
            "three_month_change_pct": round(dxy_3m_pct, 2),
            "percentile": round(dxy_pct, 2),
            "regime_label": dxy_regime,
            "is_headwind": usd_headwind,
        },
        "ovx": {
            "month": ovx_months[-1],
            "latest_value": round(ovx_latest, 2),
            "mom_change_pct": round(ovx_mom_pct, 2),
            "historical_mean": round(ovx_mean, 2),
            "percentile": round(ovx_pct, 2),
            "z_score": round(ovx_z, 2),
            "is_spike": ovx_spike,
            "spike_reason": "; ".join(ovx_reasons) if ovx_reasons else "Within normal range",
        },
        "correlations": {
            "crude_vs_dxy": dxy_corr,
            "crude_vs_ovx": ovx_corr,
        },
        "lstm_signal": {
            "direction": lstm_direction,
            "delta_usd": round(lstm_delta_usd, 4),
            "delta_pct": round(lstm_delta_pct, 2),
            "flat_or_declining": lstm_flat_or_declining,
        },
        "divergence_alert": divergence_alert,
        "alert_summary": alert_summary,
        "warning_flags": {
            "divergence_alert": divergence_alert,
            "gpr_above_90th_pct": gpr_high_stress,
            "gprt_above_90th_pct": gprt_summary["is_above_p90"],
            "gpra_above_90th_pct": gpra_summary["is_above_p90"],
            "ovx_spike": ovx_spike,
            "usd_headwind": usd_headwind,
            "lstm_flat_or_declining": lstm_flat_or_declining,
        },
        "active_warnings": active_warnings,
    }


