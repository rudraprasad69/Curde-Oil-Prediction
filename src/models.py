"""Unsupervised 4-state Hidden Markov Model for oil market regime analysis.

Reads ``data/processed_crude_oil_price.csv`` and ``data/oil_shocks.json`` plus
read-only historical predictions from ``/api/get_predictions`` to segment
1983-2025 monthly crude oil prices into four regimes:
``Balanced``, ``Supply Shock``, ``Demand Collapse``, and
``High-Volatility Transition``, and computes regime-stratified error metrics.
"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REGIME_ORDER: Tuple[str, ...] = (
    "Balanced",
    "Supply Shock",
    "Demand Collapse",
    "High-Volatility Transition",
)

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
DEFAULT_DATA_CSV = os.path.join(_PROJECT_ROOT, "data", "processed_crude_oil_price.csv")
DEFAULT_SHOCKS_JSON = os.path.join(_PROJECT_ROOT, "data", "oil_shocks.json")


def _sample_std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(max(0.0, var))


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def load_processed_oil_csv(csv_path: str = DEFAULT_DATA_CSV) -> List[Dict[str, Any]]:
    """Load processed monthly crude oil data from CSV without pandas dependency."""
    rows: List[Dict[str, Any]] = []
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_date = (row.get("date") or "").strip()
            raw_price = (row.get("price") or "").strip()
            if not raw_date or not raw_price:
                continue
            iso_date = raw_date[:10]
            price = float(raw_price)
            raw_pct = (row.get("percentChange") or "").strip()
            pct = float(raw_pct) if raw_pct != "" else None
            rows.append({"date": iso_date, "price": price, "percent_change": pct})

    if not rows:
        raise ValueError(f"No valid price rows found in {csv_path}")

    rows.sort(key=lambda r: r["date"])
    for i, r in enumerate(rows):
        if r["percent_change"] is None:
            if i == 0 or rows[i - 1]["price"] == 0:
                r["percent_change"] = 0.0
            else:
                r["percent_change"] = (
                    (r["price"] - rows[i - 1]["price"]) / rows[i - 1]["price"]
                ) * 100.0
    return rows


def load_oil_shocks(shocks_path: str = DEFAULT_SHOCKS_JSON) -> List[Dict[str, Any]]:
    """Load curated historical OPEC+ and geopolitical shock catalog."""
    with open(shocks_path, mode="r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {shocks_path}")
    return data


def _gaussian_diag_pdf(x: Sequence[float], mean: Sequence[float], var: Sequence[float]) -> float:
    prod = 1.0
    for xd, md, vd in zip(x, mean, var):
        v = max(1e-4, vd)
        diff = xd - md
        exponent = -0.5 * (diff * diff) / v
        # Guard underflow while keeping relative state likelihoods meaningful
        exponent = max(-60.0, exponent)
        prod *= math.exp(exponent) / math.sqrt(2.0 * math.pi * v)
    return max(1e-300, prod)


def _fit_4state_hmm_and_decode(
    returns: Sequence[float],
    rolling_vols: Sequence[float],
    max_iter: int = 30,
) -> Tuple[List[int], List[List[float]], str]:
    """Fit a 4-state diagonal-Gaussian HMM via scaled Baum-Welch and Viterbi decode."""
    n = len(returns)
    k = 4

    mean_r = sum(returns) / n
    std_r = max(1e-6, _sample_std(returns))
    mean_v = sum(rolling_vols) / n
    std_v = max(1e-6, _sample_std(rolling_vols))

    if n < 12 or (_sample_std(returns) < 1e-8 and _sample_std(rolling_vols) < 1e-8):
        # Threshold classifier fallback for tiny or constant series
        q25 = _quantile(sorted(rolling_vols), 0.25)
        q75 = _quantile(sorted(rolling_vols), 0.75)
        labels: List[int] = []
        for r, v in zip(returns, rolling_vols):
            if v <= q25:
                labels.append(0)
            elif v >= q75 and r >= 0:
                labels.append(1)
            elif v >= q75 and r < 0:
                labels.append(2)
            else:
                labels.append(3)
        fallback_means = [
            [0.0, q25],
            [std_r, q75],
            [-std_r, q75],
            [0.0, 0.5 * (q25 + q75)],
        ]
        return labels, fallback_means, "rolling-volatility-threshold"

    obs: List[List[float]] = [
        [(r - mean_r) / std_r, (v - mean_v) / std_v]
        for r, v in zip(returns, rolling_vols)
    ]

    z_r_sorted = sorted(o[0] for o in obs)
    z_v_sorted = sorted(o[1] for o in obs)

    # Deterministic domain-informed initialization:
    # 0: calm/low-vol, 1: positive shock/high-vol, 2: negative shock/high-vol, 3: transition/elevated-vol
    means: List[List[float]] = [
        [0.0, _quantile(z_v_sorted, 0.25)],
        [_quantile(z_r_sorted, 0.90), _quantile(z_v_sorted, 0.85)],
        [_quantile(z_r_sorted, 0.10), _quantile(z_v_sorted, 0.85)],
        [0.0, _quantile(z_v_sorted, 0.65)],
    ]
    vars_: List[List[float]] = [[0.6, 0.4] for _ in range(k)]
    pi = [0.55, 0.15, 0.15, 0.15]
    trans = [
        [0.88 if i == j else 0.04 for j in range(k)]
        for i in range(k)
    ]

    min_var = 0.08
    prev_ll = -float("inf")

    for _ in range(max_iter):
        # Emission probabilities B[t][i]
        b = [
            [_gaussian_diag_pdf(obs[t], means[i], vars_[i]) for i in range(k)]
            for t in range(n)
        ]

        # Scaled forward pass
        alpha = [[0.0] * k for _ in range(n)]
        scales = [0.0] * n
        for i in range(k):
            alpha[0][i] = pi[i] * b[0][i]
        s0 = sum(alpha[0]) or 1e-300
        scales[0] = s0
        alpha[0] = [a / s0 for a in alpha[0]]

        for t in range(1, n):
            st = 0.0
            for j in range(k):
                val = sum(alpha[t - 1][i] * trans[i][j] for i in range(k)) * b[t][j]
                alpha[t][j] = val
                st += val
            st = st or 1e-300
            scales[t] = st
            alpha[t] = [a / st for a in alpha[t]]

        ll = sum(math.log(max(1e-300, s)) for s in scales)

        # Scaled backward pass
        beta = [[0.0] * k for _ in range(n)]
        beta[n - 1] = [1.0] * k
        for t in range(n - 2, -1, -1):
            inv_s = 1.0 / (scales[t + 1] or 1e-300)
            for i in range(k):
                beta[t][i] = (
                    sum(trans[i][j] * b[t + 1][j] * beta[t + 1][j] for j in range(k))
                    * inv_s
                )

        # Posteriors gamma[t][i]
        gamma = [[0.0] * k for _ in range(n)]
        for t in range(n):
            denom = sum(alpha[t][i] * beta[t][i] for i in range(k)) or 1e-300
            for i in range(k):
                gamma[t][i] = (alpha[t][i] * beta[t][i]) / denom

        # Update initial probs
        pi = [max(1e-4, gamma[0][i]) for i in range(k)]
        pi_sum = sum(pi)
        pi = [p / pi_sum for p in pi]

        # Update transition matrix
        for i in range(k):
            row_numer = [0.0] * k
            row_denom = sum(gamma[t][i] for t in range(n - 1)) or 1e-12
            for t in range(n - 1):
                inv_s = 1.0 / (scales[t + 1] or 1e-300)
                xi_norm = sum(
                    alpha[t][a] * trans[a][b_idx] * b[t + 1][b_idx] * beta[t + 1][b_idx]
                    for a in range(k)
                    for b_idx in range(k)
                ) * inv_s
                xi_norm = xi_norm or 1e-300
                for j in range(k):
                    xi_ij = (
                        alpha[t][i] * trans[i][j] * b[t + 1][j] * beta[t + 1][j] * inv_s
                    ) / xi_norm
                    row_numer[j] += xi_ij
            new_row = [max(1e-4, row_numer[j] / row_denom) for j in range(k)]
            rsum = sum(new_row)
            trans[i] = [v / rsum for v in new_row]

        # Update Gaussian emission parameters
        for i in range(k):
            gsum = sum(gamma[t][i] for t in range(n)) or 1e-12
            for d in range(2):
                m_id = sum(gamma[t][i] * obs[t][d] for t in range(n)) / gsum
                v_id = sum(gamma[t][i] * ((obs[t][d] - m_id) ** 2) for t in range(n)) / gsum
                means[i][d] = m_id
                vars_[i][d] = max(min_var, v_id)

        if abs(ll - prev_ll) < 1e-4:
            break
        prev_ll = ll

    # Viterbi decoding in log-space
    dp = [[0.0] * k for _ in range(n)]
    back = [[0] * k for _ in range(n)]
    for i in range(k):
        emit = math.log(_gaussian_diag_pdf(obs[0], means[i], vars_[i]))
        dp[0][i] = math.log(max(1e-12, pi[i])) + emit

    for t in range(1, n):
        for j in range(k):
            emit = math.log(_gaussian_diag_pdf(obs[t], means[j], vars_[j]))
            best_prev = 0
            best_score = -float("inf")
            for i in range(k):
                score = dp[t - 1][i] + math.log(max(1e-12, trans[i][j]))
                if score > best_score:
                    best_score = score
                    best_prev = i
            dp[t][j] = best_score + emit
            back[t][j] = best_prev

    states = [0] * n
    states[n - 1] = max(range(k), key=lambda i: dp[n - 1][i])
    for t in range(n - 2, -1, -1):
        states[t] = back[t + 1][states[t + 1]]

    return states, means, "4-state-gaussian-hmm"


def _map_states_to_regimes(
    states: Sequence[int],
    returns: Sequence[float],
    rolling_vols: Sequence[float],
    learned_means: Sequence[Sequence[float]],
) -> Dict[int, str]:
    """Map numeric hidden states deterministically to the 4 domain regime names."""
    state_stats: Dict[int, Tuple[float, float]] = {}
    for s in range(4):
        idxs = [i for i, st in enumerate(states) if st == s]
        if idxs:
            avg_ret = sum(returns[i] for i in idxs) / len(idxs)
            avg_vol = sum(rolling_vols[i] for i in idxs) / len(idxs)
            state_stats[s] = (avg_ret, avg_vol)
        else:
            state_stats[s] = (learned_means[s][0], learned_means[s][1])

    by_vol = sorted(range(4), key=lambda s: (state_stats[s][1], abs(state_stats[s][0])))
    mapping: Dict[int, str] = {
        by_vol[0]: "Balanced",
        by_vol[1]: "High-Volatility Transition",
    }

    high_vol_a, high_vol_b = by_vol[2], by_vol[3]
    if state_stats[high_vol_a][0] >= state_stats[high_vol_b][0]:
        mapping[high_vol_a] = "Supply Shock"
        mapping[high_vol_b] = "Demand Collapse"
    else:
        mapping[high_vol_b] = "Supply Shock"
        mapping[high_vol_a] = "Demand Collapse"
    return mapping


def _compute_error_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    count = len(records)
    if count == 0:
        return {
            "count": 0,
            "rmse": None,
            "mae": None,
            "mape": None,
            "accuracy_pct": None,
            "directional_accuracy_pct": None,
            "avg_residual": None,
        }

    sq_errs = [(r["actual"] - r["predicted"]) ** 2 for r in records]
    abs_errs = [abs(r["actual"] - r["predicted"]) for r in records]
    resids = [r["actual"] - r["predicted"] for r in records]
    pct_errs = [
        abs(r["actual"] - r["predicted"]) / abs(r["actual"]) * 100.0
        for r in records
        if r["actual"] != 0
    ]

    dir_records = [r for r in records if r["dir_correct"] is not None]
    dir_acc = (
        sum(1 for r in dir_records if r["dir_correct"]) / len(dir_records) * 100.0
        if dir_records
        else None
    )

    rmse = math.sqrt(sum(sq_errs) / count)
    mae = sum(abs_errs) / count
    mape = sum(pct_errs) / len(pct_errs) if pct_errs else 0.0

    return {
        "count": count,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 4),
        "accuracy_pct": round(100.0 - mape, 4),
        "directional_accuracy_pct": round(dir_acc, 4) if dir_acc is not None else None,
        "avg_residual": round(sum(resids) / count, 4),
    }


def analyze_regimes(
    rows: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    predictions: Optional[Sequence[float]] = None,
    prediction_dates: Optional[Sequence[str]] = None,
    shocks: Optional[Sequence[Mapping[str, Any]]] = None,
    csv_path: str = DEFAULT_DATA_CSV,
    shocks_path: str = DEFAULT_SHOCKS_JSON,
    vol_window: int = 6,
) -> Dict[str, Any]:
    """Classify monthly oil history into 4 regimes and compute stratified error metrics."""
    data_rows = (
        [dict(r) for r in rows] if rows is not None else load_processed_oil_csv(csv_path)
    )
    shock_windows = (
        [dict(s) for s in shocks] if shocks is not None else load_oil_shocks(shocks_path)
    )

    dates = [str(r["date"])[:10] for r in data_rows]
    prices = [float(r["price"]) for r in data_rows]
    returns = [float(r.get("percent_change", r.get("percentChange", 0.0)) or 0.0) for r in data_rows]

    # 3-month return momentum + trailing 6-month log-volatility for HMM emission features
    ret_momentum: List[float] = [
        sum(returns[max(0, i - 2) : i + 1]) / len(returns[max(0, i - 2) : i + 1])
        for i in range(len(returns))
    ]
    rolling_vols: List[float] = []
    global_ret_std = _sample_std(returns)
    for i in range(len(returns)):
        start = max(0, i - vol_window + 1)
        win = returns[start : i + 1]
        rolling_vols.append(_sample_std(win) if len(win) >= 2 else global_ret_std)
    log_vols = [math.log1p(max(0.0, v)) for v in rolling_vols]

    state_seq, learned_means, method_used = _fit_4state_hmm_and_decode(ret_momentum, log_vols)
    state_map = _map_states_to_regimes(state_seq, ret_momentum, rolling_vols, learned_means)
    regime_labels = [state_map[s] for s in state_seq]

    # Build timeline and contiguous regime spans
    timeline: List[Dict[str, Any]] = []
    for d, p, ret, rv, reg in zip(dates, prices, returns, rolling_vols, regime_labels):
        timeline.append(
            {
                "date": d,
                "price": round(p, 4),
                "percent_change": round(ret, 4),
                "rolling_vol_pct": round(rv, 4),
                "regime": reg,
            }
        )

    regime_spans: List[Dict[str, Any]] = []
    span_start = 0
    for i in range(1, len(timeline) + 1):
        if i == len(timeline) or timeline[i]["regime"] != timeline[span_start]["regime"]:
            seg = timeline[span_start:i]
            regime_spans.append(
                {
                    "regime": seg[0]["regime"],
                    "start_date": seg[0]["date"],
                    "end_date": seg[-1]["date"],
                    "months": len(seg),
                    "avg_price": round(sum(x["price"] for x in seg) / len(seg), 4),
                    "avg_return_pct": round(
                        sum(x["percent_change"] for x in seg) / len(seg), 4
                    ),
                    "avg_volatility_pct": round(
                        sum(x["rolling_vol_pct"] for x in seg) / len(seg), 4
                    ),
                }
            )
            span_start = i

    # Stratify prediction errors by regime
    regime_records: Dict[str, List[Dict[str, Any]]] = {name: [] for name in REGIME_ORDER}
    all_records: List[Dict[str, Any]] = []

    if predictions is not None and len(predictions) > 0:
        pred_floats = [float(x) for x in predictions]
        date_to_idx = {d: idx for idx, d in enumerate(dates)}

        if prediction_dates is not None and len(prediction_dates) == len(pred_floats):
            aligned_pairs = [
                (date_to_idx[d[:10]], p)
                for d, p in zip(prediction_dates, pred_floats)
                if d[:10] in date_to_idx
            ]
        else:
            offset = max(0, len(dates) - len(pred_floats))
            aligned_pairs = [
                (offset + k, p)
                for k, p in enumerate(pred_floats)
                if offset + k < len(dates)
            ]

        for idx, pred_val in aligned_pairs:
            actual_val = prices[idx]
            reg = regime_labels[idx]
            dir_correct: Optional[bool] = None
            if idx > 0:
                prev_actual = prices[idx - 1]
                actual_move = actual_val - prev_actual
                pred_move = pred_val - prev_actual
                if actual_move == 0 and pred_move == 0:
                    dir_correct = True
                elif actual_move == 0 or pred_move == 0:
                    dir_correct = False
                else:
                    dir_correct = (actual_move > 0) == (pred_move > 0)

            rec = {
                "date": dates[idx],
                "regime": reg,
                "actual": actual_val,
                "predicted": pred_val,
                "dir_correct": dir_correct,
            }
            regime_records[reg].append(rec)
            all_records.append(rec)

    regime_metrics: Dict[str, Dict[str, Any]] = {}
    for name in REGIME_ORDER:
        month_count = sum(1 for r in regime_labels if r == name)
        metrics = _compute_error_metrics(regime_records[name])
        metrics["months_in_history"] = month_count
        metrics["history_share_pct"] = round(month_count / len(regime_labels) * 100.0, 2)
        regime_metrics[name] = metrics

    crisis_records = [
        rec
        for name in ("Supply Shock", "Demand Collapse", "High-Volatility Transition")
        for rec in regime_records[name]
    ]

    return {
        "regime_spans": regime_spans,
        "shock_windows": shock_windows,
        "regime_metrics": regime_metrics,
        "overall_metrics": _compute_error_metrics(all_records),
        "calm_vs_crisis": {
            "calm": _compute_error_metrics(regime_records["Balanced"]),
            "crisis": _compute_error_metrics(crisis_records),
        },
        "timeline": timeline,
        "model_info": {
            "method": method_used,
            "states": list(REGIME_ORDER),
            "total_months": len(timeline),
            "start_date": dates[0],
            "end_date": dates[-1],
        },
    }
