"""Standalone Flask extension app exposing domain endpoints in ``src/``.

Consumes ``/api/get_predictions`` from the core backend in read-only mode
without modifying ``backend/app.py``, the Keras model, the scaler, or the
core Chart.js template.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

from flask import Blueprint, Flask, jsonify, render_template, request
from flask_cors import CORS

# Ensure project root is importable whether run as `python src/domain_api.py`
# or `python -m src.domain_api`.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.data_loader import (  # noqa: E402
    DEFAULT_CACHE_DB,
    BinaryOrParsedFetcher,
    EiaCacheStore,
    EiaServiceError,
    HttpJsonFetcher,
    MacroRiskDataError,
    MarketDataError,
    fetch_commodity_quotes,
    fetch_macro_risk_inputs,
    get_eia_fundamentals,
)
from src.models import (  # noqa: E402
    DEFAULT_DATA_CSV,
    DEFAULT_SHOCKS_JSON,
    analyze_regimes,
)
from src.predict import (  # noqa: E402
    DeskBriefError,
    GeminiBriefCaller,
    _infer_next_date,
    compute_uncertainty_bounds,
    generate_energy_desk_brief,
)
from src.utils import (  # noqa: E402
    compute_commodity_spreads,
    compute_macro_risk_radar,
    run_stress_test,
)

DEFAULT_CORE_API_URL = os.environ.get("CORE_API_URL", "http://127.0.0.1:5000")
CoreFetcher = Callable[[], Dict[str, Any]]


class UpstreamServiceError(RuntimeError):
    """Raised when the core ``/api/get_predictions`` endpoint cannot be reached."""


def fetch_core_predictions(
    core_api_url: str = DEFAULT_CORE_API_URL,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Fetch read-only prediction payload from the core ``/api/get_predictions`` route."""
    base = core_api_url.rstrip("/")
    url = f"{base}/api/get_predictions"
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise UpstreamServiceError(
            f"Core API returned HTTP {exc.code} from {url}: {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise UpstreamServiceError(
            f"Could not reach core API at {url}: {exc.reason}"
        ) from exc

    if status >= 400:
        raise UpstreamServiceError(f"Core API returned HTTP {status} from {url}")

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise UpstreamServiceError(f"Invalid JSON from core API at {url}") from exc

    if not isinstance(payload, dict) or payload.get("error"):
        err_msg = payload.get("error") if isinstance(payload, dict) else "Unexpected payload"
        raise UpstreamServiceError(f"Core API error: {err_msg}")
    return payload


def create_domain_blueprint(
    core_api_url: str = DEFAULT_CORE_API_URL,
    fetcher: Optional[CoreFetcher] = None,
    csv_path: str = DEFAULT_DATA_CSV,
    shocks_path: str = DEFAULT_SHOCKS_JSON,
    cache_db_path: str = DEFAULT_CACHE_DB,
    eia_fetcher: Optional[HttpJsonFetcher] = None,
    market_fetcher: Optional[HttpJsonFetcher] = None,
    gpr_fetcher: Optional[BinaryOrParsedFetcher] = None,
    macro_fetcher: Optional[HttpJsonFetcher] = None,
    gemini_caller: Optional[GeminiBriefCaller] = None,
) -> Blueprint:
    """Create the Flask Blueprint for companion domain endpoints and dashboard."""
    bp = Blueprint(
        "domain_api",
        __name__,
        template_folder=os.path.join(_SRC_DIR, "templates"),
    )
    _fetch: CoreFetcher = fetcher or (lambda: fetch_core_predictions(core_api_url))

    @bp.route("/", methods=["GET"])
    def domain_dashboard():
        """Serve the companion dashboard with optional confidence fan and P10-P90 readout."""
        return render_template("domain_dashboard.html")

    @bp.route("/api/get_predictions", methods=["GET"])
    def proxy_core_predictions():
        """Read-only pass-through proxy to the core ``/api/get_predictions`` endpoint."""
        try:
            payload = _fetch()
        except UpstreamServiceError as exc:
            return jsonify({"error": str(exc)}), 502
        return jsonify(payload)

    @bp.route("/api/domain/uncertainty", methods=["GET"])
    def get_uncertainty():
        """Compute volatility-adjusted conformal bounds around the LSTM forecast."""
        raw_window = request.args.get("window", default="6")
        vol_method = request.args.get("vol_method", default="hybrid").lower()
        try:
            window = int(raw_window)
        except ValueError:
            return jsonify({"error": f"Invalid 'window' parameter: {raw_window!r}"}), 400

        try:
            payload = _fetch()
        except UpstreamServiceError as exc:
            return jsonify({"error": str(exc)}), 502

        try:
            result = compute_uncertainty_bounds(
                historical_prices=payload["historical_prices"],
                predictions=payload["predictions"],
                forecasted_price=payload["forecasted_price"],
                historical_dates=payload.get("historical_dates"),
                prediction_dates=payload.get("prediction_dates"),
                latest_price=payload.get("latest_price"),
                window=window,
                vol_method=vol_method,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(result)

    @bp.route("/api/domain/regimes", methods=["GET"])
    def get_regimes():
        """Return 4-state HMM market regimes, shock windows, and stratified error metrics."""
        raw_window = request.args.get("vol_window", default="6")
        try:
            vol_window = int(raw_window)
        except ValueError:
            return jsonify({"error": f"Invalid 'vol_window' parameter: {raw_window!r}"}), 400
        if vol_window < 2:
            return jsonify({"error": f"'vol_window' must be >= 2, got {vol_window}"}), 400

        try:
            payload = _fetch()
        except UpstreamServiceError as exc:
            return jsonify({"error": str(exc)}), 502

        try:
            result = analyze_regimes(
                predictions=payload.get("predictions"),
                prediction_dates=payload.get("prediction_dates"),
                csv_path=csv_path,
                shocks_path=shocks_path,
                vol_window=vol_window,
            )
        except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(result)

    @bp.route("/api/domain/stress_test", methods=["POST"])
    def post_stress_test():
        """Run stakeholder hedging and shock stress-test simulation."""
        if request.data:
            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                return jsonify({"error": "Request body must be a valid JSON object."}), 400
        else:
            body = {}

        try:
            payload = _fetch()
        except UpstreamServiceError as exc:
            return jsonify({"error": str(exc)}), 502

        try:
            uncertainty = compute_uncertainty_bounds(
                historical_prices=payload["historical_prices"],
                predictions=payload["predictions"],
                forecasted_price=payload["forecasted_price"],
                historical_dates=payload.get("historical_dates"),
                prediction_dates=payload.get("prediction_dates"),
                latest_price=payload.get("latest_price"),
            )
            result = run_stress_test(
                latest_price=payload["latest_price"],
                forecasted_price=payload["forecasted_price"],
                p10=uncertainty["p10"],
                p90=uncertainty["p90"],
                params=body,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(result)

    @bp.route("/api/domain/fundamentals", methods=["GET"])
    def get_fundamentals():
        """Return EIA physical inventories, 5y seasonal z-scores, SPR deltas, and STEO spread."""
        live_only = request.args.get("live_only", default="0").lower() in {"1", "true", "yes"}
        try:
            payload = _fetch()
        except UpstreamServiceError as exc:
            return jsonify({"error": str(exc)}), 502

        try:
            next_date = _infer_next_date(payload.get("historical_dates"))
            result = get_eia_fundamentals(
                forecasted_price=payload["forecasted_price"],
                next_forecast_date=next_date,
                cache_db_path=cache_db_path,
                http_fetcher=eia_fetcher,
                allow_fallback=not live_only,
            )
        except EiaServiceError as exc:
            return jsonify({"error": str(exc)}), 502
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(result)

    @bp.route("/api/domain/spreads", methods=["GET"])
    def get_spreads():
        """Return 3:2:1 crack spread, Brent-WTI differential, curve slope, and LSTM alignment."""
        live_only = request.args.get("live_only", default="0").lower() in {"1", "true", "yes"}
        try:
            payload = _fetch()
        except UpstreamServiceError as exc:
            return jsonify({"error": str(exc)}), 502

        try:
            quotes_res = fetch_commodity_quotes(
                cache_db_path=cache_db_path,
                http_fetcher=market_fetcher,
                allow_fallback=not live_only,
                fallback_wti=payload["latest_price"],
            )
            spreads = compute_commodity_spreads(
                quotes=quotes_res["quotes"],
                latest_price=payload["latest_price"],
                forecasted_price=payload["forecasted_price"],
            )
            result = {
                **spreads,
                "quote_details": quotes_res["quotes"],
                "cache_info": quotes_res["cache_info"],
            }
        except MarketDataError as exc:
            return jsonify({"error": str(exc)}), 502
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(result)

    @bp.route("/api/domain/risk", methods=["GET"])
    def get_risk():
        """Return GPRT/GPRA percentiles, 12M DXY/OVX correlations, and divergence alerts."""
        live_only = request.args.get("live_only", default="0").lower() in {"1", "true", "yes"}
        raw_window = request.args.get("corr_window", default="12")
        try:
            corr_window = int(raw_window)
        except ValueError:
            return jsonify({"error": f"Invalid 'corr_window' parameter: {raw_window!r}"}), 400
        if corr_window < 3:
            return jsonify({"error": f"'corr_window' must be >= 3, got {corr_window}"}), 400

        try:
            payload = _fetch()
        except UpstreamServiceError as exc:
            return jsonify({"error": str(exc)}), 502

        try:
            inputs = fetch_macro_risk_inputs(
                cache_db_path=cache_db_path,
                gpr_fetcher=gpr_fetcher,
                macro_fetcher=macro_fetcher,
                allow_fallback=not live_only,
            )
            radar = compute_macro_risk_radar(
                gpr_series=inputs["gpr"],
                dxy_series=inputs["dxy"],
                ovx_series=inputs["ovx"],
                historical_dates=payload["historical_dates"],
                historical_prices=payload["historical_prices"],
                latest_price=payload["latest_price"],
                forecasted_price=payload["forecasted_price"],
                corr_window=corr_window,
            )
            result = {
                **radar,
                "cache_info": inputs["cache_info"],
            }
        except MacroRiskDataError as exc:
            return jsonify({"error": str(exc)}), 502
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(result)

    @bp.route("/api/domain/brief", methods=["GET"])
    def get_brief():
        """Synthesize Features 1-6 into a grounded 4-part monthly Gemini desk brief."""
        live_only = request.args.get("live_only", default="0").lower() in {"1", "true", "yes"}
        force_refresh = request.args.get("refresh", default="0").lower() in {"1", "true", "yes"}

        try:
            payload = _fetch()
        except UpstreamServiceError as exc:
            return jsonify({"error": str(exc)}), 502

        uncertainty: Optional[Dict[str, Any]] = None
        regimes: Optional[Dict[str, Any]] = None
        stress_test: Optional[Dict[str, Any]] = None
        fundamentals: Optional[Dict[str, Any]] = None
        spreads: Optional[Dict[str, Any]] = None
        risk: Optional[Dict[str, Any]] = None

        try:
            uncertainty = compute_uncertainty_bounds(
                historical_prices=payload["historical_prices"],
                predictions=payload["predictions"],
                forecasted_price=payload["forecasted_price"],
                historical_dates=payload.get("historical_dates"),
                prediction_dates=payload.get("prediction_dates"),
                latest_price=payload.get("latest_price"),
            )
        except Exception:
            uncertainty = None

        try:
            regimes = analyze_regimes(
                predictions=payload.get("predictions"),
                prediction_dates=payload.get("prediction_dates"),
                csv_path=csv_path,
                shocks_path=shocks_path,
            )
        except Exception:
            regimes = None

        if uncertainty is not None:
            try:
                stress_test = run_stress_test(
                    latest_price=payload["latest_price"],
                    forecasted_price=payload["forecasted_price"],
                    p10=uncertainty["p10"],
                    p90=uncertainty["p90"],
                    params={"persona": "upstream_producer"},
                )
            except Exception:
                stress_test = None

        try:
            next_date = _infer_next_date(payload.get("historical_dates"))
            fundamentals = get_eia_fundamentals(
                forecasted_price=payload["forecasted_price"],
                next_forecast_date=next_date,
                cache_db_path=cache_db_path,
                http_fetcher=eia_fetcher,
                allow_fallback=True,
            )
        except Exception:
            fundamentals = None

        try:
            quotes_res = fetch_commodity_quotes(
                cache_db_path=cache_db_path,
                http_fetcher=market_fetcher,
                allow_fallback=True,
                fallback_wti=payload["latest_price"],
            )
            spreads = compute_commodity_spreads(
                quotes=quotes_res["quotes"],
                latest_price=payload["latest_price"],
                forecasted_price=payload["forecasted_price"],
            )
            spreads["cache_info"] = quotes_res["cache_info"]
        except Exception:
            spreads = None

        try:
            risk_inputs = fetch_macro_risk_inputs(
                cache_db_path=cache_db_path,
                gpr_fetcher=gpr_fetcher,
                macro_fetcher=macro_fetcher,
                allow_fallback=True,
            )
            risk = compute_macro_risk_radar(
                gpr_series=risk_inputs["gpr"],
                dxy_series=risk_inputs["dxy"],
                ovx_series=risk_inputs["ovx"],
                historical_dates=payload["historical_dates"],
                historical_prices=payload["historical_prices"],
                latest_price=payload["latest_price"],
                forecasted_price=payload["forecasted_price"],
            )
            risk["cache_info"] = risk_inputs["cache_info"]
        except Exception:
            risk = None

        try:
            cache_store = EiaCacheStore(db_path=cache_db_path)
            brief = generate_energy_desk_brief(
                payload,
                uncertainty=uncertainty,
                regimes=regimes,
                stress_test=stress_test,
                fundamentals=fundamentals,
                spreads=spreads,
                risk=risk,
                cache_store=cache_store,
                force_refresh=force_refresh,
                allow_fallback=not live_only,
                gemini_caller=gemini_caller,
            )
        except DeskBriefError as exc:
            return jsonify({"error": str(exc)}), 502
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(brief)

    return bp


def create_app(
    core_api_url: str = DEFAULT_CORE_API_URL,
    fetcher: Optional[CoreFetcher] = None,
    csv_path: str = DEFAULT_DATA_CSV,
    shocks_path: str = DEFAULT_SHOCKS_JSON,
    cache_db_path: str = DEFAULT_CACHE_DB,
    eia_fetcher: Optional[HttpJsonFetcher] = None,
    market_fetcher: Optional[HttpJsonFetcher] = None,
    gpr_fetcher: Optional[BinaryOrParsedFetcher] = None,
    macro_fetcher: Optional[HttpJsonFetcher] = None,
    gemini_caller: Optional[GeminiBriefCaller] = None,
) -> Flask:
    """Create and configure the standalone Flask domain extension app."""
    domain_app = Flask(
        __name__,
        template_folder=os.path.join(_SRC_DIR, "templates"),
    )
    CORS(domain_app)
    domain_app.register_blueprint(
        create_domain_blueprint(
            core_api_url=core_api_url,
            fetcher=fetcher,
            csv_path=csv_path,
            shocks_path=shocks_path,
            cache_db_path=cache_db_path,
            eia_fetcher=eia_fetcher,
            market_fetcher=market_fetcher,
            gpr_fetcher=gpr_fetcher,
            macro_fetcher=macro_fetcher,
            gemini_caller=gemini_caller,
        )
    )
    return domain_app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("DOMAIN_API_PORT", "5001"))
    app.run(debug=True, port=port)
