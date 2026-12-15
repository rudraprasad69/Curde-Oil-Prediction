# Crude Oil Price Prediction & Energy Market Analytics

An end-to-end crude oil price forecasting application combining an **LSTM neural network** backend (with a pure-NumPy `.keras` inference fallback) and a **companion domain analytics dashboard** covering uncertainty bands, market regimes, physical EIA fundamentals, commodity spreads, macro/geopolitical risk, stress testing, and Gemini-powered Energy Desk Briefs.

## Project Structure

```text
├── backend/
│   ├── app.py                        # Core Flask API & dashboard (port 5000)
│   ├── keras_numpy_fallback.py       # Pure-NumPy inference loader for .keras Sequential models
│   ├── crude_oil_lstm_model.keras    # Pre-trained 2-layer LSTM + Dense model
│   ├── scaler.gz                     # Fitted MinMaxScaler for WTI crude prices
│   └── templates/
│       └── index.html                # Core Chart.js forecast dashboard
├── src/
│   ├── __init__.py
│   ├── domain_api.py                 # Standalone domain extension Flask app (port 5001)
│   ├── predict.py                    # Conformal uncertainty bounds & Energy Desk Brief orchestrator
│   ├── models.py                     # 4-state HMM regime analysis & shock stratification
│   ├── utils.py                      # Hedging/shock stress-test P&L & spread/macro analytics
│   ├── data_loader.py                # EIA API v2, market quotes, GPR/macro loaders & SQLite cache
│   └── templates/
│       └── domain_dashboard.html     # Companion analytics & desk brief UI
├── data/
│   ├── crude-oil-price.csv           # Raw historical crude oil dataset
│   ├── processed_crude_oil_price.csv # Preprocessed monthly price series
│   └── oil_shocks.json               # Historical oil market shock windows
├── notebooks/
│   ├── 1_Data_Exploration_and_Preprocessing.ipynb
│   ├── 2_ARIMA_Modelling.ipynb
│   └── 3_LSTM_Modelling.ipynb
├── train_and_save.py                 # LSTM training script producing model & scaler artifacts
├── Crude_Oil_Prediction_Project_Report.pdf
└── requirements.txt
```

## Features

- **Core LSTM Forecast (`backend/app.py`, port `5000`)**:
  - Uses a 60-step look-back window on monthly crude oil prices (`data/processed_crude_oil_price.csv`).
  - Serves `/api/get_predictions` with historical prices, in-sample/out-of-sample predictions, next-step forecast, and accuracy (`100 - MAPE`).
  - Includes `backend/keras_numpy_fallback.py` so inference runs cleanly via `h5py` + `numpy` even in environments where TensorFlow native DLLs are unavailable (set `USE_TENSORFLOW=1` to force TensorFlow).
- **Domain Analytics Dashboard (`src/domain_api.py`, port `5001`)**:
  - Consumes `/api/get_predictions` in read-only mode and exposes:
    - `/api/domain/uncertainty`: Volatility-adjusted conformal `P10`–`P90` uncertainty bounds.
    - `/api/domain/regimes`: 4-state Hidden Markov Model regime segmentation (`Balanced`, `Supply Shock`, `Demand Collapse`, `High-Volatility Transition`).
    - `/api/domain/stress_test`: Deterministic hedging & shock P&L simulation (`upstream_producer`, `airline_buyer`, `refiner`).
    - `/api/domain/fundamentals`: EIA crude/Cushing/SPR inventories & STEO benchmark (with SQLite cache and fallback).
    - `/api/domain/spreads`: 3:2:1 crack spread, Brent-WTI differential, and curve slope analysis.
    - `/api/domain/risk`: Geopolitical risk (GPRT/GPRA) and DXY/OVX macro correlation radar.
    - `/api/domain/brief`: Grounded 4-part Energy Desk Brief (uses live Gemini synthesis when `GEMINI_API_KEY` is configured, with a strictly grounded numerical fallback).

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/rudraprasad69/Curde-Oil-Prediction.git
   cd Curde-Oil-Prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. *(Optional)* **Configure API keys for live enrichment**
   - PowerShell:
     ```powershell
     $env:GEMINI_API_KEY = "your-gemini-api-key"
     $env:EIA_API_KEY = "your-eia-api-key"
     ```
   - Bash:
     ```bash
     export GEMINI_API_KEY="your-gemini-api-key"
     export EIA_API_KEY="your-eia-api-key"
     ```

## Running the Application

Start both Flask servers in separate terminals from the repository root:

1. **Terminal 1 — Core LSTM Backend (port `5000`)**
   ```bash
   python backend/app.py
   ```
2. **Terminal 2 — Domain Analytics Dashboard (port `5001`)**
   ```bash
   python src/domain_api.py
   ```

Then open in your browser:
- **Core Forecast UI**: http://127.0.0.1:5000
- **Domain Analytics Dashboard**: http://127.0.0.1:5001

## Retraining the Model (Optional)

Pre-trained artifacts (`backend/crude_oil_lstm_model.keras` and `backend/scaler.gz`) are included. To retrain from `data/processed_crude_oil_price.csv`:

```bash
python train_and_save.py
```
