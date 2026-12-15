<div align="center">

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Flask-3.x-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
  <img src="https://img.shields.io/badge/TensorFlow_%2F_Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow / Keras" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Chart.js-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white" alt="Chart.js" />
  <img src="https://img.shields.io/badge/Gemini_API-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini API" />
</p>

<h1>🛢️ Crude Oil Price Prediction & Energy Market Analytics</h1>

<p>
  <strong>An end-to-end WTI crude oil forecasting and energy market intelligence platform combining a 2-layer LSTM neural network backend with conformal uncertainty quantification, 4-state HMM regime analysis, hedging stress tests, EIA fundamentals, and Gemini-powered Energy Desk Briefs.</strong>
</p>

<p>
  <a href="#-key-features"><img src="https://img.shields.io/badge/✨_Features-000000?style=for-the-badge" alt="Features" /></a>
  <a href="#%EF%B8%8F-technologies-used"><img src="https://img.shields.io/badge/🛠️_Technologies-000000?style=for-the-badge" alt="Technologies" /></a>
  <a href="#-architecture-overview"><img src="https://img.shields.io/badge/🧠_Architecture-000000?style=for-the-badge" alt="Architecture" /></a>
  <a href="#-project-directory-structure"><img src="https://img.shields.io/badge/📦_Structure-000000?style=for-the-badge" alt="Project Structure" /></a>
  <a href="#-api-endpoints"><img src="https://img.shields.io/badge/🔌_Endpoints-000000?style=for-the-badge" alt="API Endpoints" /></a>
  <a href="#%EF%B8%8F-installation--setup"><img src="https://img.shields.io/badge/⚙️_Setup-000000?style=for-the-badge" alt="Setup" /></a>
</p>

</div>

<br />

> Crude Oil Price Prediction pairs a standalone **Keras LSTM time-series backend** (with an exact pure-NumPy inference fallback) with a **companion Energy Market Domain Analytics server**. Without modifying or retraining the saved LSTM model, the domain layer transforms raw price predictions into calibrated `P10`–`P90` uncertainty bounds, Hidden Markov Model regime diagnostics, stakeholder hedging P&L simulations, EIA inventory & crack-spread benchmarks, geopolitical/macro risk radars, and grounded executive briefs.

---

## ✨ Key Features

### 📈 Core LSTM Price Forecasting (`backend/app.py`)

- **Stacked LSTM Architecture:** Uses a 2-layer LSTM (`50` units each) followed by two `Dense` layers (`25 → 1`) trained on a 60-step look-back window over monthly crude oil prices (`data/processed_crude_oil_price.csv`).
- **Pre-Trained Artifacts Included:** Ships with [crude_oil_lstm_model.keras](backend/crude_oil_lstm_model.keras) and fitted `MinMaxScaler` ([scaler.gz](backend/scaler.gz)) for immediate inference.
- **Pure-NumPy Keras Inference Fallback:** Includes [keras_numpy_fallback.py](backend/keras_numpy_fallback.py) to load `.keras` Sequential weights directly via `h5py` and `numpy` when TensorFlow native DLLs are unavailable or blocked (set `USE_TENSORFLOW=1` to force TensorFlow).
- **Interactive Forecast UI:** Displays Latest Price, Forecasted Price, and Model Accuracy (`100 - MAPE`) KPI cards alongside an interactive Chart.js historical vs. predicted price timeline ([index.html](backend/templates/index.html)).

### 📊 Volatility-Adjusted Conformal Uncertainty (`src/predict.py`)

- **Asymmetric Confidence Bounds:** Computes calibrated `P10`–`P90` uncertainty intervals around the LSTM point forecast without retraining the underlying model.
- **Hybrid Volatility Scaling:** Adapts interval width dynamically to recent market volatility via `/api/domain/uncertainty`.

### 🧭 4-State HMM Market Regime Analysis (`src/models.py`)

- **Unsupervised Regime Segmentation:** Classifies 1983–2025 monthly crude oil prices into four regimes: `Balanced`, `Supply Shock`, `Demand Collapse`, and `High-Volatility Transition`.
- **Historical Shock Alignment:** Overlays documented market shock windows from [oil_shocks.json](data/oil_shocks.json) and computes regime-stratified prediction error metrics (`/api/domain/regimes`).

### ⚖️ Stakeholder Hedging & Shock Stress-Test Engine (`src/utils.py`)

- **Multi-Persona P&L Modeling:** Evaluates unhedged vs. hedged monthly cash flows, breakeven barrel prices, and shock P&L deltas across three industry personas: `upstream_producer`, `airline_buyer`, and `refiner`.
- **Built-In Shock Scenarios:** Simulates `OPEC+ 1.5M bpd Cut` (`+14%`), `Strait of Hormuz Disruption` (`+35%`), and `Global Recession Demand Drop` (`-28%`) via `/api/domain/stress_test`.

### 🛢️ EIA Physical Fundamentals & Commodity Spreads (`src/data_loader.py`, `src/utils.py`)

- **EIA API v2 Integration:** Pulls U.S. commercial crude stocks (`WCESTUS1`), Cushing, OK hub inventories (`W_EPC0_SAX_YCUOK_MBBL`), Strategic Petroleum Reserve levels (`WCSSTUS1`), and STEO WTI consensus forecasts (`WTIPUUS`), computing 5-year seasonal z-scores and SPR deltas (`/api/domain/fundamentals`).
- **Refining & Curve Spreads:** Tracks the 3:2:1 crack spread, Brent–WTI differential, forward curve slope, and alignment with the LSTM forecast (`/api/domain/spreads`).
- **Resilient Local Caching:** Persists fetched market and EIA series in a local SQLite cache (`data/eia_cache.db`, 6-hour TTL) with graceful offline fallbacks.

### 🌍 Macro & Geopolitical Risk Radar (`src/data_loader.py`, `src/utils.py`)

- **Geopolitical & Macro Signals:** Monitors GPRT/GPRA percentiles alongside rolling 12-month DXY (U.S. Dollar Index) and OVX (Oil Volatility Index) correlations to surface regime divergence alerts (`/api/domain/risk`).

### 🤖 Gemini-Powered Energy Desk Brief (`src/predict.py`)

- **Grounded 4-Part Synthesis:** Consolidates forecasts, uncertainty bounds, regimes, fundamentals, spreads, and risk metrics via the Google Gemini Interactions API (`google-genai`, strict JSON schema) into an executive brief (`/api/domain/brief`).
- **Deterministic Fallback Mode:** Automatically generates a strictly grounded numerical brief whenever `GEMINI_API_KEY` is not configured in the environment.

### 📓 Research Notebooks & Technical Report (`notebooks/`)

- **Full Modeling Lifecycle:** Includes Jupyter notebooks for [1_Data_Exploration_and_Preprocessing.ipynb](notebooks/1_Data_Exploration_and_Preprocessing.ipynb), [2_ARIMA_Modelling.ipynb](notebooks/2_ARIMA_Modelling.ipynb), and [3_LSTM_Modelling.ipynb](notebooks/3_LSTM_Modelling.ipynb), plus [Crude_Oil_Prediction_Project_Report.pdf](Crude_Oil_Prediction_Project_Report.pdf).

---

## 🛠️ Technologies Used

### Backend & Machine Learning Core

<p align="left">
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/python/python-original-wordmark.svg" alt="Python" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/flask/flask-original-wordmark.svg" alt="Flask" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/tensorflow/tensorflow-original-wordmark.svg" alt="TensorFlow" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/keras/keras-original-wordmark.svg" alt="Keras" width="60" height="60" />
</p>

- **Python 3.11+** — Core runtime for model training, inference, and REST services
- **Flask & Flask-CORS** — Dual-service web APIs and server-rendered dashboard templates
- **TensorFlow / Keras & Pure-NumPy Fallback** — 2-layer LSTM training and cross-environment `.keras` inference via `h5py` + `numpy`

### Data Engineering & Scientific Computing

<p align="left">
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/numpy/numpy-original-wordmark.svg" alt="NumPy" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/pandas/pandas-original-wordmark.svg" alt="Pandas" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/scikitlearn/scikitlearn-original.svg" alt="scikit-learn" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/sqlite/sqlite-original-wordmark.svg" alt="SQLite" width="60" height="60" />
</p>

- **NumPy & Pandas** — Time-series windowing, matrix inference, and numerical analytics
- **scikit-learn & joblib** — `MinMaxScaler` preprocessing and serialized scaler persistence
- **SQLite** — Local TTL caching for EIA inventories, market quotes, macro series, and Energy Desk Briefs
- **Statsmodels & Jupyter** — ARIMA baseline modeling and exploratory notebooks

### Frontend Visualization & External Intelligence

<p align="left">
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/html5/html5-original-wordmark.svg" alt="HTML5" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/css3/css3-original-wordmark.svg" alt="CSS3" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/javascript/javascript-original.svg" alt="JavaScript" width="60" height="60" />
</p>

- **Chart.js & `chartjs-adapter-date-fns`** — Interactive time-series forecast charts and confidence fan overlays
- **Google GenAI SDK (`google-genai`)** — Structured JSON brief generation via the Gemini Interactions API
- **EIA API v2** — Live U.S. crude inventory and Short-Term Energy Outlook benchmarks

### Development & Version Control

<p align="left">
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/git/git-original.svg" alt="Git" width="60" height="60" />
  &nbsp;&nbsp;
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/github/github-original.svg" alt="GitHub" width="60" height="60" />
</p>

- **Git & GitHub** — Source control and repository hosting

---

## 🧠 Architecture Overview

The platform uses a **read-only decoupled two-service architecture**: the Domain Analytics service consumes `/api/get_predictions` from the Core LSTM service without altering the trained model weights or scaler.

```text
┌──────────────────────────────────────────────────────────────────┐
│                 Core LSTM Backend (Port 5000)                    │
│  backend/app.py + backend/keras_numpy_fallback.py                │
│  Loads crude_oil_lstm_model.keras + scaler.gz + processed CSV    │
└───────────────────────┬────────────────────────┬─────────────────┘
                        │ HTTP GET               │ Renders
                        │ /api/get_predictions   ▼
                        │              ┌───────────────────────────┐
                        │              │  Core Forecast UI (/)     │
                        │              │  backend/templates/       │
                        │              │  index.html               │
                        ▼              └───────────────────────────┘
┌──────────────────────────────────────────────────────────────────┐
│              Domain Analytics Service (Port 5001)                │
│                     src/domain_api.py                            │
├──────────────────────┬───────────────────────┬───────────────────┤
│   src/predict.py     │    src/models.py      │   src/utils.py    │
│  • Conformal P10/P90 │  • 4-State HMM        │  • Stress-Test    │
│  • Gemini Desk Brief │  • Shock Windows      │  • Crack Spreads  │
│                      │                       │  • Risk Radar     │
└──────────┬───────────┴───────────┬───────────┴─────────┬─────────┘
           │                       │                     │
           ▼                       ▼                     ▼
┌─────────────────────┐  ┌───────────────────┐  ┌──────────────────┐
│ Google Gemini API   │  │ src/data_loader.py│  │ Domain Dashboard │
│ (google-genai SDK)  │  │ EIA v2 + SQLite   │  │ domain_dashboard  │
└─────────────────────┘  └───────────────────┘  └──────────────────┘
```

### Architecture Principles

- **Non-invasive extension:** `src/domain_api.py` consumes core predictions read-only over HTTP (`CORE_API_URL`, default `http://127.0.0.1:5000`).
- **Runtime resilience:** Automatic NumPy `.keras` inference fallback ensures reliable execution even without TensorFlow native DLLs, while SQLite caching and deterministic fallbacks keep external APIs non-blocking.
- **Modular separation:** Data ingestion (`data_loader.py`), regime modeling (`models.py`), conformal/LLM orchestration (`predict.py`), and financial analytics (`utils.py`) are cleanly isolated.

---

## 📦 Project Directory Structure

```text
Curde-Oil-Prediction/
│
├── backend/
│   ├── app.py                                # Core Flask server & /api/get_predictions (port 5000)
│   ├── keras_numpy_fallback.py               # Pure-NumPy .keras Sequential LSTM/Dense loader
│   ├── crude_oil_lstm_model.keras            # Pre-trained Keras 3 LSTM model archive
│   ├── scaler.gz                             # Serialized scikit-learn MinMaxScaler
│   └── templates/
│       └── index.html                        # Core Chart.js forecast dashboard
│
├── src/
│   ├── __init__.py
│   ├── domain_api.py                         # Companion domain Flask app & blueprint (port 5001)
│   ├── data_loader.py                        # EIA API v2, quotes, GPR/macro loaders & SQLite cache
│   ├── models.py                             # 4-state HMM market regime & shock error stratification
│   ├── predict.py                            # Conformal uncertainty bounds & Energy Desk Brief
│   ├── utils.py                              # Hedging stress tests, crack spreads & risk radar
│   └── templates/
│       └── domain_dashboard.html             # Interactive domain analytics & desk brief UI
│
├── data/
│   ├── crude-oil-price.csv                   # Raw historical crude oil dataset
│   ├── processed_crude_oil_price.csv         # Preprocessed monthly WTI price series
│   └── oil_shocks.json                       # Annotated historical oil shock windows
│
├── notebooks/
│   ├── 1_Data_Exploration_and_Preprocessing.ipynb
│   ├── 2_ARIMA_Modelling.ipynb
│   └── 3_LSTM_Modelling.ipynb
│
├── train_and_save.py                         # Script to retrain and export the LSTM model & scaler
├── Crude_Oil_Prediction_Project_Report.pdf   # Project documentation & analysis report
├── requirements.txt                          # Python package dependencies
├── .gitignore                                # Git exclusion rules
└── README.md                                 # Project documentation
```

---

## 🔌 API Endpoints

### Core Backend (`http://127.0.0.1:5000`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Core LSTM Forecast dashboard (`index.html`) |
| `GET` | `/api/get_predictions` | Returns historical series, LSTM predictions, next-step forecast, and accuracy |

### Domain Analytics Extension (`http://127.0.0.1:5001`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Domain Analytics Dashboard (`domain_dashboard.html`) |
| `GET` | `/api/get_predictions` | Read-only proxy to the core backend `/api/get_predictions` |
| `GET` | `/api/domain/uncertainty` | Volatility-adjusted conformal `P10`–`P90` forecast bounds |
| `GET` | `/api/domain/regimes` | 4-state HMM market regimes, shock windows, and stratified error metrics |
| `POST` | `/api/domain/stress_test` | Hedging & shock P&L simulation (`upstream_producer`, `airline_buyer`, `refiner`) |
| `GET` | `/api/domain/fundamentals` | EIA commercial/Cushing/SPR inventories & STEO consensus benchmark |
| `GET` | `/api/domain/spreads` | 3:2:1 crack spread, Brent–WTI differential, and forward curve slope |
| `GET` | `/api/domain/risk` | GPRT/GPRA percentiles and rolling 12-month DXY/OVX correlation radar |
| `GET` | `/api/domain/brief` | 4-part Energy Desk Brief (live Gemini synthesis or grounded fallback) |

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/rudraprasad69/Curde-Oil-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Curde-Oil-Prediction
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Configure environment variables for live APIs

- **Windows PowerShell:**
  ```powershell
  $env:GEMINI_API_KEY = "your-gemini-api-key"
  $env:EIA_API_KEY = "your-eia-api-key"
  ```
- **macOS / Linux (Bash):**
  ```bash
  export GEMINI_API_KEY="your-gemini-api-key"
  export EIA_API_KEY="your-eia-api-key"
  ```

### 5. Start Terminal 1 — Core LSTM Backend (`port 5000`)

```bash
python backend/app.py
```

### 6. Start Terminal 2 — Domain Analytics Dashboard (`port 5001`)

```bash
python src/domain_api.py
```

### 7. Open the applications in your browser

```text
Core Forecast Dashboard:      http://127.0.0.1:5000
Domain Analytics Dashboard:   http://127.0.0.1:5001
```

### 8. (Optional) Retrain the LSTM model

Pre-trained artifacts are already included in `backend/`. To retrain from `data/processed_crude_oil_price.csv`:

```bash
python train_and_save.py
```

---

## ⚡ Performance & Engineering Highlights

- **Fast, dependency-resilient LSTM inference:** Pure-NumPy `.keras` forward pass matches TensorFlow/PyTorch float32 outputs within `~6e-8` while starting in under 2 seconds
- **Zero modification to core model artifacts:** All domain analytics layers wrap `/api/get_predictions` without altering `crude_oil_lstm_model.keras` or `scaler.gz`
- **Resilient external data pipeline:** 6-hour SQLite caching (`data/eia_cache.db`) and offline fallbacks prevent external API outages from breaking dashboard availability
- **Strict LLM grounding:** Gemini Energy Desk Briefs use a strict JSON response schema with a deterministic numerical fallback when no API key is configured
- **Multi-persona risk modeling:** Covers upstream producers, airline fuel buyers, and refiners under preset and custom price-shock scenarios

---

## 📝 License

No `LICENSE` file is currently included in this repository. Add a `LICENSE` file (such as the MIT License) if you plan to distribute or open-source the project under a specific license.
