# AAPL Stock Forecasting + Guardrail Optimisation Engine

A two-phase personal project extending a university group assignment on Apple stock price prediction. Phase 1 covers model selection and forecasting (EDA → ARIMA → Random Forest → LSTM). Phase 2 applies a forecast adjustment engine using Linear Programming and Constraint Programming to enforce business guardrails on the raw LSTM output.

---

## Project Structure

```
forecast_guardrail_engine/
├── data/
│   ├── AAPL_stock.csv                  # Original Kaggle dataset (1980–2022)
│   └── AAPL_guardrail_forecast.csv     # Forecast window with all layers (2017–2018)
├── Phase1_Forecasting.ipynb            # EDA + ARIMA + Random Forest + LSTM
├── Phase2_Guardrail_Optimisation.ipynb # LP + CP optimisation on LSTM output
├── streamlit_app.py                    # Interactive dashboard
├── requirements.txt
└── README.md
```

---

## Datasets

| File | Rows | Description |
|------|------|-------------|
| `AAPL_stock.csv` | 10,443 | Daily OHLCV from Yahoo Finance via Kaggle, 1980–2022 |
| `AAPL_guardrail_forecast.csv` | 442 | Forecast window: Actual + LSTM + LP Adjusted + CP Final |

---

## Phase 1 — Model Selection & Forecasting

Covers the full pipeline from raw data to trained LSTM:

- **EDA** — summary statistics, correlation heatmap, price history, monthly boxplots, moving averages
- **ARIMA(0,1,0)** — stationarity via ADF test, first-order differencing, auto_arima parameter selection
- **Random Forest** — directional classification, binary target with 0.25% threshold
- **LSTM** — 60-day sequence window, MinMaxScaler, LSTM(50) → Dropout(0.5) → Dense(1)
- **Comparison** — LSTM outperforms ARIMA (MAE 2.32 vs 11.19); Random Forest ~55.6% accuracy

Train: 2005–2016 | Test: 2017–2018 | Forecast horizon: 442 trading days

---

## Phase 2 — Guardrail Optimisation Engine

Takes the LSTM forecast from Phase 1 and applies a two-layer optimisation:

### LP Layer (scipy.optimize.linprog)
Minimises total deviation from the LSTM forecast while satisfying:
- **C1** — Adjustment limit: `|adj_t − fc_t| ≤ 5% × fc_t`
- **C2** — Confidence band: `±10% of fc_t`
- **C3** — Total budget cap: `Σ|adj_t − fc_t| ≤ budget`
- **C4 (LP)** — Daily movement cap enforced at LP level: `|adj_t − adj_{t-1}| ≤ 2.5%`

### CP Layer (iterative projection)
Enforces time-step-relational rules on the LP output:
- **C4** — Bidirectional daily cap clipping
- **C5** — Smoothness: `|adj_{t+1} − 2·adj_t + adj_{t-1}| ≤ 0.40`

### Results
| Model | MAE | RMSE | C4 Violations | C5 Violations |
|-------|-----|------|---------------|---------------|
| Raw LSTM | 1.1595 | 1.5298 | 12 | 262 |
| LP Adjusted | 1.1586 | 1.5288 | 7 | 209 |
| CP Final | 1.1374 | 1.5119 | 0 | 0 |

---

## Streamlit Dashboard

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Five pages: Forecast Overview · Guardrail Controls · Optimisation Results · Constraint Diagnostics · Model Comparison

---

## Data Source

Kaggle — [Apple Stock Price All Time](https://www.kaggle.com/datasets/alanjo/apple-stock-price-all-time), originally scraped from Yahoo Finance.
