# SERSA Industrial Demand Forecasting

Satellite project of [SERSA Industrial Bajío — Vending Machine Sales Analysis](https://github.com/Cesar423-png/SERSA_Industrial_Bajio_Sales_Analysis).  
It builds and compares five demand forecasting models for industrial vending machine sales, progressively incorporating external signals identified in previous satellite projects.

> **Central question:** Can we accurately forecast monthly industrial consumable demand — and does incorporating automotive export activity improve forecast accuracy?

---

## Key Findings

| Rank | Model | MAE | RMSE | MAPE |
|---|---|---|---|---|
| 1 | **Prophet + Exports** | **1,454.3** | **1,910.4** | **6.52%** |
| 2 | Prophet + Exports + IDI | 1,442.4 | 1,850.8 | 6.59% |
| 3 | Prophet (univariate) | 1,940.8 | 2,334.2 | 8.95% |
| 4 | Naive | 4,493.8 | 5,149.4 | 20.42% |
| 5 | Seasonal Naive | 6,781.8 | 6,886.1 | 32.81% |

**Prophet + Exports is the winning model** — achieving MAPE 6.52% on a 12-month holdout test set (May 2025 – April 2026).

### Four key conclusions

**1. Prophet vastly outperforms naive baselines.**  
Prophet univariate achieves MAPE 8.95% vs 20.42% for the Naive — more than halving the error by capturing the strong growth trend and its mid-2024 acceleration.

**2. Automotive exports improve forecast accuracy by 27%.**  
Adding `Exports_lag5` (automotive parts exports at lag +5 months) reduces MAPE from 8.95% to 6.52% — a 2.43 percentage point improvement. This confirms that the lead-lag relationship identified in *SERSA Export Activity and Industrial Consumption Dynamics* has direct forecasting value.

**3. The Industrial Demand Index adds no incremental value.**  
Prophet + Exports + IDI achieves MAPE 6.59% — marginally worse than Prophet + Exports. The IDI was constructed from export-sensitive SKUs, making `IDI_lag5` largely redundant given that `Exports_lag5` is already in the model.

**4. The model systematically underforecasts demand spikes.**  
10 of 12 test months were underforecast. The worst month — October 2025 (APE 18.7%, actual 23,544 units) — reflects a demand spike not captured by national export aggregates. This suggests client-level production surges as an important unmodeled signal.

---

## Business Context

SERSA Industrial Bajío operates vending machines supplying industrial consumables to automotive manufacturers in the Bajío region of Mexico. Accurate demand forecasting enables better inventory planning, replenishment scheduling, and capacity allocation across clients.

This project evaluates five forecasting approaches of increasing complexity, testing whether external economic signals add predictive value beyond historical sales patterns.

---

## Train / Test Split

| Split | Period | Months |
|---|---|---|
| **Train** | May 2022 – April 2025 | 36 months |
| **Test** | May 2025 – April 2026 | 12 months |

April 2022 and May 2026 are excluded as partial months — data collection started April 15, 2022 and ends May 1, 2026.

---

## Methodology

### Notebook 01 — Forecasting Dataset
**Output:** `forecasting_dataset.csv`

Constructs the unified monthly dataset from three sources: `master_sales.csv` (transaction-level sales), automotive parts trade flows (DataMéxico API, HS4 8708), and the Industrial Demand Index from *SERSA Export Activity and Industrial Consumption Dynamics*. Applies the train/test split and generates lag features (`Exports_lag5`, `IDI_lag5`).

### Notebook 02 — Baseline Models
**Output:** `baseline_metrics.csv`

Implements Naive (last observed value) and Seasonal Naive (same month prior year) forecasts. Seasonal Naive performs worse than Naive (32.81% vs 20.42% MAPE) — evidence that year-over-year comparisons fail when the business is in a sustained high-growth phase.

### Notebook 03 — Prophet Univariate
**Output:** `prophet_univariate_forecast.csv`

Prophet with trend + yearly seasonality using only historical sales. Achieves MAPE 8.95% — more than halving the Naive error by capturing the growth trend and its mid-2024 acceleration. The yearly seasonality component shows high amplitude (±300%), suggesting potential overfitting given only 3 years of training data.

### Notebook 04 — Prophet + Exports
**Output:** `prophet_exports_forecast.csv`

Adds `Exports_lag5` as an external regressor — the automotive export value from 5 months prior, which is always known at forecast time. Achieves MAPE 6.52%, a 27% relative improvement over univariate Prophet. Confirms the practical forecasting value of the lag +5 relationship identified in the correlation project.

### Notebook 05 — Prophet + Exports + IDI
**Output:** `prophet_exports_idi_forecast.csv`

Adds `IDI_lag5` as a second external regressor. Achieves MAPE 6.59% — statistically indistinguishable from Prophet + Exports. The IDI carries redundant information since it was constructed from export-sensitive SKUs.

### Notebook 06 — Model Comparison
**Output:** `06_final_model_comparison.csv`, error analysis

Consolidates MAE, RMSE, and MAPE across all five models. Performs monthly error analysis on the best model. Delivers ranking and business interpretation.

---

## Evaluation Metrics

| Metric | Interpretation |
|---|---|
| **MAE** | Average absolute error in units — interpretable as average monthly deviation |
| **RMSE** | Root mean squared error — penalizes large errors more heavily than MAE |
| **MAPE** | Mean absolute percentage error — scale-independent, enables cross-period comparison |

---

## Data Sources

| Dataset | File | Origin |
|---|---|---|
| Sales transactions | `master_sales.csv` | SERSA Industrial Bajío (main project) |
| Automotive parts trade flows | DataMéxico API CSV | Secretaría de Economía — HS4 8708 |
| Industrial Demand Index | `05_industrial_demand_index.csv` | Project 3 — *SERSA Export Activity and Industrial Consumption Dynamics* |

The IDI is sourced directly from the previous satellite project rather than recalculated, preserving pipeline integrity across the portfolio.

---

## Project Structure

```
SERSA_Industrial_Demand_Forecasting/
├── data/
│   ├── raw/                    ← master_sales.csv + trade flow CSV
│   ├── processed/              ← pipeline outputs + IDI from project 3
│   └── external/               ← source metadata
├── notebooks/
│   ├── 01_forecasting_dataset.ipynb
│   ├── 02_baseline_models.ipynb
│   ├── 03_prophet_univariate.ipynb
│   ├── 04_prophet_with_exports.ipynb
│   ├── 05_prophet_with_exports_and_idi.ipynb
│   └── 06_model_comparison.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── forecasting.py
│   ├── evaluation.py
│   └── visualization.py
├── dashboard/
│   └── powerbi/
├── outputs/
│   ├── figures/
│   ├── tables/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Notebook Overview

| # | Notebook | Input | Key Output |
|---|----------|-------|------------|
| 01 | `01_forecasting_dataset` | Raw sales + trade CSV + IDI | `forecasting_dataset.csv` — 48 months × 7 columns |
| 02 | `02_baseline_models` | `forecasting_dataset.csv` | Naive MAPE 20.42%, Seasonal Naive MAPE 32.81% |
| 03 | `03_prophet_univariate` | `forecasting_dataset.csv` | Prophet MAPE 8.95% |
| 04 | `04_prophet_with_exports` | `forecasting_dataset.csv` | Prophet + Exports MAPE **6.52%** ★ |
| 05 | `05_prophet_with_exports_and_idi` | `forecasting_dataset.csv` | Prophet + Exports + IDI MAPE 6.59% |
| 06 | `06_model_comparison` | All forecast CSVs | Final ranking + error analysis |

---

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/Cesar423-png/SERSA_Industrial_Demand_Forecasting.git
   cd SERSA_Industrial_Demand_Forecasting
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Copy source files:**
   - `master_sales.csv` → `data/raw/`
   - Trade flow CSV from DataMéxico API → `data/raw/`
   - `05_industrial_demand_index.csv` from project 3 → `data/processed/`

4. **Run the notebooks in order** from within the `notebooks/` directory:
   ```
   01 → 02 → 03 → 04 → 05 → 06
   ```

---

## Related Projects

| Project | Focus |
|---|---|
| [SERSA Industrial Bajío — Sales Analysis](https://github.com/Cesar423-png/SERSA_Industrial_Bajio_Sales_Analysis) | Business KPIs, revenue trends, profitability, Pareto |
| [SERSA Product Demand Relationship Analysis](https://github.com/Cesar423-png/SERSA_Product_Demand_Relationship_Analysis) | Inter-product correlations, lead-lag, demand network |
| [SERSA Export Activity and Industrial Consumption Dynamics](https://github.com/Cesar423-png/SERSA_Export_Activity_and_Industrial_Consumption_Dynamics) | External trade drivers, lead-lag econometrics, Industrial Demand Index |
| **This project** | Demand forecasting, Prophet, model comparison |

---

## Tech Stack

- **Python 3.14** — pandas, numpy, matplotlib, seaborn, prophet
- **Jupyter Notebook**
- **Power BI** — dashboard in progress

---

## Author

Cesar Enrique Banda Martinez — [LinkedIn](https://www.linkedin.com/in/c%C3%A9sar-banda-79b6b3262/?locale=en_US) · [GitHub](https://github.com/Cesar423-png)
