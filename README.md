# Quest 2 – Sales Forecasting for a Business (Days 1–7)

A complete, modular Python Data Analytics and Sales Forecasting application built for a Data Analyst internship (**Quest 2 – Forecast for a Business**). The system covers the full analytics lifecycle: raw data inspection, data cleaning, Exploratory Data Analysis (EDA), Moving Average & Linear Regression forecasting, chronological model evaluation, an interactive Streamlit + Plotly BI dashboard, and an executive PDF business report.

---

## 1. Project Overview

This application turns raw multi-regional transaction exports into validated historical insights and actionable 7-, 14-, and 30-day revenue forecasts. It is designed with beginner-friendly, modular Python code and clear business terminology so both analysts and business owners can inspect past performance, evaluate forecast accuracy, and export decision-ready reports.

---

## 2. Business Problem

*NexLevr Office & Tech Supply* is a multi-regional retail and B2B distributor selling **Electronics**, **Accessories**, **Office Supplies**, and **Furniture** across four sales regions (**North**, **South**, **East**, **West**). Without reliable sales visibility and forward-looking demand estimates, the business faces stockouts during seasonal peaks (such as Q4 holidays) and excess inventory during post-holiday slowdowns.

---

## 3. Project Objectives

- Load and inspect raw sales CSV data and document data quality issues without altering original raw files.
- Clean duplicates, missing values, mixed date formats, invalid numbers, and revenue mismatches.
- Calculate core business KPIs and analyse daily, weekly, monthly, product, category, and regional sales trends.
- Prepare a continuous daily time series and build **Moving Average** and **Linear Regression** forecasting models without data leakage.
- Evaluate models on a chronological 80/20 split using **MAE**, **MSE**, **RMSE**, and safely guarded **MAPE**.
- Provide an interactive **Streamlit + Plotly** dashboard with filters, model/horizon controls, and CSV/PDF/PNG downloads.
- Deliver a plain-language **executive PDF business report** for stakeholders.

---

## 4. Technology Stack

- **Python 3.13** – Core programming language
- **Pandas & NumPy** – Data manipulation, cleaning, and time-series aggregation
- **Matplotlib & Seaborn** – Static publication-quality EDA and forecasting visualizations
- **Scikit-learn** – Linear Regression modeling (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`) and error metrics
- **Plotly & Streamlit** – Interactive Business Intelligence dashboard (`dashboard.py`)
- **ReportLab** – Multi-section executive PDF report generation
- **Jupyter Notebook** – Interactive exploratory walkthrough (`notebooks/sales_analysis.ipynb`)

---

## 5. Dataset Description

Raw dataset path: `data/raw/sales.csv` (18 months of daily transactions, `2024-07-01` to `2025-12-31`).

| Column | Description & Business Significance |
|---|---|
| `Order ID` | Unique transaction identifier; essential for auditing orders and detecting duplicate records. |
| `Order Date` | Transaction date; primary time index for trend, seasonality, and forecasting models. |
| `Product` | Individual item/SKU name; identifies top revenue generators and unit-volume drivers. |
| `Category` | Product grouping (`Electronics`, `Accessories`, `Office Supplies`, `Furniture`). |
| `Quantity Sold` | Number of units purchased per order; measures physical demand. |
| `Unit Price` | Price per single unit (USD); validates transaction economics. |
| `Revenue` | Total transaction value (`Quantity Sold × Unit Price`); primary financial KPI. |
| `Region` | Geographic sales territory (`North`, `South`, `East`, `West`). |

---

## 6. Data Cleaning Methodology (Day 2)

Implemented in `src/data_cleaning.py` (preserving `data/raw/sales.csv` read-only and outputting `data/processed/cleaned_sales.csv`):
1. Removed `26` exact duplicate rows.
2. Standardized inconsistent casing, whitespace, and abbreviations across `Product` (`108`), `Category` (`160`), and `Region` (`161`).
3. Standardized `192` non-ISO date strings into `datetime64` and removed `4` unparseable dates.
4. Recovered/imputed missing values without blind deletion (`Order ID`, `Category` via product lookup, `Region` as `"Unknown"`, `Unit Price` and `Quantity Sold` via `Revenue`/product median).
5. Removed `11` invalid records (`7` with `Quantity Sold <= 0`, `4` with `Unit Price <= 0`).
6. Recalculated `Revenue = Quantity Sold × Unit Price` across all `3,216` cleaned rows (fixing `15` mismatched values and `20` missing values).
7. Investigated IQR outliers (`23` quantity outliers, `274` revenue outliers) and retained them after confirming they match valid catalog prices for legitimate bulk corporate orders.

---

## 7. Exploratory Data Analysis (Day 3)

Implemented in `src/analysis.py`:
- **10 Core KPIs:** Total Revenue (`$1,163,539.17`), Total Quantity Sold (`9,500` units), Total Orders (`3,216`), Average Order Value (`$361.80`), Average Daily Revenue (`$2,119.38`), Highest/Lowest Sales Days, Best-Selling Product (`Business Laptop Pro`), Best Category (`Electronics`), and Monthly Revenue breakdown.
- **9 Visualizations** saved inside `outputs/visualizations/eda/`.
- **Monthly Historical Summary** exported to `outputs/reports/historical_sales_analysis.csv`.

---

## 8. Forecasting Algorithms (Day 4)

Implemented in `src/forecasting.py`:
- **Time-Series Preparation:** Aggregates transactions into a continuous 549-day series (`2024-07-01` to `2025-12-31`), detecting missing calendar dates and handling gaps via interpolation rather than assuming zero sales.
- **Moving Average (7, 14, and 30 Days):** Predicts test day *t* strictly from prior observations (`shift(1).rolling(window).mean()`) to avoid data leakage, and generates future predictions recursively.
- **Linear Regression (Scikit-learn):** Learns long-term growth and calendar seasonality from known date features (`time_index`, `day_of_week`, `month`, `day_of_year`), refitted on full history after chronological test evaluation.
- **Selectable Horizons:** Supports `7`, `14`, and `30`-day forecasts exported to `outputs/reports/forecast_results.csv` and visualized in `outputs/visualizations/forecasting/`.

---

## 9. Model Evaluation (Day 5)

Implemented in `src/evaluation.py`:
- **Chronological 80/20 Split (No Shuffling):** Train = `2024-07-01` to `2025-09-12` (`439` days); Test = `2025-09-13` to `2025-12-31` (`110` days).
- **Metrics:** `MAE`, `MSE`, `RMSE`, and safely guarded `MAPE` (excluding actuals `<= $1.00` so near-zero values never distort percentages).
- **Model Comparison:** Exported to `outputs/reports/model_comparison.csv` and summarized in `outputs/reports/day4_5_forecasting_report.md`.

---

## 10. Dashboard Features (Day 6)

Interactive Streamlit + Plotly application (`dashboard.py`) featuring:
- **Sidebar Navigation:** `Overview`, `Historical Sales Analysis`, `Sales Forecasting`, `Model Performance`, and `Business Insights & Exports`.
- **Interactive Filters:** Date range, Product, Category, and Region filters updating KPIs and historical Plotly charts dynamically.
- **Forecasting Controls:** Model selector (`Best-Performing Model (Auto)`, `Linear Regression`, `Moving Average`), horizon selector (`7`, `14`, `30` days), and a `Refresh Forecast` button.
- **Export Center:** One-click downloads for Cleaned Sales CSV, Historical Sales Analysis CSV, Future Forecast CSV, Model Comparison CSV, Business Sales Forecast PDF Report, and individual PNG charts.

---

## 11. Sample Results

### Model Comparison (Held-Out 110-Day Test Set)

| Model | MAE | MSE | RMSE | MAPE |
|---|---:|---:|---:|---:|
| **Linear Regression** | **\$1,360.22** | **4,584,303.87** | **\$2,141.10** | **83.15%** |
| Moving Average (30-Day) | \$1,497.15 | 5,035,944.01 | \$2,244.09 | 97.92% |
| Moving Average (14-Day) | \$1,505.25 | 5,091,805.26 | \$2,256.50 | 98.08% |
| Moving Average (7-Day) | \$1,595.25 | 5,671,766.71 | \$2,381.55 | 106.83% |

- **Selected Better Model:** `Linear Regression`
- **30-Day Forecast (`2026-01-01` to `2026-01-30`):** `\$62,546.72` total (`\$2,084.89/day` avg)
- **Executive PDF Report:** `outputs/reports/business_sales_forecast_report.pdf`

---

## 12. Project Structure

```text
Nexlevr_2/
├── data/
│   ├── raw/
│   │   └── sales.csv
│   └── processed/
│       └── cleaned_sales.csv
├── notebooks/
│   └── sales_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── data_cleaning.py
│   ├── analysis.py
│   ├── forecasting.py
│   └── evaluation.py
├── outputs/
│   ├── visualizations/
│   │   ├── eda/
│   │   └── forecasting/
│   └── reports/
│       ├── business_sales_forecast_report.pdf
│       ├── historical_sales_analysis.csv
│       ├── forecast_results.csv
│       ├── model_comparison.csv
│       ├── day1_data_quality_report.md
│       ├── day2_cleaning_summary.md
│       ├── day3_eda_report.md
│       └── day4_5_forecasting_report.md
├── dashboard.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 13. Installation Instructions

```bash
git clone <your-repo-url>
cd Nexlevr_2
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 14. How to Run the Application

```bash
# 1. Run the complete Days 1–7 pipeline (generates CSVs, PNGs, and PDF report)
python main.py

# Optional: specify a 7-day or 14-day forecast export
python main.py --horizon 7
python main.py --horizon 14

# 2. Launch the interactive Streamlit BI dashboard
streamlit run dashboard.py

# 3. Open the Jupyter Notebook walkthrough
python -m jupyter notebook notebooks/sales_analysis.ipynb
```

---

## 15. Project Limitations

- **Statistical Estimates Only:** Forecasts are based on past patterns and cannot guarantee future sales.
- **Lumpy Daily B2B Demand:** Occasional large corporate bulk orders cause high single-day variance (`\$13,882.87` max daily miss), limiting single-day point precision.
- **18-Month History:** With 1.5 years of data, year-over-year seasonality for every calendar month is still maturing.
- **Unmodeled External Factors:** Promotional campaigns, competitor pricing, supply disruptions, and macroeconomic shifts are not explicitly included.

---

## 16. Future Improvements

- Add product-level and category-level forecasting views alongside aggregate company revenue.
- Capture marketing/discount flags and corporate bulk-order indicators as explicit features.
- Evaluate weekly/monthly aggregation horizons and seasonal time-series models (e.g., Holt-Winters or SARIMA) once multi-year history is collected.
- Automate scheduled monthly retraining and actual-vs-forecast drift monitoring.

---

## 17. GitHub Upload Commands

```bash
git init
git add .
git commit -m "Complete Quest 2 Sales Forecasting System (Days 1-7)"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```
