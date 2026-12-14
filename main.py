"""
Quest 2 - Sales Forecasting for a Business (Days 1–5)
Main Application Runner.

Runs the modular pipeline end-to-end:
- Day 1: Ensure raw dataset exists, load it, and print full inspection & data quality report.
- Day 2: Clean & validate data without modifying the raw file; save cleaned_sales.csv.
- Day 3: Compute KPIs, analyse trends, generate 9 EDA visualizations, and derive insights.
- Day 4: Prepare continuous daily time series, run Moving Average & Linear Regression forecasts.
- Day 5: Evaluate models chronologically (MAE, MSE, RMSE, MAPE), select winner, export CSVs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.analysis import KPI_FORMULAS, run_eda_pipeline
from src.data_cleaning import clean_sales_data
from src.data_loading import (
    generate_sample_sales_data,
    inspect_dataset,
    load_raw_data,
)
from src.evaluation import (
    METRIC_EXPLANATIONS,
    TRAIN_TEST_EXPLANATION,
    generate_business_pdf_report,
    generate_business_recommendations,
    run_forecasting_and_evaluation_pipeline,
)


RAW_DATA_PATH = Path("data/raw/sales.csv")
CLEANED_DATA_PATH = Path("data/processed/cleaned_sales.csv")
EDA_VIZ_DIR = Path("outputs/visualizations/eda")
FORECAST_VIZ_DIR = Path("outputs/visualizations/forecasting")
DAY1_REPORT_PATH = Path("outputs/reports/day1_data_quality_report.md")
DAY2_REPORT_PATH = Path("outputs/reports/day2_cleaning_summary.md")
DAY3_REPORT_PATH = Path("outputs/reports/day3_eda_report.md")
HISTORICAL_CSV_PATH = Path("outputs/reports/historical_sales_analysis.csv")
FORECAST_CSV_PATH = Path("outputs/reports/forecast_results.csv")
MODEL_COMPARISON_CSV_PATH = Path("outputs/reports/model_comparison.csv")
DAY4_5_REPORT_PATH = Path("outputs/reports/day4_5_forecasting_report.md")
PDF_REPORT_PATH = Path("outputs/reports/business_sales_forecast_report.pdf")


def print_banner(title: str) -> None:
    """Print a clean section header in the console."""
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments (forecast horizon in days)."""
    parser = argparse.ArgumentParser(
        description="Quest 2 – End-to-End Business Sales Analysis & Forecasting (Days 1–5)"
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=30,
        help="Future forecast horizon in days (e.g., 7, 14, or 30). Default: 30.",
    )
    return parser.parse_args()


def main(horizon_days: int = 30) -> int:
    """Execute Days 1–5 of the Sales Forecasting project."""
    try:
        # ==============================================================
        # DAY 1: Understand Dataset & Initial Inspection
        # ==============================================================
        print_banner("DAY 1: DATASET PREPARATION & INITIAL INSPECTION")
        raw_path = generate_sample_sales_data(output_path=RAW_DATA_PATH, overwrite=False)
        print(f"Raw dataset location (preserved read-only): {raw_path}")

        df_raw = load_raw_data(raw_path)
        inspection = inspect_dataset(df_raw, report_path=DAY1_REPORT_PATH)

        print(f"\nBusiness Scenario:\n{inspection['business_scenario']}")
        print(f"\nDataset Shape: {inspection['shape'][0]:,} rows x {inspection['shape'][1]} columns")

        print("\nColumn Descriptions:")
        for col, desc in inspection["column_descriptions"].items():
            print(f"  - {col}: {desc}")

        print("\nFirst 5 Rows (head):")
        print(inspection["head"].to_string(index=False))

        print("\nLast 5 Rows (tail):")
        print(inspection["tail"].to_string(index=False))

        print("\nDataset Info:")
        print(inspection["info_text"])

        print("Summary Statistics (describe):")
        print(inspection["describe_all"].to_string())

        print("\nMissing Values per Column (isnull().sum()):")
        for col, cnt in inspection["missing_values"].items():
            print(f"  - {col}: {cnt}")

        print(
            f"\nInitial Quality Flags -> Exact Duplicates: {inspection['exact_duplicate_rows']}, "
            f"Invalid Dates: {inspection['invalid_date_entries']}, "
            f"Non-Positive Qty: {inspection['non_positive_quantities']}, "
            f"Non-Positive Price: {inspection['non_positive_prices']}"
        )
        print(f"Saved Day 1 Report: {DAY1_REPORT_PATH}")

        # ==============================================================
        # DAY 2: Data Cleaning & Preprocessing
        # ==============================================================
        print_banner("DAY 2: DATA CLEANING & PREPROCESSING")
        _, clean_summary = clean_sales_data(
            raw_filepath=raw_path,
            output_filepath=CLEANED_DATA_PATH,
            report_filepath=DAY2_REPORT_PATH,
        )

        print(f"Original Records        : {clean_summary['original_records']:,}")
        print(f"Duplicates Removed      : {clean_summary['exact_duplicates_removed']:,}")
        print(f"Missing Cells Handled   : {clean_summary['total_missing_handled']:,}")
        print(f"Invalid Records Removed : {clean_summary['invalid_records_identified']:,}")
        print(f"Revenue Mismatches Fixed: {clean_summary['revenue_mismatches_fixed']:,}")
        print(f"Final Cleaned Records   : {clean_summary['final_cleaned_records']:,}")
        print(f"Remaining Null Cells    : {clean_summary['remaining_missing_values']}")
        print("\nDocumented Cleaning Decisions:")
        for item in clean_summary["decision_log"]:
            print(f"  * [{item['step']}] {item['action']}")
            print(f"    Why: {item['reason']}")

        print(f"\nSaved Cleaned Dataset : {CLEANED_DATA_PATH}")
        print(f"Saved Day 2 Report    : {DAY2_REPORT_PATH}")

        # ==============================================================
        # DAY 3: Exploratory Data Analysis (EDA)
        # ==============================================================
        print_banner("DAY 3: EXPLORATORY DATA ANALYSIS (KPIs, TRENDS & CHARTS)")
        eda = run_eda_pipeline(
            cleaned_filepath=CLEANED_DATA_PATH,
            viz_dir=EDA_VIZ_DIR,
            report_path=DAY3_REPORT_PATH,
            historical_csv_path=HISTORICAL_CSV_PATH,
        )
        kpis = eda["kpis"]
        trends = eda["trends"]

        print(
            f"Analysis Window: {kpis['date_range']['start']} to {kpis['date_range']['end']} "
            f"({kpis['date_range']['total_days']} days)"
        )
        print("\nCore Business KPIs:")
        print(f"  1. Total Revenue         : ${kpis['total_revenue']:,.2f}  ({KPI_FORMULAS['Total Revenue']})")
        print(f"  2. Total Quantity Sold   : {kpis['total_quantity_sold']:,} units")
        print(f"  3. Total Number of Orders: {kpis['total_orders']:,}")
        print(f"  4. Average Order Value   : ${kpis['average_order_value']:,.2f}")
        print(f"  5. Average Daily Revenue : ${kpis['average_daily_revenue']:,.2f}")
        print(
            f"  6. Highest Sales Day     : {kpis['highest_sales_day']['date']} "
            f"(${kpis['highest_sales_day']['revenue']:,.2f})"
        )
        print(
            f"  7. Lowest Sales Day      : {kpis['lowest_sales_day']['date']} "
            f"(${kpis['lowest_sales_day']['revenue']:,.2f})"
        )
        print(
            f"  8. Best-Selling Product  : {kpis['best_selling_product_by_revenue']['product']} "
            f"(${kpis['best_selling_product_by_revenue']['revenue']:,.2f}, "
            f"{kpis['best_selling_product_by_revenue']['share_pct']}% share)"
        )
        print(
            f"  9. Best Category         : {kpis['best_performing_category']['category']} "
            f"(${kpis['best_performing_category']['revenue']:,.2f}, "
            f"{kpis['best_performing_category']['share_pct']}% share)"
        )
        print("\n 10. Monthly Revenue Breakdown:")
        print(kpis["monthly_revenue"].to_string(index=False))

        print("\nCategory Performance:")
        print(trends["category_performance"].to_string(index=False))

        if not trends["regional_performance"].empty:
            print("\nRegional Performance:")
            print(trends["regional_performance"].to_string(index=False))

        print("\nGenerated EDA Visualizations:")
        for chart_path in eda["charts"]:
            print(f"  - {chart_path.as_posix()}")

        print("\nAutomatically Generated EDA Insights:")
        for idx, insight in enumerate(eda["insights"], start=1):
            print(f"  {idx}. {insight}")

        print(f"\nSaved Day 3 EDA Report: {DAY3_REPORT_PATH}")

        # ==============================================================
        # DAYS 4 & 5: Sales Forecasting & Model Evaluation
        # ==============================================================
        print_banner("DAYS 4 & 5: SALES FORECASTING, EVALUATION & MODEL COMPARISON")
        fc = run_forecasting_and_evaluation_pipeline(
            cleaned_filepath=CLEANED_DATA_PATH,
            horizon_days=horizon_days,
            viz_dir=FORECAST_VIZ_DIR,
            forecast_csv_path=FORECAST_CSV_PATH,
            comparison_csv_path=MODEL_COMPARISON_CSV_PATH,
            report_md_path=DAY4_5_REPORT_PATH,
        )

        prep = fc["prep_summary"]
        split = fc["split_info"]
        winner = fc["selected_model_info"]

        print(
            f"Time-Series Range      : {prep['start_date']} to {prep['end_date']} "
            f"({prep['total_calendar_days']} days, {prep['missing_dates_count']} missing date(s) via {prep['missing_date_strategy']})"
        )
        print(
            f"Chronological Split    : Train = {split['train_start']}..{split['train_end']} ({split['train_days']} days) | "
            f"Test = {split['test_start']}..{split['test_end']} ({split['test_days']} days)"
        )
        print(f"Split Rationale        : {TRAIN_TEST_EXPLANATION}")

        print("\nMoving Average Window Comparison (Held-Out Test Set):")
        print(fc["ma_window_comparison"][["Model", "MAE", "MSE", "RMSE", "MAPE"]].to_string(index=False))

        print("\nHead-to-Head Model Comparison (Held-Out Test Set):")
        print(fc["comparison_df"][["Model", "MAE", "MSE", "RMSE", "MAPE"]].to_string(index=False))

        print("\nEvaluation Metric Definitions:")
        for metric_name, explanation in METRIC_EXPLANATIONS.items():
            print(f"  - {metric_name}: {explanation}")

        print(f"\nSelected Better Model  : {winner['selected_model']}")
        print(f"Reliability Assessment : {winner['reliability_assessment']}")
        print(f"Model Limitations      : {winner['limitations']}")

        print("\nFuture Forecast Summaries (Selected Model):")
        for h in sorted(fc["horizon_summaries"].keys()):
            hs = fc["horizon_summaries"][h]
            print(
                f"  - Next {h:2d} Days ({hs['start_date']} to {hs['end_date']}): "
                f"Total = ${hs['total_predicted_revenue']:,.2f} | "
                f"Avg/Day = ${hs['avg_predicted_daily_revenue']:,.2f} | "
                f"High = {hs['highest_predicted_day']['date']} (${hs['highest_predicted_day']['revenue']:,.2f}) | "
                f"Low = {hs['lowest_predicted_day']['date']} (${hs['lowest_predicted_day']['revenue']:,.2f})"
            )

        print(f"\nFirst 7 Forecast Days (from {FORECAST_CSV_PATH}):")
        preview_fc = fc["future_forecast"].head(7).copy()
        preview_fc["Order Date"] = preview_fc["Order Date"].dt.strftime("%Y-%m-%d")
        print(
            preview_fc[
                ["Order Date", "Day_Ahead", "Moving_Average_Forecast", "Linear_Regression_Forecast", "Selected_Model_Forecast"]
            ].to_string(index=False)
        )

        print("\nGenerated Forecasting Visualizations:")
        for chart_path in fc["charts"]:
            print(f"  - {chart_path.as_posix()}")

        print("\nAutomatically Generated Forecasting Business Insights:")
        for idx, insight in enumerate(fc["insights"], start=1):
            print(f"  {idx}. {insight}")

        # ==============================================================
        # DAY 7: Executive Business PDF Report & Recommendations
        # ==============================================================
        print_banner("DAY 7: BUSINESS REPORT GENERATION (PDF)")
        recommendations = generate_business_recommendations(eda, fc)
        pdf_out = generate_business_pdf_report(eda, fc, pdf_path=PDF_REPORT_PATH)

        print("Business Recommendations:")
        for idx, rec in enumerate(recommendations, start=1):
            print(f"  {idx}. {rec}")

        print(f"\nSaved Historical CSV     : {HISTORICAL_CSV_PATH}")
        print(f"Saved Forecast CSV       : {fc['forecast_csv_path']}")
        print(f"Saved Model Comparison   : {fc['comparison_csv_path']}")
        print(f"Saved Days 4–5 Report    : {DAY4_5_REPORT_PATH}")
        print(f"Saved Business PDF Report: {pdf_out}")
        print_banner("END-TO-END PIPELINE COMPLETE (DAYS 1–7)")
        return 0

    except Exception as exc:
        print(f"\n[ERROR] Pipeline execution failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(main(horizon_days=args.horizon))
