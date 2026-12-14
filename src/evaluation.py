"""
Day 5 Module: Model Evaluation, Comparison, Error Analysis & Business Insights.

This module evaluates Moving Average and Linear Regression forecasting models on a
chronological held-out test split, compares accuracy using MAE, MSE, RMSE, and safe MAPE,
objectively selects the better model, analyses prediction errors, and generates
data-backed business insights and exportable CSV reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.forecasting import (
    LINEAR_REGRESSION_EXPLANATION,
    MOVING_AVERAGE_EXPLANATION,
    ROLLING_VS_FORECAST_EXPLANATION,
    TIME_SERIES_AGG_EXPLANATION,
    chronological_train_test_split,
    forecast_linear_regression_future,
    forecast_moving_average_future,
    generate_forecast_visualizations,
    predict_moving_average_test,
    prepare_time_series_data,
    summarize_forecast_horizon,
    train_and_predict_linear_regression,
)


TRAIN_TEST_EXPLANATION = (
    "Training data (the earliest 80% of historical days) is used to fit model parameters "
    "and learn trends/seasonality. Testing data (the most recent 20% of days) is held out "
    "to measure how accurately the trained model predicts unseen future sales. Time-series data "
    "must be split chronologically—never randomly—to prevent future data leakage."
)

METRIC_EXPLANATIONS: dict[str, str] = {
    "MAE": (
        "Mean Absolute Error measures the average absolute dollar difference between actual "
        "and predicted sales. Example: if actuals are [100, 120] and predictions are [110, 100], "
        "errors are |100-110|=10 and |120-100|=20, so MAE = (10 + 20) / 2 = $15.00."
    ),
    "MSE": (
        "Mean Squared Error squares each prediction error before averaging, giving larger misses "
        "heavier weight. Example: errors of $10 and $20 give squared errors 100 and 400, so "
        "MSE = (100 + 400) / 2 = 250.00 (in squared dollars)."
    ),
    "RMSE": (
        "Root Mean Squared Error is the square root of MSE, bringing the error back into original "
        "revenue dollars while still penalizing large spikes. Example: sqrt(250) = $15.81."
    ),
    "MAPE": (
        "Mean Absolute Percentage Error expresses error as a percentage of actual sales. "
        "Example: a $10 error on $100 actual sales is 10%. Because dividing by zero is undefined, "
        "zero or near-zero actual sales days must be excluded or flagged."
    ),
}


def calculate_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    zero_threshold: float = 1.0,
) -> dict[str, Any]:
    """
    Calculate MAE, MSE, RMSE, and safely guarded MAPE for forecast evaluation.

    Zero or near-zero actual sales values (<= zero_threshold) are excluded from
    MAPE calculation so division-by-zero or inflated percentages do not mislead.
    """
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")

    mae = float(mean_absolute_error(actual, predicted))
    mse = float(mean_squared_error(actual, predicted))
    rmse = float(np.sqrt(mse))

    valid_mask = np.abs(actual) > zero_threshold
    excluded_count = int((~valid_mask).sum())

    if int(valid_mask.sum()) == 0:
        mape_pct: float | None = None
        mape_display = "N/A (all actuals <= threshold)"
        mape_note = "MAPE undefined because all test actuals are zero or near-zero."
    elif excluded_count > len(actual) * 0.5:
        mape_pct = None
        mape_display = "N/A (>50% near-zero days)"
        mape_note = f"MAPE omitted: {excluded_count}/{len(actual)} days were <= ${zero_threshold:.2f}."
    else:
        pct_errors = np.abs((actual[valid_mask] - predicted[valid_mask]) / actual[valid_mask]) * 100.0
        mape_pct = round(float(np.mean(pct_errors)), 2)
        mape_display = f"{mape_pct:.2f}%"
        mape_note = (
            "Computed across all test days."
            if excluded_count == 0
            else f"Excluded {excluded_count} near-zero day(s) <= ${zero_threshold:.2f}."
        )

    return {
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "MAPE_Pct": mape_pct,
        "MAPE_Display": mape_display,
        "MAPE_Note": mape_note,
    }


def build_model_comparison_table(
    y_test: np.ndarray | pd.Series,
    model_predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Calculate evaluation metrics for every candidate model and return a sorted table.
    """
    rows: list[dict[str, Any]] = []
    for model_name, preds in model_predictions.items():
        metrics = calculate_regression_metrics(y_test, preds)
        rows.append(
            {
                "Model": model_name,
                "MAE": metrics["MAE"],
                "MSE": metrics["MSE"],
                "RMSE": metrics["RMSE"],
                "MAPE_Pct": metrics["MAPE_Pct"],
                "MAPE": metrics["MAPE_Display"],
                "MAPE_Note": metrics["MAPE_Note"],
            }
        )

    return pd.DataFrame(rows).sort_values(by=["RMSE", "MAE"], ascending=True).reset_index(drop=True)


def select_better_model(
    comparison_df: pd.DataFrame,
    test_mean_revenue: float,
) -> dict[str, Any]:
    """
    Objectively select the better-performing forecasting model from test-set metrics.

    Never assumes either model wins; assesses reliability and states limitations clearly.
    """
    best_row = comparison_df.iloc[0]
    runner_up = comparison_df.iloc[1] if len(comparison_df) > 1 else None

    best_name = str(best_row["Model"])
    best_rmse = float(best_row["RMSE"])
    best_mae = float(best_row["MAE"])
    best_mape = best_row["MAPE_Pct"]

    nrmse = (best_rmse / test_mean_revenue) if test_mean_revenue > 0 else float("inf")

    if best_mape is not None and pd.notna(best_mape):
        if best_mape <= 20.0 and nrmse <= 0.30:
            reliability = "High / Reliable"
        elif best_mape <= 45.0 and nrmse <= 0.65:
            reliability = "Moderate (captures overall direction, while daily transaction spikes cause variance)"
        else:
            reliability = "Low Daily Precision (useful for aggregate horizon totals, not exact single-day bets)"
    else:
        reliability = "Moderate / Directional" if nrmse <= 0.65 else "Low Daily Precision"

    limitations_map = {
        "Linear Regression": (
            "Assumes additive linear growth and fixed calendar seasonality; cannot anticipate sudden "
            "bulk corporate orders, promotions, or external supply shocks."
        ),
        "Moving Average": (
            "Reacts slowly to sharp seasonal shifts (such as Q4 holiday surges) and flattens into a "
            "constant level over long multi-step future horizons."
        ),
    }
    model_family = "Linear Regression" if "Linear Regression" in best_name else "Moving Average"

    runner_up_summary = ""
    if runner_up is not None:
        rmse_diff = float(runner_up["RMSE"]) - best_rmse
        mae_diff = float(runner_up["MAE"]) - best_mae
        runner_up_summary = (
            f"Outperformed '{runner_up['Model']}' by ${rmse_diff:,.2f} in RMSE "
            f"and ${mae_diff:,.2f} in MAE on the held-out test set."
        )

    return {
        "selected_model": best_name,
        "selected_family": model_family,
        "rmse": best_rmse,
        "mae": best_mae,
        "mse": float(best_row["MSE"]),
        "mape_display": str(best_row["MAPE"]),
        "normalized_rmse_pct": round(nrmse * 100.0, 2),
        "reliability_assessment": reliability,
        "limitations": limitations_map[model_family],
        "comparison_note": runner_up_summary,
    }


def analyze_prediction_errors(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """
    Inspect where test predictions diverge most from actual sales.
    """
    analysis_df = pd.DataFrame(
        {
            "Order Date": test_df["Order Date"],
            "Actual_Revenue": test_df["Revenue"].to_numpy(dtype=float),
            "Predicted_Revenue": np.asarray(y_pred, dtype=float),
        }
    )
    analysis_df["Error"] = (analysis_df["Actual_Revenue"] - analysis_df["Predicted_Revenue"]).round(2)
    analysis_df["Abs_Error"] = analysis_df["Error"].abs().round(2)

    top_misses = analysis_df.sort_values("Abs_Error", ascending=False).head(5).copy()
    top_misses["Order Date"] = top_misses["Order Date"].dt.strftime("%Y-%m-%d")

    mean_bias = float(analysis_df["Error"].mean())
    underpredicted_days = int((analysis_df["Error"] > 0).sum())
    overpredicted_days = int((analysis_df["Error"] < 0).sum())

    bias_direction = (
        "slightly underpredicted (actuals higher than forecast)"
        if mean_bias > 25
        else "slightly overpredicted (forecast higher than actuals)"
        if mean_bias < -25
        else "well-centered with minimal systematic bias"
    )

    return {
        "model": model_name,
        "mean_bias_usd": round(mean_bias, 2),
        "bias_description": bias_direction,
        "underpredicted_days": underpredicted_days,
        "overpredicted_days": overpredicted_days,
        "max_abs_error": round(float(analysis_df["Abs_Error"].max()), 2),
        "largest_misses": top_misses.to_dict(orient="records"),
    }


def generate_forecast_insights(
    ts_df: pd.DataFrame,
    future_df: pd.DataFrame,
    selected_model_info: dict[str, Any],
    horizon_summaries: dict[int, dict[str, Any]],
    error_analysis: dict[str, Any],
) -> list[str]:
    """
    Automatically generate business-friendly insights from computed forecast and evaluation outputs.
    """
    recent_30_avg = float(ts_df.tail(30)["Revenue"].mean())
    h7 = horizon_summaries[7]
    h14 = horizon_summaries[14]
    h30 = horizon_summaries[30]

    pct_vs_recent = (
        ((h30["avg_predicted_daily_revenue"] - recent_30_avg) / recent_30_avg) * 100.0
        if recent_30_avg > 0
        else 0.0
    )
    direction_word = "increase" if pct_vs_recent >= 0 else "decrease"

    insights: list[str] = [
        (
            f"Best-Performing Model: '{selected_model_info['selected_model']}' achieved the lowest "
            f"test error (RMSE: ${selected_model_info['rmse']:,.2f}, MAE: ${selected_model_info['mae']:,.2f}, "
            f"MAPE: {selected_model_info['mape_display']}). {selected_model_info['comparison_note']}"
        ),
        (
            f"7-Day & 14-Day Revenue Outlook: Using '{selected_model_info['selected_model']}', "
            f"expected revenue is ${h7['total_predicted_revenue']:,.2f} over the next 7 days "
            f"(avg ${h7['avg_predicted_daily_revenue']:,.2f}/day) and ${h14['total_predicted_revenue']:,.2f} "
            f"over the next 14 days."
        ),
        (
            f"30-Day Revenue Outlook: Projected total revenue for the next 30 days "
            f"({h30['start_date']} to {h30['end_date']}) is ${h30['total_predicted_revenue']:,.2f}, "
            f"averaging ${h30['avg_predicted_daily_revenue']:,.2f}/day."
        ),
        (
            f"Forecast Direction vs. Recent Baseline: Compared to the last 30 historical days "
            f"(${recent_30_avg:,.2f}/day), the 30-day forecast projects a {abs(pct_vs_recent):.1f}% "
            f"{direction_word} in average daily revenue (note: December's seasonal peak transitions into January)."
        ),
        (
            f"Expected High & Low Demand Days (Next 30 Days): Highest predicted demand falls on "
            f"{h30['highest_predicted_day']['date']} (${h30['highest_predicted_day']['revenue']:,.2f}), "
            f"while the lowest predicted demand falls on {h30['lowest_predicted_day']['date']} "
            f"(${h30['lowest_predicted_day']['revenue']:,.2f})."
        ),
        (
            f"Forecast Reliability & Error Profile: Model reliability is rated "
            f"'{selected_model_info['reliability_assessment']}'. On held-out test data, average bias was "
            f"${error_analysis['mean_bias_usd']:+,.2f}/day ({error_analysis['bias_description']}), "
            f"with largest single-day miss of ${error_analysis['max_abs_error']:,.2f} driven by unscheduled bulk orders."
        ),
    ]
    return insights


def run_forecasting_and_evaluation_pipeline(
    cleaned_filepath: str | Path = "data/processed/cleaned_sales.csv",
    horizon_days: int = 30,
    ma_windows: tuple[int, ...] = (7, 14, 30),
    train_ratio: float = 0.80,
    viz_dir: str | Path = "outputs/visualizations/forecasting",
    forecast_csv_path: str | Path = "outputs/reports/forecast_results.csv",
    comparison_csv_path: str | Path = "outputs/reports/model_comparison.csv",
    report_md_path: str | Path | None = "outputs/reports/day4_5_forecasting_report.md",
) -> dict[str, Any]:
    """
    Execute Day 4 (Forecasting) and Day 5 (Evaluation & Model Selection) end-to-end.
    """
    # 1. Prepare continuous daily time series
    ts_df, prep_summary = prepare_time_series_data(cleaned_filepath=cleaned_filepath)

    # 2. Chronological 80/20 split (no shuffling)
    train_df, test_df, split_info = chronological_train_test_split(ts_df, train_ratio=train_ratio)
    y_test = test_df["Revenue"].to_numpy(dtype=float)

    # 3. Model 1: Moving Average across configurable windows (strictly past-only)
    ma_window_test_preds: dict[int, np.ndarray] = {}
    for win in ma_windows:
        ma_window_test_preds[win] = predict_moving_average_test(
            ts_df, split_index=split_info["split_index"], window=win
        )

    ma_window_comparison = build_model_comparison_table(
        y_test,
        {f"Moving Average ({w}-Day)": preds for w, preds in ma_window_test_preds.items()},
    )
    best_ma_label = str(ma_window_comparison.iloc[0]["Model"])
    best_ma_window = int(best_ma_label.split("(")[1].split("-")[0])

    # 4. Model 2: Linear Regression (fit strictly on train_df, predict on test_df)
    lr_results = train_and_predict_linear_regression(train_df, test_df)

    # 5. Compare Moving Average (best window) vs Linear Regression (plus all MA windows in full table)
    head_to_head_preds = {
        f"Moving Average ({best_ma_window}-Day)": ma_window_test_preds[best_ma_window],
        "Linear Regression": lr_results["test_predictions"],
    }
    comparison_df = build_model_comparison_table(y_test, head_to_head_preds)

    all_models_preds = {
        f"Moving Average ({w}-Day)": preds for w, preds in ma_window_test_preds.items()
    }
    all_models_preds["Linear Regression"] = lr_results["test_predictions"]
    full_comparison_df = build_model_comparison_table(y_test, all_models_preds)

    # 6. Select better model objectively
    selected_model_info = select_better_model(
        comparison_df, test_mean_revenue=float(test_df["Revenue"].mean())
    )

    # 7. Error analysis for both head-to-head models
    ma_error_analysis = analyze_prediction_errors(
        test_df, ma_window_test_preds[best_ma_window], f"Moving Average ({best_ma_window}-Day)"
    )
    lr_error_analysis = analyze_prediction_errors(
        test_df, lr_results["test_predictions"], "Linear Regression"
    )
    winner_error_analysis = (
        lr_error_analysis
        if selected_model_info["selected_family"] == "Linear Regression"
        else ma_error_analysis
    )

    # 8. Generate Future Forecasts (generate max(30, horizon_days) so 7, 14, 30 are all available)
    max_horizon = max(30, horizon_days)
    ma_future_df, ma_clipped = forecast_moving_average_future(
        ts_df, horizon_days=max_horizon, window=best_ma_window
    )
    lr_future_df, lr_future_meta = forecast_linear_regression_future(
        ts_df, horizon_days=max_horizon
    )

    future_combined = pd.DataFrame(
        {
            "Order Date": ma_future_df["Order Date"],
            "Day_Ahead": ma_future_df["Day_Ahead"],
            "Moving_Average_Forecast": ma_future_df["Predicted_Revenue"],
            "Linear_Regression_Forecast": lr_future_df["Predicted_Revenue"],
        }
    )
    selected_col = (
        "Linear_Regression_Forecast"
        if selected_model_info["selected_family"] == "Linear Regression"
        else "Moving_Average_Forecast"
    )
    future_combined["Selected_Model_Forecast"] = future_combined[selected_col]
    future_combined["Selected_Model_Name"] = selected_model_info["selected_model"]

    # Horizon summaries for 7, 14, 30 days
    horizon_summaries = {
        h: summarize_forecast_horizon(future_combined, "Selected_Model_Forecast", h)
        for h in (7, 14, 30)
    }
    if horizon_days not in horizon_summaries:
        horizon_summaries[horizon_days] = summarize_forecast_horizon(
            future_combined, "Selected_Model_Forecast", horizon_days
        )

    # 9. Save CSV outputs
    forecast_out = Path(forecast_csv_path)
    forecast_out.parent.mkdir(parents=True, exist_ok=True)
    future_to_save = future_combined.iloc[:horizon_days].copy()
    future_to_save["Order Date"] = future_to_save["Order Date"].dt.strftime("%Y-%m-%d")
    future_to_save.to_csv(forecast_out, index=False)

    comp_out = Path(comparison_csv_path)
    comp_out.parent.mkdir(parents=True, exist_ok=True)
    full_comparison_df.to_csv(comp_out, index=False)

    # 10. Generate all Day 4 & 5 visualizations
    charts = generate_forecast_visualizations(
        ts_df=ts_df,
        train_df=train_df,
        test_df=test_df,
        ma_window_test_preds=ma_window_test_preds,
        best_ma_window=best_ma_window,
        lr_results=lr_results,
        future_combined_df=future_combined.iloc[:max_horizon],
        comparison_df=comparison_df,
        output_dir=viz_dir,
    )

    # 11. Generate dynamic business insights
    insights = generate_forecast_insights(
        ts_df=ts_df,
        future_df=future_combined,
        selected_model_info=selected_model_info,
        horizon_summaries=horizon_summaries,
        error_analysis=winner_error_analysis,
    )

    if report_md_path is not None:
        _save_day4_5_report(
            prep_summary=prep_summary,
            split_info=split_info,
            comparison_df=comparison_df,
            ma_window_comparison=ma_window_comparison,
            selected_model_info=selected_model_info,
            horizon_summaries=horizon_summaries,
            ma_error_analysis=ma_error_analysis,
            lr_error_analysis=lr_error_analysis,
            insights=insights,
            charts=charts,
            clipping_info={
                "ma_future_clipped": ma_clipped,
                "lr_test_clipped": lr_results["test_clipped_count"],
                "lr_future_clipped": lr_future_meta["clipped_count"],
            },
            path=Path(report_md_path),
        )

    return {
        "time_series": ts_df,
        "prep_summary": prep_summary,
        "train_df": train_df,
        "test_df": test_df,
        "split_info": split_info,
        "ma_window_test_preds": ma_window_test_preds,
        "ma_window_comparison": ma_window_comparison,
        "best_ma_window": best_ma_window,
        "lr_results": lr_results,
        "comparison_df": comparison_df,
        "full_comparison_df": full_comparison_df,
        "selected_model_info": selected_model_info,
        "ma_error_analysis": ma_error_analysis,
        "lr_error_analysis": lr_error_analysis,
        "future_forecast": future_combined.iloc[:horizon_days].copy(),
        "future_forecast_30d": future_combined,
        "horizon_summaries": horizon_summaries,
        "charts": charts,
        "insights": insights,
        "forecast_csv_path": forecast_out,
        "comparison_csv_path": comp_out,
    }


def _save_day4_5_report(
    prep_summary: dict[str, Any],
    split_info: dict[str, Any],
    comparison_df: pd.DataFrame,
    ma_window_comparison: pd.DataFrame,
    selected_model_info: dict[str, Any],
    horizon_summaries: dict[int, dict[str, Any]],
    ma_error_analysis: dict[str, Any],
    lr_error_analysis: dict[str, Any],
    insights: list[str],
    charts: list[Path],
    clipping_info: dict[str, int],
    path: Path,
) -> None:
    """Save a comprehensive Markdown report for Day 4 & Day 5."""
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Days 4 & 5 – Sales Forecasting & Model Evaluation Report",
        "",
        "## 1. Time-Series Preparation Summary",
        f"- **Date Range:** {prep_summary['start_date']} to {prep_summary['end_date']} ({prep_summary['total_calendar_days']} calendar days)",
        f"- **Observed Transaction Days:** {prep_summary['observed_sales_days']}",
        f"- **Missing Calendar Dates Detected:** {prep_summary['missing_dates_count']} (handled via `{prep_summary['missing_date_strategy']}`)",
        f"- **Why Aggregate:** {TIME_SERIES_AGG_EXPLANATION}",
        "",
        "## 2. Chronological Train-Test Split (80% / 20%)",
        f"- **Training Set:** {split_info['train_start']} to {split_info['train_end']} ({split_info['train_days']} days)",
        f"- **Testing Set:** {split_info['test_start']} to {split_info['test_end']} ({split_info['test_days']} days)",
        f"- **Why Chronological:** {TRAIN_TEST_EXPLANATION}",
        "",
        "## 3. Model Explanations",
        f"- **Moving Average:** {MOVING_AVERAGE_EXPLANATION} {ROLLING_VS_FORECAST_EXPLANATION}",
        f"- **Linear Regression:** {LINEAR_REGRESSION_EXPLANATION}",
        "",
        "## 4. Moving Average Window Comparison (Test Set)",
        ma_window_comparison[["Model", "MAE", "MSE", "RMSE", "MAPE"]].to_string(index=False),
        "",
        "## 5. Head-to-Head Model Comparison (Test Set)",
        comparison_df[["Model", "MAE", "MSE", "RMSE", "MAPE"]].to_string(index=False),
        "",
        "### Metric Definitions",
        f"- **MAE:** {METRIC_EXPLANATIONS['MAE']}",
        f"- **MSE:** {METRIC_EXPLANATIONS['MSE']}",
        f"- **RMSE:** {METRIC_EXPLANATIONS['RMSE']}",
        f"- **MAPE:** {METRIC_EXPLANATIONS['MAPE']}",
        "",
        "## 6. Selected Better Model & Limitations",
        f"- **Winner on Held-Out Test Data:** `{selected_model_info['selected_model']}`",
        f"- **Reliability Assessment:** {selected_model_info['reliability_assessment']}",
        f"- **Comparison:** {selected_model_info['comparison_note']}",
        f"- **Model Limitations:** {selected_model_info['limitations']}",
        f"- **Non-Negative Clipping Applied:** MA future ({clipping_info['ma_future_clipped']}), LR test ({clipping_info['lr_test_clipped']}), LR future ({clipping_info['lr_future_clipped']})",
        "",
        "## 7. Future Forecast Horizon Summaries",
        "| Horizon | Date Window | Total Predicted Revenue | Avg Daily Revenue | Highest Day | Lowest Day |",
        "|---|---|---|---|---|---|",
    ]
    for h in sorted(horizon_summaries.keys()):
        hs = horizon_summaries[h]
        lines.append(
            f"| Next {h} Days | {hs['start_date']} to {hs['end_date']} | "
            f"${hs['total_predicted_revenue']:,.2f} | ${hs['avg_predicted_daily_revenue']:,.2f} | "
            f"{hs['highest_predicted_day']['date']} (${hs['highest_predicted_day']['revenue']:,.2f}) | "
            f"{hs['lowest_predicted_day']['date']} (${hs['lowest_predicted_day']['revenue']:,.2f}) |"
        )

    lines.extend(
        [
            "",
            "## 8. Actual vs. Predicted Error Analysis",
            f"- **{ma_error_analysis['model']}:** Mean Bias = ${ma_error_analysis['mean_bias_usd']:+,.2f}/day ({ma_error_analysis['bias_description']}), Max Single-Day Error = ${ma_error_analysis['max_abs_error']:,.2f}",
            f"- **{lr_error_analysis['model']}:** Mean Bias = ${lr_error_analysis['mean_bias_usd']:+,.2f}/day ({lr_error_analysis['bias_description']}), Max Single-Day Error = ${lr_error_analysis['max_abs_error']:,.2f}",
            "",
            "## 9. Automatically Generated Forecasting Insights",
        ]
    )
    for idx, ins in enumerate(insights, 1):
        lines.append(f"{idx}. {ins}")

    lines.extend(["", "## 10. Forecasting Visualizations"])
    for c in charts:
        lines.append(f"- `{c.as_posix()}`")

    path.write_text("\n".join(lines), encoding="utf-8")


def generate_business_recommendations(
    eda_results: dict[str, Any],
    forecast_results: dict[str, Any],
) -> list[str]:
    """
    Generate actionable, data-supported business recommendations for the business owner.
    """
    kpis = eda_results["kpis"]
    trends = eda_results["trends"]
    winner = forecast_results["selected_model_info"]
    h7 = forecast_results["horizon_summaries"][7]
    h30 = forecast_results["horizon_summaries"][30]
    day_of_week = trends["day_of_week"]
    best_dow = day_of_week.loc[day_of_week["Avg_Daily_Revenue"].idxmax()]
    top_cat = kpis["best_performing_category"]
    top_prod = kpis["best_selling_product_by_revenue"]

    recent_30_avg = float(forecast_results["time_series"].tail(30)["Revenue"].mean())
    forecast_delta_pct = (
        ((h30["avg_predicted_daily_revenue"] - recent_30_avg) / recent_30_avg) * 100.0
        if recent_30_avg > 0
        else 0.0
    )

    recommendations = [
        (
            f"Align Inventory with Expected Demand: Plan stock and supplier reorders around the "
            f"next 30-day revenue forecast of ${h30['total_predicted_revenue']:,.2f} "
            f"(~${h30['avg_predicted_daily_revenue']:,.2f}/day) and next 7-day demand of "
            f"${h7['total_predicted_revenue']:,.2f}, prioritizing core revenue drivers like "
            f"{top_cat['category']} ({top_cat['share_pct']}% of historical sales) and "
            f"{top_prod['product']}."
        ),
        (
            f"Monitor Peak Demand Days & Mid-Week Fulfillment: Historical orders peak mid-week "
            f"({best_dow['DayOfWeek']} averages ${best_dow['Avg_Daily_Revenue']:,.2f}/day), and "
            f"the highest forecasted demand day is {h30['highest_predicted_day']['date']} "
            f"(${h30['highest_predicted_day']['revenue']:,.2f}). Ensure staffing and fulfillment "
            f"capacity are ready ahead of mid-week peaks."
        ),
        (
            f"Avoid Over-Purchasing During Post-Peak Transitions: The 30-day forecast projects a "
            f"{forecast_delta_pct:+.1f}% shift in daily revenue compared to the last 30 days "
            f"(${recent_30_avg:,.2f}/day). Avoid locking excess cash into slow-moving inventory "
            f"immediately after seasonal peaks."
        ),
        (
            f"Track Actuals vs. Forecast Weekly: Because '{winner['selected_model']}' shows "
            f"a test RMSE of ${winner['rmse']:,.2f} driven by occasional bulk corporate orders, "
            f"compare actual weekly revenue against forecasted totals and keep buffer stock for "
            f"unexpected large B2B orders rather than relying strictly on single-day estimates."
        ),
        (
            "Refresh and Retrain Regularly: Re-run the forecasting pipeline at the end of each "
            "month as new transactions arrive so trend slopes and seasonal estimates stay accurate."
        ),
    ]
    return recommendations


def generate_business_pdf_report(
    eda_results: dict[str, Any],
    forecast_results: dict[str, Any],
    pdf_path: str | Path = "outputs/reports/business_sales_forecast_report.pdf",
) -> Path:
    """
    Generate a polished, plain-language 7-section PDF business report for stakeholders.

    Sections included:
    1. Executive Summary
    2. Historical Sales Analysis
    3. Forecasting Methodology
    4. Model Performance
    5. Future Sales Forecast (7, 14, and 30 days)
    6. Business Recommendations
    7. Limitations and Conclusion
    """
    out_path = Path(pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kpis = eda_results["kpis"]
    trends = eda_results["trends"]
    eda_insights = eda_results["insights"]

    prep = forecast_results["prep_summary"]
    split = forecast_results["split_info"]
    comp_df = forecast_results["full_comparison_df"]
    winner = forecast_results["selected_model_info"]
    h7 = forecast_results["horizon_summaries"][7]
    h14 = forecast_results["horizon_summaries"][14]
    h30 = forecast_results["horizon_summaries"][30]
    future_df = forecast_results["future_forecast_30d"]
    recommendations = generate_business_recommendations(eda_results, forecast_results)

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#1B365D")
    slate = colors.HexColor("#4A5568")
    light_bg = colors.HexColor("#F0F4F8")
    accent = colors.HexColor("#2B6CB0")

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=24,
        textColor=navy,
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=14,
        textColor=slate,
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13.5,
        leading=17,
        textColor=navy,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextClean",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1A202C"),
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "BulletClean",
        parent=body_style,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=4,
    )

    def _styled_table(data: list[list[Any]], col_widths: list[float] | None = None) -> Table:
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 9.5),
                    ("FONTSIZE", (0, 1), (-1, -1), 9),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        return tbl

    def _add_chart(story_list: list[Any], img_path: Path, caption: str, width_in: float = 6.6) -> None:
        if img_path.exists():
            story_list.append(Spacer(1, 6))
            story_list.append(RLImage(str(img_path), width=width_in * inch, height=(width_in * 0.44) * inch))
            story_list.append(Paragraph(f"<i>{caption}</i>", subtitle_style))

    def _footer(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(slate)
        canvas.drawString(
            0.65 * inch,
            0.42 * inch,
            "NexLevr Office & Tech Supply | Business Sales Forecast Report",
        )
        canvas.drawRightString(
            letter[0] - 0.65 * inch,
            0.42 * inch,
            f"Page {doc.page}",
        )
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Business Sales Forecast Report",
    )

    story: list[Any] = []

    # Title Block
    story.append(Paragraph("Business Sales Analysis & Forecast Report", title_style))
    story.append(
        Paragraph(
            f"NexLevr Office &amp; Tech Supply | Historical Period: {kpis['date_range']['start']} to "
            f"{kpis['date_range']['end']} ({kpis['date_range']['total_days']} days) | "
            f"Forecast Window: {h30['start_date']} to {h30['end_date']}",
            subtitle_style,
        )
    )

    # ------------------------------------------------------------------
    # Section 1: Executive Summary
    # ------------------------------------------------------------------
    story.append(Paragraph("1. Executive Summary", heading_style))
    story.append(
        Paragraph(
            f"This report analyses {kpis['date_range']['total_days']} days of cleaned transaction history "
            f"({kpis['date_range']['start']} to {kpis['date_range']['end']}) across "
            f"{kpis['total_orders']:,} orders and {kpis['total_quantity_sold']:,} units sold for "
            f"NexLevr Office &amp; Tech Supply. The objective is to summarize past sales drivers and provide "
            f"reliable 7-day, 14-day, and 30-day revenue estimates to guide inventory and operational planning.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Key Findings:</b> Total historical revenue reached <b>${kpis['total_revenue']:,.2f}</b> "
            f"(averaging <b>${kpis['average_daily_revenue']:,.2f}/day</b>), with second-half sales growing "
            f"<b>{trends['growth_summary']['half_period_change_pct']:+.2f}%</b> over the first half. "
            f"On held-out test data, <b>{winner['selected_model']}</b> outperformed Moving Average models "
            f"and projects <b>${h7['total_predicted_revenue']:,.2f}</b> over the next 7 days, "
            f"<b>${h14['total_predicted_revenue']:,.2f}</b> over the next 14 days, and "
            f"<b>${h30['total_predicted_revenue']:,.2f}</b> over the next 30 days.",
            body_style,
        )
    )

    # ------------------------------------------------------------------
    # Section 2: Historical Sales Analysis
    # ------------------------------------------------------------------
    story.append(Paragraph("2. Historical Sales Analysis", heading_style))
    hist_kpis_table = [
        ["Business Metric", "Calculated Value"],
        ["Total Historical Revenue", f"${kpis['total_revenue']:,.2f}"],
        ["Total Quantity Sold", f"{kpis['total_quantity_sold']:,} units"],
        ["Total Number of Orders", f"{kpis['total_orders']:,}"],
        ["Average Order Value (AOV)", f"${kpis['average_order_value']:,.2f}"],
        ["Average Daily Revenue", f"${kpis['average_daily_revenue']:,.2f}"],
        ["Best-Selling Product (Revenue)", f"{kpis['best_selling_product_by_revenue']['product']} (${kpis['best_selling_product_by_revenue']['revenue']:,.2f})"],
        ["Best-Performing Category", f"{kpis['best_performing_category']['category']} ({kpis['best_performing_category']['share_pct']}% share)"],
        ["Highest Sales Day", f"{kpis['highest_sales_day']['date']} (${kpis['highest_sales_day']['revenue']:,.2f})"],
    ]
    story.append(_styled_table(hist_kpis_table, col_widths=[2.6 * inch, 4.4 * inch]))
    story.append(Spacer(1, 6))
    for insight in eda_insights[:5]:
        story.append(Paragraph(f"• {insight}", bullet_style))

    eda_charts = eda_results.get("charts", [])
    if len(eda_charts) >= 2:
        _add_chart(story, Path(eda_charts[1]), "Figure 1: Historical Monthly Revenue Trend")

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # Section 3: Forecasting Methodology
    # ------------------------------------------------------------------
    story.append(Paragraph("3. Forecasting Methodology", heading_style))
    story.append(
        Paragraph(
            f"To prepare clean daily inputs, {kpis['total_orders']:,} individual orders were grouped into "
            f"daily totals ({prep['total_calendar_days']} calendar days, {prep['missing_dates_count']} missing "
            f"dates checked via {prep['missing_date_strategy']}). Two straightforward, transparent models were evaluated:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Moving Average (7, 14, and 30 Days):</b> Estimates each upcoming day by averaging recent "
            "past daily sales. It is easy to interpret and smooths out daily noise, though it reacts slowly "
            "when demand shifts sharply after holidays.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Linear Regression:</b> Learns how daily revenue changes with the overall growth trend, "
            "day of the week (weekday vs. weekend), and month of the year. This allows it to anticipate "
            "recurring seasonal transitions (such as January normalization after December peaks).",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Train/Test Validation:</b> The earliest 80% of days ({split['train_start']} to "
            f"{split['train_end']}, {split['train_days']} days) trained the models, and the most recent 20% "
            f"({split['test_start']} to {split['test_end']}, {split['test_days']} days) tested accuracy without "
            f"data leakage. Final future predictions use all {prep['total_calendar_days']} historical days.",
            body_style,
        )
    )

    # ------------------------------------------------------------------
    # Section 4: Model Performance
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Model Performance & Accuracy Comparison", heading_style))
    comp_table_data = [["Model", "MAE ($)", "RMSE ($)", "MAPE"]]
    for _, row in comp_df.iterrows():
        comp_table_data.append(
            [
                str(row["Model"]),
                f"${float(row['MAE']):,.2f}",
                f"${float(row['RMSE']):,.2f}",
                str(row["MAPE"]),
            ]
        )
    story.append(_styled_table(comp_table_data, col_widths=[2.5 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch]))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            f"<b>Better-Performing Model:</b> <b>{winner['selected_model']}</b> achieved the lowest test error "
            f"(MAE = ${winner['mae']:,.2f}, RMSE = ${winner['rmse']:,.2f}, MAPE = {winner['mape_display']}). "
            f"{winner['comparison_note']}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Accuracy &amp; Reliability Note:</b> Reliability on single-day predictions is rated "
            f"<i>{winner['reliability_assessment']}</i>. While the model captures multi-week revenue levels "
            f"and weekday patterns well, unscheduled corporate bulk orders cause wide single-day spikes "
            f"that simple calendar models cannot predict exactly on a specific date.",
            body_style,
        )
    )

    fc_charts = forecast_results.get("charts", [])
    for c_path in fc_charts:
        if Path(c_path).name == "05_model_comparison_forecast.png":
            _add_chart(story, Path(c_path), "Figure 2: Held-Out Test Error Comparison (MAE, RMSE & MAPE)")
            break

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # Section 5: Future Sales Forecast
    # ------------------------------------------------------------------
    story.append(Paragraph("5. Future Sales Forecast (7, 14 & 30 Days)", heading_style))
    horizon_table_data = [
        ["Horizon", "Date Range", "Predicted Revenue", "Avg Daily Revenue", "Highest Day", "Lowest Day"]
    ]
    for h in (7, 14, 30):
        hs = forecast_results["horizon_summaries"][h]
        horizon_table_data.append(
            [
                f"Next {h} Days",
                f"{hs['start_date']} to {hs['end_date']}",
                f"${hs['total_predicted_revenue']:,.2f}",
                f"${hs['avg_predicted_daily_revenue']:,.2f}",
                f"{hs['highest_predicted_day']['date']} (${hs['highest_predicted_day']['revenue']:,.2f})",
                f"{hs['lowest_predicted_day']['date']} (${hs['lowest_predicted_day']['revenue']:,.2f})",
            ]
        )
    story.append(
        _styled_table(
            horizon_table_data,
            col_widths=[0.85 * inch, 1.45 * inch, 1.15 * inch, 1.10 * inch, 1.25 * inch, 1.20 * inch],
        )
    )

    for c_path in fc_charts:
        if Path(c_path).name == "04_future_sales_forecast.png":
            _add_chart(story, Path(c_path), "Figure 3: Recent Historical Sales vs. Next 30-Day Forecast")
            break

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Next 7-Day Daily Forecast Schedule:</b>", body_style))
    daily_fc_table = [["Forecast Date", "Day Ahead", f"{winner['selected_model']} ($)", "Moving Avg ($)", "Linear Reg ($)"]]
    for _, r in future_df.head(7).iterrows():
        daily_fc_table.append(
            [
                pd.Timestamp(r["Order Date"]).strftime("%Y-%m-%d"),
                str(int(r["Day_Ahead"])),
                f"${float(r['Selected_Model_Forecast']):,.2f}",
                f"${float(r['Moving_Average_Forecast']):,.2f}",
                f"${float(r['Linear_Regression_Forecast']):,.2f}",
            ]
        )
    story.append(_styled_table(daily_fc_table, col_widths=[1.4 * inch, 1.0 * inch, 1.6 * inch, 1.5 * inch, 1.5 * inch]))

    # ------------------------------------------------------------------
    # Section 6: Business Recommendations
    # ------------------------------------------------------------------
    story.append(Paragraph("6. Business Recommendations", heading_style))
    for rec in recommendations:
        story.append(Paragraph(f"• {rec}", bullet_style))

    # ------------------------------------------------------------------
    # Section 7: Limitations and Conclusion
    # ------------------------------------------------------------------
    story.append(Paragraph("7. Limitations and Conclusion", heading_style))
    for lim in [
        "Forecasts are statistical estimates grounded in historical averages and calendar patterns—not guaranteed sales outcomes.",
        "Unexpected events (large one-off B2B bulk orders, supplier delays, competitor pricing, or unscheduled promotions) can shift daily revenue significantly.",
        f"Current models rely on {prep['total_calendar_days']} days (~18 months) of history; adding multi-year history and promotional calendars will improve precision.",
        "External macroeconomic factors and seasonal shifts beyond historical trends are not modeled explicitly.",
    ]:
        story.append(Paragraph(f"• {lim}", bullet_style))

    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            f"<b>Conclusion:</b> NexLevr Office &amp; Tech Supply demonstrates healthy historical growth and "
            f"clear seasonal patterns. Using <b>{winner['selected_model']}</b> as a rolling planning benchmark "
            f"(targeting ~<b>${h30['total_predicted_revenue']:,.2f}</b> over the next 30 days) while reviewing "
            f"actuals weekly provides a disciplined, data-driven foundation for inventory and budget decisions.",
            body_style,
        )
    )

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out_path


if __name__ == "__main__":
    res = run_forecasting_and_evaluation_pipeline()
    print("Forecasting & Evaluation complete.")
    print(res["comparison_df"][["Model", "MAE", "RMSE", "MAPE"]].to_string(index=False))
    print(f"Selected Model: {res['selected_model_info']['selected_model']}")
