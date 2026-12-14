"""
Day 4 Module: Time-Series Preparation, Moving Average & Linear Regression Forecasting.

This module extends the Days 1–3 pipeline by:
1. Aggregating cleaned transaction-level sales into a continuous daily time series
   and handling missing calendar dates without blindly assuming zero sales.
2. Implementing a configurable Moving Average model (7, 14, 30 days) with strict
   past-only walk-forward test predictions and recursive multi-step future forecasts.
3. Implementing a Scikit-learn Linear Regression model using calendar/time features
   (no random splitting, no data leakage).
4. Generating selectable 7-, 14-, and 30-day future sales forecasts and visualizations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.analysis import load_cleaned_data


# ----------------------------------------------------------------------
# Beginner-friendly conceptual explanations (Day 4 requirements)
# ----------------------------------------------------------------------
TIME_SERIES_AGG_EXPLANATION = (
    "Transaction-level sales contain multiple irregular orders per day (or none on some days). "
    "Forecasting models require evenly spaced sequential intervals (such as one value per calendar day) "
    "so lag windows and time trends align consistently over time."
)

MOVING_AVERAGE_EXPLANATION = (
    "A Moving Average predicts tomorrow's sales as the average of the last N days of sales "
    "(for example, the past 7, 14, or 30 days). It smooths out random daily spikes and dips "
    "to follow recent demand levels."
)

ROLLING_VS_FORECAST_EXPLANATION = (
    "A historical rolling average smooths past data by sliding across known actuals (using days t-N..t-1 "
    "to estimate day t). A multi-step future forecast cannot see future actuals, so each newly predicted "
    "day is fed back into the window to estimate subsequent future days."
)

LINEAR_REGRESSION_EXPLANATION = (
    "Linear Regression fits a mathematical equation that links sales revenue to known time-based "
    "features (such as overall time index, day of week, and month). Unlike a Moving Average, it can "
    "explicitly learn upward/downward long-term trends and recurring calendar seasonality."
)


def prepare_time_series_data(
    cleaned_filepath: str | Path = "data/processed/cleaned_sales.csv",
    df: pd.DataFrame | None = None,
    missing_date_strategy: str = "interpolate",
    min_days: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Aggregate cleaned transactions into a continuous, chronologically sorted daily time series.

    Missing calendar dates are detected and handled via interpolation (or forward-fill /
    rolling-median) rather than blindly assuming missing logs equal zero revenue.

    Parameters
    ----------
    cleaned_filepath : str | Path
        Path to cleaned_sales.csv (used when df is None).
    df : pd.DataFrame | None
        Optional pre-loaded cleaned DataFrame.
    missing_date_strategy : str
        One of {'interpolate', 'ffill', 'rolling_median'}.
    min_days : int
        Minimum number of days required to support forecasting.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Continuous daily DataFrame and preparation metadata dictionary.
    """
    if df is None:
        df_clean = load_cleaned_data(cleaned_filepath)
    else:
        df_clean = df.copy()
        df_clean["Order Date"] = pd.to_datetime(df_clean["Order Date"], errors="raise")

    if df_clean.empty:
        raise ValueError("Cleaned dataset is empty; cannot prepare time-series data.")

    # Aggregate transaction rows into daily revenue, quantity, and order counts
    daily_agg = (
        df_clean.groupby(df_clean["Order Date"].dt.normalize())
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity_Sold=("Quantity Sold", "sum"),
            Orders=("Order ID", "nunique"),
        )
        .sort_index()
    )

    start_date = daily_agg.index.min()
    end_date = daily_agg.index.max()
    full_calendar = pd.date_range(start=start_date, end=end_date, freq="D")

    if len(full_calendar) < min_days:
        raise ValueError(
            f"Insufficient historical data ({len(full_calendar)} days). "
            f"At least {min_days} days are required for reliable forecasting."
        )

    # Identify missing calendar dates before filling
    missing_dates = full_calendar.difference(daily_agg.index)
    missing_count = int(len(missing_dates))

    daily = daily_agg.reindex(full_calendar)
    daily.index.name = "Order Date"
    daily["Is_Imputed_Date"] = daily["Revenue"].isna()

    if missing_count > 0:
        valid_strategies = {"interpolate", "ffill", "rolling_median"}
        if missing_date_strategy not in valid_strategies:
            raise ValueError(
                f"Unknown missing_date_strategy '{missing_date_strategy}'. "
                f"Choose from {sorted(valid_strategies)}."
            )

        if missing_date_strategy == "interpolate":
            daily["Revenue"] = daily["Revenue"].interpolate(method="time").bfill().ffill()
            daily["Quantity_Sold"] = (
                daily["Quantity_Sold"].interpolate(method="time").bfill().ffill().round()
            )
            daily["Orders"] = daily["Orders"].interpolate(method="time").bfill().ffill().round()
        elif missing_date_strategy == "ffill":
            daily["Revenue"] = daily["Revenue"].ffill().bfill()
            daily["Quantity_Sold"] = daily["Quantity_Sold"].ffill().bfill()
            daily["Orders"] = daily["Orders"].ffill().bfill()
        else:  # rolling_median
            roll_rev = daily["Revenue"].rolling(7, min_periods=1, center=True).median()
            roll_qty = daily["Quantity_Sold"].rolling(7, min_periods=1, center=True).median()
            roll_ord = daily["Orders"].rolling(7, min_periods=1, center=True).median()
            daily["Revenue"] = daily["Revenue"].fillna(roll_rev).bfill().ffill()
            daily["Quantity_Sold"] = daily["Quantity_Sold"].fillna(roll_qty).bfill().ffill().round()
            daily["Orders"] = daily["Orders"].fillna(roll_ord).bfill().ffill().round()

    daily["Revenue"] = daily["Revenue"].round(2)
    daily["Quantity_Sold"] = daily["Quantity_Sold"].astype(int)
    daily["Orders"] = daily["Orders"].astype(int)
    daily = daily.reset_index().sort_values("Order Date").reset_index(drop=True)

    prep_summary = {
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "total_calendar_days": int(len(daily)),
        "observed_sales_days": int(len(daily) - missing_count),
        "missing_dates_count": missing_count,
        "missing_dates_sample": [d.strftime("%Y-%m-%d") for d in missing_dates[:10]],
        "missing_date_strategy": missing_date_strategy,
        "explanation": TIME_SERIES_AGG_EXPLANATION,
    }
    return daily, prep_summary


def chronological_train_test_split(
    ts_df: pd.DataFrame,
    train_ratio: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Split time-series data chronologically without shuffling.

    Why chronological splitting is required:
    Shuffling would let future sales leak into training data and artificially
    inflate accuracy. Training must precede testing in time.
    """
    if not 0.5 <= train_ratio <= 0.95:
        raise ValueError("train_ratio should be between 0.50 and 0.95.")

    n_total = len(ts_df)
    split_idx = int(np.floor(n_total * train_ratio))
    if split_idx < 14 or (n_total - split_idx) < 7:
        raise ValueError(
            f"Time series too short ({n_total} days) for a {train_ratio:.0%} train-test split."
        )

    ordered = ts_df.sort_values("Order Date").reset_index(drop=True)
    train_df = ordered.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = ordered.iloc[split_idx:].copy().reset_index(drop=True)

    split_info = {
        "total_days": n_total,
        "train_days": len(train_df),
        "test_days": len(test_df),
        "train_ratio": train_ratio,
        "split_index": split_idx,
        "train_start": train_df["Order Date"].min().strftime("%Y-%m-%d"),
        "train_end": train_df["Order Date"].max().strftime("%Y-%m-%d"),
        "test_start": test_df["Order Date"].min().strftime("%Y-%m-%d"),
        "test_end": test_df["Order Date"].max().strftime("%Y-%m-%d"),
    }
    return train_df, test_df, split_info


# ----------------------------------------------------------------------
# Model 1: Moving Average Forecasting
# ----------------------------------------------------------------------
def predict_moving_average_test(
    ts_df: pd.DataFrame,
    split_index: int,
    window: int = 7,
) -> np.ndarray:
    """
    Generate strictly past-only one-step-ahead Moving Average predictions for the test period.

    At day t, uses actual sales from days [t - window, ..., t - 1] via shift(1),
    ensuring zero future information leaks into day t's prediction.
    """
    if window < 1:
        raise ValueError("Moving average window must be >= 1.")
    if split_index >= len(ts_df):
        raise ValueError("split_index must be smaller than the time-series length.")

    ordered = ts_df.sort_values("Order Date").reset_index(drop=True)
    # shift(1) guarantees day t only sees observations up to day t-1
    past_only_ma = ordered["Revenue"].shift(1).rolling(window=window, min_periods=1).mean()
    preds = past_only_ma.iloc[split_index:].to_numpy(dtype=float)
    return np.maximum(preds, 0.0).round(2)


def get_historical_moving_average_series(
    ts_df: pd.DataFrame,
    window: int = 7,
) -> pd.Series:
    """Compute strictly past-only rolling Moving Average across the series for visualization."""
    ordered = ts_df.sort_values("Order Date").reset_index(drop=True)
    return ordered["Revenue"].shift(1).rolling(window=window, min_periods=1).mean()


def forecast_moving_average_future(
    ts_df: pd.DataFrame,
    horizon_days: int = 30,
    window: int = 7,
) -> tuple[pd.DataFrame, int]:
    """
    Generate a multi-step future forecast using recursive Moving Average.

    Each newly predicted day is appended to the history buffer so subsequent
    horizon days depend only on historical observations and prior predictions.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer.")
    if window < 1:
        raise ValueError("Moving average window must be >= 1.")

    ordered = ts_df.sort_values("Order Date").reset_index(drop=True)
    history = ordered["Revenue"].tolist()
    last_date = ordered["Order Date"].max()

    future_rows: list[dict[str, Any]] = []
    clipped_count = 0

    for step in range(1, horizon_days + 1):
        recent_slice = history[-window:] if len(history) >= window else history
        raw_pred = float(np.mean(recent_slice))
        if raw_pred < 0:
            clipped_count += 1
        pred = round(max(raw_pred, 0.0), 2)
        history.append(pred)
        future_rows.append(
            {
                "Order Date": last_date + pd.Timedelta(days=step),
                "Day_Ahead": step,
                "Predicted_Revenue": pred,
            }
        )

    return pd.DataFrame(future_rows), clipped_count


# ----------------------------------------------------------------------
# Model 2: Linear Regression Forecasting (Scikit-learn)
# ----------------------------------------------------------------------
def create_time_features(
    dates: pd.Series | pd.DatetimeIndex,
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    Create calendar & trend features strictly from known Order Dates (zero data leakage).

    Features created:
    - time_index: integer days elapsed since origin_date (captures overall trend)
    - day_of_week: 0 (Monday) through 6 (Sunday) (captures weekday buying cycle)
    - month: 1 through 12 (captures seasonal monthly demand)
    - day_of_year: 1 through 366 (captures intra-year position)
    """
    dt_series = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    return pd.DataFrame(
        {
            "time_index": (dt_series - origin_date).dt.days.astype(int),
            "day_of_week": dt_series.dt.dayofweek.astype(int),
            "month": dt_series.dt.month.astype(int),
            "day_of_year": dt_series.dt.dayofyear.astype(int),
        }
    )


def _build_linear_regression_pipeline() -> Pipeline:
    """
    Build a Scikit-learn Pipeline combining calendar encoding and LinearRegression.

    One-hot encoding day_of_week and month allows Linear Regression to learn
    non-linear calendar effects (e.g., Tuesday peak vs Sunday dip, Q4 holiday lift)
    while keeping time_index and day_of_year continuous.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric_trend", "passthrough", ["time_index", "day_of_year"]),
            (
                "calendar_ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["day_of_week", "month"],
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def train_and_predict_linear_regression(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Train Linear Regression strictly on chronological training data and predict on test data.
    """
    origin_date = train_df["Order Date"].min()
    X_train = create_time_features(train_df["Order Date"], origin_date)
    y_train = train_df["Revenue"].to_numpy(dtype=float)

    X_test = create_time_features(test_df["Order Date"], origin_date)

    model = _build_linear_regression_pipeline()
    model.fit(X_train, y_train)

    raw_train_preds = model.predict(X_train)
    raw_test_preds = model.predict(X_test)

    train_clipped = int((raw_train_preds < 0).sum())
    test_clipped = int((raw_test_preds < 0).sum())

    return {
        "model": model,
        "origin_date": origin_date,
        "X_train": X_train,
        "X_test": X_test,
        "train_predictions": np.maximum(raw_train_preds, 0.0).round(2),
        "test_predictions": np.maximum(raw_test_preds, 0.0).round(2),
        "train_clipped_count": train_clipped,
        "test_clipped_count": test_clipped,
    }


def forecast_linear_regression_future(
    ts_df: pd.DataFrame,
    horizon_days: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Refit Linear Regression on all available historical data and forecast future days.

    Why refit on full history for future forecasting:
    Test evaluation strictly uses the 80%-trained model to avoid leakage. Once
    evaluated, fitting on 100% of historical observations gives the future
    forecast the most up-to-date trend and recent seasonal baseline.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer.")

    ordered = ts_df.sort_values("Order Date").reset_index(drop=True)
    origin_date = ordered["Order Date"].min()
    last_date = ordered["Order Date"].max()

    X_full = create_time_features(ordered["Order Date"], origin_date)
    y_full = ordered["Revenue"].to_numpy(dtype=float)

    model = _build_linear_regression_pipeline()
    model.fit(X_full, y_full)

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D",
    )
    X_future = create_time_features(future_dates, origin_date)
    raw_future = model.predict(X_future)
    clipped_count = int((raw_future < 0).sum())
    preds = np.maximum(raw_future, 0.0).round(2)

    forecast_df = pd.DataFrame(
        {
            "Order Date": future_dates,
            "Day_Ahead": np.arange(1, horizon_days + 1, dtype=int),
            "Predicted_Revenue": preds,
        }
    )
    meta = {
        "origin_date": origin_date,
        "full_fit_predictions": np.maximum(model.predict(X_full), 0.0).round(2),
        "clipped_count": clipped_count,
    }
    return forecast_df, meta


# ----------------------------------------------------------------------
# Forecast Horizon Summarization & Visualization
# ----------------------------------------------------------------------
def summarize_forecast_horizon(
    forecast_df: pd.DataFrame,
    prediction_col: str,
    horizon_days: int,
) -> dict[str, Any]:
    """
    Compute required Day 4 metrics for a selected forecast horizon (7, 14, or 30 days).
    """
    if horizon_days < 1 or horizon_days > len(forecast_df):
        raise ValueError(
            f"Requested horizon ({horizon_days} days) exceeds generated forecast length ({len(forecast_df)})."
        )

    subset = forecast_df.iloc[:horizon_days].copy()
    max_row = subset.loc[subset[prediction_col].idxmax()]
    min_row = subset.loc[subset[prediction_col].idxmin()]

    return {
        "horizon_days": horizon_days,
        "start_date": pd.Timestamp(subset["Order Date"].min()).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(subset["Order Date"].max()).strftime("%Y-%m-%d"),
        "total_predicted_revenue": round(float(subset[prediction_col].sum()), 2),
        "avg_predicted_daily_revenue": round(float(subset[prediction_col].mean()), 2),
        "highest_predicted_day": {
            "date": pd.Timestamp(max_row["Order Date"]).strftime("%Y-%m-%d"),
            "revenue": round(float(max_row[prediction_col]), 2),
        },
        "lowest_predicted_day": {
            "date": pd.Timestamp(min_row["Order Date"]).strftime("%Y-%m-%d"),
            "revenue": round(float(min_row[prediction_col]), 2),
        },
    }


def generate_forecast_visualizations(
    ts_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ma_window_test_preds: dict[int, np.ndarray],
    best_ma_window: int,
    lr_results: dict[str, Any],
    future_combined_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    output_dir: str | Path = "outputs/visualizations/forecasting",
) -> list[Path]:
    """
    Generate and save all Day 4 & Day 5 forecasting and evaluation charts.

    Charts saved in outputs/visualizations/forecasting/:
    1. 01_historical_vs_moving_average.png
    2. 02_historical_vs_linear_regression.png
    3. 03_actual_vs_predicted_sales.png
    4. 04_future_sales_forecast.png
    5. 05_model_comparison_forecast.png
    6. 06_forecasted_sales_by_date.png
    7. 07_prediction_errors_analysis.png
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    currency_fmt = mticker.StrMethodFormatter("${x:,.0f}")
    saved: list[Path] = []

    best_ma_test = ma_window_test_preds[best_ma_window]
    lr_test = lr_results["test_predictions"]
    y_test = test_df["Revenue"].to_numpy(dtype=float)

    # 1. Historical Sales vs Moving Average (7, 14, 30-day rolling windows)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(
        ts_df["Order Date"],
        ts_df["Revenue"],
        color="#A6BDD7",
        alpha=0.55,
        linewidth=1.0,
        label="Actual Daily Revenue",
    )
    window_colors = {7: "#08519C", 14: "#238B45", 30: "#D94801"}
    for win in sorted(ma_window_test_preds.keys()):
        ma_series = get_historical_moving_average_series(ts_df, window=win)
        ax.plot(
            ts_df["Order Date"],
            ma_series,
            linewidth=2.0,
            color=window_colors.get(win, "#333333"),
            label=f"{win}-Day Moving Average (Past-Only)",
        )
    ax.set_title("Historical Sales vs. Moving Average (7, 14, 30 Days)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Order Date", fontsize=11)
    ax.set_ylabel("Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p1 = out_path / "01_historical_vs_moving_average.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1)

    # 2. Historical Sales vs Linear Regression (Train Fit + Chronological Test)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(train_df["Order Date"], train_df["Revenue"], color="#9ECAE1", alpha=0.6, linewidth=1.0, label="Train Actuals")
    ax.plot(test_df["Order Date"], y_test, color="#3182BD", alpha=0.7, linewidth=1.2, label="Test Actuals")
    ax.plot(
        train_df["Order Date"],
        lr_results["train_predictions"],
        color="#2CA25F",
        linewidth=1.8,
        label="Linear Regression (Train Fit)",
    )
    ax.plot(
        test_df["Order Date"],
        lr_test,
        color="#DE2D26",
        linewidth=2.2,
        label="Linear Regression (Test Forecast)",
    )
    ax.axvline(test_df["Order Date"].min(), color="#444444", linestyle="--", linewidth=1.5, label="80/20 Split Boundary")
    ax.set_title("Historical Sales vs. Linear Regression Model", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Order Date", fontsize=11)
    ax.set_ylabel("Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper left", frameon=True, ncol=2)
    fig.tight_layout()
    p2 = out_path / "02_historical_vs_linear_regression.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2)

    # 3. Actual Sales vs Predicted Sales (Test Period Detail)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(test_df["Order Date"], y_test, color="#1F78B4", linewidth=1.8, alpha=0.85, label="Actual Sales (Test)")
    ax.plot(
        test_df["Order Date"],
        best_ma_test,
        color="#FF7F00",
        linewidth=2.0,
        linestyle="--",
        label=f"Moving Average ({best_ma_window}-Day)",
    )
    ax.plot(
        test_df["Order Date"],
        lr_test,
        color="#33A02C",
        linewidth=2.1,
        label="Linear Regression",
    )
    ax.set_title("Test Period: Actual Sales vs. Predicted Sales", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Order Date (Test Window)", fontsize=11)
    ax.set_ylabel("Daily Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p3 = out_path / "03_actual_vs_predicted_sales.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3)

    # 4. Future Sales Forecast (Last 60 Historical Days + Next 30 Forecast Days)
    recent_hist = ts_df.tail(60)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(
        recent_hist["Order Date"],
        recent_hist["Revenue"],
        color="#4A90D9",
        linewidth=1.8,
        label="Recent Historical Revenue (Last 60 Days)",
    )
    ax.plot(
        future_combined_df["Order Date"],
        future_combined_df["Moving_Average_Forecast"],
        color="#FF7F00",
        marker="o",
        markersize=4,
        linewidth=2.0,
        linestyle="--",
        label=f"Future Moving Average ({best_ma_window}-Day)",
    )
    ax.plot(
        future_combined_df["Order Date"],
        future_combined_df["Linear_Regression_Forecast"],
        color="#2CA25F",
        marker="s",
        markersize=4,
        linewidth=2.2,
        label="Future Linear Regression",
    )
    ax.axvline(ts_df["Order Date"].max(), color="#333333", linestyle=":", linewidth=1.6, label="Forecast Start")
    ax.set_title("Future 30-Day Sales Revenue Forecast", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Predicted Daily Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p4 = out_path / "04_future_sales_forecast.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved.append(p4)

    # 5. Comparison of Moving Average and Linear Regression (Metrics + Window Comparison)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    models_plot = comparison_df[comparison_df["Model"].isin(
        [f"Moving Average ({best_ma_window}-Day)", "Linear Regression"]
    )].copy()
    melted = models_plot.melt(
        id_vars="Model",
        value_vars=["MAE", "RMSE"],
        var_name="Metric",
        value_name="Error_USD",
    )
    sns.barplot(data=melted, x="Metric", y="Error_USD", hue="Model", palette="Set2", ax=axes[0])
    axes[0].set_title("Model Error Comparison (MAE & RMSE)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Evaluation Metric")
    axes[0].set_ylabel("Error (USD — Lower is Better)")
    axes[0].yaxis.set_major_formatter(currency_fmt)

    # Right subplot: MAPE comparison
    mape_plot = models_plot.dropna(subset=["MAPE_Pct"])
    if not mape_plot.empty:
        sns.barplot(data=mape_plot, x="Model", y="MAPE_Pct", hue="Model", palette="Set2", legend=False, ax=axes[1])
        for i, (_, r) in enumerate(mape_plot.iterrows()):
            axes[1].text(i, r["MAPE_Pct"] + 0.5, f"{r['MAPE_Pct']:.2f}%", ha="center", fontsize=10)
    axes[1].set_title("Model Percentage Error (MAPE %)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Model")
    axes[1].set_ylabel("MAPE (% — Lower is Better)")
    fig.tight_layout()
    p5 = out_path / "05_model_comparison_forecast.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved.append(p5)

    # 6. Forecasted Sales by Date (Next 30 Days Daily View)
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    x_pos = np.arange(len(future_combined_df))
    width = 0.38
    ax.bar(
        x_pos - width / 2,
        future_combined_df["Moving_Average_Forecast"],
        width=width,
        color="#FD8D3C",
        label=f"Moving Average ({best_ma_window}-Day)",
    )
    ax.bar(
        x_pos + width / 2,
        future_combined_df["Linear_Regression_Forecast"],
        width=width,
        color="#31A354",
        label="Linear Regression",
    )
    ax.axvline(6.5, color="#555555", linestyle="--", linewidth=1.2)
    ax.axvline(13.5, color="#555555", linestyle="--", linewidth=1.2)
    top_y = max(
        future_combined_df["Moving_Average_Forecast"].max(),
        future_combined_df["Linear_Regression_Forecast"].max(),
    )
    ax.text(3.0, top_y * 1.03, "7-Day Horizon", ha="center", fontsize=9, fontweight="bold")
    ax.text(10.0, top_y * 1.03, "14-Day Horizon", ha="center", fontsize=9, fontweight="bold")
    ax.text(21.5, top_y * 1.03, "30-Day Horizon", ha="center", fontsize=9, fontweight="bold")

    tick_labels = future_combined_df["Order Date"].dt.strftime("%b %d")
    ax.set_xticks(x_pos[::2])
    ax.set_xticklabels(tick_labels.iloc[::2], rotation=40, ha="right")
    ax.set_ylim(0, top_y * 1.14)
    ax.set_title("Forecasted Daily Sales by Date (Next 30 Days)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Forecast Date", fontsize=11)
    ax.set_ylabel("Predicted Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    p6 = out_path / "06_forecasted_sales_by_date.png"
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    saved.append(p6)

    # 7. Prediction Errors Analysis (Day 5 Actual vs Predicted Residuals)
    ma_errors = y_test - best_ma_test
    lr_errors = y_test - lr_test
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    axes[0].plot(test_df["Order Date"], ma_errors, color="#FF7F00", alpha=0.8, label=f"MA ({best_ma_window}D) Residual")
    axes[0].plot(test_df["Order Date"], lr_errors, color="#2CA25F", alpha=0.85, label="Linear Reg Residual")
    axes[0].axhline(0, color="#222222", linestyle="--", linewidth=1.2)
    axes[0].set_title("Test Prediction Errors Over Time (Actual - Predicted)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Order Date")
    axes[0].set_ylabel("Prediction Error (USD)")
    axes[0].yaxis.set_major_formatter(currency_fmt)
    axes[0].xaxis.set_major_locator(mdates.WeekdayLocator(interval=3))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=True)

    sns.histplot(ma_errors, color="#FF7F00", alpha=0.45, kde=True, label=f"MA ({best_ma_window}D)", ax=axes[1])
    sns.histplot(lr_errors, color="#2CA25F", alpha=0.45, kde=True, label="Linear Regression", ax=axes[1])
    axes[1].axvline(0, color="#222222", linestyle="--", linewidth=1.2)
    axes[1].set_title("Distribution of Prediction Errors (Test Set)", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Prediction Error (USD)")
    axes[1].set_ylabel("Frequency (Days)")
    axes[1].xaxis.set_major_formatter(currency_fmt)
    axes[1].legend(frameon=True)

    fig.tight_layout()
    p7 = out_path / "07_prediction_errors_analysis.png"
    fig.savefig(p7, dpi=180)
    plt.close(fig)
    saved.append(p7)

    return saved
