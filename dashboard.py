"""
Day 6 Interactive Business Intelligence Dashboard (Streamlit + Plotly).

Connects directly to the modular Quest 2 pipeline:
- Days 1–2: Data Loading & Cleaning (src/data_loading.py, src/data_cleaning.py)
- Day 3: Exploratory Data Analysis & KPIs (src/analysis.py)
- Days 4–5: Forecasting & Chronological Evaluation (src/forecasting.py, src/evaluation.py)
- Day 7: Business PDF Report & Exportable Outputs

Launch with:
    streamlit run dashboard.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import (
    analyze_trends,
    calculate_kpis,
    generate_business_insights,
    load_cleaned_data,
    run_eda_pipeline,
)
from src.data_cleaning import clean_sales_data
from src.data_loading import (
    BUSINESS_SCENARIO,
    COLUMN_DESCRIPTIONS,
    generate_sample_sales_data,
    load_raw_data,
)
from src.evaluation import (
    METRIC_EXPLANATIONS,
    TRAIN_TEST_EXPLANATION,
    generate_business_pdf_report,
    generate_business_recommendations,
    run_forecasting_and_evaluation_pipeline,
)
from src.forecasting import (
    LINEAR_REGRESSION_EXPLANATION,
    MOVING_AVERAGE_EXPLANATION,
    summarize_forecast_horizon,
)


# ----------------------------------------------------------------------
# Page Configuration & Styling
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="NexLevr Sales Analytics & Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(240, 244, 248, 0.45);
            border: 1px solid rgba(203, 213, 224, 0.7);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }
        .section-caption {
            color: #64748B;
            font-size: 0.92rem;
            margin-bottom: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

RAW_PATH = Path("data/raw/sales.csv")
CLEANED_PATH = Path("data/processed/cleaned_sales.csv")
EDA_VIZ_DIR = Path("outputs/visualizations/eda")
FORECAST_VIZ_DIR = Path("outputs/visualizations/forecasting")
HISTORICAL_CSV_PATH = Path("outputs/reports/historical_sales_analysis.csv")
FORECAST_CSV_PATH = Path("outputs/reports/forecast_results.csv")
MODEL_COMP_CSV_PATH = Path("outputs/reports/model_comparison.csv")
PDF_REPORT_PATH = Path("outputs/reports/business_sales_forecast_report.pdf")

PRIMARY_COLOR = "#1E40AF"
SECONDARY_COLOR = "#0F766E"
ACCENT_COLOR = "#D97706"


@st.cache_data(show_spinner=False)
def load_and_prepare_cleaned_data(refresh_token: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load cleaned dataset; run cleaning pipeline if cleaned CSV does not exist."""
    _ = refresh_token
    if CLEANED_PATH.exists():
        df_cleaned = load_cleaned_data(CLEANED_PATH)
        if RAW_PATH.exists():
            _, clean_summary = clean_sales_data(RAW_PATH, CLEANED_PATH, report_filepath=None)
        else:
            clean_summary = {
                "final_cleaned_records": len(df_cleaned),
                "remaining_missing_values": int(df_cleaned.isnull().sum().sum()),
            }
        return df_cleaned, clean_summary

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset missing at '{RAW_PATH}'. Generate sample data or upload sales.csv."
        )

    df_cleaned, clean_summary = clean_sales_data(
        RAW_PATH, CLEANED_PATH, report_filepath="outputs/reports/day2_cleaning_summary.md"
    )
    return df_cleaned, clean_summary


@st.cache_data(show_spinner=False)
def run_cached_forecasting(
    horizon_days: int, refresh_token: int = 0
) -> dict[str, Any]:
    """Run Day 4–5 forecasting & evaluation pipeline cleanly with cache support."""
    _ = refresh_token
    return run_forecasting_and_evaluation_pipeline(
        cleaned_filepath=CLEANED_PATH,
        horizon_days=horizon_days,
        viz_dir=FORECAST_VIZ_DIR,
        forecast_csv_path=FORECAST_CSV_PATH,
        comparison_csv_path=MODEL_COMP_CSV_PATH,
        report_md_path="outputs/reports/day4_5_forecasting_report.md",
    )


def _resolve_model_choice(
    model_choice: str, fc_res: dict[str, Any]
) -> tuple[str, str, str]:
    """Map UI model selector to forecast column, test array label, and display name."""
    best_name = fc_res["selected_model_info"]["selected_model"]
    best_ma_win = fc_res["best_ma_window"]
    ma_label = f"Moving Average ({best_ma_win}-Day)"

    if model_choice == "Moving Average":
        return "Moving_Average_Forecast", ma_label, ma_label
    if model_choice == "Linear Regression":
        return "Linear_Regression_Forecast", "Linear Regression", "Linear Regression"

    # Best-Performing Model (Auto)
    if "Linear Regression" in best_name:
        return "Linear_Regression_Forecast", "Linear Regression", f"{best_name} (Best)"
    return "Moving_Average_Forecast", ma_label, f"{best_name} (Best)"


def _style_plotly(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply clean, consistent BI chart styling."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def main() -> None:
    if "refresh_token" not in st.session_state:
        st.session_state["refresh_token"] = 0
    if "last_refreshed" not in st.session_state:
        st.session_state["last_refreshed"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ------------------------------------------------------------------
    # Header & Graceful Missing-Data Handling
    # ------------------------------------------------------------------
    st.title("📊 Business Sales Analytics & Forecasting Dashboard")
    st.markdown(
        '<div class="section-caption">NexLevr Office &amp; Tech Supply · End-to-End Historical Insights, Forecasting &amp; Model Evaluation</div>',
        unsafe_allow_html=True,
    )

    try:
        df_cleaned, clean_summary = load_and_prepare_cleaned_data(
            refresh_token=st.session_state["refresh_token"]
        )
    except Exception as exc:
        st.error(f"Data Unavailable: {exc}")
        if st.button("Initialize Sample Business Sales Dataset"):
            generate_sample_sales_data(RAW_PATH)
            st.session_state["refresh_token"] += 1
            st.rerun()
        return

    if df_cleaned.empty:
        st.error("The cleaned dataset is empty. Please inspect data/raw/sales.csv.")
        return

    # ------------------------------------------------------------------
    # Sidebar Navigation, Filters & Forecasting Controls
    # ------------------------------------------------------------------
    st.sidebar.header("Navigation")
    section = st.sidebar.radio(
        "Go to section",
        options=[
            "Overview",
            "Historical Sales Analysis",
            "Sales Forecasting",
            "Model Performance",
            "Business Insights & Exports",
        ],
    )

    st.sidebar.divider()
    st.sidebar.header("Historical Data Filters")
    min_date = df_cleaned["Order Date"].min().date()
    max_date = df_cleaned["Order Date"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_dt, end_dt = pd.Timestamp(min_date), pd.Timestamp(max_date)

    all_categories = sorted(df_cleaned["Category"].unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Category", options=all_categories, default=all_categories
    )

    # Narrow product options dynamically based on selected categories
    available_products = sorted(
        df_cleaned[df_cleaned["Category"].isin(selected_categories)]["Product"].unique().tolist()
    )
    selected_products = st.sidebar.multiselect(
        "Product", options=available_products, default=available_products
    )

    has_region = "Region" in df_cleaned.columns
    if has_region:
        all_regions = sorted(df_cleaned["Region"].unique().tolist())
        selected_regions = st.sidebar.multiselect(
            "Region", options=all_regions, default=all_regions
        )
    else:
        selected_regions = []

    st.sidebar.divider()
    st.sidebar.header("Forecasting Controls")
    model_choice = st.sidebar.selectbox(
        "Forecasting Model",
        options=[
            "Best-Performing Model (Auto)",
            "Linear Regression",
            "Moving Average",
        ],
    )
    horizon_days = st.sidebar.selectbox(
        "Forecast Horizon (Days)",
        options=[7, 14, 30],
        index=2,
    )
    if st.sidebar.button("🔄 Refresh Forecast", width="stretch"):
        st.cache_data.clear()
        st.session_state["refresh_token"] += 1
        st.session_state["last_refreshed"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.rerun()

    st.sidebar.caption(f"Last refreshed: {st.session_state['last_refreshed']}")

    # Apply historical filters
    filter_mask = (
        (df_cleaned["Order Date"] >= start_dt)
        & (df_cleaned["Order Date"] <= end_dt)
        & (df_cleaned["Category"].isin(selected_categories))
        & (df_cleaned["Product"].isin(selected_products))
    )
    if has_region:
        filter_mask = filter_mask & df_cleaned["Region"].isin(selected_regions)

    filtered_df = df_cleaned.loc[filter_mask].copy()

    # Run forecasting pipeline cleanly on full cleaned dataset
    try:
        fc_res = run_cached_forecasting(
            horizon_days=horizon_days,
            refresh_token=st.session_state["refresh_token"],
        )
    except Exception as exc:
        st.error(f"Forecasting pipeline failed: {exc}")
        return

    fc_col, test_label, model_display_name = _resolve_model_choice(model_choice, fc_res)
    selected_horizon_summary = summarize_forecast_horizon(
        fc_res["future_forecast_30d"], fc_col, horizon_days
    )

    # ==================================================================
    # SECTION A: OVERVIEW
    # ==================================================================
    if section == "Overview":
        st.subheader("Executive Overview")
        st.info(BUSINESS_SCENARIO)

        if filtered_df.empty:
            st.warning("No historical records match the active sidebar filters.")
            return

        kpis = calculate_kpis(filtered_df)
        trends = analyze_trends(filtered_df)

        r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
        r1_c1.metric("Total Historical Revenue", f"${kpis['total_revenue']:,.2f}")
        r1_c2.metric("Total Quantity Sold", f"{kpis['total_quantity_sold']:,} units")
        r1_c3.metric("Total Orders", f"{kpis['total_orders']:,}")
        r1_c4.metric("Average Order Value", f"${kpis['average_order_value']:,.2f}")

        r2_c1, r2_c2, r2_c3 = st.columns(3)
        r2_c1.metric(
            f"Forecasted Revenue ({horizon_days}D)",
            f"${selected_horizon_summary['total_predicted_revenue']:,.2f}",
            delta=f"{model_display_name}",
        )
        r2_c2.metric(
            "Best-Selling Product",
            kpis["best_selling_product_by_revenue"]["product"],
            delta=f"${kpis['best_selling_product_by_revenue']['revenue']:,.2f}",
        )
        r2_c3.metric(
            "Best-Performing Category",
            kpis["best_performing_category"]["category"],
            delta=f"{kpis['best_performing_category']['share_pct']}% share",
        )

        daily = trends["daily"]
        fig_overview = go.Figure()
        fig_overview.add_trace(
            go.Scatter(
                x=daily["Order Date"],
                y=daily["Revenue"],
                mode="lines",
                name="Daily Revenue",
                line=dict(color="rgba(30, 64, 175, 0.35)", width=1.4),
            )
        )
        fig_overview.add_trace(
            go.Scatter(
                x=daily["Order Date"],
                y=daily["Rolling_7D_Revenue"],
                mode="lines",
                name="7-Day Rolling Average",
                line=dict(color=PRIMARY_COLOR, width=2.6),
            )
        )
        fig_overview.update_layout(
            title="Historical Daily Revenue Trend (Filtered Period)",
            xaxis_title="Order Date",
            yaxis_title="Revenue (USD)",
            yaxis_tickprefix="$",
            yaxis_tickformat=",.0f",
        )
        st.plotly_chart(_style_plotly(fig_overview, height=430), width="stretch")

        st.caption(
            f"Filtered Window: {kpis['date_range']['start']} to {kpis['date_range']['end']} "
            f"| Cleaned Dataset Records: {clean_summary['final_cleaned_records']:,} (0 missing cells)."
        )

    # ==================================================================
    # SECTION B: HISTORICAL SALES ANALYSIS
    # ==================================================================
    elif section == "Historical Sales Analysis":
        st.subheader("Historical Sales Analysis")
        if filtered_df.empty:
            st.warning("No records match your selected Date, Product, Category, or Region filters.")
            return

        kpis = calculate_kpis(filtered_df)
        trends = analyze_trends(filtered_df)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Filtered Revenue", f"${kpis['total_revenue']:,.2f}")
        m2.metric("Filtered Orders", f"{kpis['total_orders']:,}")
        m3.metric("Avg Daily Revenue", f"${kpis['average_daily_revenue']:,.2f}")
        m4.metric(
            "Highest Sales Day",
            kpis["highest_sales_day"]["date"],
            delta=f"${kpis['highest_sales_day']['revenue']:,.2f}",
        )

        # 1. Daily Sales Trend & 2. Weekly Sales Trend
        col_dw1, col_dw2 = st.columns(2)
        with col_dw1:
            daily = trends["daily"]
            fig_daily = go.Figure()
            fig_daily.add_trace(
                go.Scatter(
                    x=daily["Order Date"],
                    y=daily["Revenue"],
                    name="Daily Revenue",
                    line=dict(color="rgba(15, 118, 110, 0.4)", width=1.2),
                )
            )
            fig_daily.add_trace(
                go.Scatter(
                    x=daily["Order Date"],
                    y=daily["Rolling_7D_Revenue"],
                    name="7-Day Rolling Mean",
                    line=dict(color=SECONDARY_COLOR, width=2.4),
                )
            )
            fig_daily.update_layout(
                title="1. Daily Sales Trend",
                xaxis_title="Order Date",
                yaxis_title="Revenue (USD)",
                yaxis_tickprefix="$",
                yaxis_tickformat=",.0f",
            )
            st.plotly_chart(_style_plotly(fig_daily, height=370), width="stretch")

        with col_dw2:
            weekly = trends["weekly"]
            fig_weekly = px.line(
                weekly,
                x="Order Date",
                y="Revenue",
                markers=True,
                title="2. Weekly Sales Trend",
                color_discrete_sequence=[PRIMARY_COLOR],
            )
            fig_weekly.update_layout(
                xaxis_title="Week Starting",
                yaxis_title="Weekly Revenue (USD)",
                yaxis_tickprefix="$",
                yaxis_tickformat=",.0f",
            )
            st.plotly_chart(_style_plotly(fig_weekly, height=370), width="stretch")

        # 3. Monthly Revenue Trend & 4. Product-wise Revenue
        col_mp1, col_mp2 = st.columns(2)
        with col_mp1:
            monthly = trends["monthly"]
            fig_monthly = px.bar(
                monthly,
                x="YearMonth",
                y="Revenue",
                text_auto=".2s",
                title="3. Monthly Revenue Trend",
                hover_data=["Orders", "Quantity_Sold", "MoM_Growth_Pct"],
                color_discrete_sequence=[PRIMARY_COLOR],
            )
            fig_monthly.update_layout(
                xaxis_title="Month",
                yaxis_title="Revenue (USD)",
                yaxis_tickprefix="$",
                yaxis_tickformat=",.0f",
            )
            st.plotly_chart(_style_plotly(fig_monthly, height=380), width="stretch")

        with col_mp2:
            prod_perf = trends["product_performance"].sort_values("Revenue", ascending=True)
            fig_prod = px.bar(
                prod_perf,
                x="Revenue",
                y="Product",
                color="Category",
                orientation="h",
                title="4. Product-wise Revenue",
                hover_data=["Quantity_Sold", "Orders", "Revenue_Share_Pct"],
            )
            fig_prod.update_layout(
                xaxis_title="Revenue (USD)",
                yaxis_title="Product",
                xaxis_tickprefix="$",
                xaxis_tickformat=",.0f",
                hovermode="y unified",
            )
            st.plotly_chart(_style_plotly(fig_prod, height=380), width="stretch")

        # 5. Category-wise Revenue & 6. Regional Performance
        col_cr1, col_cr2 = st.columns(2)
        with col_cr1:
            cat_perf = trends["category_performance"]
            fig_cat = px.bar(
                cat_perf,
                x="Category",
                y="Revenue",
                color="Category",
                text="Revenue_Share_Pct",
                title="5. Category-wise Revenue",
            )
            fig_cat.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_cat.update_layout(
                xaxis_title="Category",
                yaxis_title="Revenue (USD)",
                yaxis_tickprefix="$",
                yaxis_tickformat=",.0f",
                showlegend=False,
            )
            st.plotly_chart(_style_plotly(fig_cat, height=370), width="stretch")

        with col_cr2:
            reg_perf = trends["regional_performance"]
            if not reg_perf.empty:
                fig_reg = px.bar(
                    reg_perf,
                    x="Region",
                    y="Revenue",
                    color="Region",
                    text="Revenue_Share_Pct",
                    title="6. Regional Performance",
                )
                fig_reg.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_reg.update_layout(
                    xaxis_title="Region",
                    yaxis_title="Revenue (USD)",
                    yaxis_tickprefix="$",
                    yaxis_tickformat=",.0f",
                    showlegend=False,
                )
                st.plotly_chart(_style_plotly(fig_reg, height=370), width="stretch")
            else:
                st.info("Regional breakdown is unavailable because no Region column exists.")

        # 7. Actual Sales Distribution
        fig_dist = px.histogram(
            filtered_df,
            x="Revenue",
            nbins=35,
            marginal="box",
            title="7. Actual Order Revenue Distribution",
            color_discrete_sequence=[SECONDARY_COLOR],
        )
        fig_dist.update_layout(
            xaxis_title="Order Revenue (USD)",
            yaxis_title="Number of Orders",
            xaxis_tickprefix="$",
            xaxis_tickformat=",.0f",
        )
        st.plotly_chart(_style_plotly(fig_dist, height=360), width="stretch")

        # Downloads for Filtered Historical Sales & Analysis
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "⬇️ Download Filtered Historical Transactions (CSV)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="filtered_historical_sales.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "⬇️ Download Monthly Historical Analysis (CSV)",
                data=trends["monthly"].to_csv(index=False).encode("utf-8"),
                file_name="historical_sales_analysis.csv",
                mime="text/csv",
                width="stretch",
            )

    # ==================================================================
    # SECTION C: SALES FORECASTING
    # ==================================================================
    elif section == "Sales Forecasting":
        st.subheader(f"Future Sales Forecast — {model_display_name} ({horizon_days}-Day Horizon)")
        st.warning(
            "**Disclaimer:** Forecasts are statistical estimates derived from historical trends and calendar "
            "patterns. They are not guaranteed business results and should be paired with operational judgment."
        )

        hs = selected_horizon_summary
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(f"Forecasted Revenue ({horizon_days}D)", f"${hs['total_predicted_revenue']:,.2f}")
        c2.metric("Avg Predicted Daily Sales", f"${hs['avg_predicted_daily_revenue']:,.2f}")
        c3.metric(
            "Highest Predicted Day",
            hs["highest_predicted_day"]["date"],
            delta=f"${hs['highest_predicted_day']['revenue']:,.2f}",
        )
        c4.metric(
            "Lowest Predicted Day",
            hs["lowest_predicted_day"]["date"],
            delta=f"${hs['lowest_predicted_day']['revenue']:,.2f}",
        )
        c5.metric("Forecast Date Range", f"{hs['start_date']}", delta=f"to {hs['end_date']}")

        # Interactive Plotly Chart: Actual Historical + Historical Test Predictions + Future Forecast
        ts_df = fc_res["time_series"]
        test_df = fc_res["test_df"]
        future_horizon_df = fc_res["future_forecast_30d"].iloc[:horizon_days].copy()

        if test_label == "Linear Regression":
            test_preds = fc_res["lr_results"]["test_predictions"]
        else:
            test_preds = fc_res["ma_window_test_preds"][fc_res["best_ma_window"]]

        hist_display = ts_df.tail(150)  # Clear readable historical context leading into test & future
        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=hist_display["Order Date"],
                y=hist_display["Revenue"],
                mode="lines",
                name="Actual Historical Sales",
                line=dict(color=PRIMARY_COLOR, width=2.0),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=test_df["Order Date"],
                y=test_preds,
                mode="lines",
                name=f"Historical Test Predictions ({test_label})",
                line=dict(color=ACCENT_COLOR, width=2.2, dash="dot"),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=future_horizon_df["Order Date"],
                y=future_horizon_df[fc_col],
                mode="lines+markers",
                name=f"Future Forecast ({model_display_name})",
                line=dict(color=SECONDARY_COLOR, width=2.8, dash="dash"),
                marker=dict(size=6),
            )
        )

        # Vertical boundary line separating actual history from future forecast
        forecast_boundary = ts_df["Order Date"].max().strftime("%Y-%m-%d")
        fig_fc.add_vline(x=forecast_boundary, line_width=1.5, line_dash="dash", line_color="#475569")
        fig_fc.update_layout(
            title=f"Actual Historical Sales, Test Predictions & {horizon_days}-Day Future Forecast",
            xaxis_title="Date",
            yaxis_title="Daily Revenue (USD)",
            yaxis_tickprefix="$",
            yaxis_tickformat=",.0f",
        )
        st.plotly_chart(_style_plotly(fig_fc, height=460), width="stretch")

        with st.expander("How This Model Generates Predictions"):
            if "Linear Regression" in test_label:
                st.write(LINEAR_REGRESSION_EXPLANATION)
            else:
                st.write(MOVING_AVERAGE_EXPLANATION)

        st.markdown(f"### Daily Forecast Table (Next {horizon_days} Days)")
        table_df = future_horizon_df[
            [
                "Order Date",
                "Day_Ahead",
                "Moving_Average_Forecast",
                "Linear_Regression_Forecast",
            ]
        ].copy()
        table_df["Active_Selection_Forecast"] = future_horizon_df[fc_col].to_numpy()
        table_df["Order Date"] = pd.to_datetime(table_df["Order Date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(table_df, width="stretch", hide_index=True)

        st.download_button(
            f"⬇️ Download {horizon_days}-Day Forecast Results (CSV)",
            data=table_df.to_csv(index=False).encode("utf-8"),
            file_name=f"forecast_results_{horizon_days}d.csv",
            mime="text/csv",
        )

    # ==================================================================
    # SECTION D: MODEL PERFORMANCE
    # ==================================================================
    elif section == "Model Performance":
        st.subheader("Model Performance & Chronological Evaluation")
        winner = fc_res["selected_model_info"]
        split = fc_res["split_info"]

        st.info(
            f"**Better-Performing Model on Test Data:** `{winner['selected_model']}` "
            f"(MAE: **${winner['mae']:,.2f}**, RMSE: **${winner['rmse']:,.2f}**, MAPE: **{winner['mape_display']}**). "
            f"{winner['comparison_note']}"
        )
        st.caption(
            f"Chronological Split (No Shuffling): Train = {split['train_start']}..{split['train_end']} "
            f"({split['train_days']} days) | Test = {split['test_start']}..{split['test_end']} ({split['test_days']} days)."
        )

        # Highlight the best row in the model comparison table
        comp_display = fc_res["full_comparison_df"][
            ["Model", "MAE", "MSE", "RMSE", "MAPE", "MAPE_Note"]
        ].copy()

        def _highlight_winner(row: pd.Series) -> list[str]:
            if row["Model"] == winner["selected_model"]:
                return ["background-color: rgba(16, 185, 129, 0.18); font-weight: bold"] * len(row)
            return [""] * len(row)

        st.markdown("### Model Comparison Table (Held-Out Test Set)")
        st.dataframe(
            comp_display.style.apply(_highlight_winner, axis=1).format(
                {"MAE": "${:,.2f}", "MSE": "{:,.2f}", "RMSE": "${:,.2f}"}
            ),
            width="stretch",
            hide_index=True,
        )

        # Head-to-head MAE/RMSE Bar Chart + Error Over Time Chart
        col_eval1, col_eval2 = st.columns(2)
        with col_eval1:
            head_df = fc_res["comparison_df"]
            melted = head_df.melt(
                id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Error_USD"
            )
            fig_err_bar = px.bar(
                melted,
                x="Metric",
                y="Error_USD",
                color="Model",
                barmode="group",
                text_auto=".2f",
                title="Error Comparison: Moving Average vs. Linear Regression",
            )
            fig_err_bar.update_layout(
                yaxis_title="Error (USD — Lower is Better)",
                yaxis_tickprefix="$",
                yaxis_tickformat=",.0f",
            )
            st.plotly_chart(_style_plotly(fig_err_bar, height=380), width="stretch")

        with col_eval2:
            test_df = fc_res["test_df"]
            y_test = test_df["Revenue"].to_numpy(dtype=float)
            best_ma_label = f"Moving Average ({fc_res['best_ma_window']}-Day)"
            ma_err = y_test - fc_res["ma_window_test_preds"][fc_res["best_ma_window"]]
            lr_err = y_test - fc_res["lr_results"]["test_predictions"]

            fig_res = go.Figure()
            fig_res.add_trace(
                go.Scatter(
                    x=test_df["Order Date"],
                    y=ma_err,
                    mode="lines",
                    name=f"{best_ma_label} Error",
                    line=dict(color=ACCENT_COLOR, width=1.8),
                )
            )
            fig_res.add_trace(
                go.Scatter(
                    x=test_df["Order Date"],
                    y=lr_err,
                    mode="lines",
                    name="Linear Regression Error",
                    line=dict(color=SECONDARY_COLOR, width=1.8),
                )
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="#475569")
            fig_res.update_layout(
                title="Test Prediction Errors Over Time (Actual - Predicted)",
                xaxis_title="Test Date",
                yaxis_title="Residual Error (USD)",
                yaxis_tickprefix="$",
                yaxis_tickformat=",.0f",
            )
            st.plotly_chart(_style_plotly(fig_res, height=380), width="stretch")

        # Actual vs Predicted Comparison on Test Period
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=test_df["Order Date"],
                y=y_test,
                mode="lines",
                name="Actual Test Revenue",
                line=dict(color=PRIMARY_COLOR, width=2.2),
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=test_df["Order Date"],
                y=fc_res["ma_window_test_preds"][fc_res["best_ma_window"]],
                mode="lines",
                name=best_ma_label,
                line=dict(color=ACCENT_COLOR, width=2.0, dash="dot"),
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=test_df["Order Date"],
                y=fc_res["lr_results"]["test_predictions"],
                mode="lines",
                name="Linear Regression",
                line=dict(color=SECONDARY_COLOR, width=2.2, dash="dash"),
            )
        )
        fig_avp.update_layout(
            title="Held-Out Test Period: Actual Sales vs. Moving Average & Linear Regression",
            xaxis_title="Order Date",
            yaxis_title="Revenue (USD)",
            yaxis_tickprefix="$",
            yaxis_tickformat=",.0f",
        )
        st.plotly_chart(_style_plotly(fig_avp, height=400), width="stretch")

        with st.expander("Evaluation Metric Guide & Model Limitations"):
            st.write(f"**Train-Test Split:** {TRAIN_TEST_EXPLANATION}")
            for metric_name, explanation in METRIC_EXPLANATIONS.items():
                st.write(f"- **{metric_name}:** {explanation}")
            st.write(f"- **Reliability Assessment:** {winner['reliability_assessment']}")
            st.write(f"- **Model Limitations:** {winner['limitations']}")

        st.download_button(
            "⬇️ Download Model Comparison Table (CSV)",
            data=comp_display.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv",
        )

    # ==================================================================
    # SECTION E: BUSINESS INSIGHTS & EXPORTS
    # ==================================================================
    elif section == "Business Insights & Exports":
        st.subheader("Business Insights, Recommendations & Export Center")

        # Compute full-history EDA cleanly so insights and PDF stay aligned
        eda_full = run_eda_pipeline(
            cleaned_filepath=CLEANED_PATH,
            viz_dir=EDA_VIZ_DIR,
            report_path=None,
            historical_csv_path=HISTORICAL_CSV_PATH,
        )
        recommendations = generate_business_recommendations(eda_full, fc_res)

        col_in1, col_in2 = st.columns(2)
        with col_in1:
            st.markdown("### Historical Sales Insights")
            for idx, item in enumerate(eda_full["insights"], 1):
                st.write(f"{idx}. {item}")

        with col_in2:
            st.markdown("### Forecasting & Accuracy Insights")
            for idx, item in enumerate(fc_res["insights"], 1):
                st.write(f"{idx}. {item}")

        st.divider()
        st.markdown("### Actionable Business Recommendations")
        for idx, rec in enumerate(recommendations, 1):
            st.success(f"{idx}. {rec}")

        st.divider()
        st.markdown("### Downloadable Project Outputs")

        # Ensure PDF report exists or allow regeneration
        if not PDF_REPORT_PATH.exists():
            generate_business_pdf_report(eda_full, fc_res, pdf_path=PDF_REPORT_PATH)

        if st.button("📄 Regenerate PDF Business Report"):
            generate_business_pdf_report(eda_full, fc_res, pdf_path=PDF_REPORT_PATH)
            st.success(f"Regenerated {PDF_REPORT_PATH.as_posix()}")

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "1️⃣ Cleaned Sales Dataset (CSV)",
                data=df_cleaned.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_sales.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "4️⃣ Model Comparison (CSV)",
                data=fc_res["full_comparison_df"].to_csv(index=False).encode("utf-8"),
                file_name="model_comparison.csv",
                mime="text/csv",
                width="stretch",
            )

        with d2:
            st.download_button(
                "2️⃣ Historical Sales Analysis (CSV)",
                data=eda_full["trends"]["monthly"].to_csv(index=False).encode("utf-8"),
                file_name="historical_sales_analysis.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "5️⃣ Business Forecast Report (PDF)",
                data=PDF_REPORT_PATH.read_bytes(),
                file_name="business_sales_forecast_report.pdf",
                mime="application/pdf",
                width="stretch",
            )

        with d3:
            fc_export = fc_res["future_forecast"].copy()
            fc_export["Order Date"] = pd.to_datetime(fc_export["Order Date"]).dt.strftime("%Y-%m-%d")
            st.download_button(
                f"3️⃣ Future Sales Forecast ({horizon_days}D CSV)",
                data=fc_export.to_csv(index=False).encode("utf-8"),
                file_name="forecast_results.csv",
                mime="text/csv",
                width="stretch",
            )

        st.markdown("#### 6️⃣ Download Visualization Charts (PNG)")
        chart_files = sorted(EDA_VIZ_DIR.glob("*.png")) + sorted(FORECAST_VIZ_DIR.glob("*.png"))
        if chart_files:
            chart_map = {f"{p.parent.name}/{p.name}": p for p in chart_files}
            chosen_chart = st.selectbox("Select a chart to preview and download", options=list(chart_map.keys()))
            chosen_path = chart_map[chosen_chart]
            st.image(str(chosen_path), caption=chosen_chart, width=720)
            st.download_button(
                f"⬇️ Download {chosen_path.name}",
                data=chosen_path.read_bytes(),
                file_name=chosen_path.name,
                mime="image/png",
            )


if __name__ == "__main__":
    main()
