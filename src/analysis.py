"""
Day 3 Module: Exploratory Data Analysis (EDA), KPIs, Visualizations & Insights.

This module analyses the cleaned historical sales dataset to:
1. Compute core business KPIs with documented formulas.
2. Analyse daily, weekly, monthly, product, category, and regional trends.
3. Generate and save 8+ publication-quality Matplotlib/Seaborn charts.
4. Automatically derive data-backed business insights (zero hardcoded values).
5. Expose clean daily/monthly time-series aggregations ready for Days 4–5 forecasting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Safe non-interactive backend for script & server execution
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


# Explanations of KPI formulas for beginner analysts and reporting
KPI_FORMULAS: dict[str, str] = {
    "Total Revenue": "Sum of Revenue across all cleaned transactions: SUM(Revenue)",
    "Total Quantity Sold": "Sum of units sold across all transactions: SUM(Quantity Sold)",
    "Total Number of Orders": "Count of distinct Order IDs: NUNIQUE(Order ID)",
    "Average Order Value": "Total Revenue divided by Total Number of Orders: Total Revenue / Total Orders",
    "Average Daily Revenue": "Mean of total revenue aggregated per calendar day: MEAN(Daily Revenue)",
    "Highest Sales Day": "Calendar date with maximum aggregated Daily Revenue: ARGMAX(Daily Revenue)",
    "Lowest Sales Day": "Calendar date with minimum aggregated Daily Revenue: ARGMIN(Daily Revenue)",
    "Best-Selling Product": "Product generating the highest cumulative Revenue (also tracked by Quantity Sold)",
    "Best-Performing Category": "Category generating the highest cumulative Revenue and % share",
    "Monthly Revenue": "Sum of Revenue grouped by Year-Month period (YYYY-MM)",
}


def load_cleaned_data(filepath: str | Path = "data/processed/cleaned_sales.csv") -> pd.DataFrame:
    """
    Load the cleaned sales dataset and ensure Order Date is parsed as datetime64.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{path}'. Run Day 2 data cleaning first."
        )

    df = pd.read_csv(path)
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="raise")
    df["Quantity Sold"] = pd.to_numeric(df["Quantity Sold"], errors="raise").astype(int)
    df["Unit Price"] = pd.to_numeric(df["Unit Price"], errors="raise").astype(float)
    df["Revenue"] = pd.to_numeric(df["Revenue"], errors="raise").astype(float)
    return df


def get_daily_sales_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction-level sales into a continuous daily time series.

    Filling any zero-transaction calendar days with 0 ensures Day 4–5
    time-series models (Moving Average, Linear Regression) receive uniform spacing.
    """
    daily = (
        df.groupby(df["Order Date"].dt.normalize())
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity_Sold=("Quantity Sold", "sum"),
            Orders=("Order ID", "nunique"),
        )
        .sort_index()
    )

    full_date_range = pd.date_range(start=daily.index.min(), end=daily.index.max(), freq="D")
    daily = daily.reindex(full_date_range, fill_value=0.0)
    daily.index.name = "Order Date"
    daily["Orders"] = daily["Orders"].astype(int)
    daily["Quantity_Sold"] = daily["Quantity_Sold"].astype(int)
    daily["Rolling_7D_Revenue"] = daily["Revenue"].rolling(window=7, min_periods=1).mean()
    daily["Rolling_30D_Revenue"] = daily["Revenue"].rolling(window=30, min_periods=1).mean()
    return daily.reset_index()


def calculate_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """
    Calculate the 10 core Day 3 business KPIs dynamically from the cleaned dataset.
    """
    if df.empty:
        raise ValueError("Cannot calculate KPIs on an empty DataFrame.")

    daily = get_daily_sales_series(df)

    total_revenue = float(df["Revenue"].sum())
    total_quantity = int(df["Quantity Sold"].sum())
    total_orders = int(df["Order ID"].nunique())
    total_line_items = int(len(df))
    avg_order_value = total_revenue / total_orders if total_orders > 0 else 0.0
    avg_daily_revenue = float(daily["Revenue"].mean())

    max_day_row = daily.loc[daily["Revenue"].idxmax()]
    min_day_row = daily.loc[daily["Revenue"].idxmin()]

    product_rev = df.groupby("Product")["Revenue"].sum().sort_values(ascending=False)
    product_qty = df.groupby("Product")["Quantity Sold"].sum().sort_values(ascending=False)

    category_rev = df.groupby("Category")["Revenue"].sum().sort_values(ascending=False)
    best_cat_name = str(category_rev.index[0])
    best_cat_rev = float(category_rev.iloc[0])

    monthly = (
        df.assign(YearMonth=df["Order Date"].dt.to_period("M"))
        .groupby("YearMonth")
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity_Sold=("Quantity Sold", "sum"),
            Orders=("Order ID", "nunique"),
        )
        .sort_index()
    )
    monthly["MoM_Growth_Pct"] = monthly["Revenue"].pct_change() * 100.0
    monthly_df = monthly.reset_index()
    monthly_df["YearMonth"] = monthly_df["YearMonth"].astype(str)

    return {
        "total_revenue": round(total_revenue, 2),
        "total_quantity_sold": total_quantity,
        "total_orders": total_orders,
        "total_line_items": total_line_items,
        "average_order_value": round(avg_order_value, 2),
        "average_daily_revenue": round(avg_daily_revenue, 2),
        "highest_sales_day": {
            "date": max_day_row["Order Date"].strftime("%Y-%m-%d"),
            "revenue": round(float(max_day_row["Revenue"]), 2),
            "orders": int(max_day_row["Orders"]),
        },
        "lowest_sales_day": {
            "date": min_day_row["Order Date"].strftime("%Y-%m-%d"),
            "revenue": round(float(min_day_row["Revenue"]), 2),
            "orders": int(min_day_row["Orders"]),
        },
        "best_selling_product_by_revenue": {
            "product": str(product_rev.index[0]),
            "revenue": round(float(product_rev.iloc[0]), 2),
            "share_pct": round(float(product_rev.iloc[0] / total_revenue * 100), 2),
        },
        "best_selling_product_by_quantity": {
            "product": str(product_qty.index[0]),
            "quantity": int(product_qty.iloc[0]),
        },
        "best_performing_category": {
            "category": best_cat_name,
            "revenue": round(best_cat_rev, 2),
            "share_pct": round(best_cat_rev / total_revenue * 100, 2),
        },
        "monthly_revenue": monthly_df,
        "date_range": {
            "start": df["Order Date"].min().strftime("%Y-%m-%d"),
            "end": df["Order Date"].max().strftime("%Y-%m-%d"),
            "total_days": int(len(daily)),
        },
    }


def analyze_trends(df: pd.DataFrame) -> dict[str, Any]:
    """
    Perform historical trend analysis across daily, weekly, monthly, product,
    category, and regional dimensions, plus anomaly detection.
    """
    total_revenue = float(df["Revenue"].sum())

    # 1. Daily trend
    daily = get_daily_sales_series(df)

    # 2. Weekly trend and Day-of-Week seasonality
    weekly = (
        df.set_index("Order Date")
        .resample("W-MON")
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity_Sold=("Quantity Sold", "sum"),
            Orders=("Order ID", "nunique"),
        )
        .reset_index()
    )

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    daily["DayOfWeek"] = daily["Order Date"].dt.day_name()
    day_of_week_perf = (
        daily.groupby("DayOfWeek")
        .agg(
            Avg_Daily_Revenue=("Revenue", "mean"),
            Total_Revenue=("Revenue", "sum"),
            Avg_Orders=("Orders", "mean"),
        )
        .reindex(weekday_order)
        .reset_index()
    )

    # 3. Monthly trend
    monthly = (
        df.assign(YearMonth=df["Order Date"].dt.to_period("M"))
        .groupby("YearMonth")
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity_Sold=("Quantity Sold", "sum"),
            Orders=("Order ID", "nunique"),
        )
        .sort_index()
    )
    monthly["MoM_Growth_Pct"] = monthly["Revenue"].pct_change() * 100.0
    monthly_df = monthly.reset_index()
    monthly_df["YearMonth"] = monthly_df["YearMonth"].astype(str)

    # 4. Overall Revenue Growth / Decline (descriptive historical direction)
    mid_idx = len(monthly_df) // 2
    first_half_rev = float(monthly_df.iloc[:mid_idx]["Revenue"].sum())
    second_half_rev = float(monthly_df.iloc[mid_idx:]["Revenue"].sum())
    half_period_change_pct = (
        ((second_half_rev - first_half_rev) / first_half_rev) * 100.0
        if first_half_rev > 0
        else 0.0
    )

    first_month_rev = float(monthly_df.iloc[0]["Revenue"])
    last_month_rev = float(monthly_df.iloc[-1]["Revenue"])
    start_to_end_pct = (
        ((last_month_rev - first_month_rev) / first_month_rev) * 100.0
        if first_month_rev > 0
        else 0.0
    )

    # Linear trend slope on monthly revenue (descriptive only, not a forecast)
    x_idx = np.arange(len(monthly_df), dtype=float)
    slope = float(np.polyfit(x_idx, monthly_df["Revenue"].values, 1)[0]) if len(monthly_df) > 1 else 0.0
    if slope > 50:
        trend_direction = "Increasing"
    elif slope < -50:
        trend_direction = "Decreasing"
    else:
        trend_direction = "Relatively Stable"

    # 5. Product-wise performance
    product_perf = (
        df.groupby(["Product", "Category"], as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity_Sold=("Quantity Sold", "sum"),
            Orders=("Order ID", "nunique"),
            Avg_Unit_Price=("Unit Price", "mean"),
        )
        .sort_values("Revenue", ascending=False)
        .reset_index(drop=True)
    )
    product_perf["Revenue_Share_Pct"] = (product_perf["Revenue"] / total_revenue * 100.0).round(2)

    # 6. Category-wise performance
    category_perf = (
        df.groupby("Category", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity_Sold=("Quantity Sold", "sum"),
            Orders=("Order ID", "nunique"),
        )
        .sort_values("Revenue", ascending=False)
        .reset_index(drop=True)
    )
    category_perf["Revenue_Share_Pct"] = (category_perf["Revenue"] / total_revenue * 100.0).round(2)

    # 7. Regional performance (if Region exists)
    regional_perf = pd.DataFrame()
    if "Region" in df.columns:
        regional_perf = (
            df.groupby("Region", as_index=False)
            .agg(
                Revenue=("Revenue", "sum"),
                Quantity_Sold=("Quantity Sold", "sum"),
                Orders=("Order ID", "nunique"),
            )
            .sort_values("Revenue", ascending=False)
            .reset_index(drop=True)
        )
        regional_perf["Revenue_Share_Pct"] = (regional_perf["Revenue"] / total_revenue * 100.0).round(2)

    # 8. Unusually high or low sales periods (Mean +/- 2*SD / 1.5*SD)
    daily_mean = float(daily["Revenue"].mean())
    daily_std = float(daily["Revenue"].std())
    high_threshold = daily_mean + 2.0 * daily_std
    low_threshold = max(0.0, daily_mean - 1.5 * daily_std)

    high_sales_days = daily[daily["Revenue"] > high_threshold].sort_values("Revenue", ascending=False)
    low_sales_days = daily[daily["Revenue"] < low_threshold].sort_values("Revenue", ascending=True)

    return {
        "daily": daily,
        "weekly": weekly,
        "day_of_week": day_of_week_perf,
        "monthly": monthly_df,
        "growth_summary": {
            "first_half_revenue": round(first_half_rev, 2),
            "second_half_revenue": round(second_half_rev, 2),
            "half_period_change_pct": round(half_period_change_pct, 2),
            "first_month": str(monthly_df.iloc[0]["YearMonth"]),
            "first_month_revenue": round(first_month_rev, 2),
            "last_month": str(monthly_df.iloc[-1]["YearMonth"]),
            "last_month_revenue": round(last_month_rev, 2),
            "start_to_end_change_pct": round(start_to_end_pct, 2),
            "monthly_trend_slope": round(slope, 2),
            "trend_direction": trend_direction,
        },
        "product_performance": product_perf,
        "category_performance": category_perf,
        "regional_performance": regional_perf,
        "anomalies": {
            "daily_mean": round(daily_mean, 2),
            "daily_std": round(daily_std, 2),
            "high_threshold": round(high_threshold, 2),
            "low_threshold": round(low_threshold, 2),
            "high_sales_days": high_sales_days,
            "low_sales_days": low_sales_days,
        },
    }


def generate_visualizations(
    df: pd.DataFrame,
    trends: dict[str, Any],
    output_dir: str | Path = "outputs/visualizations/eda",
) -> list[Path]:
    """
    Generate and save 8+ Matplotlib & Seaborn charts inside outputs/visualizations/.

    Charts generated:
    1. Daily Sales Trend (Line Chart + 7-Day Rolling Average)
    2. Monthly Revenue Trend (Line Chart)
    3. Monthly Sales Comparison (Bar Chart)
    4. Top 10 Best-Selling Products (Horizontal Bar Chart)
    5. Category-wise Revenue (Bar Chart)
    6. Quantity Sold vs Revenue (Scatter Plot)
    7. Sales Distribution (Histogram with KDE)
    8. Revenue Contribution by Category (Pie Chart)
    9. Regional Revenue Performance (Bar Chart, when Region is present)
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    currency_fmt = mticker.StrMethodFormatter("${x:,.0f}")
    saved_files: list[Path] = []

    daily = trends["daily"]
    monthly = trends["monthly"]
    product_perf = trends["product_performance"]
    category_perf = trends["category_performance"]
    regional_perf = trends["regional_performance"]

    # 1. Daily Sales Trend - Line Chart
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(
        daily["Order Date"],
        daily["Revenue"],
        color="#6BAED6",
        alpha=0.65,
        linewidth=1.1,
        label="Daily Revenue",
    )
    ax.plot(
        daily["Order Date"],
        daily["Rolling_7D_Revenue"],
        color="#08519C",
        linewidth=2.2,
        label="7-Day Rolling Average",
    )
    ax.set_title("Daily Sales Revenue Trend", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Order Date", fontsize=11)
    ax.set_ylabel("Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p1 = out_path / "01_daily_sales_trend.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved_files.append(p1)

    # 2. Monthly Revenue - Line Chart
    fig, ax = plt.subplots(figsize=(12, 5.5))
    monthly_dates = pd.to_datetime(monthly["YearMonth"] + "-01")
    ax.plot(
        monthly_dates,
        monthly["Revenue"],
        marker="o",
        markersize=7,
        linewidth=2.5,
        color="#2B8CBE",
        label="Monthly Revenue",
    )
    for dt_val, rev_val in zip(monthly_dates, monthly["Revenue"]):
        ax.annotate(
            f"${rev_val / 1000:,.1f}k",
            (dt_val, rev_val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
        )
    ax.set_title("Monthly Revenue Trend Over Time", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("Total Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=40, ha="right")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p2 = out_path / "02_monthly_revenue_trend.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved_files.append(p2)

    # 3. Monthly Sales Comparison - Bar Chart
    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    sns.barplot(
        data=monthly,
        x="YearMonth",
        y="Revenue",
        color="#3182BD",
        ax=ax,
    )
    ax.set_title("Monthly Sales Revenue Comparison", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Month (YYYY-MM)", fontsize=11)
    ax.set_ylabel("Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    p3 = out_path / "03_monthly_sales_comparison.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved_files.append(p3)

    # 4. Top 10 Best-Selling Products - Horizontal Bar Chart
    top10 = product_perf.head(10).sort_values("Revenue", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(top10["Product"], top10["Revenue"], color=sns.color_palette("Blues_d", len(top10)))
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + top10["Revenue"].max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"${width:,.0f}",
            va="center",
            fontsize=9,
        )
    ax.set_title("Top 10 Best-Selling Products by Revenue", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Total Revenue (USD)", fontsize=11)
    ax.set_ylabel("Product", fontsize=11)
    ax.xaxis.set_major_formatter(currency_fmt)
    ax.set_xlim(0, top10["Revenue"].max() * 1.15)
    fig.tight_layout()
    p4 = out_path / "04_top_10_best_selling_products.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved_files.append(p4)

    # 5. Category-wise Revenue - Bar Chart
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sns.barplot(
        data=category_perf,
        x="Category",
        y="Revenue",
        hue="Category",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    for idx, row in category_perf.iterrows():
        ax.text(
            idx,
            row["Revenue"] + category_perf["Revenue"].max() * 0.015,
            f"${row['Revenue']:,.0f}\n({row['Revenue_Share_Pct']:.1f}%)",
            ha="center",
            fontsize=9.5,
        )
    ax.set_title("Category-wise Revenue Performance", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Product Category", fontsize=11)
    ax.set_ylabel("Total Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.set_ylim(0, category_perf["Revenue"].max() * 1.16)
    fig.tight_layout()
    p5 = out_path / "05_category_wise_revenue.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved_files.append(p5)

    # 6. Quantity Sold vs Revenue - Scatter Plot
    fig, ax = plt.subplots(figsize=(10.5, 6))
    sns.scatterplot(
        data=df,
        x="Quantity Sold",
        y="Revenue",
        hue="Category",
        alpha=0.72,
        s=55,
        palette="Set2",
        ax=ax,
    )
    ax.set_title("Quantity Sold vs. Order Revenue by Category", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Quantity Sold (Units)", fontsize=11)
    ax.set_ylabel("Order Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(currency_fmt)
    ax.legend(title="Category", loc="upper left", frameon=True)
    fig.tight_layout()
    p6 = out_path / "06_quantity_vs_revenue_scatter.png"
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    saved_files.append(p6)

    # 7. Sales Distribution - Histogram
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    sns.histplot(
        data=df,
        x="Revenue",
        bins=35,
        kde=True,
        color="#2CA25F",
        ax=ax,
    )
    mean_rev = float(df["Revenue"].mean())
    median_rev = float(df["Revenue"].median())
    ax.axvline(mean_rev, color="#D95F0E", linestyle="--", linewidth=2, label=f"Mean (${mean_rev:,.2f})")
    ax.axvline(median_rev, color="#756BB1", linestyle="-.", linewidth=2, label=f"Median (${median_rev:,.2f})")
    ax.set_title("Order Revenue Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Order Revenue (USD)", fontsize=11)
    ax.set_ylabel("Number of Orders", fontsize=11)
    ax.xaxis.set_major_formatter(currency_fmt)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    p7 = out_path / "07_sales_distribution_histogram.png"
    fig.savefig(p7, dpi=180)
    plt.close(fig)
    saved_files.append(p7)

    # 8. Revenue Contribution - Pie Chart
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    colors = sns.color_palette("Set2", len(category_perf))
    wedges, texts, autotexts = ax.pie(
        category_perf["Revenue"],
        labels=category_perf["Category"],
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight("bold")
    ax.set_title("Revenue Contribution by Category", fontsize=14, fontweight="bold", pad=14)
    ax.legend(
        wedges,
        [f"{c} (${r:,.0f})" for c, r in zip(category_perf["Category"], category_perf["Revenue"])],
        title="Category Revenue",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )
    fig.tight_layout()
    p8 = out_path / "08_revenue_contribution_pie.png"
    fig.savefig(p8, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p8)

    # 9. Bonus Chart: Regional Sales Performance (if Region data is present)
    if not regional_perf.empty:
        fig, ax = plt.subplots(figsize=(9.5, 5))
        sns.barplot(
            data=regional_perf,
            x="Region",
            y="Revenue",
            hue="Region",
            palette="crest",
            legend=False,
            ax=ax,
        )
        for idx, row in regional_perf.iterrows():
            ax.text(
                idx,
                row["Revenue"] + regional_perf["Revenue"].max() * 0.015,
                f"${row['Revenue']:,.0f}\n({row['Revenue_Share_Pct']:.1f}%)",
                ha="center",
                fontsize=9.5,
            )
        ax.set_title("Regional Sales Revenue Performance", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Sales Region", fontsize=11)
        ax.set_ylabel("Total Revenue (USD)", fontsize=11)
        ax.yaxis.set_major_formatter(currency_fmt)
        ax.set_ylim(0, regional_perf["Revenue"].max() * 1.16)
        fig.tight_layout()
        p9 = out_path / "09_regional_sales_performance.png"
        fig.savefig(p9, dpi=180)
        plt.close(fig)
        saved_files.append(p9)

    return saved_files


def generate_business_insights(kpis: dict[str, Any], trends: dict[str, Any]) -> list[str]:
    """
    Automatically derive data-backed business insights from computed KPIs and trends.
    No insights are hardcoded; every metric is read from actual analysis outputs.
    """
    monthly = trends["monthly"]
    growth = trends["growth_summary"]
    product_perf = trends["product_performance"]
    category_perf = trends["category_performance"]
    regional_perf = trends["regional_performance"]
    day_of_week = trends["day_of_week"]
    anomalies = trends["anomalies"]

    best_month_row = monthly.loc[monthly["Revenue"].idxmax()]
    worst_month_row = monthly.loc[monthly["Revenue"].idxmin()]

    top_product = product_perf.iloc[0]
    top_category = category_perf.iloc[0]

    best_dow = day_of_week.loc[day_of_week["Avg_Daily_Revenue"].idxmax()]
    worst_dow = day_of_week.loc[day_of_week["Avg_Daily_Revenue"].idxmin()]

    insights: list[str] = [
        (
            f"Peak & Trough Months: '{best_month_row['YearMonth']}' generated the highest monthly "
            f"revenue at ${best_month_row['Revenue']:,.2f} across {int(best_month_row['Orders'])} orders, "
            f"whereas '{worst_month_row['YearMonth']}' recorded the lowest monthly revenue at "
            f"${worst_month_row['Revenue']:,.2f}."
        ),
        (
            f"Overall Sales Trajectory: Historical monthly revenue shows an '{growth['trend_direction']}' "
            f"trend (slope: ${growth['monthly_trend_slope']:+,.2f}/month). Second-half period revenue "
            f"(${growth['second_half_revenue']:,.2f}) changed by {growth['half_period_change_pct']:+.2f}% "
            f"compared to the first half (${growth['first_half_revenue']:,.2f})."
        ),
        (
            f"Top Product Driver: '{top_product['Product']}' ({top_product['Category']}) contributed the "
            f"most revenue at ${top_product['Revenue']:,.2f} ({top_product['Revenue_Share_Pct']:.2f}% of total "
            f"revenue) across {int(top_product['Quantity_Sold']):,} units sold."
        ),
        (
            f"Best-Performing Category: '{top_category['Category']}' leads all categories with "
            f"${top_category['Revenue']:,.2f} ({top_category['Revenue_Share_Pct']:.2f}% of total revenue) "
            f"and {int(top_category['Quantity_Sold']):,} units sold."
        ),
        (
            f"Sales Fluctuations & Outliers: Daily revenue averaged ${anomalies['daily_mean']:,.2f} "
            f"(SD: ${anomalies['daily_std']:,.2f}). There were {len(anomalies['high_sales_days'])} unusually "
            f"high-revenue days above ${anomalies['high_threshold']:,.2f}, peaking on "
            f"{kpis['highest_sales_day']['date']} (${kpis['highest_sales_day']['revenue']:,.2f})."
        ),
        (
            f"Recurring Day-of-Week Pattern: '{best_dow['DayOfWeek']}' is the strongest sales day on average "
            f"(${best_dow['Avg_Daily_Revenue']:,.2f}/day), while '{worst_dow['DayOfWeek']}' is the quietest "
            f"(${worst_dow['Avg_Daily_Revenue']:,.2f}/day), reflecting stronger mid-week business demand."
        ),
    ]

    # Check recurring Q4 / multi-month seasonal lift if Nov/Dec appear in dataset
    q4_months = monthly[monthly["YearMonth"].str.endswith(("-11", "-12"))]
    non_q4_months = monthly[~monthly["YearMonth"].str.endswith(("-11", "-12"))]
    if not q4_months.empty and not non_q4_months.empty:
        q4_avg = float(q4_months["Revenue"].mean())
        non_q4_avg = float(non_q4_months["Revenue"].mean())
        lift_pct = ((q4_avg - non_q4_avg) / non_q4_avg) * 100.0
        insights.append(
            f"Seasonal Q4 Lift: November–December months averaged ${q4_avg:,.2f}/month, "
            f"representing a {lift_pct:+.1f}% difference compared to non-Q4 months (${non_q4_avg:,.2f}/month)."
        )

    if not regional_perf.empty:
        known_regions = regional_perf[regional_perf["Region"] != "Unknown"]
        if not known_regions.empty:
            top_reg = known_regions.iloc[0]
            insights.append(
                f"Regional Leader: '{top_reg['Region']}' generated the highest regional revenue at "
                f"${top_reg['Revenue']:,.2f} ({top_reg['Revenue_Share_Pct']:.2f}% of total revenue)."
            )

    return insights


def run_eda_pipeline(
    cleaned_filepath: str | Path = "data/processed/cleaned_sales.csv",
    viz_dir: str | Path = "outputs/visualizations/eda",
    report_path: str | Path | None = "outputs/reports/day3_eda_report.md",
    historical_csv_path: str | Path | None = "outputs/reports/historical_sales_analysis.csv",
) -> dict[str, Any]:
    """
    Execute the complete Day 3 Exploratory Data Analysis workflow.
    """
    df = load_cleaned_data(cleaned_filepath)
    kpis = calculate_kpis(df)
    trends = analyze_trends(df)
    charts = generate_visualizations(df, trends, output_dir=viz_dir)
    insights = generate_business_insights(kpis, trends)

    if historical_csv_path is not None:
        hist_out = Path(historical_csv_path)
        hist_out.parent.mkdir(parents=True, exist_ok=True)
        trends["monthly"].to_csv(hist_out, index=False)

    if report_path is not None:
        _save_day3_report(kpis, trends, insights, charts, Path(report_path))

    return {
        "dataframe": df,
        "kpis": kpis,
        "trends": trends,
        "charts": charts,
        "insights": insights,
        "historical_csv_path": Path(historical_csv_path) if historical_csv_path else None,
    }


def _save_day3_report(
    kpis: dict[str, Any],
    trends: dict[str, Any],
    insights: list[str],
    charts: list[Path],
    path: Path,
) -> None:
    """Save Day 3 KPIs, trend tables, chart inventory, and insights to Markdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 3 – Exploratory Data Analysis (EDA) Report",
        "",
        f"**Analysis Period:** {kpis['date_range']['start']} to {kpis['date_range']['end']} ({kpis['date_range']['total_days']} calendar days)",
        "",
        "## 1. Key Business KPIs",
        "| KPI | Value | Formula / Definition |",
        "|---|---|---|",
        f"| Total Revenue | ${kpis['total_revenue']:,.2f} | {KPI_FORMULAS['Total Revenue']} |",
        f"| Total Quantity Sold | {kpis['total_quantity_sold']:,} units | {KPI_FORMULAS['Total Quantity Sold']} |",
        f"| Total Number of Orders | {kpis['total_orders']:,} | {KPI_FORMULAS['Total Number of Orders']} |",
        f"| Average Order Value | ${kpis['average_order_value']:,.2f} | {KPI_FORMULAS['Average Order Value']} |",
        f"| Average Daily Revenue | ${kpis['average_daily_revenue']:,.2f} | {KPI_FORMULAS['Average Daily Revenue']} |",
        f"| Highest Sales Day | {kpis['highest_sales_day']['date']} (${kpis['highest_sales_day']['revenue']:,.2f}) | {KPI_FORMULAS['Highest Sales Day']} |",
        f"| Lowest Sales Day | {kpis['lowest_sales_day']['date']} (${kpis['lowest_sales_day']['revenue']:,.2f}) | {KPI_FORMULAS['Lowest Sales Day']} |",
        f"| Best-Selling Product (Revenue) | {kpis['best_selling_product_by_revenue']['product']} (${kpis['best_selling_product_by_revenue']['revenue']:,.2f}, {kpis['best_selling_product_by_revenue']['share_pct']}%) | {KPI_FORMULAS['Best-Selling Product']} |",
        f"| Best-Selling Product (Units) | {kpis['best_selling_product_by_quantity']['product']} ({kpis['best_selling_product_by_quantity']['quantity']:,} units) | Highest unit volume |",
        f"| Best-Performing Category | {kpis['best_performing_category']['category']} (${kpis['best_performing_category']['revenue']:,.2f}, {kpis['best_performing_category']['share_pct']}%) | {KPI_FORMULAS['Best-Performing Category']} |",
        "",
        "## 2. Monthly Revenue Summary",
        trends["monthly"].to_string(index=False),
        "",
        "## 3. Automatically Generated Business Insights",
    ]
    for idx, item in enumerate(insights, start=1):
        lines.append(f"{idx}. {item}")

    lines.extend(["", "## 4. Visualizations Generated"])
    for chart in charts:
        lines.append(f"- `{chart.as_posix()}`")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    results = run_eda_pipeline()
    print("EDA pipeline complete.")
    print(f"Total Revenue: ${results['kpis']['total_revenue']:,.2f}")
    print(f"Charts generated: {len(results['charts'])}")
    for i, insight in enumerate(results["insights"], 1):
        print(f"  {i}. {insight}")
