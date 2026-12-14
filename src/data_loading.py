"""
Day 1 Module: Data Loading, Sample Dataset Generation, and Initial Inspection.

This module establishes the foundation of the Sales Forecasting project by:
1. Generating a realistic 18-month daily business sales dataset (if not present).
2. Loading raw CSV data safely with clear error handling.
3. Inspecting dataset structure, missing values, duplicates, and data quality issues.
4. Producing a structured Day 1 Data Quality Report.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# Business context and column documentation for Day 1 deliverables
BUSINESS_SCENARIO = (
    "NexLevr Office & Tech Supply is a multi-regional retail and B2B distributor "
    "selling Electronics, Accessories, Office Supplies, and Ergonomic Furniture "
    "across four sales regions (North, South, East, and West). Management needs a "
    "reliable historical analysis and clean time-series dataset covering 18 months "
    "of daily transactions (July 2024 – December 2025) to monitor revenue performance, "
    "understand seasonal demand spikes, and prepare for future sales forecasting."
)

COLUMN_DESCRIPTIONS: dict[str, str] = {
    "Order ID": "Unique transaction identifier used to track orders and detect duplicate entries.",
    "Order Date": "Date the order was placed; essential time index for trend, seasonality, and forecasting.",
    "Product": "Specific item sold; helps evaluate product-level demand and top performers.",
    "Category": "High-level product grouping (Electronics, Accessories, Office Supplies, Furniture) for portfolio analysis.",
    "Quantity Sold": "Number of units purchased in the order; measures physical product demand.",
    "Unit Price": "Price per single unit in USD; combined with quantity to validate transaction value.",
    "Revenue": "Total monetary value of the order (Quantity Sold x Unit Price); primary KPI for business performance.",
    "Region": "Geographic sales territory (North, South, East, West); reveals regional performance differences.",
}

# Product catalog with realistic unit prices and relative demand weights
PRODUCT_CATALOG: list[dict[str, Any]] = [
    {"product": "Wireless Mouse", "category": "Accessories", "price": 29.99, "weight": 0.16},
    {"product": "Mechanical Keyboard", "category": "Accessories", "price": 89.99, "weight": 0.11},
    {"product": "USB-C Docking Station", "category": "Accessories", "price": 119.99, "weight": 0.08},
    {"product": "27-Inch 4K Monitor", "category": "Electronics", "price": 349.99, "weight": 0.07},
    {"product": "Noise-Canceling Headphones", "category": "Electronics", "price": 199.99, "weight": 0.09},
    {"product": "Business Laptop Pro", "category": "Electronics", "price": 999.99, "weight": 0.05},
    {"product": "Webcam HD 1080p", "category": "Electronics", "price": 69.99, "weight": 0.08},
    {"product": "Ergonomic Office Chair", "category": "Furniture", "price": 279.99, "weight": 0.05},
    {"product": "Standing Desk Converter", "category": "Furniture", "price": 189.99, "weight": 0.05},
    {"product": "A4 Printer Paper Box", "category": "Office Supplies", "price": 42.50, "weight": 0.11},
    {"product": "Laser Toner Cartridge", "category": "Office Supplies", "price": 74.99, "weight": 0.08},
    {"product": "Executive Notebook Set", "category": "Office Supplies", "price": 24.99, "weight": 0.07},
]

REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.30, 0.24, 0.27, 0.19]


def generate_sample_sales_data(
    output_path: str | Path = "data/raw/sales.csv",
    start_date: str = "2024-07-01",
    end_date: str = "2025-12-31",
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    """
    Generate a realistic raw historical sales CSV file with controlled data-quality defects.

    Why defects are included:
    Real-world business exports frequently contain duplicate rows, missing fields,
    inconsistent date strings, messy category casing, invalid quantities, and stale
    revenue calculations. Injecting reproducible imperfections allows Day 2's cleaning
    pipeline to demonstrate realistic data validation without modifying raw data.

    Parameters
    ----------
    output_path : str | Path
        Destination path for the raw CSV file.
    start_date : str
        Start date (inclusive) in YYYY-MM-DD format.
    end_date : str
        End date (inclusive) in YYYY-MM-DD format.
    seed : int
        Random seed for reproducibility.
    overwrite : bool
        If False and the file already exists, preserves the existing raw file.

    Returns
    -------
    Path
        Path to the raw CSV file.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not overwrite:
        return target

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    total_days = len(dates)

    products = [item["product"] for item in PRODUCT_CATALOG]
    product_weights = np.array([item["weight"] for item in PRODUCT_CATALOG])
    product_weights = product_weights / product_weights.sum()
    catalog_lookup = {item["product"]: item for item in PRODUCT_CATALOG}

    rows: list[dict[str, Any]] = []
    order_counter = 1001

    for day_idx, current_date in enumerate(dates):
        # Gradual business growth over the 18-month horizon (+28% from start to end)
        growth_factor = 1.0 + 0.28 * (day_idx / max(total_days - 1, 1))

        # Seasonal demand multipliers
        month = current_date.month
        if month in (11, 12):
            seasonal_factor = 1.45  # Q4 holiday and year-end procurement surge
        elif month in (8, 9):
            seasonal_factor = 1.20  # Back-to-school / Q3 budget refresh
        elif month in (1, 2):
            seasonal_factor = 0.82  # Post-holiday slowdown
        else:
            seasonal_factor = 1.00

        # Weekday vs weekend pattern (B2B orders peak mid-week)
        weekday_factor = 0.78 if current_date.dayofweek >= 5 else 1.08

        expected_orders = 4.6 * growth_factor * seasonal_factor * weekday_factor
        num_orders = max(1, int(rng.poisson(lam=expected_orders)))

        for _ in range(num_orders):
            prod_name = str(rng.choice(products, p=product_weights))
            prod_info = catalog_lookup[prod_name]
            category = prod_info["category"]
            base_price = prod_info["price"]

            # Realistic small promotional variance (+/- 5%) or standard catalog price
            promo_choice = rng.random()
            if promo_choice < 0.15:
                unit_price = round(base_price * 0.95, 2)
            else:
                unit_price = base_price

            # Quantity depends on price tier; occasional bulk corporate orders
            if base_price >= 300:
                qty = int(rng.choice([1, 1, 1, 2, 2, 3]))
            elif base_price >= 100:
                qty = int(rng.choice([1, 1, 2, 2, 3, 4]))
            else:
                qty = int(rng.choice([1, 2, 2, 3, 4, 5, 6]))

            # Occasional legitimate B2B bulk corporate order (~0.7% of orders)
            if rng.random() < 0.007:
                qty = int(rng.integers(18, 36))

            region = str(rng.choice(REGIONS, p=REGION_WEIGHTS))
            revenue = round(qty * unit_price, 2)

            rows.append(
                {
                    "Order ID": f"ORD-{order_counter}",
                    "Order Date": current_date.strftime("%Y-%m-%d"),
                    "Product": prod_name,
                    "Category": category,
                    "Quantity Sold": qty,
                    "Unit Price": unit_price,
                    "Revenue": revenue,
                    "Region": region,
                }
            )
            order_counter += 1

    df_raw = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Inject realistic raw-data defects (fixed seed, reproducible)
    # ------------------------------------------------------------------
    n_rows = len(df_raw)
    df_raw["Quantity Sold"] = df_raw["Quantity Sold"].astype(object)
    df_raw["Unit Price"] = df_raw["Unit Price"].astype(object)
    df_raw["Revenue"] = df_raw["Revenue"].astype(object)

    # 1. Mixed date formats (~6% of rows)
    mixed_date_indices = rng.choice(n_rows, size=int(n_rows * 0.06), replace=False)
    for i, idx in enumerate(mixed_date_indices):
        parsed = pd.Timestamp(df_raw.at[idx, "Order Date"])
        if i % 3 == 0:
            df_raw.at[idx, "Order Date"] = parsed.strftime("%m/%d/%Y")
        elif i % 3 == 1:
            df_raw.at[idx, "Order Date"] = parsed.strftime("%d-%b-%Y")
        else:
            df_raw.at[idx, "Order Date"] = parsed.strftime("%Y/%m/%d")

    # 2. Invalid/unparseable date entries (4 rows)
    invalid_date_indices = rng.choice(n_rows, size=4, replace=False)
    invalid_date_values = ["INVALID_DATE", "2025-13-45", "TBD", ""]
    for idx, bad_val in zip(invalid_date_indices, invalid_date_values):
        df_raw.at[idx, "Order Date"] = bad_val

    # 3. Text standardization issues in Product, Category, Region (~5% of rows)
    messy_text_indices = rng.choice(n_rows, size=int(n_rows * 0.05), replace=False)
    category_aliases = {
        "Electronics": ["electronics", "ELEC", " Electronics "],
        "Accessories": ["accessories", "Accessory ", "ACCESSORIES"],
        "Office Supplies": ["office supplies", "Office Supply", " OFFICE SUPPLIES "],
        "Furniture": ["furniture", "FURN", " Furniture "],
    }
    for i, idx in enumerate(messy_text_indices):
        prod = str(df_raw.at[idx, "Product"])
        cat = str(df_raw.at[idx, "Category"])
        reg = str(df_raw.at[idx, "Region"])
        if i % 3 == 0:
            df_raw.at[idx, "Product"] = f"  {prod.lower()} "
        elif i % 3 == 1:
            df_raw.at[idx, "Product"] = prod.upper()
        df_raw.at[idx, "Category"] = str(rng.choice(category_aliases[cat]))
        df_raw.at[idx, "Region"] = f" {reg.lower()} " if i % 2 == 0 else reg.upper()

    # 4. Missing values across multiple columns (preserving row identity where possible)
    available = set(range(n_rows)) - set(invalid_date_indices)
    available_list = sorted(available)

    missing_region_idx = rng.choice(available_list, size=24, replace=False)
    df_raw.loc[missing_region_idx, "Region"] = np.nan

    missing_cat_idx = rng.choice(available_list, size=18, replace=False)
    df_raw.loc[missing_cat_idx, "Category"] = np.nan

    missing_price_idx = rng.choice(available_list, size=16, replace=False)
    df_raw.loc[missing_price_idx, "Unit Price"] = np.nan

    missing_qty_idx = rng.choice(available_list, size=14, replace=False)
    df_raw.loc[missing_qty_idx, "Quantity Sold"] = np.nan

    missing_rev_idx = rng.choice(available_list, size=20, replace=False)
    df_raw.loc[missing_rev_idx, "Revenue"] = np.nan

    missing_order_id_idx = rng.choice(available_list, size=5, replace=False)
    df_raw.loc[missing_order_id_idx, "Order ID"] = np.nan

    # 5. String-formatted currency numbers in Unit Price (10 rows)
    currency_idx = rng.choice(available_list, size=10, replace=False)
    for idx in currency_idx:
        val = df_raw.at[idx, "Unit Price"]
        if pd.notna(val):
            df_raw.at[idx, "Unit Price"] = f"${float(val):,.2f}"

    # 6. Negative / zero quantities and invalid prices (small set of corrupt records)
    bad_qty_idx = rng.choice(available_list, size=7, replace=False)
    for i, idx in enumerate(bad_qty_idx):
        df_raw.at[idx, "Quantity Sold"] = -int(rng.integers(1, 5)) if i < 5 else 0

    bad_price_idx = rng.choice(
        [x for x in available_list if x not in set(bad_qty_idx)], size=4, replace=False
    )
    for i, idx in enumerate(bad_price_idx):
        df_raw.at[idx, "Unit Price"] = -25.00 if i < 2 else 0.00

    # 7. Incorrect / stale Revenue values (15 rows where Revenue != Qty * Unit Price)
    protected = set(missing_rev_idx) | set(missing_qty_idx) | set(missing_price_idx)
    stale_candidates = [x for x in available_list if x not in protected]
    stale_rev_idx = rng.choice(stale_candidates, size=15, replace=False)
    for idx in stale_rev_idx:
        current_rev = pd.to_numeric(df_raw.at[idx, "Revenue"], errors="coerce")
        if pd.notna(current_rev):
            df_raw.at[idx, "Revenue"] = round(float(current_rev) * 0.72 + 13.5, 2)

    # 8. Exact duplicate rows (26 rows appended and shuffled)
    dup_indices = rng.choice(n_rows, size=26, replace=False)
    df_dups = df_raw.iloc[dup_indices].copy()
    df_raw = pd.concat([df_raw, df_dups], ignore_index=True)

    # Shuffle slightly around the duplicates while keeping overall chronological feel
    df_raw = df_raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    df_raw.to_csv(target, index=False)
    return target


def load_raw_data(filepath: str | Path = "data/raw/sales.csv") -> pd.DataFrame:
    """
    Load the raw historical sales CSV file with graceful error handling.

    Parameters
    ----------
    filepath : str | Path
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame exactly as stored in the CSV.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If the file is empty or missing required columns.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{path}'. "
            "Run generate_sample_sales_data() or place your CSV at that path."
        )

    try:
        df = pd.read_csv(path, keep_default_na=True)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The file '{path}' is empty and contains no data.") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to read CSV file '{path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Loaded dataset from '{path}' has 0 rows.")

    expected_columns = {
        "Order ID",
        "Order Date",
        "Product",
        "Category",
        "Quantity Sold",
        "Unit Price",
        "Revenue",
        "Region",
    }
    missing_cols = expected_columns - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Raw dataset is missing expected columns: {sorted(missing_cols)}"
        )

    return df


def inspect_dataset(
    df: pd.DataFrame,
    report_path: str | Path | None = "outputs/reports/day1_data_quality_report.md",
) -> dict[str, Any]:
    """
    Perform a comprehensive Day 1 inspection of the raw sales dataset.

    Captures head(), tail(), info(), describe(), shape, isnull().sum(),
    exact duplicate count, and initial data-quality findings. Optionally
    saves a Markdown report to disk.

    Parameters
    ----------
    df : pd.DataFrame
        Raw sales DataFrame.
    report_path : str | Path | None
        Optional path to save the Day 1 Data Quality Report.

    Returns
    -------
    dict[str, Any]
        Structured inspection dictionary for CLI, notebook, or dashboard use.
    """
    info_buffer = io.StringIO()
    df.info(buf=info_buffer)
    info_text = info_buffer.getvalue()

    missing_series = df.isnull().sum()
    duplicate_count = int(df.duplicated().sum())

    # Preliminary quality checks (read-only; does not alter df)
    parsed_dates = pd.to_datetime(df["Order Date"], format="mixed", errors="coerce")
    invalid_dates_count = int(parsed_dates.isna().sum())

    numeric_qty = pd.to_numeric(df["Quantity Sold"], errors="coerce")
    non_positive_qty_count = int((numeric_qty <= 0).sum())

    cleaned_price_str = (
        df["Unit Price"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    numeric_price = pd.to_numeric(cleaned_price_str, errors="coerce")
    non_positive_price_count = int((numeric_price <= 0).sum())

    inspection = {
        "business_scenario": BUSINESS_SCENARIO,
        "shape": df.shape,
        "columns": list(df.columns),
        "column_descriptions": COLUMN_DESCRIPTIONS,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "head": df.head(5),
        "tail": df.tail(5),
        "info_text": info_text,
        "describe_all": df.describe(include="all"),
        "missing_values": missing_series.to_dict(),
        "total_missing_cells": int(missing_series.sum()),
        "exact_duplicate_rows": duplicate_count,
        "invalid_date_entries": invalid_dates_count,
        "non_positive_quantities": non_positive_qty_count,
        "non_positive_prices": non_positive_price_count,
    }

    if report_path is not None:
        _save_day1_report(inspection, Path(report_path))

    return inspection


def _save_day1_report(inspection: dict[str, Any], path: Path) -> None:
    """Write the Day 1 inspection and data quality findings to a Markdown file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = inspection["shape"]

    lines = [
        "# Day 1 – Dataset Overview & Initial Data Quality Report",
        "",
        "## 1. Business Scenario",
        inspection["business_scenario"],
        "",
        "## 2. Dataset Shape & Structure",
        f"- **Rows:** {rows:,}",
        f"- **Columns:** {cols}",
        "",
        "## 3. Column Descriptions & Business Significance",
        "| Column | Data Type (Raw) | Business Significance |",
        "|---|---|---|",
    ]
    for col in inspection["columns"]:
        dtype = inspection["dtypes"].get(col, "object")
        desc = inspection["column_descriptions"].get(col, "")
        lines.append(f"| `{col}` | `{dtype}` | {desc} |")

    lines.extend(
        [
            "",
            "## 4. Missing Values (`isnull().sum()`)",
            "| Column | Missing Count |",
            "|---|---|",
        ]
    )
    for col, count in inspection["missing_values"].items():
        lines.append(f"| `{col}` | {count} |")

    lines.extend(
        [
            "",
            "## 5. Initial Data Quality Issues Detected",
            f"- **Total missing cells:** {inspection['total_missing_cells']}",
            f"- **Exact duplicate rows:** {inspection['exact_duplicate_rows']}",
            f"- **Unparseable / invalid `Order Date` entries:** {inspection['invalid_date_entries']}",
            f"- **Zero or negative `Quantity Sold` entries:** {inspection['non_positive_quantities']}",
            f"- **Zero or negative `Unit Price` entries:** {inspection['non_positive_prices']}",
            "- **Formatting issues:** Mixed date formats, currency strings in `Unit Price`, and inconsistent text casing/whitespace in `Product`, `Category`, and `Region`.",
            "",
            "## 6. First 5 Rows (`head()`)",
            "```text",
            inspection["head"].to_string(index=False),
            "```",
            "",
            "## 7. Last 5 Rows (`tail()`)",
            "```text",
            inspection["tail"].to_string(index=False),
            "```",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raw_path = generate_sample_sales_data()
    raw_df = load_raw_data(raw_path)
    report = inspect_dataset(raw_df)
    print(f"Raw dataset ready at: {raw_path}")
    print(f"Shape: {report['shape']}")
    print(f"Exact duplicates: {report['exact_duplicate_rows']}")
    print("Missing values:\n", pd.Series(report["missing_values"]))
