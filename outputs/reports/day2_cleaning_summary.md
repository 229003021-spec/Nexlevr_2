# Day 2 – Data Cleaning & Preprocessing Summary

## 1. Record Count Summary
- **Original number of records:** 3,257
- **Exact duplicate records removed:** 26
- **Invalid records removed (bad dates / non-positive qty or price):** 15
  - Unparseable `Order Date` rows removed: 4
  - `Quantity Sold <= 0` rows removed: 7
  - `Unit Price <= 0` rows removed: 4
- **Final number of cleaned records:** 3,216
- **Remaining missing values in cleaned dataset:** 0

## 2. Missing Values Handled (Without Blind Deletion)
| Column | Missing Count Handled |
|---|---|
| `Order ID` | 5 |
| `Product` | 0 |
| `Category` | 18 |
| `Region` | 24 |
| `Unit Price` | 16 |
| `Quantity Sold` | 14 |
| `Revenue` | 20 |

## 3. Data Standardization & Revenue Validation
- **Non-ISO `Order Date` strings standardized:** 192
- **Text standardization corrections:** Product (108), Category (160), Region (161)
- **Incorrect / stale `Revenue` values recalculated:** 15

## 4. Outlier Investigation (IQR Method)
- **Quantity Sold IQR upper bound:** 7.00 units (`23` records above bound, max = 35 units)
- **Revenue IQR upper bound:** $819.97 (`274` records above bound, max = $9,799.72)
- **Conclusion:** High-value outliers align with valid catalog unit prices and represent legitimate bulk corporate orders; therefore, they are retained in `cleaned_sales.csv`.

## 5. Documented Cleaning Decisions
| Step | Action Taken | Business Justification |
|---|---|---|
| Exact Duplicate Removal | Removed 26 exact duplicate rows. | Identical duplicate records double-count revenue and quantity, distorting KPIs and forecasts. |
| Text Standardization | Standardized formatting/aliases for Product (108 values), Category (160 values), and Region (161 values). | Prevents split aggregations caused by casing, extra whitespace, or abbreviations (e.g. 'ELEC' vs 'Electronics'). |
| Date Parsing & Validation | Standardized 192 non-ISO date strings into datetime64; removed 4 records with unparseable dates. | Time-series trend analysis and future forecasting require a valid chronological Order Date. |
| Numeric Type Conversion | Stripped currency/comma formatting from 10 Unit Price entries and cast numeric columns. | Quantity Sold, Unit Price, and Revenue must be numeric for mathematical aggregation and validation. |
| Missing Value Imputation | Imputed/recovered missing values without dropping rows: Order ID (5), Category (18 via Product lookup), Region (24 -> 'Unknown'), Unit Price (16 via Revenue/Qty or Product median), Quantity Sold (14 via Revenue/Price or Product median), Revenue (20 recalculated). | Preserves valid historical sales volume while avoiding fabricated regional or product attributes. |
| Invalid Quantity & Price Filtering | Removed 11 invalid records (7 with Quantity Sold <= 0, 4 with Unit Price <= 0). | Zero or negative quantities/prices represent corrupt entries or unlinked returns that distort positive sales demand. |
| Revenue Recalculation | Recalculated Revenue = Quantity Sold * Unit Price across all rows; corrected 15 mismatched values and 20 missing values. | Guarantees mathematical consistency between unit economics and reported revenue. |
| Outlier Investigation (IQR) | Detected 23 Quantity outliers (above 7.0 units) and 274 Revenue outliers (above $819.97). Retained after verification. | High-value orders match valid catalog unit prices and represent legitimate B2B bulk purchases rather than data errors. |