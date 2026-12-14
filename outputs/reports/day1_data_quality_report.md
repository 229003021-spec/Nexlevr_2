# Day 1 – Dataset Overview & Initial Data Quality Report

## 1. Business Scenario
NexLevr Office & Tech Supply is a multi-regional retail and B2B distributor selling Electronics, Accessories, Office Supplies, and Ergonomic Furniture across four sales regions (North, South, East, and West). Management needs a reliable historical analysis and clean time-series dataset covering 18 months of daily transactions (July 2024 – December 2025) to monitor revenue performance, understand seasonal demand spikes, and prepare for future sales forecasting.

## 2. Dataset Shape & Structure
- **Rows:** 3,257
- **Columns:** 8

## 3. Column Descriptions & Business Significance
| Column | Data Type (Raw) | Business Significance |
|---|---|---|
| `Order ID` | `str` | Unique transaction identifier used to track orders and detect duplicate entries. |
| `Order Date` | `str` | Date the order was placed; essential time index for trend, seasonality, and forecasting. |
| `Product` | `str` | Specific item sold; helps evaluate product-level demand and top performers. |
| `Category` | `str` | High-level product grouping (Electronics, Accessories, Office Supplies, Furniture) for portfolio analysis. |
| `Quantity Sold` | `float64` | Number of units purchased in the order; measures physical product demand. |
| `Unit Price` | `str` | Price per single unit in USD; combined with quantity to validate transaction value. |
| `Revenue` | `float64` | Total monetary value of the order (Quantity Sold x Unit Price); primary KPI for business performance. |
| `Region` | `str` | Geographic sales territory (North, South, East, West); reveals regional performance differences. |

## 4. Missing Values (`isnull().sum()`)
| Column | Missing Count |
|---|---|
| `Order ID` | 5 |
| `Order Date` | 1 |
| `Product` | 0 |
| `Category` | 19 |
| `Quantity Sold` | 14 |
| `Unit Price` | 16 |
| `Revenue` | 20 |
| `Region` | 24 |

## 5. Initial Data Quality Issues Detected
- **Total missing cells:** 99
- **Exact duplicate rows:** 26
- **Unparseable / invalid `Order Date` entries:** 5
- **Zero or negative `Quantity Sold` entries:** 7
- **Zero or negative `Unit Price` entries:** 4
- **Formatting issues:** Mixed date formats, currency strings in `Unit Price`, and inconsistent text casing/whitespace in `Product`, `Category`, and `Region`.

## 6. First 5 Rows (`head()`)
```text
Order ID Order Date                    Product        Category  Quantity Sold Unit Price  Revenue Region
ORD-3830 2025-11-13             Wireless Mouse     Accessories            6.0      28.49   170.94   East
ORD-1135 2024-07-30            Webcam HD 1080p     Electronics            1.0      69.99    69.99   West
ORD-3300 2025-08-22       A4 Printer Paper Box Office Supplies            2.0      40.38    80.76  North
ORD-2611 2025-04-19         27-Inch 4K Monitor     Electronics            1.0     349.99   349.99   West
ORD-1991 2024-12-19 Noise-Canceling Headphones     Electronics            4.0     199.99   799.96   East
```

## 7. Last 5 Rows (`tail()`)
```text
Order ID Order Date                    Product    Category  Quantity Sold Unit Price  Revenue Region
ORD-2096 2025-01-08        Mechanical Keyboard Accessories            2.0      89.99   179.98   East
ORD-2131 2025-01-14             Wireless Mouse Accessories            3.0      29.99    89.97   West
ORD-2295 2025-02-20         27-Inch 4K Monitor Electronics            3.0     349.99  1049.97  North
ORD-1861 2024-11-30      USB-C Docking Station Accessories            2.0     119.99   239.98  South
ORD-4175 2025-12-25 Noise-Canceling Headphones Electronics            1.0     189.99   189.99   East
```