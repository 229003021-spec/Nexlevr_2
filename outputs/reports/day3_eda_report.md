# Day 3 – Exploratory Data Analysis (EDA) Report

**Analysis Period:** 2024-07-01 to 2025-12-31 (549 calendar days)

## 1. Key Business KPIs
| KPI | Value | Formula / Definition |
|---|---|---|
| Total Revenue | $1,163,539.17 | Sum of Revenue across all cleaned transactions: SUM(Revenue) |
| Total Quantity Sold | 9,500 units | Sum of units sold across all transactions: SUM(Quantity Sold) |
| Total Number of Orders | 3,216 | Count of distinct Order IDs: NUNIQUE(Order ID) |
| Average Order Value | $361.80 | Total Revenue divided by Total Number of Orders: Total Revenue / Total Orders |
| Average Daily Revenue | $2,119.38 | Mean of total revenue aggregated per calendar day: MEAN(Daily Revenue) |
| Highest Sales Day | 2025-12-09 ($16,856.94) | Calendar date with maximum aggregated Daily Revenue: ARGMAX(Daily Revenue) |
| Lowest Sales Day | 2025-04-06 ($59.98) | Calendar date with minimum aggregated Daily Revenue: ARGMIN(Daily Revenue) |
| Best-Selling Product (Revenue) | Business Laptop Pro ($270,547.28, 23.25%) | Product generating the highest cumulative Revenue (also tracked by Quantity Sold) |
| Best-Selling Product (Units) | Wireless Mouse (1,880 units) | Highest unit volume |
| Best-Performing Category | Electronics ($623,307.22, 53.57%) | Category generating the highest cumulative Revenue and % share |

## 2. Monthly Revenue Summary
YearMonth   Revenue  Quantity_Sold  Orders  MoM_Growth_Pct
  2024-07  40085.02            385     143             NaN
  2024-08  75561.78            606     211       88.503785
  2024-09  60811.99            442     151      -19.520173
  2024-10  46910.03            434     158      -22.860558
  2024-11  72490.05            502     198       54.529959
  2024-12  71858.04            651     204       -0.871858
  2025-01  45463.38            374     132      -36.731673
  2025-02  45959.76            415     131        1.091824
  2025-03  55390.88            499     167       20.520386
  2025-04  63661.27            484     167       14.930960
  2025-05  47159.02            381     137      -25.921962
  2025-06  57205.58            491     175       21.303581
  2025-07  65330.38            557     174       14.202810
  2025-08  79586.53            598     203       21.821624
  2025-09  72745.01            617     207       -8.596329
  2025-10  58291.42            541     173      -19.868840
  2025-11 103796.32            797     241       78.064490
  2025-12 101232.71            726     244       -2.469847

## 3. Automatically Generated Business Insights
1. Peak & Trough Months: '2025-11' generated the highest monthly revenue at $103,796.32 across 241 orders, whereas '2024-07' recorded the lowest monthly revenue at $40,085.02.
2. Overall Sales Trajectory: Historical monthly revenue shows an 'Increasing' trend (slope: $+1,860.89/month). Second-half period revenue ($649,008.24) changed by +26.14% compared to the first half ($514,530.93).
3. Top Product Driver: 'Business Laptop Pro' (Electronics) contributed the most revenue at $270,547.28 (23.25% of total revenue) across 272 units sold.
4. Best-Performing Category: 'Electronics' leads all categories with $623,307.22 (53.57% of total revenue) and 2,278 units sold.
5. Sales Fluctuations & Outliers: Daily revenue averaged $2,119.38 (SD: $1,666.29). There were 17 unusually high-revenue days above $5,451.97, peaking on 2025-12-09 ($16,856.94).
6. Recurring Day-of-Week Pattern: 'Tuesday' is the strongest sales day on average ($2,510.10/day), while 'Sunday' is the quietest ($1,531.15/day), reflecting stronger mid-week business demand.
7. Seasonal Q4 Lift: November–December months averaged $87,344.28/month, representing a +50.2% difference compared to non-Q4 months ($58,154.43/month).
8. Regional Leader: 'North' generated the highest regional revenue at $387,112.69 (33.27% of total revenue).

## 4. Visualizations Generated
- `outputs/visualizations/eda/01_daily_sales_trend.png`
- `outputs/visualizations/eda/02_monthly_revenue_trend.png`
- `outputs/visualizations/eda/03_monthly_sales_comparison.png`
- `outputs/visualizations/eda/04_top_10_best_selling_products.png`
- `outputs/visualizations/eda/05_category_wise_revenue.png`
- `outputs/visualizations/eda/06_quantity_vs_revenue_scatter.png`
- `outputs/visualizations/eda/07_sales_distribution_histogram.png`
- `outputs/visualizations/eda/08_revenue_contribution_pie.png`
- `outputs/visualizations/eda/09_regional_sales_performance.png`