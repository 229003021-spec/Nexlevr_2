# Days 4 & 5 – Sales Forecasting & Model Evaluation Report

## 1. Time-Series Preparation Summary
- **Date Range:** 2024-07-01 to 2025-12-31 (549 calendar days)
- **Observed Transaction Days:** 549
- **Missing Calendar Dates Detected:** 0 (handled via `interpolate`)
- **Why Aggregate:** Transaction-level sales contain multiple irregular orders per day (or none on some days). Forecasting models require evenly spaced sequential intervals (such as one value per calendar day) so lag windows and time trends align consistently over time.

## 2. Chronological Train-Test Split (80% / 20%)
- **Training Set:** 2024-07-01 to 2025-09-12 (439 days)
- **Testing Set:** 2025-09-13 to 2025-12-31 (110 days)
- **Why Chronological:** Training data (the earliest 80% of historical days) is used to fit model parameters and learn trends/seasonality. Testing data (the most recent 20% of days) is held out to measure how accurately the trained model predicts unseen future sales. Time-series data must be split chronologically—never randomly—to prevent future data leakage.

## 3. Model Explanations
- **Moving Average:** A Moving Average predicts tomorrow's sales as the average of the last N days of sales (for example, the past 7, 14, or 30 days). It smooths out random daily spikes and dips to follow recent demand levels. A historical rolling average smooths past data by sliding across known actuals (using days t-N..t-1 to estimate day t). A multi-step future forecast cannot see future actuals, so each newly predicted day is fed back into the window to estimate subsequent future days.
- **Linear Regression:** Linear Regression fits a mathematical equation that links sales revenue to known time-based features (such as overall time index, day of week, and month). Unlike a Moving Average, it can explicitly learn upward/downward long-term trends and recurring calendar seasonality.

## 4. Moving Average Window Comparison (Test Set)
                  Model     MAE        MSE    RMSE    MAPE
Moving Average (30-Day) 1497.15 5035944.01 2244.09  97.92%
Moving Average (14-Day) 1505.25 5091805.26 2256.50  98.08%
 Moving Average (7-Day) 1595.25 5671766.71 2381.55 106.83%

## 5. Head-to-Head Model Comparison (Test Set)
                  Model     MAE        MSE    RMSE   MAPE
      Linear Regression 1360.22 4584303.87 2141.10 83.15%
Moving Average (30-Day) 1497.15 5035944.01 2244.09 97.92%

### Metric Definitions
- **MAE:** Mean Absolute Error measures the average absolute dollar difference between actual and predicted sales. Example: if actuals are [100, 120] and predictions are [110, 100], errors are |100-110|=10 and |120-100|=20, so MAE = (10 + 20) / 2 = $15.00.
- **MSE:** Mean Squared Error squares each prediction error before averaging, giving larger misses heavier weight. Example: errors of $10 and $20 give squared errors 100 and 400, so MSE = (100 + 400) / 2 = 250.00 (in squared dollars).
- **RMSE:** Root Mean Squared Error is the square root of MSE, bringing the error back into original revenue dollars while still penalizing large spikes. Example: sqrt(250) = $15.81.
- **MAPE:** Mean Absolute Percentage Error expresses error as a percentage of actual sales. Example: a $10 error on $100 actual sales is 10%. Because dividing by zero is undefined, zero or near-zero actual sales days must be excluded or flagged.

## 6. Selected Better Model & Limitations
- **Winner on Held-Out Test Data:** `Linear Regression`
- **Reliability Assessment:** Low Daily Precision (useful for aggregate horizon totals, not exact single-day bets)
- **Comparison:** Outperformed 'Moving Average (30-Day)' by $102.99 in RMSE and $136.93 in MAE on the held-out test set.
- **Model Limitations:** Assumes additive linear growth and fixed calendar seasonality; cannot anticipate sudden bulk corporate orders, promotions, or external supply shocks.
- **Non-Negative Clipping Applied:** MA future (0), LR test (0), LR future (0)

## 7. Future Forecast Horizon Summaries
| Horizon | Date Window | Total Predicted Revenue | Avg Daily Revenue | Highest Day | Lowest Day |
|---|---|---|---|---|---|
| Next 7 Days | 2026-01-01 to 2026-01-07 | $13,874.82 | $1,982.12 | 2026-01-06 ($2,389.37) | 2026-01-04 ($1,376.01) |
| Next 14 Days | 2026-01-01 to 2026-01-14 | $28,128.76 | $2,009.20 | 2026-01-13 ($2,443.53) | 2026-01-04 ($1,376.01) |
| Next 30 Days | 2026-01-01 to 2026-01-30 | $62,546.72 | $2,084.89 | 2026-01-27 ($2,551.85) | 2026-01-04 ($1,376.01) |

## 8. Actual vs. Predicted Error Analysis
- **Moving Average (30-Day):** Mean Bias = $+134.93/day (slightly underpredicted (actuals higher than forecast)), Max Single-Day Error = $13,837.57
- **Linear Regression:** Mean Bias = $+397.80/day (slightly underpredicted (actuals higher than forecast)), Max Single-Day Error = $13,882.87

## 9. Automatically Generated Forecasting Insights
1. Best-Performing Model: 'Linear Regression' achieved the lowest test error (RMSE: $2,141.10, MAE: $1,360.22, MAPE: 83.15%). Outperformed 'Moving Average (30-Day)' by $102.99 in RMSE and $136.93 in MAE on the held-out test set.
2. 7-Day & 14-Day Revenue Outlook: Using 'Linear Regression', expected revenue is $13,874.82 over the next 7 days (avg $1,982.12/day) and $28,128.76 over the next 14 days.
3. 30-Day Revenue Outlook: Projected total revenue for the next 30 days (2026-01-01 to 2026-01-30) is $62,546.72, averaging $2,084.89/day.
4. Forecast Direction vs. Recent Baseline: Compared to the last 30 historical days ($3,228.85/day), the 30-day forecast projects a 35.4% decrease in average daily revenue (note: December's seasonal peak transitions into January).
5. Expected High & Low Demand Days (Next 30 Days): Highest predicted demand falls on 2026-01-27 ($2,551.85), while the lowest predicted demand falls on 2026-01-04 ($1,376.01).
6. Forecast Reliability & Error Profile: Model reliability is rated 'Low Daily Precision (useful for aggregate horizon totals, not exact single-day bets)'. On held-out test data, average bias was $+397.80/day (slightly underpredicted (actuals higher than forecast)), with largest single-day miss of $13,882.87 driven by unscheduled bulk orders.

## 10. Forecasting Visualizations
- `outputs/visualizations/forecasting/01_historical_vs_moving_average.png`
- `outputs/visualizations/forecasting/02_historical_vs_linear_regression.png`
- `outputs/visualizations/forecasting/03_actual_vs_predicted_sales.png`
- `outputs/visualizations/forecasting/04_future_sales_forecast.png`
- `outputs/visualizations/forecasting/05_model_comparison_forecast.png`
- `outputs/visualizations/forecasting/06_forecasted_sales_by_date.png`
- `outputs/visualizations/forecasting/07_prediction_errors_analysis.png`