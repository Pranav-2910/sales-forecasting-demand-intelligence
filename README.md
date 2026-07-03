# End-to-End Sales Forecasting & Demand Intelligence System

An intelligent demand forecasting, anomaly detection, and product segmentation system designed for retail and e-commerce supply chains. This repository contains the complete capstone project codebase, models, and interactive dashboard.

---

## 📋 Overview of Processes Performed

### Task 1 — Data Loading, Cleaning & Deep Exploration
* **Date Parsing**: Formatted and parsed transaction `Order Date` and `Ship Date` columns.
* **Feature Extraction**: Generated temporal features: `Year`, `Month`, `Week_Number`, `Day_of_Week`, `Quarter`, and `Season` (Winter, Spring, Summer, Autumn).
* **Missing Value Resolution**: Checked for duplicates (0 found) and handled missing `Postal Code` fields by substituting zero.
* **Multi-Source Data Merging**: Cleaned the supplementary Video Game Sales dataset (`vgsales.csv`) and grouped it by Year to calculate global and regional gaming demand, merging it with retail sales to analyze cross-industry annual correlations.
* **Key EDA Findings**:
  1. **Highest Revenue Category**: *Technology* generated the highest total revenue ($836k), followed by *Furniture* ($742k) and *Office Supplies* ($719k).
  2. **Most Consistent Growth**: The *West Region* showed the most consistent sales growth and highest total volume ($725k), with stable positive growth year-over-year.
  3. **Shipping Duration**: Measured an overall average order-to-ship time of **3.96 days**, with no statistically significant regional variance (ranging from 3.90 to 4.06 days).
  4. **Seasonal Spikes**: Identified consistent annual sales surges in **November and December**, driven by Q4 holiday shopping.

### Task 2 — Time Series Analysis & Decomposition
* **Trend Visualization**: Plotted the continuous 4-year monthly sales curve.
* **Additive Decomposition**: Broke the sales signal into **Trend** (showing continuous upward growth), **Seasonal** (showing clear annual patterns peaking in Q4), and **Residual** (noise) components.
* **Stationarity Testing**: Executed the Augmented Dickey-Fuller (ADF) test, showing the original series was non-stationary ($p$-value > 0.05). Applied first-order differencing to successfully stabilize the mean and achieve stationarity ($p$-value < 0.01).

### Task 3 — Sales Forecasting (Model Comparison)
Evaluated three models on a 6-month validation test set (July 2018 – December 2018):
1. **SARIMA**: Performed a parameter grid search to find the optimal seasonal model (`SARIMAX(1,1,1)x(1,1,0)[12]`).
2. **Facebook Prophet**: Fitted the additive forecasting model on monthly totals, and fitted a daily Prophet model to isolate weekly and yearly seasonality patterns.
3. **XGBoost Regressor**: Formulated the time series as a supervised ML problem by engineering feature lags (Lag 1, Lag 2, Lag 3), a 3-month rolling average, and dummy season columns. Generated a 3-month future forecast recursively.
* **Production Recommendation**: **Facebook Prophet** was recommended for production use as it yielded the lowest validation errors:
  * **Prophet MAE**: $14,501.23 | **RMSE**: $19,156.48 | **MAPE**: **17.76%**
  * *SARIMA MAPE*: 28.20% | *XGBoost MAPE*: 28.23%

### Task 4 — Product Category & Region Level Forecasting
* Retrained the best performing model (Prophet) separately on five distinct segments: *Furniture*, *Technology*, *Office Supplies*, *West Region*, and *East Region*.
* Plotted the forecasts together to identify segment growth, showing **Technology** category as the strongest upcoming growth driver in Q1 2019.

### Task 5 — Anomaly Detection in Sales Data
* **Isolation Forest**: Flagged weekly sales outliers (5% contamination threshold) and plotted them as scatter points.
* **Z-Score Detection**: Flagged weekly sales deviating by $>2$ standard deviations from a 12-week rolling mean.
* **Comparison & Explanations**: The two methods agreed on major seasonal anomalies: holiday shopping spikes (late November and mid-December) and the post-holiday sales dip (early January).

### Task 6 — Product Demand Segmentation using K-Means
* Grouped transactions by product sub-category and engineered four demand metrics: *Total Sales*, *Volatility* (standard deviation of monthly sales), *Average Order Value*, and *YoY Growth*.
* Applied the **Elbow Method** to identify the optimal number of clusters ($K=4$).
* Standardized features, ran **K-Means**, and projected assignments in 2D using **Principal Component Analysis (PCA)**. Classified categories into four profiles (e.g. *High Volume High Volatility* vs. *High Value Premium*) to assign tailored warehouse stocking strategies.

### Task 7 — Interactive Streamlit Dashboard (`app.py`)
Developed a multi-page dashboard featuring:
* **Page 1: Sales Overview**: Interactive metrics and Plotly charts filtered dynamically by region/category.
* **Page 2: Forecast Explorer**: Displays predicted sales and confidence bounds for selected segments and horizons.
* **Page 3: Anomaly Report**: Interactive scatter plots showing weekly anomaly flags and data tables.
* **Page 4: Product Demand Segments**: Displays K-Means cluster assignments and warehouse stocking recommendations.

---

## 🚀 How to Run the Dashboard Locally

1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit web application:
   ```bash
   streamlit run app.py
   ```


