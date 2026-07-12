# End-to-End Sales Forecasting & Demand Intelligence System

An enterprise-grade sales forecasting, anomaly detection, and demand intelligence system built for retail and e-commerce supply chains. This repository contains the complete analytical workflow, precomputed modeling results, and an interactive Streamlit dashboard.

---

## 🎯 Business Problem & System Architecture

Every retail and e-commerce business must solve the critical question: *"How much of each product will we sell next month, and will we have enough stock to meet that demand?"* 
* **Overstocking** wastes capital and increases warehousing costs.
* **Understocking** leads to lost revenue, stockouts, and customer dissatisfaction.

This system resolves this challenge by providing:
1. **Time Series Decomposition**: Isolating long-term trends, annual seasonal patterns, and irregular residuals.
2. **Comparative Forecasting Models**: Implementing and validating **SARIMA**, **Facebook Prophet**, and **XGBoost** on a 6-month holdout set.
3. **Multi-Segment Forecasting**: Running segment-level forecasting for 8 category and regional dimensions.
4. **Dual-Method Anomaly Detection**: Flagging sales spikes and drops using **Isolation Forest** and **rolling Z-Score** thresholds.
5. **Product Demand Segmentation**: Clustering products into 4 distinct groups using **K-Means Clustering** and **PCA** to assign tailored warehousing policies.
6. **Executive Dashboard**: An interactive decision-support interface for supply chain managers and CFOs.

---

## 📈 Detailed Methodology & Processes Performed

### 1. Data Exploration, Cleaning & Feature Engineering
* **Date Manipulation**: Parsing raw strings into unified datetime objects for `Order Date` and `Ship Date`.
* **Feature Extraction**: Engineering temporal variables: `Year`, `Month`, `Week_Number`, `Day_of_Week`, `Quarter`, and `Season` (Winter, Spring, Summer, Autumn).
* **Missing Value Resolution**: Validating data integrity, checking for duplicates (0 found), and imputing missing `Postal Code` entries with zero.
* **Cross-Industry Analysis**: Merging retail transaction datasets with a global Video Game Sales dataset (`vgsales.csv`) grouped by Year to calculate annual Pearson correlations.

### 2. Time Series Analysis & Stationarity
* **Additive Decomposition**: Isolating the monthly sales trend, annual seasonal peaks (predictable Q4 surges), and residuals.
* **Augmented Dickey-Fuller (ADF) Test**: Evaluating stationarity. The original series was non-stationary ($p$-value > 0.05), so we applied first-order differencing to successfully stabilize the mean ($p$-value < 0.01).

### 3. Model Comparison & Forecast Evaluation
We trained three models on 42 months of historical data and validated them on a 6-month holdout set (July 2018 – December 2018):

| Model | MAE ($) | RMSE ($) | MAPE (%) | Month 1 Forecast ($) | Month 2 Forecast ($) | Month 3 Forecast ($) |
|---|---|---|---|---|---|---|
| **SARIMA** | 22,116.28 | 25,392.80 | 28.20% | 59,859.64 | 42,533.52 | 60,410.31 |
| **Prophet (Best)** | **14,501.23** | **19,156.48** | **17.76%** | **42,548.14** | **33,310.13** | **80,304.67** |
| **XGBoost** | 23,555.99 | 26,783.32 | 28.23% | 43,347.95 | 24,110.70 | 51,676.09 |

* **Prophet** outperformed the baselines, offering a **37% relative accuracy improvement** (MAPE of 17.76% vs. 28.2% for SARIMA).
* **Segment-Level Forecasting**: Retrained Prophet models separately for categories (Technology, Furniture, Office Supplies) and regions (East, West, Central, South).

### 4. Outlier & Anomaly Detection
* **Isolation Forest**: Flagging multi-dimensional outliers based on isolation paths with a 5% contamination factor.
* **Z-Score Detection**: Flagging weeks where sales deviate by $>2$ standard deviations from a 12-week rolling average.
* **Core Findings**: Successfully identified Black Friday/Christmas demand surges and the post-holiday sales dip in early January.

### 5. Product Segmentation (K-Means Clustering)
* Grouped products by sub-category and engineered four attributes: *Total Sales*, *Volatility* (standard deviation of monthly sales), *Average Order Value (AOV)*, and *YoY Growth Rate*.
* Identified the optimal cluster count ($K=4$) using the **Elbow Method**, scaling features via `StandardScaler`, and projecting the 4 clusters in a 2D space using **PCA**.

---

## 🛠️ Recommended Inventory Stocking Strategies

| Demand Group | Sub-Categories | Recommended Stocking Policy |
|---|---|---|
| **High Volume, High Volatility** | Binders, Storage, Paper | Maintain dynamic safety stock buffers (20-30%) to handle Q4 spikes. |
| **High Value, Premium** | Copiers, Phones, Machines | Keep safety stock low (1-2 units) and fulfill orders on demand. |
| **Moderate Volume, Growing** | Accessories, Appliances, Art | Plan standard safety stock (1.5x lead time demand) with quarterly re-orders. |
| **Low Volume, Low Growth** | Bookcases, Chairs, Tables, Fasteners | Minimize inventory to reduce holding costs; transition to dropshipping. |

---

## 🚀 Setup & Execution

### 1. Installation
Clone this repository and install the dependencies:
```bash
# Installing the required Python packages
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web Application
Run the interactive dashboard locally:
```bash
# Starting the Streamlit server
streamlit run app.py
```

---

## 📁 Repository Structure
* **`analysis.ipynb`**: Execution code for data cleaning, stationarity tests, model evaluation, and K-Means.
* **`app.py`**: Interative Streamlit application with premium UI/UX styles and Plotly visual themes.
* **`dashboard_data.json`**: Pre-calculated metrics, forecasts, and anomaly flags for instant dashboard loads.
* **`requirements.txt`**: Documented project dependencies list.
* **`charts/`**: Folder containing the 16 generated PNG chart images.
* **`train.csv`** & **`vgsales.csv`**: Project datasets.
