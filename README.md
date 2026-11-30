# RetailLens: Sales Analytics and Customer Insights

An end-to-end data analytics project on two years of online retail orders: data cleaning, exploratory analysis, SQL, statistical testing, an interactive dashboard, machine learning and Apache Spark.

**[Live dashboard](https://YOUR-USERNAME.github.io/retaillens/)** · **[Project report (PDF)](report/RetailLens_Internship_Report.pdf)** · **[Walkthrough notebook](notebooks/RetailLens_Walkthrough.ipynb)**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-E25A1C?logo=apachespark&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

Final project for the **Data Analytics Internship** at **Codec Technologies Pvt. Ltd.** (AICTE & ICAC approved, 18/07/2026 to 18/09/2026)
by **Gokul Ram Sai Tej Kona**, Department of Information Technology and Computer Applications, Andhra University College of Engineering, Visakhapatnam.

![Dashboard](outputs/figures/dashboard_top.png)

## What it does

The project takes a messy order export from an online store (34,709 rows, January 2024 to December 2025, 10 Indian cities, 7 product categories) and answers five business questions:

1. How have sales changed, and when are the peaks?
2. Which categories, products and cities drive revenue?
3. Does delivery speed affect ratings, and does the payment method affect returns?
4. Which groups of customers deserve different treatment?
5. Can returns be predicted, and can daily revenue be forecast?

## Key results

| Area | Result |
|---|---|
| Cleaning | 34,709 raw rows → 34,061 clean orders in 13 logged steps |
| Sales | ₹11.02 crore revenue; 2025 up 13.3% on 2024; October-November bring 25.7% of revenue |
| Delivery | Each extra delivery day lowers the average rating by 0.22 stars (OLS, p < 0.001) |
| Returns | Cash-on-delivery orders returned at 7.3% vs 4.9% for prepaid (chi-square, p < 0.001) |
| Customers | K-Means: the top 22% of customers ("Champions") bring 48% of revenue |
| Return model | Logistic regression, test ROC-AUC 0.761 |
| Revenue forecast | Linear regression, Jul-Dec 2025: MAE ₹43,537, R² 0.485 |
| Big data | PySpark totals match Pandas exactly |

<p align="center">
  <img src="outputs/figures/eda_monthly_revenue.png" width="49%" alt="Monthly revenue">
  <img src="outputs/figures/ml_segments_share.png" width="49%" alt="Customer segments">
</p>
<p align="center">
  <img src="outputs/figures/stats_regression_delivery_rating.png" width="49%" alt="Delivery vs rating regression">
  <img src="outputs/figures/ml_revenue_forecast.png" width="49%" alt="Revenue forecast">
</p>

## Run it

```bash
git clone https://github.com/YOUR-USERNAME/retaillens.git
cd retaillens
pip install -r requirements.txt
python run_all.py              # whole pipeline, about 45 seconds
python run_all.py --no-spark   # if Java 17+ is not installed
```

Then open `outputs/dashboard.html` in a browser, or `notebooks/RetailLens_Walkthrough.ipynb` in Jupyter.

## Pipeline

| Week | Module | What it does |
|---|---|---|
| 1 | `src/generate_data.py` | Creates the raw order export with realistic quality problems |
| 2 | `src/clean_data.py` | Duplicates, mixed dates, labels, invalid rows, price errors, missing values, derived columns, scaling |
| 3 | `src/eda.py` | 10 charts with Pandas, Matplotlib and Seaborn |
| 3 | `src/sql_analysis.py`, `sql/queries.sql` | 9 SQL queries in SQLite (CTEs, LAG, RANK) |
| 4 | `src/statistics_tests.py` | t-test, ANOVA, chi-square, correlation, Mann-Whitney, Shapiro-Wilk, OLS regression |
| 4 | `src/dashboard.py` | Interactive Plotly dashboard in a single offline HTML file |
| 5-6 | `src/ml_models.py` | K-Means segmentation; return classification with CV and GridSearchCV; daily revenue regression |
| 7 | `src/spark_analysis.py` | PySpark DataFrames, Spark SQL, window functions, Parquet; cross-checked with Pandas |
| 7 | `cloud/` | BigQuery versions of the queries and notes for Dataproc, EMR and Databricks |

## Project structure

```
retaillens/
├── run_all.py               run every stage
├── requirements.txt
├── src/                     one module per stage
├── sql/queries.sql
├── cloud/                   BigQuery queries and cloud notes
├── notebooks/               walkthrough notebook
├── data/raw, data/processed
├── outputs/                 dashboard.html, figures/, reports/
├── docs/index.html          dashboard published with GitHub Pages
└── report/                  internship report (PDF) and presentation
```

## About the data

The store is fictional. Its orders are simulated by `src/generate_data.py` with a fixed seed (42), so every run gives the same numbers. The simulation follows patterns common in Indian online retail (festive peaks, weekend uplift, slower delivery to smaller cities) and is deliberately made messy so that the cleaning stage has real problems to solve. Findings describe this dataset, not a real company.

## License

[MIT](LICENSE)
