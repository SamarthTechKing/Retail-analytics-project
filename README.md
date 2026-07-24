# Retail Customer Analytics: Segmentation, Churn & CLV

End-to-end business analytics project on retail customer transaction data — combining **SQL** (window functions, CTEs, views) with **Python** (statistical modeling, visualization) to answer four questions a retail/e-commerce business would actually ask:

1. Which customers matter most, and why? (RFM segmentation)
2. How much revenue concentration risk do we carry? (Pareto analysis)
3. Are we retaining customers over time? (Cohort retention)
4. Who is likely to churn, and what's each segment worth? (Churn model + CLV)

## Why this project

Built to practice the kind of quantitative, business-facing analysis used in retail/consulting analytics roles and academic research on customer behavior — RFM segmentation, cohort-based retention analysis, and lifetime value estimation are standard tools in both industry BI teams and marketing-analytics research.

**A note on the data:** this project uses a synthetically generated dataset (`src/generate_data.py`), not real company data. The generator builds in realistic patterns on purpose — Pareto-distributed customer spend, seasonal order volume, and loyalty-driven churn — so the analysis surfaces genuine, non-trivial signal rather than being fit to arbitrary numbers. This is disclosed here explicitly so the methodology can be evaluated on its own merits.

## Repository structure

```
retail-analytics-project/
├── src/
│   ├── generate_data.py     # synthetic data generator (customers, products, orders, order_items)
│   └── analysis.py          # full analysis pipeline: RFM, cohorts, churn model, CLV
├── sql/
│   └── analysis_queries.sql # SQL views: RFM, segments, cohort retention, category margin
├── data/                     # generated CSVs + SQLite database (created on run)
├── visuals/                  # output charts + churn model report (created on run)
└── README.md
```

## Methodology

### 1. RFM Segmentation (SQL)
Customers are scored on **Recency, Frequency, Monetary** value using SQLite window functions (`NTILE`), then bucketed into six actionable segments: *Champions, Loyal Customers, New/Promising, At Risk (High Value), Needs Attention, Churned/Lost*. See `sql/analysis_queries.sql`.

### 2. Revenue Concentration (Pareto Check)
A cumulative-revenue-share query (`SUM() OVER (ORDER BY ... )`) quantifies what % of the customer base drives 80% of revenue — a standard test of customer-base health and concentration risk.

### 3. Cohort Retention
Customers are grouped by acquisition month; a month-index CTE tracks what % of each cohort remains active in each subsequent month, visualized as a retention heatmap.

### 4. Churn Prediction + CLV
A logistic regression model (scikit-learn) predicts churn risk from frequency, monetary value, and a loyalty proxy, evaluated via ROC-AUC on a held-out test set. A simple 12-month CLV estimate (avg. order value × order rate × 12) is then computed per RFM segment to translate segments into a $-value business priority order.

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib
python src/generate_data.py   # builds data/*.csv and data/retail.db
python src/analysis.py        # runs SQL views + churn model + CLV, writes visuals/
```

## Sample results (from the synthetic dataset shipped in this repo)

- ~56% of customers account for 80% of total revenue — a concentration pattern worth monitoring if it held in a real business
- Churn model ROC-AUC: **0.64** on held-out data (reported as-is; a modest-but-real lift over chance, consistent with using only 3 behavioral features — see `visuals/churn_model_report.txt`)
- "Champions" segment shows ~4x the estimated 12-month CLV of the "Churned/Lost" segment, quantifying the value of retention efforts

## Tech stack

Python (pandas, NumPy, scikit-learn, matplotlib), SQL (SQLite — window functions, CTEs, views)

## Possible extensions

- Swap the logistic regression for a gradient-boosted model and compare AUC
- Add a Power BI/Tableau dashboard on top of `retail.db` for stakeholder-facing reporting
- Extend CLV estimate to a proper probabilistic model (e.g. BG/NBD)
