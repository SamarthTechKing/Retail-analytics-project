"""
analysis.py
-----------
End-to-end analysis pipeline:
  1. Loads SQL views (RFM, segments, cohort retention, category margin)
     from retail.db
  2. Builds a churn-prediction logistic regression model
  3. Estimates simple 12-month Customer Lifetime Value (CLV) per segment
  4. Saves all charts to visuals/ and a summary CSV to data/

Run: python src/analysis.py
"""

import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(BASE, "data")
SQL = os.path.join(BASE, "sql", "analysis_queries.sql")
VIS = os.path.join(BASE, "visuals")
os.makedirs(VIS, exist_ok=True)

conn = sqlite3.connect(os.path.join(DATA, "retail.db"))

# Execute the SQL file to (re)create views
with open(SQL, "r") as f:
    script = f.read()
# split out the two standalone SELECT queries (Pareto + margin) so they
# don't get silently swallowed by executescript; run view-creation first
view_stmts = script.split("-- 4.")[0]
conn.executescript(view_stmts)

rfm = pd.read_sql("SELECT * FROM v_customer_segments", conn)
cohort = pd.read_sql("SELECT * FROM v_cohort_retention", conn)

# ------------------------------------------------------------------
# 1. Segment distribution chart
# ------------------------------------------------------------------
seg_counts = rfm["segment"].value_counts()
plt.figure(figsize=(8, 5))
seg_counts.sort_values().plot(kind="barh", color="#2E5A88")
plt.title("Customer Segments (RFM Analysis)")
plt.xlabel("Number of Customers")
plt.tight_layout()
plt.savefig(os.path.join(VIS, "segment_distribution.png"), dpi=150)
plt.close()

# ------------------------------------------------------------------
# 2. Revenue concentration (Pareto) check
# ------------------------------------------------------------------
pareto = pd.read_sql("""
    WITH ranked AS (
        SELECT customer_id, monetary,
               SUM(monetary) OVER (ORDER BY monetary DESC) AS running_total,
               SUM(monetary) OVER () AS grand_total,
               ROW_NUMBER() OVER (ORDER BY monetary DESC) AS rn,
               COUNT(*) OVER () AS n
        FROM v_customer_rfm
    )
    SELECT rn, running_total, grand_total, n FROM ranked ORDER BY rn
""", conn)
pareto["cum_pct_revenue"] = 100 * pareto["running_total"] / pareto["grand_total"]
pareto["cum_pct_customers"] = 100 * pareto["rn"] / pareto["n"]

pct_cust_for_80pct_rev = pareto.loc[pareto["cum_pct_revenue"] >= 80, "cum_pct_customers"].iloc[0]

plt.figure(figsize=(7, 5))
plt.plot(pareto["cum_pct_customers"], pareto["cum_pct_revenue"], color="#2E5A88")
plt.axhline(80, ls="--", color="gray", lw=1)
plt.axvline(pct_cust_for_80pct_rev, ls="--", color="gray", lw=1)
plt.title("Revenue Concentration Across Customer Base")
plt.xlabel("Cumulative % of Customers (sorted by spend)")
plt.ylabel("Cumulative % of Revenue")
plt.tight_layout()
plt.savefig(os.path.join(VIS, "revenue_concentration.png"), dpi=150)
plt.close()

# ------------------------------------------------------------------
# 3. Cohort retention heatmap
# ------------------------------------------------------------------
cohort_pivot = cohort.pivot(index="cohort_month", columns="month_index", values="active_customers")
cohort_size = cohort_pivot[0]
retention = cohort_pivot.divide(cohort_size, axis=0) * 100

plt.figure(figsize=(11, 6))
plt.imshow(retention.iloc[:, :12], aspect="auto", cmap="Blues", vmin=0, vmax=100)
plt.colorbar(label="% of cohort still active")
plt.yticks(range(len(retention)), retention.index)
plt.xticks(range(12), [f"M{i}" for i in range(12)])
plt.title("Monthly Cohort Retention (%)")
plt.tight_layout()
plt.savefig(os.path.join(VIS, "cohort_retention_heatmap.png"), dpi=150)
plt.close()

# ------------------------------------------------------------------
# 4. Churn prediction model (logistic regression)
#    Label: churned = recency_days in the top quartile (i.e. hasn't
#    purchased recently relative to the rest of the base)
# ------------------------------------------------------------------
churn_df = rfm.copy()
recency_threshold = churn_df["recency_days"].quantile(0.75)
churn_df["churned"] = (churn_df["recency_days"] >= recency_threshold).astype(int)

features = ["frequency", "monetary", "loyalty_score"]
X = churn_df[features]
y = churn_df["churned"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)

model = LogisticRegression()
model.fit(X_train, y_train)
y_prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)
report = classification_report(y_test, model.predict(X_test))

with open(os.path.join(VIS, "churn_model_report.txt"), "w") as f:
    f.write(f"Churn model — ROC-AUC: {auc:.3f}\n\n")
    f.write(report)

coef_df = pd.DataFrame({"feature": features, "coefficient": model.coef_[0]}).sort_values(
    "coefficient"
)
plt.figure(figsize=(7, 4))
plt.barh(coef_df["feature"], coef_df["coefficient"], color="#2E5A88")
plt.title(f"Churn Model — Feature Importance (ROC-AUC = {auc:.2f})")
plt.tight_layout()
plt.savefig(os.path.join(VIS, "churn_feature_importance.png"), dpi=150)
plt.close()

# ------------------------------------------------------------------
# 5. Simple 12-month CLV estimate per segment
#    CLV ≈ avg order value * purchase frequency rate * 12 months * (1 - churn risk)
# ------------------------------------------------------------------
rfm["avg_order_value"] = rfm["monetary"] / rfm["frequency"]
rfm["monthly_order_rate"] = rfm["frequency"] / 24  # ~24 month observation window
rfm["est_12m_clv"] = rfm["avg_order_value"] * rfm["monthly_order_rate"] * 12

clv_by_segment = (
    rfm.groupby("segment")["est_12m_clv"]
    .agg(["mean", "count"])
    .rename(columns={"mean": "avg_est_12m_clv", "count": "n_customers"})
    .sort_values("avg_est_12m_clv", ascending=False)
    .round(2)
)
clv_by_segment.to_csv(os.path.join(DATA, "clv_by_segment.csv"))

plt.figure(figsize=(8, 5))
clv_by_segment["avg_est_12m_clv"].sort_values().plot(kind="barh", color="#2E5A88")
plt.title("Estimated 12-Month CLV by Segment")
plt.xlabel("Avg. Estimated CLV (currency units)")
plt.tight_layout()
plt.savefig(os.path.join(VIS, "clv_by_segment.png"), dpi=150)
plt.close()

# ------------------------------------------------------------------
# Summary printout
# ------------------------------------------------------------------
print("=== Analysis Summary ===")
print(f"Customers analyzed: {len(rfm)}")
print(f"~{pct_cust_for_80pct_rev:.1f}% of customers drive 80% of revenue (Pareto pattern)")
print(f"Churn model ROC-AUC: {auc:.3f}")
print("\nCLV by segment:")
print(clv_by_segment)
print(f"\nCharts saved to: {VIS}")

conn.close()
