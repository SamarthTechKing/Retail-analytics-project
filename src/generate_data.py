"""
generate_data.py
----------------
Generates a synthetic but statistically realistic retail transactions dataset
(customers, products, orders, order_items) modeled loosely on real-world
e-commerce/retail patterns (Pareto-distributed spend, seasonal demand,
churn-prone segments). Data is entirely synthetic — no real company or
customer data is used anywhere in this project.

Run: python src/generate_data.py
Outputs: data/customers.csv, data/products.csv, data/orders.csv,
         data/order_items.csv, data/retail.db (SQLite)
"""

import numpy as np
import pandas as pd
import sqlite3
from datetime import datetime, timedelta
import os

np.random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

N_CUSTOMERS = 2000
N_PRODUCTS = 150
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2025, 12, 31)

REGIONS = ["North", "South", "East", "West", "Central"]
CATEGORIES = ["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports", "Books"]
CHANNELS = ["Web", "Mobile App", "Marketplace"]

# ---------------------------------------------------------------
# Customers: acquisition date + a latent "loyalty" score that drives
# future purchase frequency and churn probability
# ---------------------------------------------------------------
customer_ids = np.arange(1, N_CUSTOMERS + 1)
signup_days_offset = np.random.randint(0, (END_DATE - START_DATE).days - 30, N_CUSTOMERS)
signup_dates = [START_DATE + timedelta(days=int(d)) for d in signup_days_offset]
loyalty_score = np.clip(np.random.beta(2, 5, N_CUSTOMERS), 0, 1)  # most customers low-moderate loyalty
region = np.random.choice(REGIONS, N_CUSTOMERS)
acquisition_channel = np.random.choice(CHANNELS, N_CUSTOMERS, p=[0.5, 0.35, 0.15])

customers = pd.DataFrame({
    "customer_id": customer_ids,
    "signup_date": signup_dates,
    "region": region,
    "acquisition_channel": acquisition_channel,
    "loyalty_score": loyalty_score.round(3),
})

# ---------------------------------------------------------------
# Products
# ---------------------------------------------------------------
product_ids = np.arange(1, N_PRODUCTS + 1)
category = np.random.choice(CATEGORIES, N_PRODUCTS)
base_price = np.round(np.random.gamma(shape=2.0, scale=25, size=N_PRODUCTS) + 5, 2)
unit_cost = np.round(base_price * np.random.uniform(0.45, 0.7, N_PRODUCTS), 2)

products = pd.DataFrame({
    "product_id": product_ids,
    "category": category,
    "unit_price": base_price,
    "unit_cost": unit_cost,
})

# ---------------------------------------------------------------
# Orders + order items: Pareto-style — a minority of customers drive
# a majority of orders; purchase frequency scales with loyalty_score
# and decays after long gaps (churn simulation)
# ---------------------------------------------------------------
orders = []
order_items = []
order_id_counter = 1

for _, cust in customers.iterrows():
    # expected number of orders over lifetime, driven by loyalty
    lam = 1 + cust["loyalty_score"] * 18
    n_orders = np.random.poisson(lam)
    if n_orders == 0:
        continue

    cust_signup = cust["signup_date"]
    max_days_active = (END_DATE - cust_signup).days
    if max_days_active <= 0:
        continue

    # simulate a churn point: with prob influenced by (1 - loyalty), the
    # customer stops purchasing partway through the window
    churns = np.random.rand() > (0.35 + cust["loyalty_score"] * 0.5)
    active_window = max_days_active
    if churns:
        active_window = int(max_days_active * np.random.uniform(0.15, 0.7))
        active_window = max(active_window, 1)

    order_day_offsets = np.sort(np.random.randint(0, active_window + 1, n_orders))

    for offset in order_day_offsets:
        order_date = cust_signup + timedelta(days=int(offset))
        if order_date > END_DATE:
            continue
        channel = np.random.choice(CHANNELS, p=[0.5, 0.35, 0.15])
        n_items = np.random.randint(1, 5)
        chosen_products = np.random.choice(product_ids, n_items, replace=False)

        order_total = 0.0
        for pid in chosen_products:
            prod = products.loc[products.product_id == pid].iloc[0]
            qty = np.random.randint(1, 4)
            # occasional discount
            discount = np.random.choice([0, 0.05, 0.10, 0.15], p=[0.6, 0.2, 0.15, 0.05])
            line_price = round(prod.unit_price * qty * (1 - discount), 2)
            order_total += line_price
            order_items.append({
                "order_id": order_id_counter,
                "product_id": int(pid),
                "quantity": int(qty),
                "discount_pct": discount,
                "line_revenue": line_price,
            })

        orders.append({
            "order_id": order_id_counter,
            "customer_id": int(cust.customer_id),
            "order_date": order_date.strftime("%Y-%m-%d"),
            "channel": channel,
            "order_total": round(order_total, 2),
        })
        order_id_counter += 1

orders_df = pd.DataFrame(orders)
order_items_df = pd.DataFrame(order_items)

customers.to_csv(os.path.join(OUT_DIR, "customers.csv"), index=False)
products.to_csv(os.path.join(OUT_DIR, "products.csv"), index=False)
orders_df.to_csv(os.path.join(OUT_DIR, "orders.csv"), index=False)
order_items_df.to_csv(os.path.join(OUT_DIR, "order_items.csv"), index=False)

# ---------------------------------------------------------------
# Load into SQLite so SQL analysis (views, window functions, CTEs) can run
# ---------------------------------------------------------------
db_path = os.path.join(OUT_DIR, "retail.db")
conn = sqlite3.connect(db_path)
customers.to_sql("customers", conn, if_exists="replace", index=False)
products.to_sql("products", conn, if_exists="replace", index=False)
orders_df.to_sql("orders", conn, if_exists="replace", index=False)
order_items_df.to_sql("order_items", conn, if_exists="replace", index=False)
conn.close()

print(f"Customers: {len(customers)}, Products: {len(products)}, "
      f"Orders: {len(orders_df)}, Order items: {len(order_items_df)}")
print(f"Data written to {OUT_DIR}")
