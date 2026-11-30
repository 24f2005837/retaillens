"""Week 3 - Exploratory data analysis with Pandas, Matplotlib and Seaborn.

Outputs: outputs/figures/eda_*.png, outputs/reports/eda_summary.json
"""
import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd
import seaborn as sns

import plot_style as ps
from config import CLEAN_ORDERS, FIG_DIR, REPORT_DIR

ps.apply()
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)


def main():
    df = pd.read_csv(CLEAN_ORDERS, parse_dates=["order_date"])
    summary = {}

    # 1. Monthly revenue trend
    m = df.groupby("month")["revenue"].sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(m.index, m.values, color=ps.SERIES[0], lw=2, marker="o", ms=4)
    ax.yaxis.set_major_formatter(mt.FuncFormatter(ps.rupees_lakh))
    ax.set_xticks(range(0, len(m), 2)); ax.set_xticklabels(m.index[::2], rotation=45, ha="right")
    for lbl in [m[m.index.str.startswith(y)].idxmax() for y in ("2024", "2025")]:
        i = list(m.index).index(lbl)
        ax.annotate(f"Peak {lbl}: {ps.rupees_lakh(m[lbl])}", (i, m[lbl]), textcoords="offset points",
                    xytext=(-10, 6), ha="right", fontsize=8, color=ps.TEXT)
    ax.set_ylim(0, m.max() * 1.15)
    ax.set_title("Monthly revenue, Jan 2024 - Dec 2025"); ax.set_ylabel("Revenue")
    save(fig, "eda_monthly_revenue")
    summary["peak_months"] = {k: round(v, 2) for k, v in m.nlargest(3).items()}
    summary["lowest_month"] = {m.idxmin(): round(m.min(), 2)}

    # 2. Revenue by category
    c = df.groupby("category")["revenue"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(c.index, c.values, color=ps.SERIES[0], height=0.6)
    ax.xaxis.set_major_formatter(mt.FuncFormatter(ps.rupees_lakh))
    for i, v in enumerate(c.values):
        ax.text(v, i, f"  {v / c.sum():.0%}", va="center", fontsize=8, color=ps.TEXT2)
    ax.set_title("Revenue by category (share of total)"); ax.grid(axis="y", visible=False)
    save(fig, "eda_category_revenue")
    summary["category_revenue_share"] = {k: round(v / c.sum() * 100, 1) for k, v in c.sort_values(ascending=False).items()}

    # 3. Orders by weekday
    w = df["weekday"].value_counts().reindex(WEEKDAYS)
    avg_per_day = df.groupby([df["order_date"].dt.date, "weekday"]).size().groupby("weekday").mean().reindex(WEEKDAYS)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [ps.SERIES[1] if d in ("Saturday", "Sunday") else ps.SERIES[0] for d in WEEKDAYS]
    ax.bar([d[:3] for d in WEEKDAYS], avg_per_day.values, color=colors, width=0.6)
    ax.set_title("Average orders per day, by weekday (weekend in orange)"); ax.grid(axis="x", visible=False)
    save(fig, "eda_weekday_orders")
    summary["avg_orders_weekday"] = round(avg_per_day[WEEKDAYS[:5]].mean(), 1)
    summary["avg_orders_weekend"] = round(avg_per_day[WEEKDAYS[5:]].mean(), 1)

    # 4. Revenue by city
    city = df[df.customer_city != "Unknown"].groupby("customer_city")["revenue"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(city.index, city.values, color=ps.SERIES[0], height=0.6)
    ax.xaxis.set_major_formatter(mt.FuncFormatter(ps.rupees_lakh))
    ax.set_title("Revenue by customer city"); ax.grid(axis="y", visible=False)
    save(fig, "eda_city_revenue")
    summary["top_cities"] = {k: round(v, 2) for k, v in city.sort_values(ascending=False).head(3).items()}

    # 5. Payment methods
    p = df["payment_method"].value_counts(normalize=True).sort_values() * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(p.index, p.values, color=ps.SERIES[0], height=0.6)
    for i, v in enumerate(p.values):
        ax.text(v, i, f"  {v:.1f}%", va="center", fontsize=8, color=ps.TEXT2)
    ax.set_title("Share of orders by payment method"); ax.set_xlabel("% of orders"); ax.grid(axis="y", visible=False)
    save(fig, "eda_payment_share")
    summary["payment_share_pct"] = {k: round(v, 1) for k, v in p.sort_values(ascending=False).items()}

    # 6. Delivery days vs rating
    r = df.dropna(subset=["rating"]).groupby("delivery_days").agg(avg_rating=("rating", "mean"), n=("rating", "size"))
    r = r[r.n >= 50]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(r.index, r.avg_rating, color=ps.SERIES[0], lw=2, marker="o", ms=6)
    ax.set_xlabel("Delivery days"); ax.set_ylabel("Average rating (1-5)")
    ax.set_title("Slower delivery, lower rating"); ax.set_ylim(1, 5)
    save(fig, "eda_delivery_rating")
    summary["rating_by_delivery_days"] = {int(k): round(v, 2) for k, v in r.avg_rating.items()}

    # 7. Discount vs quantity
    d = df.groupby("discount_pct")["quantity"].mean()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(d.index.astype(str) + "%", d.values, color=ps.SERIES[0], width=0.6)
    ax.set_title("Average units per order by discount level"); ax.set_xlabel("Discount")
    ax.grid(axis="x", visible=False)
    save(fig, "eda_discount_quantity")
    summary["avg_qty_by_discount"] = {int(k): round(v, 2) for k, v in d.items()}

    # 8. Order value distribution
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(np.log10(df["revenue"]), bins=50, color=ps.SERIES[0], edgecolor="white", linewidth=0.5)
    ax.set_xticks([2, 3, 4, 5]); ax.set_xticklabels(["₹100", "₹1,000", "₹10,000", "₹1,00,000"])
    ax.set_title("Distribution of order value (log scale)"); ax.set_ylabel("Orders")
    save(fig, "eda_order_value_hist")
    summary["order_value"] = {"mean": round(df.revenue.mean(), 2), "median": round(df.revenue.median(), 2),
                              "skew": round(df.revenue.skew(), 2)}

    # 9. Return rate by category
    rr = df.groupby("category")["returned_flag"].mean().sort_values() * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(rr.index, rr.values, color=ps.SERIES[1], height=0.6)
    for i, v in enumerate(rr.values):
        ax.text(v, i, f"  {v:.1f}%", va="center", fontsize=8, color=ps.TEXT2)
    ax.set_title("Return rate by category"); ax.set_xlabel("% of orders returned"); ax.grid(axis="y", visible=False)
    save(fig, "eda_return_rate")
    summary["return_rate_pct"] = {k: round(v, 1) for k, v in rr.sort_values(ascending=False).items()}

    # 10. Correlation heatmap
    num = df[["unit_price", "quantity", "discount_pct", "delivery_days", "rating", "customer_age",
              "revenue", "returned_flag"]]
    corr = num.corr().round(2)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                linewidths=1, linecolor="white", cbar_kws={"shrink": 0.7}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation between numeric columns")
    save(fig, "eda_correlation_heatmap")
    corr.to_csv(REPORT_DIR / "correlation_matrix.csv")

    # Headline KPIs
    summary["kpis"] = {
        "orders": int(len(df)), "customers": int(df.customer_id.nunique()),
        "revenue_total": round(df.revenue.sum(), 2),
        "revenue_2024": round(df[df.year == 2024].revenue.sum(), 2),
        "revenue_2025": round(df[df.year == 2025].revenue.sum(), 2),
        "yoy_growth_pct": round((df[df.year == 2025].revenue.sum() / df[df.year == 2024].revenue.sum() - 1) * 100, 1),
        "avg_order_value": round(df.revenue.mean(), 2),
        "return_rate_pct": round(df.returned_flag.mean() * 100, 2),
        "avg_rating": round(df.rating.mean(), 2),
        "festive_share_of_revenue_pct": round(df[df.is_festive].revenue.sum() / df.revenue.sum() * 100, 1),
    }
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[eda] 10 figures saved; revenue ₹{summary['kpis']['revenue_total']:,.0f}")


if __name__ == "__main__":
    main()
