"""Week 4 - Interactive dashboard with Plotly.

Builds a single self-contained HTML page (works offline) with KPI tiles and
interactive charts: hover tooltips, zoom, legend toggling and a category
selector on the trend chart.

Output: outputs/dashboard.html
"""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from config import CLEAN_ORDERS, OUTPUT_DIR, REPORT_DIR

BLUE, ORANGE = "#257de0", "#f47230"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LAYOUT = dict(template="plotly_white", font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#191919"),
              margin=dict(l=50, r=20, t=50, b=40), height=360, title_x=0.01)


def fmt_inr(x):
    if x >= 1e7:
        return f"₹{x / 1e7:.2f} Cr"
    if x >= 1e5:
        return f"₹{x / 1e5:.1f} L"
    return f"₹{x:,.0f}"


def main():
    df = pd.read_csv(CLEAN_ORDERS, parse_dates=["order_date"])
    figs = []

    # Monthly revenue with category selector
    pm = df.pivot_table(index="month", columns="category", values="revenue", aggfunc="sum").fillna(0)
    pm["All categories"] = pm.sum(axis=1)
    cats = ["All categories"] + sorted(c for c in pm.columns if c != "All categories")
    f1 = go.Figure()
    for i, c in enumerate(cats):
        f1.add_trace(go.Scatter(x=pm.index, y=pm[c], mode="lines+markers", name=c, visible=(i == 0),
                                line=dict(color=BLUE, width=2), marker=dict(size=6),
                                hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>"))
    buttons = [dict(label=c, method="update",
                    args=[{"visible": [j == i for j in range(len(cats))]},
                          {"title": f"Monthly revenue - {c}"}]) for i, c in enumerate(cats)]
    f1.update_layout(**LAYOUT, title="Monthly revenue - All categories", yaxis_title="Revenue (₹)",
                     updatemenus=[dict(buttons=buttons, x=1, xanchor="right", y=1.22, yanchor="top")])
    f1.update_layout(margin=dict(l=60, r=20, t=80, b=40))
    figs.append(f1)

    # Category revenue
    c = df.groupby("category", as_index=False)["revenue"].sum().sort_values("revenue")
    f2 = px.bar(c, x="revenue", y="category", orientation="h", title="Revenue by category")
    f2.update_traces(marker_color=BLUE, hovertemplate="%{y}<br>₹%{x:,.0f}<extra></extra>")
    f2.update_layout(**LAYOUT, xaxis_title="Revenue (₹)", yaxis_title=None)
    figs.append(f2)

    # Year comparison by category
    yc = df.groupby(["category", "year"], as_index=False)["revenue"].sum()
    yc["year"] = yc["year"].astype(str)
    f3 = px.bar(yc, x="category", y="revenue", color="year", barmode="group", title="Revenue by category, 2024 vs 2025",
                color_discrete_sequence=[BLUE, ORANGE])
    f3.update_traces(hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>")
    f3.update_layout(**LAYOUT, yaxis_title="Revenue (₹)", xaxis_title=None, legend_title=None)
    figs.append(f3)

    # City: revenue vs delivery vs rating
    city = df[df.customer_city != "Unknown"].groupby("customer_city").agg(
        revenue=("revenue", "sum"), delivery=("delivery_days", "mean"), rating=("rating", "mean"),
        orders=("order_id", "size")).reset_index()
    metro = city.delivery < 2.6
    city["label"] = city.customer_city.where(~metro, "")
    f4 = px.scatter(city, x="delivery", y="rating", size="revenue", text="label", hover_name="customer_city",
                    title="Cities: average delivery days vs average rating (bubble = revenue)",
                    hover_data={"orders": True, "revenue": ":,.0f"})
    f4.update_traces(marker=dict(color=BLUE, opacity=0.7, line=dict(color="white", width=2)),
                     textposition=["bottom center" if c in ("Pune", "Kolkata") else "top center"
                                   for c in city.customer_city])
    m = city[metro]
    f4.add_annotation(x=m.delivery.mean(), y=m.rating.mean(), text=", ".join(m.customer_city), showarrow=True,
                      ax=150, ay=0, font=dict(size=11))
    f4.update_layout(**LAYOUT, xaxis_title="Average delivery days", yaxis_title="Average rating")
    figs.append(f4)

    # Payment methods
    p = df.groupby("payment_method").agg(orders=("order_id", "size"), return_rate=("returned_flag", "mean")).reset_index()
    p["return_rate"] *= 100
    p = p.sort_values("orders")
    f5 = px.bar(p, x="orders", y="payment_method", orientation="h", title="Orders by payment method",
                hover_data={"return_rate": ":.1f"})
    f5.update_traces(marker_color=BLUE)
    f5.update_layout(**LAYOUT, xaxis_title="Orders", yaxis_title=None)
    figs.append(f5)

    # Heatmap weekday x month-of-year
    df["mon"] = df.order_date.dt.strftime("%b")
    order_m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    order_w = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    days = df.groupby(["weekday", "mon"]).order_date.nunique()
    h = (df.groupby(["weekday", "mon"]).size() / days).unstack().reindex(index=order_w, columns=order_m)
    f6 = px.imshow(h.round(1), color_continuous_scale="Blues", aspect="auto", text_auto=True,
                   title="Average orders per day: weekday x month")
    f6.update_layout(**LAYOUT, coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
    figs.append(f6)

    k = json.loads((REPORT_DIR / "eda_summary.json").read_text())["kpis"]
    tiles = [("Total revenue", fmt_inr(k["revenue_total"])), ("Orders", f"{k['orders']:,}"),
             ("Customers", f"{k['customers']:,}"), ("Avg order value", fmt_inr(k["avg_order_value"])),
             ("Growth 2025 vs 2024", f"{k['yoy_growth_pct']:+.1f}%"), ("Return rate", f"{k['return_rate_pct']:.1f}%"),
             ("Avg rating", f"{k['avg_rating']:.2f} / 5")]
    tile_html = "".join(f'<div class="tile"><div class="label">{a}</div><div class="value">{b}</div></div>'
                        for a, b in tiles)
    charts = "".join(f'<div class="card">{f.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})}</div>'
                     for i, f in enumerate(figs))
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>RetailLens Sales Dashboard</title><script>{get_plotlyjs()}</script>
<style>
 body{{margin:0;background:#f5f6f8;font-family:Inter,Segoe UI,system-ui,sans-serif;color:#191919}}
 header{{background:#14213d;color:#fff;padding:22px 32px}} header h1{{margin:0;font-size:22px}}
 header p{{margin:4px 0 0;color:#c9d1e3;font-size:13px}}
 .tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;padding:20px 32px 4px}}
 .tile{{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px rgba(0,0,0,.06)}}
 .label{{font-size:12px;color:#666}} .value{{font-size:22px;font-weight:700;margin-top:4px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px;padding:16px 32px 32px}}
 .card{{min-width:0;overflow:hidden;background:#fff;border-radius:10px;padding:8px;box-shadow:0 1px 2px rgba(0,0,0,.06)}}
 footer{{padding:0 32px 24px;color:#666;font-size:12px}}
</style></head><body>
<header><h1>RetailLens - Sales Dashboard</h1><p>Online retail orders, January 2024 to December 2025 · Hover any chart for exact values · Use the selector on the trend chart to switch category</p></header>
<div class="tiles">{tile_html}</div><div class="grid">{charts}</div>
<footer>Built with Python, Pandas and Plotly by Gokul Ram Sai Tej Kona · Data Analytics Internship, Codec Technologies Pvt. Ltd. · Data is simulated for the project.</footer>
<script>window.addEventListener("load",()=>document.querySelectorAll(".js-plotly-plot").forEach(g=>Plotly.Plots.resize(g)));</script>
</body></html>"""
    (OUTPUT_DIR / "dashboard.html").write_text(html, encoding="utf-8")
    print("[dashboard] outputs/dashboard.html written")


if __name__ == "__main__":
    main()
