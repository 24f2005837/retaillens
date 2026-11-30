"""Week 4 - Descriptive and inferential statistics.

Descriptive statistics, five hypothesis tests, correlation and an OLS
regression. Significance level alpha = 0.05 throughout.

Outputs: outputs/reports/descriptive_stats.csv, hypothesis_tests.csv,
         ols_rating_summary.txt, outputs/figures/stats_*.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import plot_style as ps
from config import CLEAN_ORDERS, REPORT_DIR, FIG_DIR

ps.apply()
ALPHA = 0.05


def main():
    df = pd.read_csv(CLEAN_ORDERS, parse_dates=["order_date"])
    rated = df.dropna(subset=["rating"])

    # Descriptive statistics
    num = ["revenue", "unit_price", "quantity", "discount_pct", "delivery_days", "rating", "customer_age"]
    desc = df[num].describe().T
    desc["median"] = df[num].median()
    desc["skew"] = df[num].skew()
    desc["kurtosis"] = df[num].kurt()
    desc.round(2).to_csv(REPORT_DIR / "descriptive_stats.csv")

    tests = []

    def add(name, h0, stat_name, stat, p, extra=""):
        tests.append({"test": name, "null_hypothesis": h0, "statistic": f"{stat_name} = {stat:.3f}",
                      "p_value": p, "decision": "Reject H0" if p < ALPHA else "Fail to reject H0",
                      "note": extra})

    # 1. Welch t-test: weekend vs weekday daily order count
    daily = df.groupby("order_date").agg(orders=("order_id", "size")).reset_index()
    daily["weekend"] = daily.order_date.dt.dayofweek >= 5
    a, b = daily[daily.weekend].orders, daily[~daily.weekend].orders
    t, p = stats.ttest_ind(a, b, equal_var=False)
    add("Welch two-sample t-test", "Mean orders per day is the same on weekends and weekdays",
        "t", t, p, f"weekend {a.mean():.1f} vs weekday {b.mean():.1f} orders/day")

    # 2. One-way ANOVA: rating across categories
    groups = [g.rating.values for _, g in rated.groupby("category")]
    f, p = stats.f_oneway(*groups)
    add("One-way ANOVA", "Mean rating is equal across the 7 categories", "F", f, p)

    # 3. Chi-square: payment method vs returned
    ct = pd.crosstab(df.payment_method, df.returned)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    cod = df[df.payment_method == "Cash on Delivery"].returned_flag.mean() * 100
    other = df[df.payment_method != "Cash on Delivery"].returned_flag.mean() * 100
    add("Chi-square test of independence", "Return status is independent of payment method",
        "chi2", chi2, p, f"dof={dof}; COD return rate {cod:.1f}% vs others {other:.1f}%")

    # 4. Pearson and Spearman correlation: delivery days vs rating
    r, p = stats.pearsonr(rated.delivery_days, rated.rating)
    add("Pearson correlation", "No linear correlation between delivery days and rating", "r", r, p)
    rho, p2 = stats.spearmanr(rated.delivery_days, rated.rating)
    add("Spearman rank correlation", "No monotonic relation between delivery days and rating", "rho", rho, p2)

    # 5. Mann-Whitney: order value, festive vs regular (order value is skewed)
    u, p = stats.mannwhitneyu(df[df.is_festive].revenue, df[~df.is_festive].revenue)
    add("Mann-Whitney U test", "Order value distribution is the same in festive and regular months",
        "U", u, p, f"medians ₹{df[df.is_festive].revenue.median():,.0f} vs ₹{df[~df.is_festive].revenue.median():,.0f}")

    # 6. Shapiro on a sample of order values (normality check)
    sample = df.revenue.sample(500, random_state=1)
    w, p = stats.shapiro(sample)
    add("Shapiro-Wilk normality test (n=500)", "Order value is normally distributed", "W", w, p,
        "justifies a non-parametric test for order value")

    res = pd.DataFrame(tests)
    res["p_value"] = res.p_value.map(lambda x: "< 1e-300" if x == 0 else (f"{x:.2e}" if x < 0.001 else f"{x:.4f}"))
    res.to_csv(REPORT_DIR / "hypothesis_tests.csv", index=False)

    # OLS regression: rating ~ delivery_days + discount_pct + C(category)
    model = smf.ols("rating ~ delivery_days + discount_pct + C(category)", data=rated).fit()
    (REPORT_DIR / "ols_rating_summary.txt").write_text(model.summary().as_text())
    ols = {"r_squared": round(model.rsquared, 3), "adj_r_squared": round(model.rsquared_adj, 3),
           "coef_delivery_days": round(model.params["delivery_days"], 3),
           "p_delivery_days": float(model.pvalues["delivery_days"]),
           "coef_discount_pct": round(model.params["discount_pct"], 4),
           "p_discount_pct": float(model.pvalues["discount_pct"]), "n": int(model.nobs)}
    (REPORT_DIR / "ols_rating.json").write_text(json.dumps(ols, indent=2))

    # Figure: regression line delivery days vs rating (jittered points)
    s = rated.sample(3000, random_state=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(s.delivery_days + np.random.uniform(-0.25, 0.25, len(s)),
               s.rating + np.random.uniform(-0.25, 0.25, len(s)), s=8, alpha=0.25, color=ps.SERIES[0], lw=0)
    slope, intercept, *_ = stats.linregress(rated.delivery_days, rated.rating)
    xs = np.array([rated.delivery_days.min(), rated.delivery_days.max()])
    ax.plot(xs, intercept + slope * xs, color=ps.SERIES[1], lw=2.5,
            label=f"rating = {intercept:.2f} {slope:+.3f} x delivery days")
    ax.set_xlabel("Delivery days"); ax.set_ylabel("Rating"); ax.legend(loc="lower left")
    ax.set_title(f"Simple linear regression: rating on delivery days (r = {r:.2f})")
    fig.savefig(FIG_DIR / "stats_regression_delivery_rating.png"); plt.close(fig)

    # Figure: weekend vs weekday box plot
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bp = ax.boxplot([b, a], tick_labels=["Weekday", "Weekend"], patch_artist=True, widths=0.5,
                    medianprops={"color": ps.TEXT})
    for patch, col in zip(bp["boxes"], [ps.SERIES[0], ps.SERIES[1]]):
        patch.set_facecolor(col); patch.set_alpha(0.75)
    ax.set_ylabel("Orders per day"); ax.set_title("Orders per day: weekday vs weekend")
    fig.savefig(FIG_DIR / "stats_weekend_boxplot.png"); plt.close(fig)

    print(f"[stats] {len(res)} tests run; OLS R² = {ols['r_squared']}")


if __name__ == "__main__":
    main()
