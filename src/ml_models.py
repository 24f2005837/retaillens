"""Weeks 5 and 6 - Machine learning with scikit-learn.

Three tasks, one of each kind covered in the internship:
  A. Unsupervised  - customer segmentation with K-Means on RFM features
  B. Supervised    - classification: will an order be returned?
                     (logistic regression, decision tree, random forest;
                      stratified 5-fold cross-validation; GridSearchCV tuning)
  C. Supervised    - regression: forecast daily revenue
                     (linear regression, decision tree, random forest;
                      time-ordered train/test split; TimeSeriesSplit CV)

Outputs: outputs/reports/ml_*.csv / ml_metrics.json, outputs/figures/ml_*.png,
         data/processed/customer_segments.csv
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, TimeSeriesSplit, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import plot_style as ps
from config import CLEAN_ORDERS, FIG_DIR, PROCESSED_DIR, REPORT_DIR, SEED

ps.apply()
metrics = {}


# ---------------------------------------------------------------- A. Segmentation
def segmentation(df):
    snapshot = df.order_date.max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_id").agg(
        recency=("order_date", lambda s: (snapshot - s.max()).days),
        frequency=("order_id", "size"),
        monetary=("revenue", "sum")).reset_index()
    X = StandardScaler().fit_transform(np.log1p(rfm[["recency", "frequency", "monetary"]]))

    ks, inertia, sil = list(range(2, 9)), [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(ks, inertia, marker="o", color=ps.SERIES[0], lw=2); axes[0].set_title("Elbow method")
    axes[0].set_xlabel("k (clusters)"); axes[0].set_ylabel("Inertia")
    axes[1].plot(ks, sil, marker="o", color=ps.SERIES[1], lw=2); axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k (clusters)")
    for ax in axes:
        ax.axvline(4, color=ps.TEXT2, ls="--", lw=1)
    fig.tight_layout(); fig.savefig(FIG_DIR / "ml_kmeans_elbow_silhouette.png"); plt.close(fig)

    K = 4
    km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(X)
    rfm["cluster"] = km.labels_
    prof = rfm.groupby("cluster").agg(customers=("customer_id", "size"), recency_days=("recency", "median"),
                                      orders=("frequency", "median"), spend=("monetary", "median"),
                                      total_revenue=("monetary", "sum")).reset_index()
    # Name clusters by their profile: score = high spend/frequency, low recency
    prof["score"] = prof.spend.rank() + prof.orders.rank() - prof.recency_days.rank()
    names = ["Champions", "Loyal regulars", "Occasional buyers", "At-risk / lapsed"]
    order = prof.sort_values("score", ascending=False).cluster.tolist()
    # The lapsed group is the one with the highest recency among the bottom two
    bottom = prof[prof.cluster.isin(order[2:])].sort_values("recency_days")
    mapping = {order[0]: names[0], order[1]: names[1],
               bottom.cluster.iloc[0]: names[2], bottom.cluster.iloc[1]: names[3]}
    prof["segment"] = prof.cluster.map(mapping)
    rfm["segment"] = rfm.cluster.map(mapping)
    prof["revenue_share_pct"] = (prof.total_revenue / prof.total_revenue.sum() * 100).round(1)
    prof["customer_share_pct"] = (prof.customers / prof.customers.sum() * 100).round(1)
    prof = prof.set_index("segment").loc[names].reset_index().drop(columns=["score"])
    prof.round(1).to_csv(REPORT_DIR / "ml_segments_profile.csv", index=False)
    rfm.to_csv(PROCESSED_DIR / "customer_segments.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(prof)); w = 0.38
    ax.bar(x - w / 2, prof.customer_share_pct, w, label="% of customers", color=ps.SERIES[0])
    ax.bar(x + w / 2, prof.revenue_share_pct, w, label="% of revenue", color=ps.SERIES[1])
    ax.set_xticks(x); ax.set_xticklabels(prof.segment); ax.set_ylabel("%")
    ax.set_title("Customer segments: share of customers vs share of revenue"); ax.legend()
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG_DIR / "ml_segments_share.png"); plt.close(fig)

    metrics["segmentation"] = {"k_tested": ks, "silhouette": [round(s, 3) for s in sil],
                               "chosen_k": K, "silhouette_chosen": round(sil[ks.index(K)], 3),
                               "customers": int(len(rfm))}


# ---------------------------------------------------------------- B. Classification
def classification(df):
    data = df.copy()
    data["rating_filled"] = data.rating.fillna(data.rating.median())
    num = ["unit_price", "quantity", "discount_pct", "delivery_days", "rating_filled", "customer_age"]
    cat = ["category", "payment_method", "gender"]
    X, y = data[num + cat + ["rating_given"]], data.returned_flag
    X = X.assign(rating_given=X.rating_given.astype(int))
    num_all = num + ["rating_given"]
    pre = ColumnTransformer([("num", StandardScaler(), num_all),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree (default)": DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced",
                                                n_jobs=-1, random_state=SEED),
    }
    rows, fitted = [], {}
    for name, m in models.items():
        pipe = Pipeline([("pre", pre), ("model", m)])
        cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
        pipe.fit(X_tr, y_tr)
        fitted[name] = pipe
        rows.append(evaluate_clf(name, pipe, X_te, y_te, cv_auc))

    # Hyperparameter tuning of the decision tree
    grid = GridSearchCV(Pipeline([("pre", pre), ("model", DecisionTreeClassifier(random_state=SEED,
                                                                                 class_weight="balanced"))]),
                        {"model__max_depth": [3, 4, 5, 6, 8, 10], "model__min_samples_leaf": [10, 50, 100, 200]},
                        cv=cv, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_tr, y_tr)
    best_cv = grid.cv_results_["mean_test_score"][grid.best_index_]
    std_cv = grid.cv_results_["std_test_score"][grid.best_index_]
    rows.append(evaluate_clf("Decision Tree (tuned)", grid.best_estimator_, X_te, y_te,
                             np.array([best_cv - std_cv, best_cv, best_cv + std_cv]), mean_override=(best_cv, std_cv)))
    fitted["Decision Tree (tuned)"] = grid.best_estimator_
    res = pd.DataFrame(rows)
    res.to_csv(REPORT_DIR / "ml_classification_results.csv", index=False)

    best_name = res.sort_values("test_roc_auc", ascending=False).iloc[0]["model"]
    best = fitted[best_name]
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay.from_estimator(best, X_te, y_te, display_labels=["Kept", "Returned"],
                                          cmap="Blues", colorbar=False, ax=ax, text_kw={"fontsize": 12})
    ax.set_title(f"Confusion matrix - {best_name}", fontsize=10); ax.grid(False)
    fig.savefig(FIG_DIR / "ml_confusion_matrix.png"); plt.close(fig)

    rf = fitted["Random Forest"]
    names = rf.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
    imp.index = imp.index.str.replace("num__", "").str.replace("cat__", "")
    imp = imp.sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(imp.index, imp.values, color=ps.SERIES[0], height=0.6)
    ax.set_title("Random forest: top 10 features for predicting returns"); ax.grid(axis="y", visible=False)
    fig.savefig(FIG_DIR / "ml_feature_importance.png"); plt.close(fig)

    metrics["classification"] = {"rows_train": int(len(X_tr)), "rows_test": int(len(X_te)),
                                 "positive_rate_pct": round(y.mean() * 100, 2),
                                 "best_params": {k.replace("model__", ""): v for k, v in grid.best_params_.items()},
                                 "best_model": best_name}


def evaluate_clf(name, pipe, X_te, y_te, cv_scores, mean_override=None):
    prob = pipe.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    mean, std = mean_override if mean_override else (cv_scores.mean(), cv_scores.std())
    return {"model": name, "cv_roc_auc_mean": round(mean, 3), "cv_roc_auc_std": round(std, 3),
            "test_roc_auc": round(roc_auc_score(y_te, prob), 3), "precision": round(precision_score(y_te, pred), 3),
            "recall": round(recall_score(y_te, pred), 3), "f1": round(f1_score(y_te, pred), 3)}


# ---------------------------------------------------------------- C. Regression
def regression(df):
    d = df.groupby("order_date").agg(revenue=("revenue", "sum")).asfreq("D", fill_value=0).reset_index()
    d["t"] = np.arange(len(d))
    d["dow"] = d.order_date.dt.dayofweek
    d["month"] = d.order_date.dt.month
    d["is_weekend"] = (d.dow >= 5).astype(int)
    d["is_festive"] = d.month.isin([10, 11]).astype(int)
    d["is_december"] = (d.month == 12).astype(int)
    d["sale_day"] = (((d.month == 1) & (d.order_date.dt.day == 26)) | ((d.month == 8) & (d.order_date.dt.day == 15))
                     | ((d.month == 10) & (d.order_date.dt.day == 2))).astype(int)
    feats = ["t", "dow", "month", "is_weekend", "is_festive", "is_december", "sale_day"]
    train = d[d.order_date < "2025-07-01"]; test = d[d.order_date >= "2025-07-01"]

    ohe = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["dow", "month"])], remainder="passthrough")
    models = {
        "Linear Regression": Pipeline([("pre", ohe), ("m", LinearRegression())]),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
    }
    tscv = TimeSeriesSplit(n_splits=5)
    rows, preds = [], {}
    for name, m in models.items():
        cv_mae = -cross_val_score(m, train[feats], train.revenue, cv=tscv, scoring="neg_mean_absolute_error")
        m.fit(train[feats], train.revenue)
        p = m.predict(test[feats]); preds[name] = p
        rows.append({"model": name, "cv_mae_mean": round(cv_mae.mean(), 0),
                     "test_mae": round(mean_absolute_error(test.revenue, p), 0),
                     "test_rmse": round(mean_squared_error(test.revenue, p) ** 0.5, 0),
                     "test_r2": round(r2_score(test.revenue, p), 3),
                     "test_mape_pct": round(np.mean(np.abs((test.revenue - p) / test.revenue)) * 100, 1)})
    res = pd.DataFrame(rows)
    res.to_csv(REPORT_DIR / "ml_regression_results.csv", index=False)

    best = res.sort_values("test_mae").iloc[0]["model"]
    fig, ax = plt.subplots(figsize=(10, 4))
    wk = test.set_index("order_date").revenue.resample("W").sum().iloc[:-1]
    pw = pd.Series(preds[best], index=test.order_date).resample("W").sum().iloc[:-1]
    ax.plot(wk.index, wk.values, color=ps.SERIES[0], lw=2, label="Actual")
    ax.plot(pw.index, pw.values, color=ps.SERIES[1], lw=2, ls="--", label=f"Predicted ({best})")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(ps.rupees_lakh))
    ax.set_title("Weekly revenue, Jul-Dec 2025 (test period): actual vs predicted"); ax.legend()
    fig.savefig(FIG_DIR / "ml_revenue_forecast.png"); plt.close(fig)

    metrics["regression"] = {"train_days": int(len(train)), "test_days": int(len(test)), "best_model": best,
                             "test_mean_daily_revenue": round(test.revenue.mean(), 0)}


def main():
    df = pd.read_csv(CLEAN_ORDERS, parse_dates=["order_date"])
    segmentation(df)
    classification(df)
    regression(df)
    (REPORT_DIR / "ml_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print("[ml] segmentation, classification and regression done")


if __name__ == "__main__":
    main()
