"""Week 2 - Data cleaning and preprocessing.

Reads the raw export, fixes every data-quality problem found in it, adds the
derived columns used later, and records each step in a cleaning log.

Outputs: data/processed/orders_clean.csv, outputs/reports/cleaning_log.csv,
         outputs/reports/scaling_demo.csv
"""
import numpy as np
import pandas as pd

from config import RAW_ORDERS, CLEAN_ORDERS, REPORT_DIR

CATEGORY_MAP = {"electronics": "Electronics", "fashion": "Fashion", "home&kitchen": "Home & Kitchen",
                "home & kitchen": "Home & Kitchen", "beauty": "Beauty", "books": "Books",
                "sports": "Sports", "grocery": "Grocery"}
PAYMENT_MAP = {"upi": "UPI", "cod": "Cash on Delivery", "cash on delivery": "Cash on Delivery",
               "credit card": "Credit Card", "creditcard": "Credit Card", "debit card": "Debit Card",
               "net banking": "Net Banking", "wallet": "Wallet"}


def clean(df: pd.DataFrame):
    log = []

    def note(step, detail, rows_affected):
        log.append({"step": len(log) + 1, "action": step, "detail": detail,
                    "rows_affected": int(rows_affected), "rows_after": len(df)})

    note("Load raw file", "orders_raw.csv read with pandas", 0)

    # 1. Duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    note("Remove duplicate rows", "Exact duplicates (same order exported twice)", before - len(df))

    # 2. Mixed date formats
    iso = pd.to_datetime(df["order_date"], format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(df["order_date"], format="%d-%m-%Y", errors="coerce")
    fixed = iso.isna() & dmy.notna()
    df["order_date"] = iso.fillna(dmy)
    note("Parse dates", "dd-mm-yyyy values converted to ISO dates", fixed.sum())

    # 3. Inconsistent labels
    raw_cat = df["category"].copy()
    df["category"] = df["category"].str.strip().str.lower().map(CATEGORY_MAP)
    note("Standardise category labels", "Case, spaces and '&' spacing unified (7 categories)",
         (raw_cat != df["category"]).sum())
    raw_pay = df["payment_method"].copy()
    df["payment_method"] = df["payment_method"].str.strip().str.lower().map(PAYMENT_MAP)
    note("Standardise payment labels", "e.g. 'upi', 'Upi ', 'COD' mapped to 6 methods",
         (raw_pay != df["payment_method"]).sum())

    # 4. Invalid quantities
    bad_qty = df["quantity"] <= 0
    df = df[~bad_qty].reset_index(drop=True)
    note("Drop invalid quantity", "Rows with quantity 0 or negative removed", bad_qty.sum())

    # 5. Price outliers (extra zeros typed): > 10x the product median
    med = df.groupby("product")["unit_price"].transform("median")
    outlier = df["unit_price"] > 10 * med
    df.loc[outlier, "unit_price"] = df.loc[outlier, "unit_price"] / 100
    note("Correct price outliers", "Prices above 10x the product median divided by 100", outlier.sum())

    # 6. Impossible ages -> missing, then impute
    bad_age = df["customer_age"] > 100
    df.loc[bad_age, "customer_age"] = np.nan
    note("Flag impossible ages", "Age above 100 set to missing", bad_age.sum())

    # Ages: a customer's age is the same across orders, so fill from their other orders first
    miss = df["customer_age"].isna().sum()
    df["customer_age"] = df.groupby("customer_id")["customer_age"].transform(lambda s: s.fillna(s.median()))
    still = df["customer_age"].isna()
    df.loc[still, "customer_age"] = df["customer_age"].median()
    note("Impute missing age", "From the same customer's other orders; overall median if none", miss)

    miss = df["customer_city"].isna().sum()
    df["customer_city"] = df.groupby("customer_id")["customer_city"].transform(
        lambda s: s.fillna(s.mode().iloc[0] if not s.mode().empty else "Unknown"))
    df["customer_city"] = df["customer_city"].fillna("Unknown")
    note("Impute missing city", "From the same customer's other orders; 'Unknown' if none", miss)

    miss = df["delivery_days"].isna().sum()
    df["delivery_days"] = df.groupby("customer_city")["delivery_days"].transform(lambda s: s.fillna(s.median()))
    note("Impute missing delivery days", "Median delivery days of the same city", miss)

    miss = df["rating"].isna().sum()
    df["rating_given"] = df["rating"].notna()
    note("Keep missing ratings", "Not imputed (customer did not rate); flag column added", miss)

    # 7. Types and derived columns
    df["customer_age"] = df["customer_age"].round().astype(int)
    df["delivery_days"] = df["delivery_days"].round().astype(int)
    df["gross_amount"] = (df["unit_price"] * df["quantity"]).round(2)
    df["revenue"] = (df["gross_amount"] * (1 - df["discount_pct"] / 100)).round(2)
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    df["weekday"] = df["order_date"].dt.day_name()
    df["is_weekend"] = df["order_date"].dt.dayofweek >= 5
    df["is_festive"] = df["order_date"].dt.month.isin([10, 11])
    df["age_group"] = pd.cut(df["customer_age"], [17, 24, 34, 44, 100],
                             labels=["18-24", "25-34", "35-44", "45+"]).astype(str)
    df["returned_flag"] = (df["returned"] == "Yes").astype(int)
    note("Add derived columns", "revenue, gross_amount, month, weekday, festive flag, age_group", 0)

    df = df.sort_values(["order_date", "order_id"]).reset_index(drop=True)
    return df, pd.DataFrame(log)


def scaling_demo(df: pd.DataFrame) -> pd.DataFrame:
    """Normalisation (min-max) and standardisation (z-score) of numeric columns."""
    cols = ["unit_price", "quantity", "discount_pct", "delivery_days", "customer_age"]
    rows = []
    for c in cols:
        x = df[c].astype(float)
        mm = (x - x.min()) / (x.max() - x.min())
        z = (x - x.mean()) / x.std()
        rows.append({"column": c, "raw_min": x.min(), "raw_max": x.max(), "raw_mean": round(x.mean(), 2),
                     "minmax_min": mm.min(), "minmax_max": mm.max(),
                     "z_mean": round(z.mean(), 4), "z_std": round(z.std(), 4)})
    return pd.DataFrame(rows)


def main():
    raw = pd.read_csv(RAW_ORDERS)
    quality = pd.DataFrame({"missing": raw.isna().sum(), "dtype": raw.dtypes.astype(str)})
    quality.to_csv(REPORT_DIR / "raw_quality.csv")
    df, log = clean(raw)
    df.to_csv(CLEAN_ORDERS, index=False)
    log.to_csv(REPORT_DIR / "cleaning_log.csv", index=False)
    scaling_demo(df).to_csv(REPORT_DIR / "scaling_demo.csv", index=False)
    print(f"[clean] {len(raw):,} raw rows -> {len(df):,} clean rows; {len(log)} steps logged")


if __name__ == "__main__":
    main()
