"""Week 1 - Data collection.

Creates the raw order data used in the project. The store is fictional, so the
data is simulated with NumPy: it follows patterns seen in real Indian online
retail (festive peaks in October-November, weekend uplift, discount-driven
quantity, slower delivery to smaller cities) and is then deliberately made
"dirty" (duplicates, missing values, inconsistent labels, bad entries) so that
the cleaning stage in Week 2 has real work to do.

Output: data/raw/orders_raw.csv
"""
import numpy as np
import pandas as pd

from config import RAW_ORDERS, SEED

rng = np.random.default_rng(SEED)

START, END = "2024-01-01", "2025-12-31"
N_CUSTOMERS = 3500

CITIES = {  # city: (tier, share of customers, typical delivery days)
    "Bengaluru": (1, 0.16, 2), "Mumbai": (1, 0.15, 2), "Delhi": (1, 0.14, 2),
    "Hyderabad": (1, 0.12, 2), "Chennai": (1, 0.10, 3), "Pune": (2, 0.08, 3),
    "Kolkata": (2, 0.07, 4), "Visakhapatnam": (2, 0.07, 4),
    "Vijayawada": (3, 0.06, 5), "Guntur": (3, 0.05, 6),
}

CATALOG = {  # category: (share of orders, {product: (min price, max price)}, return base)
    "Electronics": (0.20, {"Smartphone": (8999, 34999), "Earbuds": (999, 4999),
                           "Smartwatch": (1999, 9999), "Power Bank": (699, 2499),
                           "Bluetooth Speaker": (1199, 5999)}, 0.07),
    "Fashion": (0.24, {"T-Shirt": (299, 999), "Jeans": (799, 2499), "Kurta": (499, 1999),
                       "Sneakers": (1299, 4999), "Saree": (899, 4999)}, 0.16),
    "Home & Kitchen": (0.16, {"Mixer Grinder": (1999, 5499), "Cookware Set": (999, 3999),
                              "Bedsheet": (399, 1499), "Water Bottle": (199, 799),
                              "Storage Box": (249, 999)}, 0.06),
    "Beauty": (0.12, {"Face Wash": (149, 499), "Moisturiser": (199, 899),
                      "Perfume": (499, 2999), "Hair Dryer": (799, 2499)}, 0.05),
    "Books": (0.08, {"Fiction": (199, 599), "Exam Guide": (299, 899),
                     "Self-Help": (199, 699)}, 0.02),
    "Sports": (0.08, {"Yoga Mat": (399, 1499), "Cricket Bat": (799, 4999),
                      "Dumbbells": (999, 3499)}, 0.05),
    "Grocery": (0.12, {"Dry Fruits": (399, 1499), "Tea & Coffee": (149, 699),
                       "Cooking Oil": (199, 899), "Rice 10kg": (599, 1199)}, 0.01),
}

PAYMENTS = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Net Banking", "Wallet"]
PAY_P = [0.44, 0.16, 0.12, 0.18, 0.05, 0.05]


def make_customers() -> pd.DataFrame:
    cities = list(CITIES)
    shares = np.array([CITIES[c][1] for c in cities]); shares /= shares.sum()
    cust = pd.DataFrame({
        "customer_id": [f"C{1000 + i}" for i in range(N_CUSTOMERS)],
        "city": rng.choice(cities, N_CUSTOMERS, p=shares),
        "age": np.clip(rng.normal(31, 8, N_CUSTOMERS), 18, 65).round().astype(int),
        "gender": rng.choice(["Male", "Female"], N_CUSTOMERS, p=[0.55, 0.45]),
    })
    # A few heavy buyers and many occasional buyers (gives RFM segments shape)
    cust["activity"] = rng.gamma(shape=0.9, scale=1.0, size=N_CUSTOMERS)
    return cust


def daily_order_counts(dates: pd.DatetimeIndex) -> np.ndarray:
    t = np.arange(len(dates)) / 365.0
    base = 32 * (1 + 0.22 * t)                              # yearly growth
    weekend = np.where(dates.dayofweek >= 5, 1.22, 1.0)     # Sat/Sun uplift
    festive = np.where(dates.month.isin([10, 11]), 1.55, 1.0)
    festive = festive * np.where(dates.month == 12, 1.15, 1.0)
    sale = np.ones(len(dates))
    for md in [(1, 26), (8, 15), (10, 2)]:                  # one-day sales
        sale[(dates.month == md[0]) & (dates.day == md[1])] = 2.4
    lam = base * weekend * festive * sale
    return rng.poisson(lam)


def make_orders(cust: pd.DataFrame) -> pd.DataFrame:
    dates = pd.date_range(START, END, freq="D")
    counts = daily_order_counts(dates)
    n = counts.sum()
    order_date = np.repeat(dates.values, counts)
    month = pd.DatetimeIndex(order_date).month

    p_cust = cust["activity"].values / cust["activity"].sum()
    idx = rng.choice(len(cust), n, p=p_cust)
    c = cust.iloc[idx].reset_index(drop=True)

    cats = list(CATALOG)
    cat_p = np.array([CATALOG[k][0] for k in cats])
    category = rng.choice(cats, n, p=cat_p / cat_p.sum())

    product, price = [], []
    for cat in category:
        prods = CATALOG[cat][1]
        p = rng.choice(list(prods))
        lo, hi = prods[p]
        product.append(p)
        price.append(round(rng.uniform(lo, hi) / 10) * 10 - 1)

    festive = np.isin(month, [10, 11])
    disc_levels = np.array([0, 5, 10, 15, 20, 30])
    disc = np.where(festive,
                    rng.choice(disc_levels, n, p=[0.10, 0.10, 0.20, 0.25, 0.20, 0.15]),
                    rng.choice(disc_levels, n, p=[0.35, 0.20, 0.20, 0.12, 0.09, 0.04]))
    cheap = np.array(price) < 1000
    qty = 1 + rng.poisson(0.15 + 0.025 * disc + 0.5 * cheap)
    qty = np.where(np.isin(category, ["Electronics"]), np.minimum(qty, 2), qty)

    tier = c["city"].map(lambda x: CITIES[x][0]).values
    typical = c["city"].map(lambda x: CITIES[x][2]).values
    delivery = np.clip(typical + rng.poisson(1.0, n) - 1 + festive.astype(int), 1, 12)

    pay = rng.choice(PAYMENTS, n, p=PAY_P)
    # COD is more common in tier-3 cities
    swap = (tier == 3) & (rng.random(n) < 0.15)
    pay = np.where(swap, "Cash on Delivery", pay)

    raw_rating = 4.75 - 0.28 * (delivery - 2) + 0.006 * disc + rng.normal(0, 0.75, n)
    rating = np.clip(np.round(raw_rating), 1, 5).astype(int)

    ret_base = np.array([CATALOG[k][2] for k in category])
    logit = (np.log(ret_base / (1 - ret_base)) + 0.75 * (3.5 - rating)
             + 0.45 * (pay == "Cash on Delivery") + 0.05 * (delivery - 3))
    returned = rng.random(n) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame({
        "order_id": [f"ORD{100000 + i}" for i in range(n)],
        "order_date": pd.to_datetime(order_date).strftime("%Y-%m-%d"),
        "customer_id": c["customer_id"].values,
        "customer_city": c["city"].values,
        "customer_age": c["age"].values.astype(float),
        "gender": c["gender"].values,
        "category": category,
        "product": product,
        "unit_price": np.array(price, dtype=float),
        "quantity": qty,
        "discount_pct": disc,
        "payment_method": pay,
        "delivery_days": delivery,
        "rating": rating.astype(float),
        "returned": np.where(returned, "Yes", "No"),
    })
    return df


def make_dirty(df: pd.DataFrame) -> pd.DataFrame:
    """Inject realistic data-quality problems."""
    df = df.copy()
    n = len(df)

    def pick(frac):
        return rng.choice(n, int(frac * n), replace=False)

    df.loc[pick(0.04), "customer_age"] = np.nan
    df.loc[pick(0.03), "rating"] = np.nan
    df.loc[pick(0.012), "customer_city"] = np.nan
    df.loc[pick(0.008), "delivery_days"] = np.nan

    pay_variants = {"UPI": ["upi", "Upi", "UPI "], "Cash on Delivery": ["COD", "cod", "cash on delivery"],
                    "Credit Card": ["credit card", "CreditCard"], "Debit Card": ["debit card"]}
    for clean, variants in pay_variants.items():
        rows = df.index[df["payment_method"] == clean]
        chosen = rng.choice(rows, int(0.08 * len(rows)), replace=False)
        df.loc[chosen, "payment_method"] = rng.choice(variants, len(chosen))

    cat_variants = {"Electronics": ["electronics", "ELECTRONICS"], "Home & Kitchen": ["Home&Kitchen", "home & kitchen"],
                    "Fashion": ["fashion "], "Beauty": ["beauty"]}
    for clean, variants in cat_variants.items():
        rows = df.index[df["category"] == clean]
        chosen = rng.choice(rows, int(0.05 * len(rows)), replace=False)
        df.loc[chosen, "category"] = rng.choice(variants, len(chosen))

    # Mixed date formats (dd-mm-yyyy) for some rows
    rows = pick(0.05)
    df.loc[rows, "order_date"] = pd.to_datetime(df.loc[rows, "order_date"]).dt.strftime("%d-%m-%Y")

    # Data-entry errors
    df.loc[pick(0.002), "quantity"] = 0
    df.loc[pick(0.002), "quantity"] = -1
    rows = pick(0.0015)
    df.loc[rows, "unit_price"] = df.loc[rows, "unit_price"] * 100   # extra zeros typed
    df.loc[pick(0.002), "customer_age"] = 150

    # Duplicate rows (the same order exported twice)
    dups = df.iloc[pick(0.015)]
    df = pd.concat([df, dups], ignore_index=True)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    cust = make_customers()
    orders = make_orders(cust)
    dirty = make_dirty(orders)
    dirty.to_csv(RAW_ORDERS, index=False)
    print(f"[generate] {len(dirty):,} raw rows written to {RAW_ORDERS.name} "
          f"({len(orders):,} true orders, {len(dirty) - len(orders):,} duplicates)")


if __name__ == "__main__":
    main()
