"""Week 3 - SQL analysis.

Loads the clean data into a SQLite database and runs the queries in
sql/queries.sql. Every result is saved as CSV in outputs/reports/sql/.
"""
import sqlite3

import pandas as pd

from config import CLEAN_ORDERS, DB_PATH, SQL_DIR, REPORT_DIR

OUT = REPORT_DIR / "sql"
OUT.mkdir(exist_ok=True)


def load_queries(path):
    blocks, name, lines = {}, None, []
    for line in path.read_text().splitlines():
        if line.startswith("-- name:"):
            if name:
                blocks[name] = "\n".join(lines)
            name, lines = line.split(":", 1)[1].strip(), []
        elif name:
            lines.append(line)
    if name:
        blocks[name] = "\n".join(lines)
    return blocks


def main():
    df = pd.read_csv(CLEAN_ORDERS)
    with sqlite3.connect(DB_PATH) as con:
        df.to_sql("orders", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS idx_month ON orders(month)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_customer ON orders(customer_id)")
        queries = load_queries(SQL_DIR / "queries.sql")
        for name, sql in queries.items():
            res = pd.read_sql_query(sql, con)
            res.to_csv(OUT / f"{name}.csv", index=False)
    print(f"[sql] {len(df):,} rows loaded into SQLite; {len(queries)} queries run")


if __name__ == "__main__":
    main()
