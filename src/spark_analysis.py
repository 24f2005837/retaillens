"""Week 7 - Big data processing with Apache Spark (PySpark, local mode).

The same data is processed with Spark DataFrames and Spark SQL, and the
results are checked against the Pandas results to show they agree. On a
cluster (AWS EMR, Google Dataproc or Azure HDInsight/Databricks) the same
code runs unchanged; only the master URL and the file path (s3://, gs://,
abfss://) change.

Outputs: outputs/reports/spark_*.csv, data/processed/orders_parquet/,
         outputs/reports/spark_check.json
"""
import json
import os
import time

import pandas as pd

from config import CLEAN_ORDERS, PROCESSED_DIR, REPORT_DIR

os.environ.setdefault("PYSPARK_PYTHON", "python3")


def main():
    from pyspark.sql import SparkSession, functions as F, Window

    spark = (SparkSession.builder.master("local[*]").appName("RetailLens")
             .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t0 = time.time()

    sdf = spark.read.csv(str(CLEAN_ORDERS), header=True, inferSchema=True)
    n_rows, n_parts = sdf.count(), sdf.rdd.getNumPartitions()

    # Columnar storage: write Parquet partitioned by year
    pq = PROCESSED_DIR / "orders_parquet"
    sdf.write.mode("overwrite").partitionBy("year").parquet(str(pq))
    sdf = spark.read.parquet(str(pq))

    # DataFrame API: revenue by category
    cat = (sdf.groupBy("category").agg(F.count("*").alias("orders"), F.round(F.sum("revenue"), 2).alias("revenue"),
                                       F.round(F.avg("rating"), 2).alias("avg_rating"))
           .orderBy(F.desc("revenue")))
    cat_pd = cat.toPandas(); cat_pd.to_csv(REPORT_DIR / "spark_category.csv", index=False)

    # Window function: running revenue per year by month
    monthly = sdf.groupBy("year", "month").agg(F.sum("revenue").alias("revenue"))
    w = Window.partitionBy("year").orderBy("month").rowsBetween(Window.unboundedPreceding, 0)
    running = monthly.withColumn("cumulative_revenue", F.round(F.sum("revenue").over(w), 2)) \
                     .withColumn("revenue", F.round("revenue", 2)).orderBy("month")
    running.toPandas().to_csv(REPORT_DIR / "spark_running_revenue.csv", index=False)

    # Spark SQL
    sdf.createOrReplaceTempView("orders")
    city = spark.sql("""
        SELECT customer_city, COUNT(*) AS orders, ROUND(SUM(revenue),2) AS revenue,
               ROUND(AVG(delivery_days),2) AS avg_delivery
        FROM orders WHERE customer_city <> 'Unknown'
        GROUP BY customer_city ORDER BY revenue DESC""")
    city.toPandas().to_csv(REPORT_DIR / "spark_city.csv", index=False)
    elapsed = round(time.time() - t0, 1)

    # Cross-check against Pandas
    pdf = pd.read_csv(CLEAN_ORDERS)
    pd_cat = pdf.groupby("category").revenue.sum().round(2)
    sp_cat = cat_pd.set_index("category").revenue
    max_diff = float((pd_cat - sp_cat).abs().max())
    check = {"spark_version": spark.version, "rows": n_rows, "input_partitions": n_parts,
             "parquet_partitions_by_year": sorted(int(p.name.split("=")[1]) for p in pq.glob("year=*")),
             "max_abs_difference_vs_pandas": max_diff, "results_match": max_diff < 0.05,
             "seconds": elapsed}
    (REPORT_DIR / "spark_check.json").write_text(json.dumps(check, indent=2))
    spark.stop()
    print(f"[spark] Spark {check['spark_version']}: {n_rows:,} rows; matches pandas: {check['results_match']}")


if __name__ == "__main__":
    main()
