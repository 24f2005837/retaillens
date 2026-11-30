# Week 7 - Running RetailLens on a cloud platform

The Spark job in `src/spark_analysis.py` was run locally (`local[*]` mode).
The same code runs on a managed cluster with only the paths changed. The files
here are the cloud versions of the project's queries. **They were prepared
during the internship exercises but are not run by `run_all.py`**, because they
need a cloud account.

| Platform | Storage | Query / compute service | What changes in the code |
|---|---|---|---|
| Google Cloud | Cloud Storage (`gs://`) | BigQuery, Dataproc (Spark) | Load CSV into a BigQuery table, run `bigquery_queries.sql` |
| AWS | S3 (`s3://`) | Athena (SQL), EMR (Spark) | Point Spark at `s3://bucket/orders_clean.csv` |
| Azure | Data Lake Gen2 (`abfss://`) | Synapse / Databricks | Point Spark at the `abfss://` path |

## Google BigQuery (free sandbox)

1. Open the BigQuery console and create a dataset named `retaillens`.
2. Create table `orders` from upload: `data/processed/orders_clean.csv`, schema auto-detect.
3. Paste a query from `bigquery_queries.sql` and run it.

## Spark on Dataproc / EMR

```bash
# Dataproc
gsutil cp data/processed/orders_clean.csv gs://<bucket>/retaillens/
gcloud dataproc jobs submit pyspark src/spark_analysis.py --cluster=<cluster> --region=asia-south1
```

In `spark_analysis.py`, replace `.master("local[*]")` with the cluster default
(remove the line) and `CLEAN_ORDERS` with the `gs://` or `s3://` path.
