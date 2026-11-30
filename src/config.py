"""Shared paths and settings for the RetailLens project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"
OUTPUT_DIR = ROOT / "outputs"
SQL_DIR = ROOT / "sql"

RAW_ORDERS = RAW_DIR / "orders_raw.csv"
CLEAN_ORDERS = PROCESSED_DIR / "orders_clean.csv"
DB_PATH = PROCESSED_DIR / "retaillens.db"

SEED = 42

for d in (RAW_DIR, PROCESSED_DIR, FIG_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)
