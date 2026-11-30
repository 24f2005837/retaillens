"""Run the whole RetailLens pipeline, stage by stage.

    python run_all.py            # everything
    python run_all.py --no-spark # skip the Spark stage (needs Java 17+)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import generate_data, clean_data, eda, sql_analysis, statistics_tests, dashboard, ml_models  # noqa: E402

STAGES = [("Week 1  Data collection", generate_data), ("Week 2  Cleaning and preprocessing", clean_data),
          ("Week 3  Exploratory analysis", eda), ("Week 3  SQL analysis", sql_analysis),
          ("Week 4  Statistics", statistics_tests), ("Week 4  Dashboard", dashboard),
          ("Week 5-6 Machine learning", ml_models)]

if __name__ == "__main__":
    if "--no-spark" not in sys.argv:
        import spark_analysis
        STAGES.append(("Week 7  Big data (Spark)", spark_analysis))
    start = time.time()
    for label, module in STAGES:
        print(f"\n== {label}")
        module.main()
    print(f"\nPipeline finished in {time.time() - start:.0f} s. See outputs/.")
