"""Loading helpers, so every notebook reads the data the same way."""

from pathlib import Path

import pandas as pd

# Resolved from this file rather than the working directory, because Jupyter
# and a plain `python` run do not agree on what the working directory is.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "bike_sharing_hourly.csv"

TARGET = "cnt"
CATEGORICAL = ["season", "weathersit", "time_of_day"]
NUMERIC = ["temp", "atemp", "hum", "windspeed"]


def load_raw() -> pd.DataFrame:
    """Return the dataset exactly as it was received, with no cleaning."""
    return pd.read_csv(RAW_CSV)
