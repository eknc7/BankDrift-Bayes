from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "bank-additional-full.csv"
TARGET = "y"


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the semicolon-delimited UCI Bank Marketing full additional set."""
    data = pd.read_csv(path, sep=";", decimal=".")
    if TARGET not in data.columns:
        raise ValueError(f"Target column {TARGET!r} is missing")
    if data.empty or data[TARGET].isna().any():
        raise ValueError("Dataset is empty or has missing target values")
    if not set(data[TARGET].unique()).issubset({"yes", "no"}):
        raise ValueError("Unexpected target labels")
    return data
