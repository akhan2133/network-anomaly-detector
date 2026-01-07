import pandas as pd
from .config import RAW_DATA_PATH

def load_raw_data(path: str | None = None) -> pd.DataFrame:
    """
    Load raw network log data from CSV.

    For now, uses RAW_DATA_PATH by default.
    """
    csv_path = path or RAW_DATA_PATH
    return pd.read_csv(csv_path)
