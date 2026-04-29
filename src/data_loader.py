import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from .config import DROP_COLS, TARGET_COL, TEST_SIZE, RANDOM_STATE


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)
    df = df.drop_duplicates()
    return df


def split(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return train_test_split(X, y, stratify=y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
