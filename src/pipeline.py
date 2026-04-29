import json
from pathlib import Path

import joblib
import numpy as np


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

from .config import DATA_PATH, MODEL_DIR
from .data_loader import load_raw, split
from .preprocessor import build_preprocessor, remove_inconsistent_rows
from .trainer import train_models


def run(data_path: str | Path | None = None) -> dict:
    data_path = Path(data_path) if data_path else DATA_PATH
    MODEL_DIR.mkdir(exist_ok=True)

    print(f"Loading data from {data_path} ...")
    df = load_raw(data_path)

    X_train, X_test, y_train, y_test = split(df)
    print(f"Split — train: {X_train.shape[0]} rows | test: {X_test.shape[0]} rows")
    print(f"Churn rate — train: {y_train.mean():.3f} | test: {y_test.mean():.3f}")

    X_train, y_train, n_removed = remove_inconsistent_rows(X_train, y_train)
    print(f"Removed {n_removed} inconsistent rows (Tenure=0, DaySinceLastOrder>0)")

    preprocessor = build_preprocessor(X_train)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    print(f"Processed shape — train: {X_train_proc.shape} | test: {X_test_proc.shape}")

    preprocessor_path = MODEL_DIR / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Preprocessor saved → {preprocessor_path}")

    print("\nTraining models and logging to MLflow ...")
    results = train_models(X_train_proc, X_test_proc, y_train, y_test)

    for model_name, result in results.items():
        model_path = MODEL_DIR / f"{model_name}.joblib"
        joblib.dump(result["model"], model_path)

        metadata = {
            "threshold": result["threshold"],
            "auprc": result["auprc"],
            "metrics": result["metrics"],
        }
        with open(MODEL_DIR / f"{model_name}_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2, cls=_NumpyEncoder)

        m = result["metrics"]["1"]
        print(
            f"  {model_name}: threshold={result['threshold']:.3f} | "
            f"precision={m['precision']:.3f} | recall={m['recall']:.3f} | "
            f"AUPRC={result['auprc']:.3f}"
        )

    print("\nDone. Models saved to models/")
    return results
