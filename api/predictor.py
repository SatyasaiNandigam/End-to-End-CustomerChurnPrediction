import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class ChurnPredictor:
    def __init__(
        self,
        model_path: Path,
        preprocessor_path: Path,
        threshold: float,
        model_name: str,
    ) -> None:
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.threshold = threshold
        self.model_name = model_name

    def predict(self, features: dict) -> dict:
        # None → np.nan so all columns are present for the ColumnTransformer;
        # missing values are filled by the fitted SimpleImputer inside the pipeline
        clean = {k: (v if v is not None else np.nan) for k, v in features.items()}
        df = pd.DataFrame([clean])
        X_proc = self.preprocessor.transform(df)
        proba = float(self.model.predict_proba(X_proc)[0, 1])
        return {
            "churn_prediction": int(proba >= self.threshold),
            "churn_probability": proba,
            "model_name": self.model_name,
            "threshold": self.threshold,
        }


def load_predictor(model_name: str = "random_forest") -> ChurnPredictor:
    model_dir = Path("models")
    metadata_path = model_dir / f"{model_name}_metadata.json"

    threshold = 0.43
    if metadata_path.exists():
        with open(metadata_path) as f:
            threshold = json.load(f)["threshold"]

    return ChurnPredictor(
        model_path=model_dir / f"{model_name}.joblib",
        preprocessor_path=model_dir / "preprocessor.joblib",
        threshold=threshold,
        model_name=model_name,
    )
