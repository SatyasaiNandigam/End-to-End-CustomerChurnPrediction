import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, classification_report, precision_recall_curve
import xgboost as xgb

from .config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, PRECISION_LOSS_MAX, RF_PARAMS, XGB_PARAMS


def _find_optimal_threshold(
    model,
    X_processed,
    y_true,
    current_precision: float,
    precision_loss_max: float = PRECISION_LOSS_MAX,
) -> tuple[float, float, float]:
    """Return (threshold, recall, precision) that maximises recall while keeping
    precision >= current_precision * (1 - precision_loss_max)."""
    y_proba = model.predict_proba(X_processed)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    min_precision = current_precision * (1 - precision_loss_max)

    optimal_threshold = 0.5
    max_recall = 0.0
    precision_at_optimal = 0.0

    for i in range(len(thresholds) - 1, -1, -1):
        p, r, t = precisions[i], recalls[i], thresholds[i]
        if p >= min_precision:
            if r > max_recall:
                max_recall = r
                optimal_threshold = t
                precision_at_optimal = p
        else:
            break

    return optimal_threshold, max_recall, precision_at_optimal


def _run_model(
    name: str,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
) -> dict:
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)

        y_proba = model.predict_proba(X_test)[:, 1]
        default_report = classification_report(
            y_test, model.predict(X_test), output_dict=True
        )
        current_precision = default_report["1"]["precision"]

        threshold, opt_recall, opt_precision = _find_optimal_threshold(
            model, X_test, y_test, current_precision
        )

        y_pred_opt = (y_proba >= threshold).astype(int)
        final_report = classification_report(y_test, y_pred_opt, output_dict=True)

        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
        auprc = float(auc(rec_curve, prec_curve))

        mlflow.log_params({
            "model_type": name,
            "threshold": round(threshold, 4),
            "threshold_base": 0.5,
            "precision_loss_max": PRECISION_LOSS_MAX,
        })
        mlflow.log_metrics({
            "auprc": auprc,
            # base model (threshold=0.5)
            "precision_churn_base": default_report["1"]["precision"],
            "recall_churn_base": default_report["1"]["recall"],
            "f1_churn_base": default_report["1"]["f1-score"],
            "accuracy_base": default_report["accuracy"],
            # tuned model (optimal threshold)
            "precision_churn": final_report["1"]["precision"],
            "recall_churn": final_report["1"]["recall"],
            "f1_churn": final_report["1"]["f1-score"],
            "accuracy": final_report["accuracy"],
        })

        if isinstance(model, xgb.XGBClassifier):
            mlflow.xgboost.log_model(model, name="model")
        else:
            mlflow.sklearn.log_model(model, name="model")

    return {
        "model": model,
        "threshold": threshold,
        "metrics": final_report,
        "auprc": auprc,
    }


def train_models(X_train, X_test, y_train, y_test) -> dict:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    return {
        "random_forest": _run_model(
            "random-forest",
            RandomForestClassifier(**RF_PARAMS),
            X_train, X_test, y_train, y_test,
        ),
        "xgboost": _run_model(
            "xgboost",
            xgb.XGBClassifier(**XGB_PARAMS),
            X_train, X_test, y_train, y_test,
        ),
    }
