from pathlib import Path

DATA_PATH = Path("notebook/Ecomm.xlsx")
MODEL_DIR = Path("models")

MLFLOW_EXPERIMENT = "churn-prediction"
MLFLOW_TRACKING_URI = "sqlite:///mlruns/mlflow.db"

# Imputation strategy groupings — must match column names in the Excel exactly
NUMERICAL_COLS_MEDIAN = ["Tenure", "WarehouseToHome", "DaySinceLastOrder"]
NUMERICAL_COLS_MEAN = ["OrderAmountHikeFromlastYear"]
NUMERICAL_COLS_MODE = ["HourSpendOnApp", "CouponUsed"]
NUMERICAL_COLS_ORDER_COUNT = ["OrderCount"]
# Integer-coded categoricals that must be OHE'd (not treated as continuous numbers)
CATEGORICAL_COLS_INT = ["CityTier"]

TARGET_COL = "Churn"
DROP_COLS = ["CustomerID"]

RF_PARAMS: dict = {"random_state": 42, "n_estimators": 100}
XGB_PARAMS: dict = {"random_state": 42, "eval_metric": "logloss"}

# Max fraction of current precision we allow to drop when tuning threshold for recall
PRECISION_LOSS_MAX = 0.04

TEST_SIZE = 0.2
RANDOM_STATE = 42
