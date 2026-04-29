from typing import Optional
from pydantic import BaseModel, ConfigDict


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(
        alias_generator=lambda name: name.lower(),
        populate_by_name=True,
    )

    # Numerical — median imputed
    Tenure: Optional[float] = None
    WarehouseToHome: Optional[float] = None
    DaySinceLastOrder: Optional[float] = None

    # Numerical — mean imputed
    OrderAmountHikeFromlastYear: Optional[float] = None

    # Numerical — mode imputed
    HourSpendOnApp: Optional[float] = None
    CouponUsed: Optional[float] = None

    # Numerical — mean imputed then rounded
    OrderCount: Optional[float] = None

    # Remaining numericals — mean imputed
    NumberOfDeviceRegistered: Optional[int] = None
    SatisfactionScore: Optional[int] = None
    NumberOfAddress: Optional[int] = None
    Complain: Optional[int] = None
    CashbackAmount: Optional[float] = None
    CityTier: Optional[int] = None

    # Categorical — OHE encoded
    PreferredLoginDevice: Optional[str] = None
    PreferredPaymentMode: Optional[str] = None
    Gender: Optional[str] = None
    PreferedOrderCat: Optional[str] = None
    MaritalStatus: Optional[str] = None


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    model_name: str
    threshold: float
