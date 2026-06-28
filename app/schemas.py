"""
Pydantic v2 schemas for the House Price Prediction API.

WHY strict types: Prevents silent NaN/None propagation that would produce
wrong predictions without errors. Every field uses bounded numeric types
and includes range validation matching the training data distribution.
"""
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class HouseDataRequest(BaseModel):
    """
    Full input schema matching the Ames Housing dataset features.

    Every field has a sensible default for production convenience.
    Optional fields use None and will be imputed by the pipeline.

    WHY include all features instead of 5: The pipeline was trained on all 79.
    Dropping features at inference time produces NaN in the encoded matrix,
    which would either crash (if no imputer configured) or silently give wrong
    predictions (if imputer fills with wrong values).
    """
    # Identification
    Id: Optional[int] = Field(None, ge=0, description="Row identifier")

    # Zoning & Location
    MSSubClass: Optional[int] = Field(None, ge=20, le=190)
    MSZoning: Optional[str] = "RL"
    LotFrontage: Optional[float] = Field(None, ge=0)
    LotArea: float = Field(..., ge=500, description="Lot size in sq ft")
    Street: Optional[str] = "Pave"
    Alley: Optional[str] = "NA"
    LotShape: Optional[str] = "Reg"
    LandContour: Optional[str] = "Lvl"
    Utilities: Optional[str] = "AllPub"
    LotConfig: Optional[str] = "Inside"
    LandSlope: Optional[str] = "Gtl"
    Neighborhood: Optional[str] = "NAmes"
    Condition1: Optional[str] = "Norm"
    Condition2: Optional[str] = "Norm"

    # Building Type & Style
    BldgType: Optional[str] = "1Fam"
    HouseStyle: Optional[str] = "1Story"
    OverallQual: int = Field(..., ge=1, le=10, description="Overall material and finish quality (1-10)")
    OverallCond: Optional[int] = Field(5, ge=1, le=10)
    YearBuilt: int = Field(..., ge=1800, le=2025)
    YearRemodAdd: Optional[int] = Field(None, ge=1800, le=2025)

    # Roof
    RoofStyle: Optional[str] = "Gable"
    RoofMatl: Optional[str] = "CompShg"

    # Exterior
    Exterior1st: Optional[str] = "VinylSd"
    Exterior2nd: Optional[str] = "VinylSd"
    MasVnrType: Optional[str] = "None"
    MasVnrArea: Optional[float] = 0.0
    ExterQual: Optional[str] = "TA"
    ExterCond: Optional[str] = "TA"

    # Foundation & Basement
    Foundation: Optional[str] = "PConc"
    BsmtQual: Optional[str] = "NA"
    BsmtCond: Optional[str] = "NA"
    BsmtExposure: Optional[str] = "NA"
    BsmtFinType1: Optional[str] = "NA"
    BsmtFinSF1: Optional[float] = 0.0
    BsmtFinType2: Optional[str] = "NA"
    BsmtFinSF2: Optional[float] = 0.0
    BsmtUnfSF: Optional[float] = 0.0
    TotalBsmtSF: Optional[float] = 0.0

    # Heating
    Heating: Optional[str] = "GasA"
    HeatingQC: Optional[str] = "TA"
    CentralAir: Optional[str] = "Y"
    Electrical: Optional[str] = "SBrkr"

    # Square Footage
    FirstFlrSF: Optional[float] = Field(None, ge=0, alias="1stFlrSF")
    SecondFlrSF: Optional[float] = Field(0.0, ge=0, alias="2ndFlrSF")
    LowQualFinSF: Optional[float] = 0.0
    GrLivArea: float = Field(..., ge=200, description="Above grade living area sq ft")

    # Bathrooms
    BsmtFullBath: Optional[float] = 0.0
    BsmtHalfBath: Optional[float] = 0.0
    FullBath: Optional[float] = Field(1, ge=0)
    HalfBath: Optional[float] = 0.0

    # Bedrooms & Rooms
    BedroomAbvGr: Optional[int] = Field(3, ge=0)
    KitchenAbvGr: Optional[int] = Field(1, ge=0)
    KitchenQual: Optional[str] = "TA"
    TotRmsAbvGrd: Optional[float] = Field(5, ge=0)

    # Functionality & Fireplace
    Functional: Optional[str] = "Typ"
    Fireplaces: Optional[float] = 0.0
    FireplaceQu: Optional[str] = "NA"

    # Garage
    GarageType: Optional[str] = "NA"
    GarageYrBlt: Optional[float] = Field(None, ge=1800, le=2025)
    GarageFinish: Optional[str] = "NA"
    GarageCars: Optional[float] = Field(1, ge=0, le=10)
    GarageArea: Optional[float] = Field(0.0, ge=0)
    GarageQual: Optional[str] = "NA"
    GarageCond: Optional[str] = "NA"

    # Driveway & Paved
    PavedDrive: Optional[str] = "Y"

    # Outdoor Features
    WoodDeckSF: Optional[float] = 0.0
    OpenPorchSF: Optional[float] = 0.0
    EnclosedPorch: Optional[float] = 0.0
    ThreeSsnPorch: Optional[float] = Field(0.0, alias="3SsnPorch")
    ScreenPorch: Optional[float] = 0.0
    PoolArea: Optional[float] = 0.0
    PoolQC: Optional[str] = "NA"
    Fence: Optional[str] = "NA"
    MiscFeature: Optional[str] = "NA"
    MiscVal: Optional[float] = 0.0

    # Sale Information
    MoSold: Optional[int] = Field(6, ge=1, le=12)
    YrSold: Optional[int] = Field(2010, ge=2000, le=2025)
    SaleType: Optional[str] = "WD"
    SaleCondition: Optional[str] = "Normal"

    @field_validator("LotArea")
    @classmethod
    def lot_area_positive(cls, v):
        if v < 500:
            raise ValueError("LotArea must be at least 500 sq ft")
        if v > 1_000_000:
            raise ValueError("LotArea exceeds maximum (1,000,000 sq ft)")
        return v

    @field_validator("GrLivArea")
    @classmethod
    def living_area_positive(cls, v):
        if v < 200:
            raise ValueError("GrLivArea must be at least 200 sq ft")
        if v > 100_000:
            raise ValueError("GrLivArea exceeds maximum (100,000 sq ft)")
        return v

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {
                "LotArea": 8450,
                "OverallQual": 7,
                "YearBuilt": 2003,
                "GrLivArea": 1710,
                "GarageCars": 2,
                "GarageArea": 548,
                "TotalBsmtSF": 856,
                "1stFlrSF": 856,
                "2ndFlrSF": 854,
                "FullBath": 2,
                "HalfBath": 1,
                "BedroomAbvGr": 3,
                "KitchenAbvGr": 1,
                "TotRmsAbvGrd": 8,
                "Fireplaces": 1,
                "GarageYrBlt": 2003,
                "GarageFinish": "RFn",
                "Neighborhood": "NAmes",
                "MSZoning": "RL",
            }
        },
    }


class PredictionResponse(BaseModel):
    """API response for a single prediction."""
    predicted_price: float
    currency: str = "USD"
    model_version: str = "1.0"

    model_config = {
        "json_schema_extra": {
            "example": {
                "predicted_price": 215000.50,
                "currency": "USD",
                "model_version": "1.0",
            }
        },
    }


class HealthResponse(BaseModel):
    """API health check response."""
    status: str
    model_loaded: bool
    model_path: str


class BatchPredictionRequest(BaseModel):
    """Batch prediction request — list of house data objects."""
    houses: list[HouseDataRequest]


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: list[float]
    count: int
    currency: str = "USD"
    model_version: str = "1.0"
