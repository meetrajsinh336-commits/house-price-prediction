"""
House Price Prediction API — FastAPI application.

Endpoints:
  GET  /health       — Health check (model loaded, uptime)
  POST /predict      — Single house price prediction
  POST /predict/batch — Batch prediction (up to 100 houses)
  GET  /             — Welcome message (backwards compatibility)

WHY FastAPI:
  - Native Pydantic v2 validation (matches our schemas exactly)
  - Async by default (supports concurrent requests)
  - Automatic OpenAPI docs at /docs
  - Production-grade with uvicorn + gunicorn
"""
import logging
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import MODEL_PATH
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    HouseDataRequest,
    PredictionResponse,
)
from app.services.prediction import prediction_service

# =========================
# Logging
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("api")
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

# =========================
# App Initialization
# =========================
app = FastAPI(
    title="House Price Prediction API",
    description="Production-grade ML API for Ames Housing price estimation",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow all origins for development; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Startup timestamp
START_TIME = time.time()

# =========================
# Lifespan Events
# =========================


@app.on_event("startup")
async def startup():
    """Load the trained model on startup."""
    logger.info("Starting House Price Prediction API v1.0.0")
    success = prediction_service.load_model()
    if success:
        logger.info("Model loaded and ready for predictions")
    else:
        logger.warning(
            "Model NOT loaded — pipeline.joblib not found. "
            "Run 'python training/train.py' first."
        )


# =========================
# Routes
# =========================


@app.get("/", tags=["General"])
async def home():
    """Welcome endpoint (backwards compatibility)."""
    return {
        "message": "House Price Prediction API is running!",
        "docs": "/docs",
        "version": "1.0.0",
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health():
    """Health check — returns model status and uptime."""
    uptime_seconds = int(time.time() - START_TIME)
    return HealthResponse(
        status="healthy" if prediction_service.is_loaded else "degraded",
        model_loaded=prediction_service.is_loaded,
        model_path=str(MODEL_PATH),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(data: HouseDataRequest):
    """
    Predict house price from a single set of features.

    Accepts all 79 Ames Housing features. Only LotArea, OverallQual,
    YearBuilt, and GrLivArea are required; the rest have sensible defaults.
    """
    if not prediction_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Contact administrator.",
        )

    try:
        # Convert Pydantic model to dict, then predict
        input_dict = data.model_dump(by_alias=True)
        price = prediction_service.predict_from_dict(input_dict)

        return PredictionResponse(
            predicted_price=round(price, 2),
        )
    except Exception as e:
        logger.error("Prediction failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}",
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict house prices for multiple houses in a single request.

    Max batch size: 100 records. For larger datasets, send multiple requests.
    """
    if not prediction_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Contact administrator.",
        )

    if len(request.houses) > 100:
        raise HTTPException(
            status_code=422,
            detail="Batch size exceeds maximum of 100 records",
        )

    if len(request.houses) == 0:
        raise HTTPException(
            status_code=422,
            detail="Batch must contain at least 1 record",
        )

    try:
        records = [h.model_dump(by_alias=True) for h in request.houses]
        prices = prediction_service.predict_batch(records)

        return BatchPredictionResponse(
            predictions=[round(p, 2) for p in prices],
            count=len(prices),
        )
    except Exception as e:
        logger.error("Batch prediction failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}",
        )


# =========================
# Error Handlers
# =========================


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Catch-all for unhandled exceptions."""
    logger.error(
        "Unhandled error on %s %s: %s",
        request.method,
        request.url.path,
        exc,
        exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# =========================
# Entry Point
# =========================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
