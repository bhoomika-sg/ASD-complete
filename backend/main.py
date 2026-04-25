from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

try:
    from .model import LoadedModel, load_trained_model, predict_image
    from .utils import InvalidImageError, preprocess_image
except ImportError:  # pragma: no cover - allows running from backend/ directly
    from model import LoadedModel, load_trained_model, predict_image
    from utils import InvalidImageError, preprocess_image

BACKEND_DIR = Path(__file__).resolve().parent
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def resolve_model_path() -> Path:
    preferred_names = [
        "model.pth",
        "vit_asd_best.pth",
    ]

    for file_name in preferred_names:
        candidate = BACKEND_DIR / file_name
        if candidate.exists():
            return candidate

    available_models = sorted(BACKEND_DIR.glob("*.pth"))
    if len(available_models) == 1:
        return available_models[0]

    return BACKEND_DIR / "model.pth"


MODEL_PATH = resolve_model_path()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_bundle = None
    app.state.model_error = None

    try:
        app.state.model_bundle = load_trained_model(MODEL_PATH)
    except Exception as exc:  # pragma: no cover - startup safety path
        app.state.model_error = str(exc)

    yield


app = FastAPI(
    title="ASD Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    model_bundle = getattr(app.state, "model_bundle", None)
    model_error = getattr(app.state, "model_error", None)

    return {
        "message": "ASD Detection API is running.",
        "model_loaded": bool(model_bundle),
        "architecture": getattr(model_bundle, "architecture", None),
        "model_path": MODEL_PATH.name,
        "health_url": "/health",
        "docs_url": "/docs",
        "detail": model_error,
    }


@app.get("/health")
def health_check():
    model_bundle = getattr(app.state, "model_bundle", None)
    model_error = getattr(app.state, "model_error", None)

    return {
        "status": "ready" if model_bundle else "error",
        "model_loaded": bool(model_bundle),
        "model_path": str(MODEL_PATH.name),
        "architecture": getattr(model_bundle, "architecture", None),
        "detail": model_error,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    model_bundle: LoadedModel | None = getattr(app.state, "model_bundle", None)
    model_error: str | None = getattr(app.state, "model_error", None)

    if model_bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=model_error or "Model is not available. Check the backend/model.pth file.",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a valid image file.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        input_tensor = preprocess_image(image_bytes, input_size=model_bundle.input_size)
        prediction, confidence = predict_image(input_tensor, model_bundle)
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc
    except Exception as exc:  # pragma: no cover - unexpected runtime failure
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected inference error: {exc}",
        ) from exc

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
    }
