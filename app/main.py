"""FastAPI application entry point for Face Verification API."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.core.model_loader import initialize_model, is_model_loaded

# Set environment variables before anything else
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Handles startup and shutdown events.
    """
    # Startup
    logger = setup_logging()
    logger.info("Starting Face Verification API...")

    # Ensure model is initialized at startup.
    # If Gunicorn preload already loaded it, this is a no-op.
    if not is_model_loaded():
        try:
            initialize_model()
            logger.info("Model initialization complete")
        except Exception as e:
            # Don't crash the server; /verify will return 503 until ready.
            logger.error(f"Model initialization failed: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Face Verification API...")


def create_app() -> FastAPI:
    """
    Application factory.
    Creates and configures the FastAPI application.
    """
    settings = get_settings()
    
    app = FastAPI(
        title=settings.API_TITLE,
        version=settings.API_VERSION,
        description="CPU-optimized facial verification API using InsightFace and ONNX Runtime",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json"
    )

    # Swagger alias (some deployments expect /swagger)
    @app.get("/swagger", include_in_schema=False)
    @app.get("/swagger/", include_in_schema=False)
    async def swagger_alias():
        return RedirectResponse(url="/docs")
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include API routes
    app.include_router(
        router,
        prefix=settings.API_PREFIX,
        tags=["Face Verification"]
    )

    # Ensure error responses are NOT nested under "detail"
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        if isinstance(exc.detail, dict):
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error_code": "HTTP_ERROR", "message": str(exc.detail)},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        field_errors = []
        for err in exc.errors():
            field_errors.append(
                {
                    "loc": err.get("loc"),
                    "msg": err.get("msg"),
                    "type": err.get("type"),
                }
            )
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "VALIDATION_ERROR",
                "message": "Request validation error",
                "field_errors": field_errors,
            },
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger = get_logger()
        logger.error(f"Unhandled exception: {str(exc)}")
        return JSONResponse(
            status_code=500,
            content={"error_code": "INTERNAL_ERROR", "message": "An unexpected error occurred"},
        )
    
    return app


# Create application instance
app = create_app()

# Preload model as early as possible.
# With Gunicorn `preload_app = True`, this runs in the master process before forking,
# enabling copy-on-write memory sharing across workers.
try:
    setup_logging()
    initialize_model()
except Exception:
    # Let the app start and surface readiness via /health (503 until loaded)
    # so orchestration can retry.
    pass
