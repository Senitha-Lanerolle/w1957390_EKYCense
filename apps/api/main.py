from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from apps.api.routes.verify import router as verify_router
from apps.api.routes.cases import router as cases_router
from apps.api.routes.review import router as review_router
from packages.core.schemas.error import ErrorResponse
from packages.infra.config import settings
from packages.infra.logging import get_logger
from packages.data.db import init_db

logger = get_logger(__name__)

app = FastAPI(title=settings.APP_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all for untrapped exceptions."""
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected system error occurred.",
            details={"type": type(exc).__name__} if settings.ENV == "dev" else None
        ).model_dump()
    )


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError):
    """Specific handler for common operational errors."""
    err_str = str(exc)
    status_code = 500
    error_code = "RUNTIME_ERROR"

    if "Qdrant Backend Unavailable" in err_str or "SYSTEM_ERROR_TIMEOUT_QDRANT" in err_str:
        status_code = 503
        error_code = "SERVICE_UNAVAILABLE_QDRANT"
    
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            error_code=error_code,
            message=err_str,
        ).model_dump()
    )


@app.on_event("startup")
def on_startup():
    """Initialise database tables and run preflight checks on startup."""
    logger.info("Starting EKYCense API (ENV=%s, DEMO_MODE=%s)", settings.ENV, settings.DEMO_MODE)
    init_db()

    # Preflight diagnostics
    if settings.VERIFY_BACKEND == "qdrant_engine":
        logger.info("Preflight: Checking Qdrant connection to %s", settings.QDRANT_URL)
        from apps.api.verify_service import get_baseline_engine
        try:
            engine = get_baseline_engine()
            logger.info("Preflight: Qdrant Engine READY. Collection: %s", engine.collection_name)
        except Exception as exc:
            logger.error("Preflight: Qdrant Engine FAILED: %s", exc)
            if settings.DEMO_MODE:
                logger.warning("DEMO_MODE active: Continuing despite Qdrant failure, but verification requests will fail.")


@app.get("/")
def health():
    """Health check."""
    return {"app": settings.APP_NAME, "status": "ok"}


app.include_router(verify_router, prefix="/api/v1")
app.include_router(cases_router, prefix="/api/v1")
app.include_router(review_router, prefix="/api/v1")
