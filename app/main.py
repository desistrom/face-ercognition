"""
main.py
-------
FastAPI application for the face recognition microservice.

Endpoints:
  POST /verify  — accept two face photos, return match result + confidence
  GET  /health  — liveness probe

Input  (POST /verify): multipart/form-data with fields:
  reference_photo (UploadFile) — face reference image
  check_in_photo  (UploadFile) — face image captured at check-in

Output (POST /verify):
  200  {"match": bool, "confidence": float}
  400  {"match": false, "confidence": 0.0, "error": str}   # no face detected
  500  {"error": str}                                        # unexpected error

Dependencies: fastapi, uvicorn, app.verifier, app.schemas
"""

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from app.schemas import ErrorResponse, VerifyResponse
from app.verifier import NoFaceDetectedError, verify_faces

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN001
    logger.info("Face recognition microservice starting up.")
    yield
    logger.info("Face recognition microservice shutting down.")


app = FastAPI(
    title="Face Recognition Microservice",
    description="Verifies whether two face photos belong to the same person.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
async def _save_upload(upload: UploadFile) -> str:
    """Persist an UploadFile to /tmp and return its absolute path."""
    suffix = os.path.splitext(upload.filename or "photo")[1] or ".jpg"
    path = f"/tmp/{uuid.uuid4().hex}{suffix}"
    content = await upload.read()
    with open(path, "wb") as fh:
        fh.write(content)
    return path


def _cleanup(*paths: str) -> None:
    """Delete temporary files, ignoring errors."""
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", summary="Liveness probe")
async def health() -> dict:
    return {"status": "ok"}


@app.post(
    "/verify",
    summary="Verify two face photos",
    response_model=VerifyResponse,
    responses={
        400: {"model": ErrorResponse, "description": "No face detected"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def verify(
    reference_photo: UploadFile = File(..., description="Reference face image"),
    check_in_photo: UploadFile = File(..., description="Check-in face image"),
) -> JSONResponse:
    ref_path: str = ""
    chk_path: str = ""
    start = time.perf_counter()

    try:
        # 1. Persist uploads to /tmp
        ref_path, chk_path = await asyncio.gather(
            _save_upload(reference_photo),
            _save_upload(check_in_photo),
        )

        # 2. Run blocking DeepFace call off the event loop
        result: dict = await asyncio.to_thread(verify_faces, ref_path, chk_path)

        elapsed = time.perf_counter() - start
        logger.info(
            "POST /verify | match=%s confidence=%.4f elapsed=%.3fs",
            result["match"],
            result["confidence"],
            elapsed,
        )

        return JSONResponse(status_code=200, content=result)

    except NoFaceDetectedError as exc:
        elapsed = time.perf_counter() - start
        logger.warning(
            "POST /verify | no face detected elapsed=%.3fs error=%s",
            elapsed,
            str(exc),
        )
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(error=str(exc)).model_dump(),
        )

    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - start
        logger.error(
            "POST /verify | internal error elapsed=%.3fs error=%s",
            elapsed,
            str(exc),
            exc_info=True,
        )
        # Never leak stack trace to the client
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error."},
        )

    finally:
        _cleanup(ref_path, chk_path)


# ---------------------------------------------------------------------------
# Entrypoint (for local dev without Docker)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "5000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
