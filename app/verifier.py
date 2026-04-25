"""
verifier.py
-----------
Core face verification logic using DeepFace.

Input:
  - reference_path (str): absolute path to the reference image saved in /tmp
  - check_in_path   (str): absolute path to the check-in image saved in /tmp

Output:
  - dict: {"match": bool, "confidence": float}
  - Raises NoFaceDetectedError when either image contains no detectable face.
  - Raises RuntimeError for all other unexpected failures.

Model choice: Facenet512
  Facenet512 consistently outperforms VGG-Face on LFW and IJB-C benchmarks
  (~99.6 % LFW accuracy vs ~98.9 % for VGG-Face) while remaining practical
  to run on CPU inside a container.  VGG-Face is larger (~550 MB) with lower
  accuracy, so Facenet512 is the clear winner for this use-case.

Dependencies: deepface, opencv-python-headless, tensorflow (pulled by deepface)
"""

import logging
import os
from typing import Any

from deepface import DeepFace

logger = logging.getLogger(__name__)

# Read from env so docker-compose / Kubernetes can override without rebuilding.
MODEL_NAME: str = os.getenv("MODEL_NAME", "Facenet512")
DETECTOR_BACKEND: str = os.getenv("DETECTOR_BACKEND", "opencv")


class NoFaceDetectedError(Exception):
    """Raised when at least one of the supplied images has no detectable face."""


def _cosine_distance_to_confidence(distance: float, threshold: float) -> float:
    """
    Convert a DeepFace cosine distance to a [0.0, 1.0] confidence score.

    DeepFace returns a raw distance (lower = more similar).  We invert it so
    that higher output = higher similarity, then clamp to [0, 1].

    A distance of 0.0 → confidence 1.0 (identical)
    A distance ≥ 1.0 → confidence 0.0 (completely dissimilar)
    """
    confidence = max(0.0, min(1.0, 1.0 - distance))
    return round(confidence, 6)


def verify_faces(reference_path: str, check_in_path: str) -> dict[str, Any]:
    """
    Compare two face images and return a verification result.

    Parameters
    ----------
    reference_path : str
        Path to the reference photo (stored temporarily in /tmp).
    check_in_path : str
        Path to the check-in photo (stored temporarily in /tmp).

    Returns
    -------
    dict
        {"match": bool, "confidence": float}

    Raises
    ------
    NoFaceDetectedError
        If no face is detected in either image.
    RuntimeError
        For any other DeepFace / model failure.
    """
    try:
        result: dict[str, Any] = DeepFace.verify(
            img1_path=reference_path,
            img2_path=check_in_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            # enforce_detection=True makes DeepFace raise ValueError when no
            # face is found — we translate that into NoFaceDetectedError below.
            enforce_detection=True,
            # align=True improves accuracy slightly at negligible cost.
            align=True,
            # distance_metric must be consistent with the confidence formula.
            distance_metric="cosine",
        )
    except ValueError as exc:
        # DeepFace raises ValueError with a message containing "Face could not
        # be detected" when enforce_detection=True and no face is found.
        msg = str(exc).lower()
        if "face could not be detected" in msg or "no face" in msg:
            raise NoFaceDetectedError("No face detected in photo.") from exc
        raise RuntimeError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(str(exc)) from exc

    distance: float = float(result.get("distance", 1.0))
    threshold: float = float(result.get("threshold", 0.4))
    match: bool = bool(result.get("verified", False))
    confidence: float = _cosine_distance_to_confidence(distance, threshold)

    logger.debug(
        "verify_faces | model=%s detector=%s distance=%.4f threshold=%.4f "
        "match=%s confidence=%.4f",
        MODEL_NAME,
        DETECTOR_BACKEND,
        distance,
        threshold,
        match,
        confidence,
    )

    return {"match": match, "confidence": confidence}
