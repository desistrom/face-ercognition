"""
schemas.py
----------
Pydantic response models for the face recognition microservice.

Output:
  - VerifyResponse: returned on successful /verify (HTTP 200)
  - ErrorResponse:  returned on face-not-found (HTTP 400) or internal error (HTTP 500)

Dependencies: pydantic
"""

from pydantic import BaseModel, Field


class VerifyResponse(BaseModel):
    """Successful face verification result."""

    match: bool = Field(..., description="True if both photos belong to the same person.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Raw similarity score in range [0.0, 1.0]. Threshold decisions are made by the caller.",
    )


class ErrorResponse(BaseModel):
    """Error response returned on 400 (no face detected) or 500 (internal error)."""

    match: bool = Field(default=False)
    confidence: float = Field(default=0.0)
    error: str = Field(..., description="Human-readable error message.")
