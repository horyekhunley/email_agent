"""Pydantic schemas for structured email representation and triage."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EmailHeader(BaseModel):
    """Lightweight metadata for an email message."""

    uid: str
    subject: str
    date: str
    sender: str
    seen: bool = False


class EmailDetail(EmailHeader):
    """Full email payload with bounded body preview."""

    body: str


class EmailTriageResult(BaseModel):
    """Structured triage assessment for an email."""

    uid: str
    category: Literal["urgent", "action_required", "meeting", "newsletter", "notification", "other"]
    priority: Literal["high", "medium", "low"]
    summary: str = Field(description="Concise 1-2 sentence summary of the email.")
    action_required: bool
    suggested_reply: str | None = Field(
        default=None,
        description="Optional short draft reply if a response is needed.",
    )
