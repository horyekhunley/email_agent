"""LangChain tools for inbox inspection and HITL-protected mutations."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool
from langgraph.types import interrupt

from email_agent.mailbox import EmailClient


def _is_approved(decision: Any) -> bool:
    if isinstance(decision, bool):
        return decision
    if isinstance(decision, dict):
        return decision.get("approved") is True
    if isinstance(decision, str):
        return decision.strip().lower() in {"y", "yes", "true", "approve", "approved"}
    return False


def build_tools(client: EmailClient, *, require_confirmation: bool = True) -> list[Any]:
    """Create inbox tools bound to an EmailClient instance."""

    @tool
    def list_unread_emails() -> str:
        """Return JSON listing every unread email's UID, subject, date, and sender."""
        unread = client.list_unread()
        if not unread:
            return "No unread emails."
        return json.dumps({"emails": [item.model_dump() for item in unread]})

    @tool
    def read_email(uid: str) -> str:
        """Read the full subject, sender, date, and body preview for an email UID."""
        email = client.read_email(str(uid))
        if email is None:
            return f"Could not find email {uid}."
        return json.dumps(email.model_dump())

    @tool
    def search_emails(query: str, limit: int = 10) -> str:
        """Search emails by keyword across subject, sender, and body."""
        matches = client.search_emails(query, limit=max(1, min(limit, 100)))
        if not matches:
            return f"No emails matched '{query}'."
        return json.dumps({"emails": [item.model_dump() for item in matches]})

    @tool
    def mark_email_as_read(uid: str) -> str:
        """Mark the email with the given UID as read (requires human approval when enabled)."""
        if require_confirmation:
            decision = interrupt(
                {
                    "action": "mark_email_as_read",
                    "uid": str(uid),
                    "prompt": f"Approve marking email {uid} as read?",
                }
            )
            if not _is_approved(decision):
                return f"Cancelled: email {uid} was not marked as read."

        updated = client.mark_as_read(str(uid))
        if not updated:
            return f"Could not find email {uid}."
        return f"Email {uid} marked as read."

    return [list_unread_emails, read_email, search_emails, mark_email_as_read]
