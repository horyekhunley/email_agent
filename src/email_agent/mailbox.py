"""IMAP mailbox client and in-memory demo client."""

from __future__ import annotations

from typing import Protocol

from imap_tools import AND, MailBox

from email_agent.config import Settings
from email_agent.schemas import EmailDetail, EmailHeader


class EmailClient(Protocol):
    """Abstract interface for inbox operations."""

    def list_unread(self) -> list[EmailHeader]: ...
    def read_email(self, uid: str, max_chars: int = 2000) -> EmailDetail | None: ...
    def search_emails(self, query: str, limit: int = 10) -> list[EmailHeader]: ...
    def mark_as_read(self, uid: str) -> bool: ...


class ImapEmailClient:
    """IMAP implementation backed by imap-tools."""

    def __init__(self, settings: Settings) -> None:
        missing = settings.missing_imap_vars()
        if missing:
            raise ValueError(f"Missing required IMAP environment variables: {', '.join(missing)}")
        self._settings = settings

    def _mailbox(self) -> MailBox:
        mailbox = MailBox(self._settings.imap_host)
        return mailbox.login(
            self._settings.imap_user,
            self._settings.imap_password,
            initial_folder=self._settings.imap_folder,
        )

    def list_unread(self) -> list[EmailHeader]:
        with self._mailbox() as mailbox:
            messages = list(mailbox.fetch(criteria=AND(seen=False), headers_only=True, mark_seen=False))
        return [
            EmailHeader(
                uid=str(msg.uid),
                subject=msg.subject or "(no subject)",
                date=msg.date.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                sender=msg.from_,
                seen=False,
            )
            for msg in messages
        ]

    def read_email(self, uid: str, max_chars: int = 2000) -> EmailDetail | None:
        with self._mailbox() as mailbox:
            msg = next(mailbox.fetch(AND(uid=uid), mark_seen=False), None)
        if msg is None:
            return None
        content = (msg.text or msg.html or "").strip()
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        return EmailDetail(
            uid=str(msg.uid),
            subject=msg.subject or "(no subject)",
            date=msg.date.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
            sender=msg.from_,
            seen="\\Seen" in (msg.flags or ()),
            body=content,
        )

    def search_emails(self, query: str, limit: int = 10) -> list[EmailHeader]:
        with self._mailbox() as mailbox:
            messages = list(mailbox.fetch(AND(text=query), headers_only=True, mark_seen=False, limit=limit))
        return [
            EmailHeader(
                uid=str(msg.uid),
                subject=msg.subject or "(no subject)",
                date=msg.date.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                sender=msg.from_,
                seen="\\Seen" in (msg.flags or ()),
            )
            for msg in messages
        ]

    def mark_as_read(self, uid: str) -> bool:
        with self._mailbox() as mailbox:
            existing = next(mailbox.fetch(AND(uid=uid), headers_only=True, mark_seen=False), None)
            if existing is None:
                return False
            mailbox.flag(uid, "\\Seen", True)
        return True


class InMemoryEmailClient:
    """In-memory inbox for local demos and automated tests without an IMAP server."""

    def __init__(self, emails: list[EmailDetail] | None = None) -> None:
        items = emails if emails is not None else default_demo_emails()
        self._emails: dict[str, EmailDetail] = {item.uid: item.model_copy() for item in items}

    def list_unread(self) -> list[EmailHeader]:
        return [
            EmailHeader(**item.model_dump(exclude={"body"}))
            for item in self._emails.values()
            if not item.seen
        ]

    def read_email(self, uid: str, max_chars: int = 2000) -> EmailDetail | None:
        item = self._emails.get(str(uid))
        if item is None:
            return None
        body = item.body[:max_chars] + ("..." if len(item.body) > max_chars else "")
        return item.model_copy(update={"body": body})

    def search_emails(self, query: str, limit: int = 10) -> list[EmailHeader]:
        needle = query.casefold().strip()
        matches = [
            EmailHeader(**item.model_dump(exclude={"body"}))
            for item in self._emails.values()
            if needle in item.subject.casefold()
            or needle in item.body.casefold()
            or needle in item.sender.casefold()
        ]
        return matches[:limit]

    def mark_as_read(self, uid: str) -> bool:
        item = self._emails.get(str(uid))
        if item is None:
            return False
        self._emails[str(uid)] = item.model_copy(update={"seen": True})
        return True


def default_demo_emails() -> list[EmailDetail]:
    """Return a realistic sample inbox for --demo mode."""
    return [
        EmailDetail(
            uid="101",
            subject="Action Required: Production DB Backup Alert",
            date="2026-12-27 08:15:00",
            sender="alerts@infra.example.com",
            seen=False,
            body=(
                "Nightly snapshot for prod-analytics-db completed with 1 warning: "
                "retention policy cleanup skipped 2 expired snapshots. Please confirm "
                "whether to purge snapshots older than 30 days before 17:00 UTC."
            ),
        ),
        EmailDetail(
            uid="102",
            subject="Interview Availability: Senior AI Engineer",
            date="2026-12-27 09:40:00",
            sender="recruiting@acme-ai.example.com",
            seen=False,
            body=(
                "Hi Mahbub, we enjoyed reviewing your Road Risk Explorer project. "
                "Are you available Tuesday or Wednesday at 14:00 GMT for a 45-minute "
                "technical deep dive on RAG evaluation and agent workflows?"
            ),
        ),
        EmailDetail(
            uid="103",
            subject="Weekly AI Engineering Digest #42",
            date="2026-12-26 18:00:00",
            sender="newsletter@aidigest.example.com",
            seen=False,
            body=(
                "This week: LangGraph human-in-the-loop patterns, structured outputs "
                "for tool calling, and benchmarking local Qwen models with Ollama."
            ),
        ),
    ]
