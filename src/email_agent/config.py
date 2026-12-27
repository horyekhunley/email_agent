"""Configuration and environment validation for Email Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    imap_host: str = ""
    imap_folder: str = "INBOX"
    imap_user: str = ""
    imap_password: str = ""
    chat_model: str = "qwen3:latest"
    model_provider: str = "ollama"

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings from `.env` and process environment."""
        load_dotenv(override=False)
        return cls(
            imap_host=os.getenv("IMAP_HOST", "").strip(),
            imap_folder=os.getenv("IMAP_FOLDER", "INBOX").strip() or "INBOX",
            imap_user=os.getenv("IMAP_USER", "").strip(),
            imap_password=os.getenv("IMAP_PASSWORD", "").strip(),
            chat_model=os.getenv("CHAT_MODEL", "qwen3:latest").strip() or "qwen3:latest",
            model_provider=os.getenv("MODEL_PROVIDER", "ollama").strip() or "ollama",
        )

    def missing_imap_vars(self) -> list[str]:
        """Return names of any missing IMAP configuration variables."""
        checks = {
            "IMAP_HOST": self.imap_host,
            "IMAP_USER": self.imap_user,
            "IMAP_PASSWORD": self.imap_password,
        }
        return [name for name, value in checks.items() if not value]
