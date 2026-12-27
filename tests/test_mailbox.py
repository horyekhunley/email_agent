import pytest

from email_agent.config import Settings
from email_agent.mailbox import ImapEmailClient, InMemoryEmailClient


def test_settings_missing_imap_vars():
    settings = Settings(imap_host="imap.example.com", imap_user="", imap_password="")
    assert settings.missing_imap_vars() == ["IMAP_USER", "IMAP_PASSWORD"]


def test_imap_client_requires_credentials():
    with pytest.raises(ValueError, match="IMAP_HOST"):
        ImapEmailClient(Settings())


def test_in_memory_client_lifecycle():
    client = InMemoryEmailClient()
    unread = client.list_unread()
    assert len(unread) == 3

    detail = client.read_email("101", max_chars=40)
    assert detail is not None
    assert detail.body.endswith("...")
    assert client.read_email("999") is None

    matches = client.search_emails("Road Risk Explorer")
    assert [m.uid for m in matches] == ["102"]

    assert client.mark_as_read("101") is True
    assert client.mark_as_read("999") is False
    assert [m.uid for m in client.list_unread()] == ["102", "103"]


def test_imap_mark_as_read_passes_uid_to_flag(monkeypatch):
    flagged = []

    class FakeMailbox:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def fetch(self, *args, **kwargs):
            return iter([object()])

        def flag(self, uid, flag_name, value):
            flagged.append((uid, flag_name, value))

    client = ImapEmailClient(
        Settings(imap_host="imap.example.com", imap_user="u", imap_password="p")
    )
    monkeypatch.setattr(client, "_mailbox", lambda: FakeMailbox())

    assert client.mark_as_read("42") is True
    assert flagged == [("42", "\\Seen", True)]
