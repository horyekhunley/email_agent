"""LangGraph-powered Email Agent package."""

from email_agent.config import Settings
from email_agent.graph import AgentState, build_graph, triage_email_structured
from email_agent.mailbox import EmailClient, ImapEmailClient, InMemoryEmailClient
from email_agent.schemas import EmailDetail, EmailHeader, EmailTriageResult

__all__ = [
    "AgentState",
    "EmailClient",
    "EmailDetail",
    "EmailHeader",
    "EmailTriageResult",
    "ImapEmailClient",
    "InMemoryEmailClient",
    "Settings",
    "build_graph",
    "triage_email_structured",
]
