from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from email_agent.graph import build_graph, triage_email_structured
from email_agent.mailbox import InMemoryEmailClient
from email_agent.schemas import EmailTriageResult


class FakeToolChatModel(BaseChatModel):
    """Deterministic chat model for testing LangGraph tool loops and HITL."""

    responses: list[AIMessage]
    _idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self.responses[self._idx]
        self._idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolChatModel":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        return RunnableLambda(
            lambda _msgs: {
                "uid": "101",
                "category": "urgent",
                "priority": "high",
                "summary": "Backup retention policy warning requires confirmation.",
                "action_required": True,
                "suggested_reply": "Please purge snapshots older than 30 days.",
            }
        )


def test_graph_lists_unread_emails():
    client = InMemoryEmailClient()
    model = FakeToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "list_unread_emails", "args": {}}],
            ),
            AIMessage(content="You have 3 unread emails (UIDs 101, 102, 103)."),
        ]
    )
    graph = build_graph(model, client, require_confirmation=True)
    result = graph.invoke(
        {"messages": [HumanMessage(content="List my unread emails")]},
        config={"configurable": {"thread_id": "t-list"}},
    )
    assert "3 unread emails" in result["messages"][-1].content


def test_graph_hitl_approval_marks_email_read():
    client = InMemoryEmailClient()
    model = FakeToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_1", "name": "mark_email_as_read", "args": {"uid": "101"}}
                ],
            ),
            AIMessage(content="Marked email 101 as read."),
        ]
    )
    graph = build_graph(model, client, require_confirmation=True)
    config = {"configurable": {"thread_id": "t-approve"}}

    paused = graph.invoke(
        {"messages": [HumanMessage(content="Mark email 101 as read")]},
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["uid"] == "101"

    resumed = graph.invoke(Command(resume="yes"), config=config)
    assert "101" in resumed["messages"][-1].content
    assert "101" not in [m.uid for m in client.list_unread()]


def test_graph_hitl_rejection_keeps_email_unread():
    client = InMemoryEmailClient()
    model = FakeToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_1", "name": "mark_email_as_read", "args": {"uid": "102"}}
                ],
            ),
            AIMessage(content="Cancelled marking email 102 as read."),
        ]
    )
    graph = build_graph(model, client, require_confirmation=True)
    config = {"configurable": {"thread_id": "t-reject"}}

    paused = graph.invoke(
        {"messages": [HumanMessage(content="Mark email 102 as read")]},
        config=config,
    )
    assert "__interrupt__" in paused

    resumed = graph.invoke(Command(resume="no"), config=config)
    assert "Cancelled" in resumed["messages"][-1].content
    assert "102" in [m.uid for m in client.list_unread()]


def test_triage_email_structured():
    client = InMemoryEmailClient()
    email = client.read_email("101")
    assert email is not None
    model = FakeToolChatModel(responses=[])
    triage = triage_email_structured(model, email)
    assert isinstance(triage, EmailTriageResult)
    assert triage.priority == "high"
    assert triage.action_required is True


def test_approval_requires_literal_boolean_for_dict():
    from email_agent.tools import _is_approved

    assert _is_approved({"approved": True})
    assert not _is_approved({"approved": "false"})
    assert not _is_approved({"approved": 1})
