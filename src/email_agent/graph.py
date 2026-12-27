"""LangGraph StateGraph definition with MemorySaver checkpointer and structured triage."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from email_agent.mailbox import EmailClient
from email_agent.schemas import EmailDetail, EmailTriageResult
from email_agent.tools import build_tools


class AgentState(TypedDict):
    """Conversation state tracked across LangGraph turns."""

    messages: Annotated[list[AnyMessage], add_messages]


def build_graph(
    model: BaseChatModel,
    client: EmailClient,
    *,
    require_confirmation: bool = True,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compile the LangGraph email assistant with tool calling and HITL support."""
    tools = build_tools(client, require_confirmation=require_confirmation)
    bound_model = model.bind_tools(tools)

    def llm_node(state: AgentState) -> dict[str, list[AnyMessage]]:
        response = bound_model.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("llm", llm_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "llm")
    builder.add_conditional_edges("llm", tools_condition)
    builder.add_edge("tools", "llm")

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def triage_email_structured(model: BaseChatModel, email: EmailDetail) -> EmailTriageResult:
    """Classify and summarize an email into a validated EmailTriageResult schema."""
    structured_model = model.with_structured_output(EmailTriageResult)
    messages = [
        SystemMessage(
            content=(
                "Triage the following email into category, priority, summary, action_required, "
                "and an optional concise suggested_reply."
            )
        ),
        HumanMessage(
            content=(
                f"UID: {email.uid}\n"
                f"From: {email.sender}\n"
                f"Date: {email.date}\n"
                f"Subject: {email.subject}\n\n"
                f"{email.body}"
            )
        ),
    ]
    result: Any = structured_model.invoke(messages)
    if isinstance(result, EmailTriageResult):
        return result
    return EmailTriageResult.model_validate(result)
