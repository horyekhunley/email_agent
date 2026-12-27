"""Interactive CLI entrypoint for Email Agent (supports --demo and HITL approval)."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from email_agent.config import Settings
from email_agent.graph import build_graph
from email_agent.mailbox import EmailClient, ImapEmailClient, InMemoryEmailClient


SYSTEM_PROMPT = (
    "You are an email assistant that helps users manage their inbox. "
    "You can list unread emails, read emails, search emails, and mark emails as read. "
    "Always summarize clearly and cite email UIDs."
)


def _create_client(settings: Settings, demo: bool) -> EmailClient:
    if demo:
        return InMemoryEmailClient()
    return ImapEmailClient(settings)


def run_cli(demo: bool = False) -> None:
    settings = Settings.from_env()
    try:
        client = _create_client(settings, demo=demo)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        print("Tip: run with `python main.py --demo` to try the in-memory sample inbox.")
        raise SystemExit(1)

    model = init_chat_model(settings.chat_model, model_provider=settings.model_provider)
    graph = build_graph(model, client, require_confirmation=True)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    mode_label = "Demo Inbox" if demo else f"IMAP ({settings.imap_user})"
    print(f"Email Agent [{mode_label}] — model: {settings.chat_model}")
    print("Type a request or 'exit' to quit.\n")

    first_turn = True
    while True:
        try:
            user_input = input(">> ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            messages = (
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]
                if first_turn
                else [HumanMessage(content=user_input)]
            )
            first_turn = False
            result = graph.invoke({"messages": messages}, config=config)

            while "__interrupt__" in result:
                payload = result["__interrupt__"][0].value
                prompt = payload.get("prompt", "Approve action?")
                approval = input(f"[Approval Required] {prompt} [y/N]: ").strip()
                result = graph.invoke(Command(resume=approval), config=config)

            print(f"\nAssistant: {result['messages'][-1].content}\n")
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as exc:
            print(f"\nError: {exc}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph Email Assistant")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use an in-memory sample inbox instead of connecting to an IMAP server",
    )
    args = parser.parse_args()
    run_cli(demo=args.demo)


if __name__ == "__main__":
    main()
