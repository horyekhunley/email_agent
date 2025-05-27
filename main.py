import os
import json

from typing import TypedDict

from dotenv import load_dotenv
from imap_tools import MailBox, AND

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END

load_dotenv()

IMAP_HOST = os.getenv("IMAP_HOST")
IMAP_FOLDER = os.getenv("IMAP_FOLDER", "INBOX")  # Use INBOX as default
IMAP_USER = os.getenv("IMAP_USER")
IMAP_PASS = os.getenv("IMAP_PASSWORD")  # Match the variable name in .env

CHAT_MODEL = 'qwen3:latest'

class ChatState(TypedDict):
    messages: list

def connect():
    try:
        print(f"Connecting to {IMAP_HOST} with user {IMAP_USER}")
        mail_box = MailBox(IMAP_HOST)
        mail_box.login(IMAP_USER, IMAP_PASS, initial_folder=IMAP_FOLDER)
        print("Successfully connected to email")
        return mail_box
    except Exception as e:
        print(f"Error connecting to email: {e}")
        return None

@tool
def list_unread_emails():
    """"
        Return a bullet list of every UNREAD message's UID, subject, date and sender.
    """
    print("Listing unread emails...")
    
    with connect() as mail_box:
        unread_emails = list(mail_box.fetch(criteria=AND(seen=False), headers_only=True, mark_seen=False))
        
    if not unread_emails:
        return "No unread emails."
    
    response = json.dumps(
        {
            "emails": [
                {
                    "uid": mail.uid,
                    "subject": mail.subject,
                    "date": mail.date.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                    "sender": mail.from_
                }
                for mail in unread_emails
            ]
        }
    )
    return response
    
@tool    
def summarize_email(uid):
    """"
        Summarize the email with the given imap UID. Returns a short summary of the email's content and body in plain text.
    """
    print(f"Summarizing email {uid}...")
    
    with connect() as mail_box:
        email = next(mail_box.fetch(AND(uid=uid), mark_seen=False), None)
        if not email:
            return f"Could not summarize email {uid}."
        
        prompt = (
            "Summarize the following email:\n\n"
            f"Subject: {email.subject}\n"
            f"From: {email.from_}\n"
            f"Date: {email.date.astimezone().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            f"{email.text or email.html}"
        
        )
        return naive_llm.invoke(prompt).content

@tool
def mark_email_as_read(uid):
    """Mark the email with the given UID as read."""
    print(f"Marking email {uid} as read...")
    
    with connect() as mail_box:
        mail_box.flag(mail_box.fetch(AND(uid=uid)), '\\Seen', True)
        return f"Email {uid} marked as read."

@tool
def read_email(uid):
    """Read the full content of the email with the given UID."""
    print(f"Reading email {uid}...")
    
    with connect() as mail_box:
        email = next(mail_box.fetch(AND(uid=uid), mark_seen=False), None)
        if not email:
            return f"Could not find email {uid}."
        
        content = email.text or email.html
        return {
            "subject": email.subject,
            "from": email.from_,
            "date": email.date.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
            "body": content[:1000] + ("..." if len(content) > 1000 else "")
        }

llm = init_chat_model(CHAT_MODEL, model_provider='ollama')

llm = llm.bind_tools([list_unread_emails, summarize_email, mark_email_as_read, read_email])

naive_llm = init_chat_model(CHAT_MODEL, model_provider='ollama')
        
def llm_node(state):
    response = llm.invoke(state['messages'])
    return { 'messages': state['messages'] + [response] }

def router(state):
    last_message = state['messages'][-1]
    return 'tools' if getattr(last_message, 'tool_calls', None) else 'end'

tool_node = ToolNode([list_unread_emails, summarize_email, mark_email_as_read, read_email])

def tools_node(state):
    result = tool_node.invoke(state)
    return { 'messages': state['messages'] + result['messages'] }

builder = StateGraph(ChatState)
builder.add_node('llm', llm_node)
builder.add_node('tools', tools_node)
builder.add_edge(START, 'llm')
builder.add_edge('tools', 'llm')
builder.add_conditional_edges('llm', router, {'tools': 'tools', 'end': END})

graph = builder.compile()

def validate_env_vars():
    required_vars = ["IMAP_HOST", "IMAP_USER", "IMAP_PASS", "IMAP_FOLDER"]
    missing = [var for var in required_vars if not os.getenv(var)]
    if missing:
        print(f"Missing required environment variables: {', '.join(missing)}")
        return False
    return True

if __name__ == "__main__":
    system_message = {
        "role": "system", 
        "content": "You are an email assistant that helps users manage their inbox. You can list unread emails, summarize emails, and read email content."
    }
    state = { 'messages': [system_message]}
    
    print("📧 Email Assistant")
    print("Type your question about emails or type 'exit' to quit.\n")
    
    while True:
        try:
            user_input = input(">> ")
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
            
            state['messages'].append({'role': 'user', 'content': user_input})
            state = graph.invoke(state)
            print(f"\n🤖: {state['messages'][-1].content}\n")
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")
