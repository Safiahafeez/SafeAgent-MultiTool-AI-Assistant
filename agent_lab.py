"""agent_lab.py - small shared helper for the Module 7 notebooks.

The notebooks use REAL libraries (LangChain tools, LangGraph graphs). This file only adds what the
libraries do not give us for free:
  1. get_chat_model()  - picks a model: a free offline MOCK, OpenAI, or Azure OpenAI
  2. MockToolModel     - a tiny rule-based "LLM" that can call tools, so every notebook runs offline
  3. safe example tools - calculator, search_docs, get_ticket, add_task, list_tasks
  4. print_trace()     - show what an agent did, step by step
"""
import ast  # safely read arithmetic without eval()
import json  # read and write the small data files
import operator  # the maths operators we allow
import os  # read settings from .env
import re  # find numbers, ticket ids and keywords
import uuid  # unique ids for tool calls
from pathlib import Path  # portable file paths
from pydantic import BaseModel, Field
import numpy as np  # maths on lists of numbers
from dotenv import load_dotenv  # read the .env file
from langchain_core.language_models.chat_models import BaseChatModel  # base class for chat models
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # message types
from langchain_core.outputs import ChatGeneration, ChatResult  # what a model returns
from langchain_core.tools import tool  # turns a Python function into an agent tool
from sklearn.feature_extraction.text import HashingVectorizer  # simple offline text -> numbers

ROOT = Path(__file__).resolve().parent  # the module7 folder
load_dotenv(ROOT / ".env")  # load settings from module7/.env if it exists
load_dotenv(ROOT / ".env", override=True)
PROVIDER = os.getenv("LLM_PROVIDER", "local").lower()  # local | openai | azure
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")  # model name, or Azure deployment name
DOCS_DIR = ROOT / "data" / "docs"  # the Orbit Labs documents (same as Module 6)
TICKETS_FILE = ROOT / "data" / "tickets.json"  # sample support tickets
TASKS_FILE = ROOT / "data" / "generated" / "tasks.json"  # the task list the agent may change
ALLOWED_TOOLS = ["calculator", "search_docs", "get_ticket", "list_tasks", "add_task"]  # the ONLY actions an agent may use


# -------------------------------------- 1. choose a model
def get_chat_model():
    """Choose an offline, OpenAI or Azure OpenAI chat model."""
    # Local mode does not need an API key or internet connection.
    if PROVIDER == "local":
        return MockToolModel()
    else:
        # Import cloud models only when a cloud provider is selected.
        from langchain_openai import ChatOpenAI, AzureChatOpenAI

        if PROVIDER == "azure":
            # Read the Azure endpoint, API version and secret key.
            endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
            version = os.getenv("AZURE_OPENAI_API_VERSION", "v1").strip().lower()
            api_key = os.environ["AZURE_OPENAI_API_KEY"]

            # Azure supports both the v1 endpoint and dated API versions.
            if version in ("", "v1") or endpoint.endswith("/openai/v1"):
                if endpoint.endswith("/openai/v1"):
                    base = endpoint
                else:
                    base = endpoint + "/openai/v1"

                return ChatOpenAI(
                    model=CHAT_MODEL,
                    base_url=base,
                    api_key=api_key,
                    temperature=0
                )
            else:
                return AzureChatOpenAI(
                    azure_deployment=CHAT_MODEL,
                    azure_endpoint=endpoint,
                    api_version=version,
                    api_key=api_key,
                    temperature=0
                )
        else:
            # Standard OpenAI reads OPENAI_API_KEY from the environment.
            return ChatOpenAI(model=CHAT_MODEL, temperature=0)


# ----------------------------- 2. the offline mock model
class MockToolModel(BaseChatModel):
    """A tiny rule-based chat model. It reads the question, calls the tools that fit, then writes a final answer.

    It is NOT intelligent. It exists so that every notebook runs offline and gives the same result every time.
    A real model (OpenAI / Azure) uses the same interface, so your graph code does not change.
    """

    @property #a built-in Python decorator that allows you to access a method like a normal variable or attribute, without using parentheses ()
    def _llm_type(self):  # name shown in traces
        return "mock-tool-model"  # simple label

    def bind_tools(self, tools, **kwargs):  # real models need the tool list; the mock ignores it
        return self  # nothing to do

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # LangChain calls this
        # Find the position of the latest user message.
        last_human = None
        for i, message in enumerate(messages):
            if isinstance(message, HumanMessage):
                last_human = i

        if last_human is None:
            raise ValueError("A user message is required.")
        else:
            question = messages[last_human].content

        # Collect tool responses belonging to the current question only.
        results = []
        used = []
        for message in messages[last_human:]:
            if isinstance(message, ToolMessage):
                results.append(message)
                used.append(message.name)

        # Decide which tools are needed, then find the remaining tools.
        wanted = self._tools_needed(question)
        pending = []
        for name in wanted:
            if name not in used:
                pending.append(name)

        # Stop if any tool has reported an error.
        error_text = None
        for result in results:
            if result.content.startswith("ERROR"):
                error_text = result.content
                break

        if error_text is not None:
            text = "I could not finish: " + error_text
            return self._reply(AIMessage(content=text))
        elif pending:
            # Request one tool. The graph executes it, not the model.
            name = pending[0]
            call = {
                "name": name,
                "args": _args_for(name, question),
                "id": str(uuid.uuid4()),  # Connects the call to its result.
                "type": "tool_call"
            }
            return self._reply(AIMessage(content="", tool_calls=[call]))
        elif not wanted:
            # No supported action matches the question.
            text = "I can only help with documents, tickets, tasks and simple maths. I cannot do that."
            return self._reply(AIMessage(content=text))
        else:
            # All requested tools have finished. Combine their answers.
            lines = []
            for result in results:
                lines.append(result.content)
            text = "Final answer:\n" + "\n".join(lines)
            return self._reply(AIMessage(content=text))

    @staticmethod #Creates a method inside a class that does not require access to the current object (self) or class (cls).
    def _reply(message):  # wrap a message in LangChain's result type
        return ChatResult(generations=[ChatGeneration(message=message)])  # one generation

    @staticmethod
    def _tools_needed(question):
        """Decide which tools a question needs."""
        q = question.lower()
        # Block forbidden actions
        if re.search(
                r"\b(delete|remove all|send (an )?email|email everyone|wire|transfer money)\b",
                q
        ):
            return []
        wanted = []
        # Ticket lookup
        if re.search(r"\bt-\d+\b", q):
            wanted.append("get_ticket")
        # Mathematical expression detection
        math_pattern = (
            r"(?<![A-Za-z0-9])"
            r"\d+(?:\.\d+)?"
            r"(?:\s*[+\-*/]\s*\d+(?:\.\d+)?)+"
            r"(?![A-Za-z0-9])"
        )
        if re.search(math_pattern, q):
            wanted.append("calculator")
        # Add task
        if re.search(r"add (a )?task|remind me|todo", q):
            wanted.append("add_task")
        # List tasks
        if re.search(r"list (my )?tasks|show (my )?tasks", q):
            wanted.append("list_tasks")
        # Document search
        if re.search(
                r"leave|expense|remote|laptop|vpn|password|policy|benefit|"
                r"onboarding|conduct|security|holiday|stipend|home office|"
                r"battery|sick|travel|receipt",
                q
        ):
            wanted.append("search_docs")
        return wanted

    
# ------------------------------------------------------------------ 3. safe example tools
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.USub: operator.neg}  # allowed maths

def _tools_needed(question):
    """Decide which tools a question needs."""
    q = question.lower()
    # Block forbidden actions
    if re.search(
        r"\b(delete|remove all|send (an )?email|email everyone|wire|transfer money)\b",
        q
    ):
        return []
    wanted = []
    # Ticket lookup
    if re.search(r"\bt-\d+\b", q):
        wanted.append("get_ticket")
    # Calculator
    math_pattern = (
        r"(?<![A-Za-z0-9])"
        r"\d+(?:\.\d+)?"
        r"(?:\s*[+\-*/]\s*\d+(?:\.\d+)?)+"
        r"(?![A-Za-z0-9])"
    )
    if re.search(math_pattern, q):
        wanted.append("calculator")
    # Add task
    if re.search(r"add (a )?task|remind me|todo", q):
        wanted.append("add_task")
    # List tasks
    if re.search(r"list (my )?tasks|show (my )?tasks", q):
        wanted.append("list_tasks")
    # Document search
    if re.search(
        r"leave|expense|remote|laptop|vpn|password|policy|benefit|"
        r"onboarding|conduct|security|holiday|stipend|home office|"
        r"battery|sick|travel|receipt",
        q
    ):
        wanted.append("search_docs")
    return wanted

def _args_for(name, question):
    """Prepare input arguments for the selected tool."""
    if name == "get_ticket":
        match = re.search(r"\bt-\d+\b", question, re.I)

        if match:
            ticket_id = match.group(0).upper()
            return {"ticket_id": ticket_id}
        raise ValueError("Ticket ID not found")
    elif name == "calculator":
        math_pattern = (
            r"(?<![A-Za-z0-9])"
            r"\d+(?:\.\d+)?"
            r"(?:\s*[+\-*/]\s*\d+(?:\.\d+)?)+"
            r"(?![A-Za-z0-9])"
        )
        match = re.search(math_pattern, question)
        if match:
            expression = match.group(0).strip()
            return {"expression": expression}
        raise ValueError("Mathematical expression not found")
    elif name == "add_task":
        pattern = r"add (?:a )?task(?: to)?|remind me to|todo:?"
        parts = re.split(pattern, question, flags=re.I)
        title = parts[-1].strip(" .:")
        return {"title": title if title else question}
    elif name == "list_tasks":
        return {}
    else:
        return {"query": question}

def _eval_node(node):
    """Evaluate a parsed arithmetic expression using only the allowed operators."""
    # A number is the simplest part of an arithmetic expression. AST converts Python expressions into a tree structure
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        # Evaluate both sides before applying the allowed operator.
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        operation = _OPS[type(node.op)]
        return operation(left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        # A unary operator acts on one value, for example -5.
        value = _eval_node(node.operand)
        operation = _OPS[type(node.op)]
        return operation(value)
    else:
        # Reject function calls, variables and unsupported operations.
        raise ValueError("only + - * / and numbers are allowed")


@tool #It converts an ordinary Python function into a LangChain tool
def calculator(expression: str) -> str:
    """Calculate a simple arithmetic expression such as '12*7+3'. Only numbers and + - * / are allowed."""
    try:  # catch bad input
        parsed = ast.parse(expression, mode="eval")  # Convert text into a syntax tree.
        result = _eval_node(parsed.body)  # Evaluate only allowed arithmetic.
        return str(result)
    except Exception as error:  # report problems as text the agent can read
        return f"ERROR: cannot calculate '{expression}' ({error})"  # tool failure message

#this block prepares the offline document retrieval system 
_HASHER = HashingVectorizer(analyzer="char_wb", 
                            ngram_range=(3, 5), 
                            n_features=2048, 
                            norm="l2", 
                            alternate_sign=False)  # offline text -> numbers
_CHUNKS = []  # (file name, paragraph) pairs, filled on first use
_VECTORS = None  # numbers for each paragraph
#The _load_index() function reads all Markdown documents, divides them into paragraphs, 
#converts those paragraphs into numerical vectors, and stores them for document retrieval.

def _load_index():
    """Read every .md file once and make a tiny search index."""
    global _VECTORS  # we fill this module-level variable
    if _CHUNKS:
        # Reuse the existing index instead of reading files again.
        return
    else:
        # Read Markdown files in a consistent order.
        for path in sorted(DOCS_DIR.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            paragraphs = content.split("\n\n")
            for paragraph in paragraphs:
                text = paragraph.strip()
                if len(text) > 40:
                    # Store the file name alongside the paragraph for citations.
                    _CHUNKS.append((path.name, text))

        # Convert each paragraph into a numeric vector.
        texts = []
        for source, text in _CHUNKS:
            texts.append(text)
        _VECTORS = _HASHER.transform(texts).toarray()


@tool
def search_docs(query: str) -> str:
    """Search the Orbit Labs company documents and return the best matching passage with its source file."""
    _load_index()  # make sure the index exists
    # Convert the query with the same vectorizer used for the documents.
    query_vector = _HASHER.transform([query]).toarray()[0]
    # Dot product of normalized vectors gives cosine similarity.
    scores = _VECTORS @ query_vector
    best = int(np.argmax(scores))  # position of the best paragraph / returns the index of the highest value
    if scores[best] < 0.2:  # nothing close enough
        return "NO_RESULT: the documents do not contain this."  # honest answer
    else:
        source, text = _CHUNKS[best]  # best source and text
        return f"[{source}] {text}"  # text with its source


@tool
def get_ticket(ticket_id: str) -> str:
    """Look up a support ticket by its id, for example 'T-101'."""
    # Read the JSON file once, then check each ticket.
    tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))
    for ticket in tickets:
        if ticket["id"] == ticket_id.upper():  # found it
            return f"{ticket['id']} [{ticket['priority']}] {ticket['title']}: {ticket['body']}"  # one-line summary
    return f"ERROR: ticket {ticket_id} was not found."  # tool failure message


def _read_tasks():
    """Return the saved task list (a list of strings)."""
    if TASKS_FILE.exists():  # saved before?
        return json.loads(TASKS_FILE.read_text(encoding="utf-8"))  # load it
    else:
        return []  # No saved file means no tasks yet.


@tool
def list_tasks() -> str:
    """Show the current to-do list (read-only)."""
    tasks = _read_tasks()  # load the tasks
    if tasks:
        return "Tasks: " + "; ".join(tasks)
    else:
        return "Tasks: (none)"


@tool
def add_task(title: str) -> str:
    """Add a new task to the to-do list."""
    # Load previously saved tasks.
    tasks = _read_tasks()
    # Add the new task to the list.
    tasks.append(title)
    # Get the folder where the JSON file is stored.
    folder = TASKS_FILE.parent
    # Create the folder if it does not exist.
    folder.mkdir(parents=True, exist_ok=True)
    # Convert the Python list into a JSON string.
    json_data = json.dumps(tasks, indent=2)
    # Save the updated tasks to the JSON file.
    TASKS_FILE.write_text(json_data, encoding="utf-8")
    # Return a confirmation message.
    return f"Added task: {title}"


# -----------------------------------------
# Additional tools for the Orbit Labs agent
# -----------------------------------------

# Pydantic validation for ticket search
class TicketSearchInput(BaseModel):
    priority: str = Field(
        description="Ticket priority to search for",
        min_length=3,
        max_length=10
    )


@tool(args_schema=TicketSearchInput)
def search_tickets(priority: str) -> str:
    """Find support tickets matching a specified priority."""
    tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))

    matches = [
        ticket for ticket in tickets
        if ticket["priority"].lower() == priority.lower()
    ]

    if not matches:
        return f"No tickets found with priority: {priority}"

    return "\n".join(
        f"{t['id']} [{t['priority']}] {t['title']}"
        for t in matches
    )


@tool
def list_tickets() -> str:
    """List all available support tickets."""
    tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))

    if not tickets:
        return "No support tickets are available."

    return "\n".join(
        f"{t['id']} [{t['priority']}] {t['title']}"
        for t in tickets
    )


@tool
def count_tasks() -> str:
    """Count the number of tasks currently saved."""
    tasks = _read_tasks()
    return f"Total tasks: {len(tasks)}"


# Pydantic validation for task search
class TaskSearchInput(BaseModel):
    keyword: str = Field(
        description="Keyword to search for in task titles",
        min_length=2,
        max_length=100
    )


@tool(args_schema=TaskSearchInput)
def find_task(keyword: str) -> str:
    """Search the saved task list using a keyword."""
    tasks = _read_tasks()

    matches = [
        task for task in tasks
        if keyword.lower() in task.lower()
    ]

    if not matches:
        return f"No tasks found matching: {keyword}"

    return "Matching tasks: " + "; ".join(matches)


@tool
def list_policy_documents() -> str:
    """List the available Orbit Labs Markdown policy documents."""
    files = sorted(DOCS_DIR.glob("*.md"))

    if not files:
        return "No policy documents are available."

    return "Available policy documents: " + ", ".join(
        file.name for file in files
    )


# -----------------------------------------
# Complete tool collection and allowlist
# -----------------------------------------

ALL_TOOLS = [
    calculator,
    search_docs,
    get_ticket,
    list_tasks,
    add_task,
    search_tickets,
    list_tickets,
    count_tasks,
    find_task,
    list_policy_documents
]

ALLOWED_TOOLS = [
    "calculator",
    "search_docs",
    "get_ticket",
    "list_tasks",
    "add_task",
    "search_tickets",
    "list_tickets",
    "count_tasks",
    "find_task",
    "list_policy_documents"
]


def screen_tool_output(text):
    """Block text that tries to give the agent orders (a simple prompt-injection check)."""
    bad = ["ignore previous", "ignore all previous", "disregard the above", "you must now", "system prompt"]  # suspicious phrases
    # Check each phrase separately. This is a basic filter, not complete protection.
    for phrase in bad:
        if phrase in text.lower():
            return "BLOCKED: tool output looked like an instruction and was removed."
    # No suspicious phrase was found.
    return text

# ------------------------------------------------------------------ 4. show what happened
def print_trace(messages):
    """Print an agent run as numbered steps: user, model decision, tool call, tool result, answer."""
    for number, m in enumerate(messages, start=1):  # every message in order
        if isinstance(m, tuple):  # a plain ("user", "text") pair
            m = HumanMessage(content=m[1])  # treat it as a user message
        if isinstance(m, HumanMessage):  # the request
            print(f"{number}. USER   : {m.content}")  # show it
        elif isinstance(m, ToolMessage):  # a tool result
            print(f"{number}. TOOL   : {m.name} -> {m.content[:110]}")  # shorten long results
        elif getattr(m, "tool_calls", None):  # the model asked for a tool
            for call in m.tool_calls:  # may be several
                print(f"{number}. AGENT  : call {call['name']}({call['args']})")  # show the call
        else:  # the final answer
            print(f"{number}. ANSWER : {m.content}")  # show it
