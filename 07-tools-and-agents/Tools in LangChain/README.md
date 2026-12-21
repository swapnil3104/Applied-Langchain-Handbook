# 🛠️ Tools in LangChain: Complete Professional Learning Resource

> **Comprehensive Guide** covering fundamentals, architecture, custom tool creation, tool calling, structured outputs, error handling, real-world projects, interview preparation, and quick revision.

> [!NOTE]
> **Part of [Module 07: Tools & Agents](../README.md)**
>
> **Prerequisites:** Python 3.10+, [Module 01 — Foundations](../../01-foundations/README.md), and [Module 02 — Prompts & Structured Output](../../02-prompts-and-structured-output/README.md).
>
> **Learning Objectives:** Build custom tools via `@tool`, `StructuredTool`, and `BaseTool`, hide runtime secrets using `InjectedToolArg`, separate LLM-visible summaries from artifacts, and handle tool errors safely.
>
> **Package Note:** For Tavily web search, prefer the standalone `langchain-tavily` package (`TavilySearch`) over the legacy `TavilySearchResults` in `langchain_community`.

---

## 📑 Table of Contents

1. [🌟 Fundamentals of LangChain Tools](#1--fundamentals-of-langchain-tools)
2. [🔑 Important Concepts & Terminology](#2--important-concepts--terminology)
3. [🏗️ Architecture & Workflow](#3--architecture--workflow)
4. [🧰 Built-in Tools & Toolkits](#4--built-in-tools--toolkits)
5. [💻 Creating Custom Tools (Code Examples)](#5--creating-custom-tools-code-examples)
6. [🔗 Tool Binding & Tool Calling](#6--tool-binding--tool-calling)
7. [🚀 Advanced Concepts](#7--advanced-concepts)
8. [🌍 Real-World Use Cases](#8--real-world-use-cases)
9. [⚖️ Advantages & Limitations](#9--advantages--limitations)
10. [✅ Best Practices & Common Mistakes](#10--best-practices--common-mistakes)
11. [💼 Interview Points & Q&A](#11--interview-points--qa)
12. [🧪 Practical Mini-Project: Smart Tech Support Assistant](#12--practical-mini-project-smart-tech-support-assistant)
13. [⚡ Quick Revision & Visual Roadmap](#13--quick-revision--visual-roadmap)

---

## 1. 🌟 Fundamentals of LangChain Tools

Large Language Models (LLMs) are powerful reasoning engines, but out of the box they are **frozen in time**, **isolated from external systems**, and **prone to hallucination** on precise calculations or private data.

**Tools** are interfaces that allow an LLM, Chain, or Agent to interact with the outside world—such as APIs, databases, file systems, search engines, or custom Python functions.

### Why Do We Need Tools?
* **Real-time Information:** Fetch live stock prices, weather, or news.
* **Action Execution:** Send emails, create Jira tickets, or update databases.
* **Deterministic Computation:** Offload math, code execution, or data aggregation to reliable code instead of probabilistic token prediction.
* **Private Data Access:** Query internal SQL databases, vector stores, or enterprise APIs.

### Anatomy of a LangChain Tool
Every tool in LangChain consists of five core components:

| Component | Description | Importance |
| :--- | :--- | :--- |
| **`name`** | Unique identifier string for the tool (e.g., `get_weather`). | LLM uses this to select which tool to invoke. |
| **`description`** | Natural language explanation of what the tool does and when to use it. | Acts as the **prompt** guiding the LLM's routing decision. |
| **`args_schema`** | Pydantic schema defining expected input parameters, types, and descriptions. | Ensures structured, validated arguments from the LLM. |
| **`return_direct`** | Boolean (`True`/`False`) determining whether tool output returns straight to the user. | Bypasses the LLM's final synthesis step when `True`. |
| **`func` / `coroutine`** | The actual Python callable (sync or async) executed when invoked. | Contains the business logic / external API call. |

---

## 2. 🔑 Important Concepts & Terminology

| Term | Definition |
| :--- | :--- |
| **Tool (`BaseTool`)** | An atomic, single-purpose function wrapped with metadata so an LLM can understand and call it. |
| **Toolkit** | A curated collection of related tools designed to work together (e.g., `SQLDatabaseToolkit`, `FileManagementToolkit`). |
| **Tool Calling** | A native LLM capability where the model outputs structured JSON specifying tool name(s) and arguments instead of plain text. |
| **Tool Binding (`bind_tools`)** | Attaching tool schemas to a ChatModel so the model is aware of available tools during inference. |
| **`ToolMessage`** | A specialized message type used to send the execution result of a tool back to the LLM using the matching `tool_call_id`. |
| **`InjectedToolArg`** | Annotation marking arguments that must be injected at runtime by the application (e.g., `user_id`, API tokens) and hidden from the LLM. |
| **`response_format`** | Controls whether a tool returns just `content` or `(content, artifact)` (raw data kept for downstream code, hidden from LLM). |
| **Structured Tool** | A tool capable of accepting multiple typed arguments defined via a Pydantic model (`StructuredTool`). |

### Quantitative View: Context Window & Tool Selection Cost
When binding $N$ tools to an LLM, each tool consumes schema tokens in the system prompt. Total prompt token overhead is modeled as:

$$T_{\text{total}} = T_{\text{system}} + T_{\text{user}} + \sum_{i=1}^{N} T_{\text{schema}, i}$$

where $T_{\text{schema}, i}$ represents the serialized JSON schema tokens (name, description, and parameter definitions) for tool $i$.

To measure tool-calling reliability in production, engineers track **Tool Selection Accuracy**:

$$A_{\text{tool}} = \frac{C_{\text{correct\_calls}}}{N_{\text{total\_requests}}} \times 100\%$$

---

## 3. 🏗️ Architecture & Workflow

LangChain separates **Tool Selection** (done by the LLM) from **Tool Execution** (done by your application or Agent Executor / LangGraph). The LLM **never** executes code directly.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant App as Application / Agent
    participant LLM as ChatModel (Bound Tools)
    participant Tool as Tool Executor

    User->>App: "What is the weather in Pune?"
    App->>LLM: HumanMessage + Tool Schemas (JSON)
    LLM-->>App: AIMessage (tool_calls: [{name: "get_weather", args: {"city": "Pune"}, id: "call_123"}])
    App->>Tool: Invoke get_weather(city="Pune")
    Tool-->>App: "31°C, Sunny"
    App->>LLM: Conversation History + ToolMessage(content="31°C, Sunny", tool_call_id="call_123")
    LLM-->>App: AIMessage ("The weather in Pune is currently 31°C and sunny.")
    App-->>User: Final Natural Language Answer
```

### Decision Flow Inside a Tool Call Loop

```mermaid
flowchart TD
    A[User Input] --> B[Send to LLM with Bound Tools]
    B --> C{LLM Output Contains tool_calls?}
    C -->|No| D[Return Final Text Response]
    C -->|Yes| E[Parse Tool Name & Args]
    E --> F[Validate Args against Pydantic Schema]
    F --> G{Validation Passed?}
    G -->|No| H[Return Validation Error as ToolMessage]
    G -->|Yes| I[Execute Tool Function]
    I --> J{return_direct == True?}
    J -->|Yes| K[Return Tool Output Directly to User]
    J -->|No| L[Append ToolMessage to History]
    H --> L
    L --> B
```

---

## 4. 🧰 Built-in Tools & Toolkits

LangChain provides hundreds of pre-built integrations via `langchain-community` and partner packages.

### Comparison: Tool vs. Toolkit vs. Retriever Tool

| Feature | Single Tool | Toolkit | Retriever Tool |
| :--- | :--- | :--- | :--- |
| **Scope** | One specific action | Group of related actions | Semantic search over a Vector Store |
| **Example** | `TavilySearchResults` | `SQLDatabaseToolkit` | `create_retriever_tool` |
| **Complexity** | Low | Medium to High | Low |
| **Use Case** | Simple lookup or API call | Multi-step workflows (list tables → query) | Agentic RAG (Retrieval-Augmented Generation) |

### Common Built-in Tools
* **Search:** `TavilySearchResults`, `DuckDuckGoSearchRun`, `WikipediaQueryRun`
* **Code / Math:** `PythonREPLTool`, `WolframAlphaQueryRun`
* **Data / Files:** `SQLDatabaseToolkit`, `FileManagementToolkit`
* **Productivity:** `GmailToolkit`, `SlackToolkit`, `GitHubToolkit`

---

## 5. 💻 Creating Custom Tools (Code Examples)

There are **three primary ways** to build custom tools in LangChain.

### Comparison of Creation Methods

| Method | Best For | Boilerplate | Customization |
| :--- | :--- | :--- | :--- |
| **`@tool` Decorator** | Fast, clean Python functions | Minimal | Medium |
| **`StructuredTool.from_function`** | Wrapping existing functions with separate sync/async logic | Low | High |
| **Subclassing `BaseTool`** | Complex tools needing state, DB clients, or custom error handling | High | Maximum |

### Method 1: Using the `@tool` Decorator (Recommended)

```python
from langchain_core.tools import tool
from pydantic import BaseModel, Field

class CalculatorInput(BaseModel):
    a: float = Field(description="First operand")
    b: float = Field(description="Second operand")

@tool("multiply_numbers", args_schema=CalculatorInput, return_direct=False)
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together accurately."""
    return a * b

# Inspect metadata
print(multiply.name)         # multiply_numbers
print(multiply.description)  # Multiply two numbers together accurately.
print(multiply.args)         # {'a': ..., 'b': ...}

# Direct invocation
result = multiply.invoke({"a": 6, "b": 7})
print(result)                # 42.0
```

> **Explanation:** The docstring automatically becomes the tool's `description`, and `args_schema` strictly enforces input types for the LLM.

### Method 2: Using `StructuredTool.from_function`

```python
from langchain_core.tools import StructuredTool

def fetch_order_status(order_id: str, include_items: bool = False) -> str:
    """Retrieve the shipping status for a customer order."""
    return f"Order {order_id} is Shipped (include_items={include_items})"

order_tool = StructuredTool.from_function(
    func=fetch_order_status,
    name="OrderStatusChecker",
    description="Use this tool when a user asks about the delivery status of an order.",
)

print(order_tool.invoke({"order_id": "ORD-9021", "include_items": True}))
```

### Method 3: Subclassing `BaseTool` (Production / Stateful)

```python
from typing import Optional, Type
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

class CurrencyInput(BaseModel):
    amount: float = Field(description="Amount in USD")
    target: str = Field(description="Target currency code, e.g., INR, EUR")

class CurrencyConverterTool(BaseTool):
    name: str = "currency_converter"
    description: str = "Convert USD into another currency using configured exchange rates."
    args_schema: Type[BaseModel] = CurrencyInput
    rates: dict = {"INR": 84.0, "EUR": 0.92}

    def _run(
        self,
        amount: float,
        target: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        rate = self.rates.get(target.upper())
        if not rate:
            return f"Unsupported currency: {target}"
        return f"{amount} USD = {amount * rate:.2f} {target.upper()}"

tool = CurrencyConverterTool()
print(tool.invoke({"amount": 100, "target": "INR"}))
```

---

## 6. 🔗 Tool Binding & Tool Calling

Once tools are defined, bind them to any tool-capable ChatModel (`ChatOpenAI`, `ChatAnthropic`, `ChatGoogleGenerativeAI`, etc.).

```python
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [multiply]
tools_by_name = {t.name: t for t in tools}

# 1. Bind tools to LLM
llm_with_tools = llm.bind_tools(tools)

# 2. Invoke model
messages = [HumanMessage(content="What is 14.5 multiplied by 8?")]
ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

# 3. Execute requested tool calls
for tool_call in ai_msg.tool_calls:
    selected_tool = tools_by_name[tool_call["name"]]
    tool_output = selected_tool.invoke(tool_call["args"])
    messages.append(
        ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"])
    )

# 4. Get final response
final_response = llm_with_tools.invoke(messages)
print(final_response.content)
```

---

## 7. 🚀 Advanced Concepts

### 7.1 Returning Content + Artifacts (`response_format="content_and_artifact"`)
Sometimes your application needs raw data (e.g., a Pandas DataFrame or full document list) while sending only a concise summary string to the LLM to save tokens.

```python
from typing import Tuple
from langchain_core.tools import tool

@tool(response_format="content_and_artifact")
def search_docs(query: str) -> Tuple[str, list[dict]]:
    """Search internal knowledge base."""
    raw_docs = [{"id": 1, "text": "Refund policy is 30 days."}]
    summary = f"Found {len(raw_docs)} document(s) matching '{query}'."
    return summary, raw_docs
```

### 7.2 Hiding Runtime Secrets with `InjectedToolArg`
Never ask the LLM to generate or pass sensitive IDs like `user_id` or API tokens.

```python
from typing import Annotated
from langchain_core.tools import InjectedToolArg, tool

@tool
def get_my_invoices(
    month: str,
    user_id: Annotated[str, InjectedToolArg]
) -> str:
    """Get invoices for the authenticated user for a given month."""
    return f"Invoices for user {user_id} in {month}: [INV-101]"
```

### 7.3 Error Handling (`handle_tool_error`)
Prevent an entire agent run from crashing when a tool throws a runtime exception.

```python
from langchain_core.tools import ToolException, StructuredTool

def risky_api(endpoint: str) -> str:
    raise ToolException(f"Endpoint {endpoint} timed out.")

safe_tool = StructuredTool.from_function(
    func=risky_api,
    name="risky_api",
    description="Call external API.",
    handle_tool_error=True,  # Feeds exception text back to LLM so it can recover
)
```

### 7.4 Async Execution (`_arun` / `ainvoke`)
For high-throughput APIs and parallel tool calling, define `async def` tools and call `.ainvoke()` or `.abatch()` to minimize I/O wait latency.

---

## 8. 🌍 Real-World Use Cases

* **Customer Support Automation:** Check order status, process refunds, and open Zendesk tickets autonomously.
* **Enterprise Data Analytics:** Text-to-SQL assistant using `SQLDatabaseToolkit` to query Snowflake/PostgreSQL.
* **DevOps & SRE Copilots:** Fetch Kubernetes pod logs, check Prometheus alerts, and restart unhealthy services.
* **Financial Research Assistants:** Pull live market tickers, run Python ratio calculations, and summarize SEC filings.
* **Agentic RAG:** Decide dynamically whether to query a vector DB, search the live web, or answer directly from memory.

---

## 9. ⚖️ Advantages & Limitations

| ✅ Advantages | ❌ Limitations |
| :--- | :--- |
| **Grounding:** Eliminates hallucinations for live facts and math. | **Latency:** Each tool-call loop adds extra LLM round-trips. |
| **Extensibility:** Easily wraps any REST API, DB, or SDK. | **Token Cost:** Tool JSON schemas are sent on every single prompt. |
| **Modularity:** Reusable across Chains, Agents, and LangGraph. | **Security Risk:** Misconfigured tools can cause data leaks or destructive actions (Prompt Injection). |
| **Standardization:** Unified `BaseTool` interface across all LLM providers. | **Routing Drift:** Accuracy drops when too many overlapping tools are bound. |

---

## 10. ✅ Best Practices & Common Mistakes

### Best Practices
* **Write crystal-clear docstrings:** Treat the tool description as prompt engineering—state *when* to use it and *when not* to use it.
* **Keep tools atomic:** One tool = one clear responsibility.
* **Use strict Pydantic types:** Add `Literal`, `Enum`, and `Field(description=...)` to constrain LLM arguments.
* **Limit tool count:** Keep bound tools focused (ideally 3–10 per node/agent); use dynamic tool retrieval if you have 50+.
* **Use `temperature=0`** for deterministic tool selection.

### Common Mistakes
* ❌ **Vague descriptions** like `"Does stuff with DB"` causing the LLM to hallucinate parameters or ignore the tool.
* ❌ **Exposing secrets/user IDs** as LLM-visible parameters instead of using `InjectedToolArg`.
* ❌ **Missing error handling**, causing unhandled exceptions to crash the entire agent workflow.
* ❌ **Returning massive raw JSON payloads** (e.g., 50 KB API dumps) directly into the LLM context window.

---

## 11. 💼 Interview Points & Q&A

1. **Q: Does the LLM actually execute a LangChain tool?**
   * **A:** No. The LLM only emits structured JSON (`tool_calls`) containing the tool name and arguments. Your application runtime executes the code and sends the result back via a `ToolMessage`.
2. **Q: What is the purpose of `tool_call_id`?**
   * **A:** It maps each `ToolMessage` result back to the exact `tool_call` requested by the LLM—crucial when the LLM makes multiple **parallel tool calls** in one turn.
3. **Q: When should you use `return_direct=True`?**
   * **A:** When the tool output is already formatted for the end user (e.g., a pre-rendered table or exact lookup) and you want to save latency and tokens by skipping the final LLM call.
4. **Q: How do you protect against Prompt Injection in tool-using agents?**
   * **A:** Apply least-privilege permissions, validate all inputs, use `InjectedToolArg` for auth context, sanitize external outputs, and require **Human-in-the-Loop (HITL)** approval for destructive actions.

---

## 12. 🧪 Practical Mini-Project: Smart Tech Support Assistant

A minimal working example combining custom tools, error handling, and a complete tool-calling execution loop.

```python
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# Define tools
@tool
def check_service_status(service_name: str) -> str:
    """Check operational status of an internal microservice (auth, billing, search)."""
    statuses = {"auth": "Operational", "billing": "Degraded (High Latency)", "search": "Operational"}
    return statuses.get(service_name.lower(), f"Unknown service: {service_name}")

@tool
def create_support_ticket(service_name: str, summary: str) -> str:
    """Create a P2 support ticket for a degraded or down service."""
    return f"Ticket #INC-402 created for [{service_name}]: {summary}"

# Setup LLM with tools
tools = [check_service_status, create_support_ticket]
tool_map = {t.name: t for t in tools}
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)

def run_assistant(user_query: str) -> str:
    messages = [HumanMessage(content=user_query)]
    while True:
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        if not ai_msg.tool_calls:
            return ai_msg.content
        for tc in ai_msg.tool_calls:
            output = tool_map[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(content=str(output), tool_call_id=tc["id"]))

# Run test query
response = run_assistant("Check the billing service status. If it has issues, create a ticket.")
print(response)
```

---

## 13. ⚡ Quick Revision & Visual Roadmap

### Key Takeaways
* A **Tool** = `name` + `description` + `args_schema` + `func` (+ optional `return_direct`).
* Always prefer `@tool` for simple functions and `BaseTool` for stateful/enterprise tools.
* `llm.bind_tools(tools)` informs the model; **your loop / LangGraph** executes the function.
* Always pass results back using `ToolMessage(content=..., tool_call_id=...)`.
* Protect sensitive runtime values using `InjectedToolArg`.

### Important Commands & Patterns Cheatsheet

```python
# Decorator definition
@tool("custom_name", args_schema=MySchema, return_direct=False)

# Bind to LLM
llm_with_tools = llm.bind_tools([tool_1, tool_2])

# Direct test call
tool_1.invoke({"arg": "value"})

# Async batch call
await tool_1.abatch([{"arg": "a"}, {"arg": "b"}])
```

### Core Token Overhead Formula

$$T_{\text{total}} = T_{\text{system}} + T_{\text{user}} + \sum_{i=1}^{N} T_{\text{schema}, i}$$

### Learning & Mastery Roadmap

```mermaid
flowchart LR
    A[1. Built-in Tools] --> B[2. @tool & Pydantic Schemas]
    B --> C[3. bind_tools & ToolMessage Loop]
    C --> D[4. Error Handling & InjectedToolArg]
    D --> E[5. Async & Parallel Tool Calls]
    E --> F[6. LangGraph Agents & HITL]
```

---

## Companion Notebook, Related Topics & Further Reading
- Notebook: [`tools_in_langchain.ipynb`](./tools_in_langchain.ipynb)
- Companion Guide: [Tool Calling in LangChain](../Tool%20Calling%20in%20LangChain/README.md)
- Parent Module: [Module 07 — Tools & Agents](../README.md)
- Full Handbook Index: [Root README](../../README.md)
- Official Docs: [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)