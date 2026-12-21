# 🛠️ Tool Calling in LangChain: The Complete Learning Resource

> **Overview:** Tool Calling (formerly known as Function Calling) enables Large Language Models (LLMs) to interact with external APIs, databases, local functions, and real-time data sources. Instead of merely generating text, LLMs output structured arguments to invoke tools, bridging the gap between **reasoning** and **action**.

> [!NOTE]
> **Part of [Module 07: Tools & Agents](../README.md)**
>
> **Prerequisites:** Python 3.10+, [Tools in LangChain](../Tools%20in%20LangChain/README.md), and [Module 01 — Foundations](../../01-foundations/README.md).
>
> **Learning Objectives:** Bind tool schemas with `bind_tools()`, control invocation via `tool_choice`, execute parallel tool calls with matching `tool_call_id`s, stream tool call chunks, and distinguish tool calling from full agent loops.

---

## 📑 Table of Contents

1. [🔰 Fundamentals of Tool Calling](#1--fundamentals-of-tool-calling)
2. [📚 Important Concepts & Terminology](#2--important-concepts--terminology)
3. [🏗️ Architecture & Workflow](#3--architecture--workflow)
4. [💻 Creating & Binding Tools in LangChain](#4--creating--binding-tools-in-langchain)
5. [⚙️ Practical Code Examples](#5--practical-code-examples)
6. [🚀 Advanced Concepts](#6--advanced-concepts)
7. [🌍 Real-World Use Cases](#7--real-world-use-cases)
8. [⚖️ Advantages & Limitations](#8--advantages--limitations)
9. [🛠️ Mini-Project: Smart Weather & Finance Assistant](#9--mini-project-smart-weather--finance-assistant)
10. [✅ Best Practices & Common Mistakes](#10--best-practices--common-mistakes)
11. [🎤 Interview Questions & Key Points](#11--interview-questions--key-points)
12. [⚡ Quick Revision & Roadmap](#12--quick-revision--roadmap)

---

## 1. 🔰 Fundamentals of Tool Calling

### What is Tool Calling?
**Tool Calling** is a technique that allows an LLM to generate a structured output (typically JSON) containing the **name of a tool** and the **arguments** required to execute it, based on a user's prompt.

> **Crucial Concept:** The **LLM does NOT execute the tool itself.** The LLM only *decides* which tool to call and *generates the arguments*. Your application code (or a LangChain Agent/Runtime) executes the tool and sends the result back to the LLM.

### Evolution: Prompting vs. Native Tool Calling

| Feature | Legacy Prompt Engineering (ReAct via Text) | Native Tool Calling (Modern LangChain) |
| :--- | :--- | :--- |
| **Output Format** | Unstructured text parsed via Regex | Structured JSON via API schema |
| **Reliability** | Prone to formatting errors & hallucinations | High reliability (constrained decoding) |
| **Parallel Execution** | Difficult to parse multiple calls | Natively supports parallel tool calls |
| **Schema Validation** | Manual parsing | Automatic Pydantic / JSON Schema validation |
| **Model Support** | Any text-completion LLM | Models trained for tool calling (GPT-4o, Claude 3.5, Gemini, Llama 3.1+) |

### Mathematical Representation of Tool Selection
In an agentic loop, given a user query $Q$, conversation history $H$, and a set of available tools $T = \{t_1, t_2, \dots, t_n\}$, the LLM predicts the optimal tool call tuple $(t^*, A^*)$:

$$(t^*, A^*) = \arg\max_{t \in T, \, A \in \text{Schema}(t)} P(t, A \mid Q, H, \text{Desc}(T))$$

Where:
* $t^*$ is the selected tool name.
* $A^*$ is the dictionary of arguments adhering to $\text{Schema}(t)$.
* $\text{Desc}(T)$ represents the natural language docstrings and schemas of all bound tools.

---

## 2. 📚 Important Concepts & Terminology

| Term | Definition |
| :--- | :--- |
| **Tool (`BaseTool`)** | A LangChain abstraction encapsulating a function, its name, natural language description, and input argument schema (`args_schema`). |
| **Tool Schema** | A JSON Schema (usually generated via Pydantic) defining expected parameter names, data types, descriptions, and whether they are required. |
| **Tool Binding (`bind_tools`)** | The process of attaching tool schemas to a ChatModel so the model is aware of what tools it can invoke. |
| **`AIMessage.tool_calls`** | An attribute on LangChain's `AIMessage` containing a list of tool call dicts (`name`, `args`, `id`, `type`). |
| **`ToolMessage`** | A message type used to pass the **output** of an executed tool back to the LLM, linked via `tool_call_id`. |
| **`tool_choice`** | A parameter passed to `bind_tools()` to force or restrict tool usage (e.g., `"auto"`, `"any"`, `"required"`, or a specific tool name). |
| **InjectedToolArg** | A special annotation allowing parameters to be passed by your application at runtime without exposing them to the LLM schema (e.g., `user_id`, API tokens). |

---

## 3. 🏗️ Architecture & Workflow

### The 5-Step Tool Calling Loop

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant App as Application / LangChain Runtime
    participant LLM as ChatModel (with bound tools)
    participant Tool as External API / Python Function

    User->>App: "What is the weather in Tokyo?"
    App->>LLM: Send Prompt + Tool Schemas (bind_tools)
    Note over LLM: Decides to use `get_weather`
    LLM-->>App: AIMessage (tool_calls: [{name: "get_weather", args: {"city": "Tokyo"}, id: "call_123"}])
    App->>Tool: Execute get_weather(city="Tokyo")
    Tool-->>App: Return "22°C, Sunny"
    App->>LLM: Send History + ToolMessage(content="22°C, Sunny", tool_call_id="call_123")
    Note over LLM: Synthesizes final answer
    LLM-->>App: AIMessage ("The weather in Tokyo is currently 22°C and Sunny.")
    App-->>User: Display final response
```

### Decision Flow inside LangChain

```mermaid
flowchart TD
    A[User Input] --> B[ChatModel with bind_tools]
    B --> C{Does LLM need a tool?}
    C -- No --> D[Return Direct Text Response]
    C -- Yes --> E[Generate AIMessage.tool_calls]
    E --> F[Execute Tool Function in Python]
    F --> G[Wrap Output in ToolMessage]
    G --> H[Pass Messages back to LLM]
    H --> C
```

---

## 4. 💻 Creating & Binding Tools in LangChain

LangChain provides **three primary ways** to define tools.

| Method | Best Use Case | Complexity | Async Support |
| :--- | :--- | :--- | :--- |
| **`@tool` Decorator** | Simple, standalone Python functions | Low | Yes |
| **`StructuredTool.from_function`** | Dynamic creation or wrapping existing functions | Medium | Yes |
| **Subclassing `BaseTool`** | Complex tools needing custom initialization, state, or API clients | High | Yes |

### Method 1: Using the `@tool` Decorator (Recommended)
Type hints and docstrings are **mandatory** because LangChain converts them directly into the LLM's JSON schema.

```python
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers together. Use this for exact multiplication."""
    return a * b

# Inspect the auto-generated schema
print(multiply.name)         # 'multiply'
print(multiply.description)  # 'Multiply two integers together...'
print(multiply.args)         # {'a': {'title': 'A', 'type': 'integer'}, 'b': {'title': 'B', 'type': 'integer'}}
```

### Method 2: Using Pydantic for Rich Input Validation

```python
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class CalculatorInput(BaseModel):
    a: float = Field(description="The first number to add")
    b: float = Field(description="The second number to add")

@tool("custom_adder", args_schema=CalculatorInput, return_direct=False)
def add(a: float, b: float) -> float:
    """Add two floating point numbers."""
    return a + b
```

### Method 3: Subclassing `BaseTool`

```python
from typing import Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

class SearchInput(BaseModel):
    query: str = Field(description="Search query string")

class CustomSearchTool(BaseTool):
    name: str = "internal_db_search"
    description: str = "Searches the internal company database for documents."
    args_schema: Type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:
        # Synchronous execution logic
        return f"Results for: {query}"

    async def _arun(self, query: str) -> str:
        # Asynchronous execution logic
        return f"Async results for: {query}"
```

---

## 5. ⚙️ Practical Code Examples

### Complete End-to-End Tool Execution (No Agent Required)

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# 1. Define Tools
@tool
def get_stock_price(ticker: str) -> str:
    """Get the current stock price for a given ticker symbol."""
    prices = {"AAPL": "$225.50", "GOOGL": "$178.20", "MSFT": "$415.00"}
    return prices.get(ticker.upper(), "Ticker not found.")

tools = [get_stock_price]
tool_map = {t.name: t for t in tools}

# 2. Initialize Model & Bind Tools
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# 3. Step 1: Invoke LLM
messages = [HumanMessage(content="What is the stock price of Apple (AAPL)?")]
ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

# 4. Step 2: Check and Execute Tool Calls
if ai_msg.tool_calls:
    for tool_call in ai_msg.tool_calls:
        selected_tool = tool_map[tool_call["name"]]
        tool_output = selected_tool.invoke(tool_call["args"])
        
        # Append ToolMessage with matching tool_call_id
        messages.append(ToolMessage(
            content=str(tool_output),
            tool_call_id=tool_call["id"]
        ))

    # 5. Step 3: Get Final Answer from LLM
    final_response = llm_with_tools.invoke(messages)
    print(final_response.content)
    # Output: "The current stock price of Apple (AAPL) is $225.50."
```

### Controlling Tool Selection with `tool_choice`

| `tool_choice` Value | Behavior |
| :--- | :--- |
| `"auto"` *(default)* | LLM decides whether to call a tool or reply directly. |
| `"any"` / `"required"` | Forces the LLM to call at least one of the bound tools. |
| `"get_stock_price"` | Forces the LLM to call the specific named tool. |
| `False` / `"none"` | Prevents the LLM from calling any tools. |

```python
# Force the model to ALWAYS use the `get_stock_price` tool
forced_llm = llm.bind_tools(tools, tool_choice="get_stock_price")
```

---

## 6. 🚀 Advanced Concepts

### 6.1 Parallel Tool Calling
Modern LLMs can emit multiple tool calls in a **single turn**. For example, asking *"Compare the weather in Delhi and Mumbai"* produces two items in `ai_msg.tool_calls`. Your application executes both (ideally concurrently using `asyncio.gather`) and returns two `ToolMessage` objects.

### 6.2 Runtime Argument Injection (`InjectedToolArg`)
Never let an LLM generate sensitive arguments like `user_id`, `tenant_id`, or `auth_token`. Hide them from the LLM schema using `InjectedToolArg`:

```python
from typing_extensions import Annotated
from langchain_core.tools import tool, InjectedToolArg

@tool
def update_user_bio(
    bio: str, 
    user_id: Annotated[str, InjectedToolArg]
) -> str:
    """Update the user's profile biography."""
    return f"Updated bio for user {user_id}: {bio}"
```

### 6.3 Tool Call Streaming
When streaming responses from an LLM, tool call arguments arrive as JSON string chunks inside `AIMessageChunk.tool_call_chunks`. LangChain aggregates these automatically when you concatenate chunks (`chunk_1 + chunk_2`).

### 6.4 Structured Output vs. Tool Calling
Under the hood, `llm.with_structured_output(PydanticModel)` often uses **Tool Calling** with `tool_choice` forced to the Pydantic schema!

---

## 7. 🌍 Real-World Use Cases

| Domain | Tool Example | Real-World Action |
| :--- | :--- | :--- |
| **Customer Support** | `refund_order(order_id)` | Triggers Stripe API refund after verifying policy |
| **Data Analytics** | `execute_sql(query)` | Runs read-only SQL queries on PostgreSQL/Snowflake |
| **DevOps / SRE** | `restart_k8s_pod(pod_name)` | Restarts failing Kubernetes pods via API |
| **RAG / Search** | `hybrid_vector_search(query)` | Queries Pinecone/ChromaDB dynamically only when needed |
| **Personal Assistant** | `create_calendar_event(...)` | Schedules meetings via Google Calendar API |

---

## 8. ⚖️ Advantages & Limitations

| ✅ Advantages | ❌ Limitations |
| :--- | :--- |
| **Up-to-date Information:** Overcomes LLM training cutoff dates via live APIs. | **Latency & Cost:** Requires at least 2 LLM round-trips per tool call loop. |
| **Exact Computation:** Offloads math/logic to Python instead of LLM token prediction. | **Context Window Bloat:** Large tool schemas consume input tokens on every call. |
| **Actionable AI:** Enables agents to mutate state (send emails, book tickets). | **Prompt Injection Risk:** Untrusted tool outputs can hijack LLM behavior. |
| **High Reliability:** Structured schemas drastically reduce parsing errors. | **Hallucinated Args:** LLMs can still pass invalid IDs or misinterpret edge cases. |

### Latency Calculation Formula
The total latency $L_{\text{total}}$ for a single sequential tool-calling turn is:

$$L_{\text{total}} = L_{\text{LLM\_1}} + \sum_{i=1}^{k} L_{\text{tool}_i} + L_{\text{LLM\_2}}$$

With **parallel execution**, tool latency drops to the slowest tool:

$$L_{\text{parallel}} = L_{\text{LLM\_1}} + \max_{i=1..k} (L_{\text{tool}_i}) + L_{\text{LLM\_2}}$$

---

## 9. 🛠️ Mini-Project: Smart Weather & Finance Assistant

This mini-project demonstrates a multi-tool loop handling both weather queries and currency conversions.

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    mock_db = {"London": "15°C, Rainy", "Mumbai": "30°C, Humid", "New York": "20°C, Clear"}
    return mock_db.get(city, "Weather data unavailable.")

@tool
def convert_currency(amount: float, from_curr: str, to_curr: str) -> str:
    """Convert currency amount from one currency code to another."""
    rates = {("USD", "INR"): 84.0, ("EUR", "USD"): 1.08}
    rate = rates.get((from_curr.upper(), to_curr.upper()))
    if not rate:
        return "Conversion rate not found."
    return f"{amount * rate:.2f} {to_curr.upper()}"

def run_assistant(query: str):
    tools = [get_weather, convert_currency]
    tool_map = {t.name: t for t in tools}
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)

    messages = [HumanMessage(content=query)]
    
    while True:
        response = llm.invoke(messages)
        messages.append(response)
        
        if not response.tool_calls:
            return response.content
            
        for tc in response.tool_calls:
            print(f"[Executing Tool]: {tc['name']} with args {tc['args']}")
            result = tool_map[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

# Example Run (Triggers Parallel Tool Calling!)
print(run_assistant("What's the weather in Mumbai and how much is 100 USD in INR?"))
```

---

## 10. ✅ Best Practices & Common Mistakes

### Best Practices
1. **Write Crystal-Clear Docstrings:** The LLM relies heavily on descriptions to decide *when* to call a tool and *what* to pass.
2. **Limit Tool Count:** Keep active tools under **10–15 per LLM call**. Use a **Tool Retriever** if you have dozens of tools.
3. **Always Handle Errors Gracefully:** Catch exceptions inside tools and return informative error strings so the LLM can self-correct.
4. **Use `temperature=0`:** Minimizes randomness when selecting tools and formatting JSON arguments.
5. **Enforce Least Privilege:** Never give an LLM unrestricted `DROP TABLE` or arbitrary bash execution permissions without human-in-the-loop approval.

### Common Mistakes to Avoid
* ❌ **Forgetting `tool_call_id`:** Omitting `tool_call_id` in `ToolMessage` causes API errors in OpenAI/Anthropic/Gemini.
* ❌ **Missing Type Hints:** Without Python type hints, LangChain cannot generate an accurate JSON schema.
* ❌ **Returning Huge Payloads:** Returning a 50,000-character raw JSON response from an API will blow up your context window and token bill. Always truncate or filter tool outputs!

---

## 11. 🎤 Interview Questions & Key Points

1. **Q: Does the LLM execute the tool directly?**
   * **A:** No. The LLM only returns structured instructions (`AIMessage.tool_calls`). Your application code executes the tool and passes the result back in a `ToolMessage`.
2. **Q: Why is `tool_call_id` required in `ToolMessage`?**
   * **A:** Because LLMs support **parallel tool calling**. The `tool_call_id` uniquely maps each tool output back to the exact request generated by the LLM.
3. **Q: How do you hide sensitive parameters (like `api_key` or `user_id`) from the LLM?**
   * **A:** Use `InjectedToolArg` in LangChain (or closures/class state in `BaseTool`) so the parameter is injected at runtime by your application and omitted from the JSON schema.
4. **Q: What is the difference between Tool Calling and LangChain Agents?**
   * **A:** **Tool Calling** is the low-level capability of an LLM to output structured arguments. An **Agent** (e.g., in LangGraph) is the orchestration loop that repeatedly invokes the LLM, executes tools, handles errors, and decides when to stop.

---

## 12. ⚡ Quick Revision & Roadmap

### Key Takeaways
* **`@tool`** turns a Python function + type hints + docstring into a LangChain Tool.
* **`llm.bind_tools(tools)`** attaches schemas to the model without executing anything.
* **`AIMessage.tool_calls`** holds `[{name, args, id, type}]`.
* **`ToolMessage(content=..., tool_call_id=...)`** returns tool outputs to the LLM.
* **Error Handling:** Return concise error strings to let the LLM retry with corrected arguments.

### Learning Roadmap

```mermaid
flowchart LR
    A[1. @tool & Pydantic Schemas] --> B[2. bind_tools & AIMessage]
    B --> C[3. ToolMessage Execution Loop]
    C --> D[4. Parallel Calling & Error Handling]
    D --> E[5. LangGraph Prebuilt ToolNode & Agents]
```

---

## Companion Notebook, Related Topics & Further Reading
- Notebook: [`tool_calling_in_langchain.ipynb`](./tool_calling_in_langchain.ipynb)
- Companion Guide: [Tools in LangChain](../Tools%20in%20LangChain/README.md)
- Parent Module: [Module 07 — Tools & Agents](../README.md)
- Next Module: [Module 08 — MCP & Middleware](../../08-mcp-and-middleware/README.md)
- Full Handbook Index: [Root README](../../README.md)
- Official Docs: [LangChain Tools & Tool Calling](https://docs.langchain.com/oss/python/langchain/tools)