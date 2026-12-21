# 🔗 Chains in LangChain: Complete Learning Resource

> **A comprehensive, developer-focused guide to mastering workflows, pipelines, and orchestration in LangChain using modern LangChain Expression Language (LCEL) and legacy paradigms.**

> [!NOTE]
> **Part of [Module 03: LCEL & Runnables](../README.md)**
>
> **Prerequisites:** Python 3.10+, [Module 01 — Foundations](../../01-foundations/README.md), and [Module 02 — Prompts & Structured Output](../../02-prompts-and-structured-output/README.md).
>
> **Version Compatibility Note (LangChain v1.0+):** Classic helper chains (`LLMChain`, `SequentialChain`, `create_stuff_documents_chain`, `create_history_aware_retriever`, `create_retrieval_chain`) moved to the **`langchain-classic`** package (`from langchain_classic.chains import ...`). Modern code should prefer direct LCEL composition or LangGraph.

---

## 📑 Table of Contents

1. [Introduction & Fundamentals](#-1-introduction--fundamentals)
2. [Core Concepts & Terminology](#-2-core-concepts--terminology)
3. [Architecture & Workflow](#-3-architecture--workflow)
4. [LangChain Expression Language (LCEL)](#-4-langchain-expression-language-lcel)
5. [Types of Chains (Modern vs. Legacy)](#-5-types-of-chains-modern-vs-legacy)
6. [Practical Code Examples](#-6-practical-code-examples)
7. [Advanced Chain Concepts](#-7-advanced-chain-concepts)
8. [Real-World Use Cases](#-8-real-world-use-cases)
9. [Advantages & Limitations](#-9-advantages--limitations)
10. [Best Practices & Common Mistakes](#-10-best-practices--common-mistakes)
11. [Mini-Project: Automated Blog Content Generator](#-11-mini-project-automated-blog-content-generator)
12. [Interview Preparation & Key Takeaways](#-12-interview-preparation--key-takeaways)
13. [Quick Revision & Cheat Sheet](#-13-quick-revision--cheat-sheet)
14. [Companion Scripts, Related Topics & Further Reading](#14-companion-scripts-related-topics--further-reading)

---

## 🌟 1. Introduction & Fundamentals

### 1.1 What is a Chain in LangChain?
In **LangChain**, a **Chain** is a sequence of calls—whether to a Large Language Model (LLM), a tool, a data preprocessing step, or another chain—linked together to accomplish a complex task. 

While a single LLM call is sufficient for simple Q&A, real-world AI applications require multi-step reasoning, data retrieval, formatting, and conditional logic. Chains provide the **orchestration layer** that connects modular components into a cohesive execution pipeline.

### 1.2 Why Do We Need Chains?
* **Modularity:** Break complex tasks into smaller, testable, and reusable sub-tasks.
* **Context Management:** Pass outputs from one step seamlessly as inputs to the next step.
* **Standardization:** Provide a unified interface (`invoke`, `stream`, `batch`) regardless of underlying complexity.
* **State & Memory Integration:** Easily inject conversational history or external retrieved context into prompts.

### 1.3 Evolution of Chains
LangChain has evolved from rigid, class-based abstractions (`LLMChain`, `SequentialChain`) to a declarative, composable pipe-based architecture known as **LCEL (LangChain Expression Language)**.

| Era | Paradigm | Primary Mechanism | Status |
| :--- | :--- | :--- | :--- |
| **v0.0.x (Legacy)** | Class Inheritance (`Chain` subclasses) | Object instantiation & `run()` / `__call__()` | Deprecated / Legacy |
| **v0.1.x - v0.3.x+ (Modern)** | Functional Composition (**LCEL**) | Unix-style pipe operator (`\|`) & `Runnable` protocol | **Recommended Standard** |

---

## 🧠 2. Core Concepts & Terminology

Understanding chains requires familiarity with the building blocks that sit inside them:

| Term | Description | Role in a Chain |
| :--- | :--- | :--- |
| **Runnable** | The foundational interface in modern LangChain. Every component (Prompt, Model, Parser) is a `Runnable`. | Ensures every step supports `invoke`, `batch`, `stream`, and async equivalents. |
| **PromptTemplate** | A parameterized string or chat message structure that formats raw inputs into model-ready instructions. | **Input Layer:** Translates user variables into structured prompts. |
| **ChatModel / LLM** | The core intelligence engine (e.g., `ChatOpenAI`, `ChatAnthropic`, `ChatGoogleGenerativeAI`). | **Processing Layer:** Generates completions or chat messages based on prompts. |
| **OutputParser** | Transforms raw LLM text/message outputs into structured formats (JSON, Pydantic, Lists, Strings). | **Output Layer:** Ensures downstream code receives predictable data types. |
| **RunnablePassthrough** | Passes inputs through unchanged or adds extra keys to the current dictionary state. | **Routing/State:** Preserves original user queries alongside retrieved context. |
| **RunnableParallel** | Executes multiple Runnables concurrently using the same input and returns a dictionary of results. | **Concurrency:** Speeds up independent tasks (e.g., summarizing + extracting keywords). |
| **RunnableLambda** | Wraps any standard Python function into a `Runnable` component. | **Custom Logic:** Injects custom data cleaning, math, or API calls into a chain. |

---

## 🏗️ 3. Architecture & Workflow

### 3.1 Basic Linear Chain Flow
A standard LCEL chain transforms raw input dictionaries into structured final outputs step-by-step.

```mermaid
flowchart LR
    A[User Input Dict<br/>'topic': 'AI'] --> B[PromptTemplate]
    B --> C[Formatted PromptValue]
    C --> D[ChatModel / LLM]
    D --> E[AIMessage Object]
    E --> F[OutputParser]
    F --> G[Final Output<br/>String / JSON]

    style A fill:#e1f5fe,stroke:#0288d1,stroke-width:2px
    style D fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    style G fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
```

### 3.2 Retrieval-Augmented Generation (RAG) Chain Flow
In advanced workflows, chains branch out to fetch external data before combining it with the original query.

```mermaid
flowchart TD
    Input[User Question] --> Split{RunnableParallel}
    Split -->|Branch 1: Retrieve| Retriever[Vector Store Retriever]
    Split -->|Branch 2: Preserve| Passthrough[RunnablePassthrough]
    
    Retriever --> FormatDocs[Format Documents]
    FormatDocs --> Context[Context String]
    Passthrough --> Question[Original Question]
    
    Context --> Prompt[RAG Prompt Template]
    Question --> Prompt
    
    Prompt --> LLM[ChatModel]
    LLM --> Parser[StrOutputParser]
    Parser --> Output[Grounded Answer]

    style Split fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style LLM fill:#fff3e0,stroke:#f57c00,stroke-width:2px
```

---

## ⚡ 4. LangChain Expression Language (LCEL)

**LCEL** is a declarative way to compose chains together. Any two `Runnable` objects can be chained together using the `|` (pipe) operator, forming a `RunnableSequence`.

### 4.1 Mathematical Representation of LCEL
Conceptually, a chain behaves like functional composition where the output of function $f$ becomes the input of function $g$:

$$
\text{Chain}(x) = (h \circ g \circ f)(x) = h(g(f(x)))
$$

Where:
* $x$ = Initial input dictionary
* $f$ = `PromptTemplate`
* $g$ = `ChatModel`
* $h$ = `OutputParser`

### 4.2 The Unified Runnable Interface
Every chain built with LCEL automatically inherits the following execution methods without extra boilerplate:

| Method | Async Equivalent | Description |
| :--- | :--- | :--- |
| `chain.invoke(input)` | `await chain.ainvoke(input)` | Calls the chain on a single input and waits for the complete result. |
| `chain.stream(input)` | `async for chunk in chain.astream(input)` | Streams output chunks as soon as they are generated by the LLM. |
| `chain.batch([in1, in2])` | `await chain.abatch([in1, in2])` | Processes a list of inputs in parallel with built-in concurrency control. |
| `chain.astream_events()` | `async for event in chain.astream_events()` | Streams intermediate steps, token usage, and tool calls for debugging/UI. |

---

## 🧩 5. Types of Chains (Modern vs. Legacy)

When studying LangChain documentation or existing codebases, you will encounter both legacy chain classes and modern LCEL patterns.

| Chain Pattern | Legacy Class Name | Modern LCEL Equivalent | Purpose |
| :--- | :--- | :--- | :--- |
| **Basic Chain** | `LLMChain` | `prompt \| llm \| parser` | Single prompt + LLM + output parser. |
| **Sequential Chain** | `SimpleSequentialChain` / `SequentialChain` | `chain1 \| chain2` or `RunnablePassthrough.assign()` | Output of Step 1 feeds into Step 2. |
| **Parallel Chain** | *No native simple class* | `RunnableParallel(a=chain1, b=chain2)` | Runs multiple chains simultaneously on the same input. |
| **Router / Branching** | `MultiPromptChain` / `LLMRouterChain` | `RunnableBranch` or Structured Output Routing | Dynamically selects the next chain based on input intent. |
| **Document Stuffing** | `StuffDocumentsChain` | `create_stuff_documents_chain` | Stuffs all retrieved documents into a single prompt context. |
| **Map-Reduce** | `MapReduceDocumentsChain` | Custom LCEL with `.map()` + combine step | Summarizes large documents chunk-by-chunk, then merges summaries. |
| **Conversational RAG** | `ConversationalRetrievalChain` | `create_history_aware_retriever` + `create_retrieval_chain` | Handles multi-turn chat history alongside document retrieval. |

---

## 💻 6. Practical Code Examples

### 6.1 Basic LCEL Chain (`Prompt | Model | Parser`)
This is the foundational "Hello World" of modern LangChain chains.

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Define components
prompt = ChatPromptTemplate.from_template(
    "Explain {concept} to a {audience} in 2 concise sentences."
)
model = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
parser = StrOutputParser()

# 2. Compose the chain using the pipe operator
chain = prompt | model | parser

# 3. Execute synchronously
response = chain.invoke({"concept": "Quantum Computing", "audience": "10-year-old"})
print(response)

# 4. Execute via streaming
for chunk in chain.stream({"concept": "Neural Networks", "audience": "Product Manager"}):
    print(chunk, end="", flush=True)
```

### 6.2 Multi-Step Sequential Chain (`RunnablePassthrough.assign`)
When chaining multiple LLM calls, `RunnablePassthrough.assign()` lets you preserve existing dictionary keys while adding new computed keys.

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

model = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

# Step 1: Generate a company name
name_prompt = ChatPromptTemplate.from_template(
    "Suggest one creative startup name for a company that makes {product}."
)
name_chain = name_prompt | model | parser

# Step 2: Generate a tagline using the generated company name
tagline_prompt = ChatPromptTemplate.from_template(
    "Write a catchy 5-word tagline for {company_name}, which builds {product}."
)
tagline_chain = tagline_prompt | model | parser

# Combine into a multi-step pipeline preserving intermediate state
full_chain = (
    RunnablePassthrough.assign(company_name=name_chain)
    | RunnablePassthrough.assign(tagline=tagline_chain)
)

result = full_chain.invoke({"product": "solar-powered backpacks"})
print(result)
# Output: {'product': 'solar-powered backpacks', 'company_name': 'SunPack', 'tagline': 'Carry the power of sunlight.'}
```

### 6.3 Parallel Execution (`RunnableParallel`)
Execute multiple independent chains concurrently to reduce total latency.

```python
from langchain_core.runnables import RunnableParallel
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

model = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

pros_chain = ChatPromptTemplate.from_template("List 3 pros of {topic}.") | model | parser
cons_chain = ChatPromptTemplate.from_template("List 3 cons of {topic}.") | model | parser

# Both chains run at the same time
parallel_chain = RunnableParallel(
    pros=pros_chain,
    cons=cons_chain
)

analysis = parallel_chain.invoke({"topic": "Remote Work"})
print("PROS:\n", analysis["pros"])
print("\nCONS:\n", analysis["cons"])
```

---

## 🚀 7. Advanced Chain Concepts

### 7.1 Conditional Routing (`RunnableBranch`)
`RunnableBranch` evaluates conditions in order and routes execution to the first matching chain (similar to `if / elif / else`).

```mermaid
flowchart TD
    Query[Input Query] --> Classifier[Topic Classifier Chain]
    Classifier --> Branch{RunnableBranch}
    Branch -->|topic == 'billing'| BillingChain[Billing Support Chain]
    Branch -->|topic == 'technical'| TechChain[Technical Support Chain]
    Branch -->|default| GeneralChain[General FAQ Chain]

    style Branch fill:#fff9c4,stroke:#fbc02d,stroke-width:2px
```

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda

def route_logic(info):
    if "billing" in info["category"].lower():
        return RunnableLambda(lambda x: "Routing to Billing Department...")
    elif "tech" in info["category"].lower():
        return RunnableLambda(lambda x: "Routing to Technical Support...")
    return RunnableLambda(lambda x: "Routing to General Support...")

# Dynamic routing using RunnableLambda
router_chain = {"category": classification_chain, "query": lambda x: x["query"]} | RunnableLambda(route_logic)
```

### 7.2 Custom Functions (`RunnableLambda`) & Coercion
Any Python function placed inside an LCEL pipe is automatically coerced into a `RunnableLambda`.

```python
from langchain_core.runnables import RunnableLambda

def clean_text(text: str) -> str:
    return text.strip().upper()

# Automatic coercion of Python function into Runnable
chain = prompt | model | StrOutputParser() | clean_text
```

### 7.3 Fallbacks, Retries & Configurations
Production chains must handle API rate limits, network timeouts, and malformed JSON gracefully:

* **Retries:** `chain.with_retry(stop_after_attempt=3)` automatically retries transient failures with exponential backoff.
* **Fallbacks:** `primary_chain.with_fallbacks([backup_chain])` switches to a secondary model (e.g., falling back from GPT-4o to Claude 3.5 Sonnet or GPT-4o-mini) if the primary provider fails.
* **Runtime Config:** `chain.invoke(input, config={"callbacks": [ConsoleCallbackHandler()], "max_concurrency": 5})` controls execution behavior without modifying chain code.

### 7.4 Adding Conversational Memory (`RunnableWithMessageHistory`)
Stateless chains can be wrapped with `RunnableWithMessageHistory` to automatically load and save chat messages per `session_id`.

```python
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

conversational_chain = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

conversational_chain.invoke(
    {"input": "Hi, I'm Alex."},
    config={"configurable": {"session_id": "user_123"}}
)
```

> **Note:** `InMemoryChatMessageHistory` from `langchain_core.chat_history` replaces the legacy `ChatMessageHistory` import from `langchain_community`. For stateful agents built with LangGraph / `create_agent`, prefer LangGraph checkpointers (see [Module 04 — Memory & Persistence](../../04-memory-and-persistence/README.md)).

---

## 🌍 8. Real-World Use Cases

| Use Case | Chain Architecture | Business Impact |
| :--- | :--- | :--- |
| **Customer Support Triage** | Classifier Chain $\rightarrow$ `RunnableBranch` $\rightarrow$ Specialized RAG Chains | Automates ticket routing and resolves 60%+ of Tier-1 queries instantly. |
| **Document Intelligence** | Document Loader $\rightarrow$ Map-Reduce / Stuff Chain $\rightarrow$ Structured JSON Parser | Extracts key clauses, dates, and risks from legal contracts. |
| **E-Commerce SEO Generator** | Product Specs $\rightarrow$ `RunnableParallel` (Title + Description + Tags) | Generates consistent, high-converting product listings at scale. |
| **SQL Query Assistant** | Schema Retriever $\rightarrow$ SQL Generator Chain $\rightarrow$ Validator $\rightarrow$ Executor | Enables non-technical teams to query databases using natural language. |
| **Code Review Pipeline** | Git Diff $\rightarrow$ Security Audit Chain + Style Check Chain $\rightarrow$ Summary | Provides automated first-pass PR reviews before human inspection. |

---

## ⚖️ 9. Advantages & Limitations

### ✅ Advantages
1. **First-Class Streaming:** Tokens stream end-to-end through intermediate parsers seamlessly.
2. **Async & Parallel Native:** Built-in `ainvoke`, `abatch`, and `RunnableParallel` maximize throughput.
3. **Observability Ready:** Seamless integration with **LangSmith** for step-by-step latency, token cost, and trace inspection.
4. **Type Safety & Schema Inspection:** Chains expose `.input_schema` and `.output_schema` (Pydantic models) for API deployment (e.g., FastAPI or LangSmith Deployment).

### ❌ Limitations
1. **Cyclic Loops are Hard:** LCEL is designed for **Directed Acyclic Graphs (DAGs)**. If your workflow requires complex loops, self-correction cycles, or multi-agent state machines, use **LangGraph** instead.
2. **Debugging Pipe Syntax:** Deeply nested `RunnableParallel` and `RunnablePassthrough` dictionaries can produce cryptic `KeyError` or type mismatch errors if schemas aren't tracked carefully.
3. **Abstraction Overhead:** Over-chaining simple logic can make code harder to read than standard Python functions.

---

## 🛡️ 10. Best Practices & Common Mistakes

### 💡 Best Practices
* **Always Use Output Parsers:** Never rely on raw `AIMessage` objects downstream; terminate chains with `StrOutputParser()`, `JsonOutputParser()`, or `.with_structured_output(PydanticModel)`.
* **Keep Prompts Modular:** Separate system instructions from user variables using `ChatPromptTemplate.from_messages([("system", ...), ("human", ...)])`.
* **Use `RunnablePassthrough.assign()`:** Prefer `.assign()` over manual dictionary reconstruction to keep data flow readable.
* **Set Concurrency Limits:** When using `.batch()`, pass `config={"max_concurrency": 5}` to avoid hitting LLM provider rate limits (`429 Too Many Requests`).

### ⚠️ Common Mistakes
| Mistake | Why It Fails | How to Fix |
| :--- | :--- | :--- |
| **Passing a string instead of a dict** | `PromptTemplate` expects a dictionary matching its `{variables}`. | Pass `{"topic": "AI"}` instead of `"AI"` (unless using `RunnablePassthrough()`). |
| **Forgetting `StrOutputParser()`** | Passing an `AIMessage` directly into another `PromptTemplate` inserts metadata noise. | Always add `\| StrOutputParser()` between LLM calls. |
| **Using Legacy `LLMChain`** | Misses out on modern streaming, async, and LangSmith tracing features. | Refactor `LLMChain(llm=llm, prompt=prompt)` to `prompt \| llm`. |
| **Building Loops in LCEL** | Leads to recursion errors or unreadable hacky lambdas. | Migrate cyclic/agentic workflows to **LangGraph**. |

---

## 🛠️ 11. Mini-Project: Automated Blog Content Generator

Below is a complete, production-style LCEL pipeline that takes a raw topic, generates an outline, drafts an introduction, generates SEO keywords in parallel, and formats the final output.

```python
import os
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# Ensure API Key is set: os.environ["OPENAI_API_KEY"] = "sk-..."

# 1. Initialize Model
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
str_parser = StrOutputParser()

# 2. Define Structured Output Schema for SEO Metadata
class SEOMetadata(BaseModel):
    seo_title: str = Field(description="Catchy SEO-optimized title under 60 characters")
    keywords: list[str] = Field(description="List of 5 high-impact SEO keywords")

# 3. Sub-Chain A: Outline Generator
outline_prompt = ChatPromptTemplate.from_template(
    "Create a 3-point blog post outline for the topic: {topic}"
)
outline_chain = outline_prompt | llm | str_parser

# 4. Sub-Chain B: SEO Metadata Generator (Structured Output)
seo_prompt = ChatPromptTemplate.from_template(
    "Generate SEO metadata for a blog post about: {topic}"
)
seo_chain = seo_prompt | llm.with_structured_output(SEOMetadata)

# 5. Sub-Chain C: Introduction Writer (Depends on Topic + Outline)
intro_prompt = ChatPromptTemplate.from_template(
    "Write an engaging 100-word blog introduction based on this outline:\n\nTopic: {topic}\nOutline:\n{outline}"
)
intro_chain = intro_prompt | llm | str_parser

# 6. Compose Full Pipeline (Parallel + Sequential)
blog_pipeline = (
    RunnableParallel(
        topic=RunnablePassthrough(),
        outline=outline_chain,
        seo=seo_chain
    )
    | RunnablePassthrough.assign(introduction=intro_chain)
)

# 7. Run the Mini-Project
if __name__ == "__main__":
    result = blog_pipeline.invoke("The Future of Edge AI in Healthcare")
    
    print(f"📌 SEO TITLE: {result['seo'].seo_title}")
    print(f"🏷️ KEYWORDS: {', '.join(result['seo'].keywords)}")
    print(f"\n📋 OUTLINE:\n{result['outline']}")
    print(f"\n✍️ INTRODUCTION:\n{result['introduction']}")
```

---

## 🎯 12. Interview Preparation & Key Takeaways

1. **Q: What is LCEL and why did LangChain replace `LLMChain` with it?**
   * *A:* LCEL (LangChain Expression Language) is a declarative composition framework built on the `Runnable` protocol. It replaced `LLMChain` to provide native async support, end-to-end token streaming, automatic parallelization, simplified fallback/retry handling, and cleaner syntax via the `|` operator.
2. **Q: How does `RunnablePassthrough` differ from `RunnableParallel`?**
   * *A:* `RunnablePassthrough` forwards input unchanged (or appends new fields via `.assign()`), whereas `RunnableParallel` executes multiple distinct Runnables concurrently on the same input and merges their outputs into a single dictionary.
3. **Q: When should you choose LangGraph over a standard LangChain LCEL Chain?**
   * *A:* Use LCEL Chains for linear or branching **DAG (Directed Acyclic Graph)** workflows (e.g., RAG, extraction, summarization). Use **LangGraph** when the workflow requires **cycles/loops**, persistent state across multi-agent steps, or human-in-the-loop approval interrupts.
4. **Q: How do you inspect intermediate inputs and outputs inside a complex LCEL chain?**
   * *A:* You can insert `RunnableLambda(lambda x: print(x) or x)` between pipe steps, inspect `.get_graph().print_ascii()`, or trace execution visually using **LangSmith**.

---

## ⚡ 13. Quick Revision & Cheat Sheet

### 🔑 Core Formula & Pipe Syntax
$$
\text{LCEL Pipeline} = \text{Input} \xrightarrow{\text{dict}} \text{Prompt} \xrightarrow{\text{PromptValue}} \text{LLM} \xrightarrow{\text{AIMessage}} \text{Parser} \xrightarrow{\text{str / JSON}} \text{Output}
$$

### 📌 Essential Commands & Snippets
```python
# 1. Basic Pipe
chain = prompt | model | StrOutputParser()

# 2. Execution Modes
chain.invoke({"key": "val"})          # Synchronous single call
await chain.ainvoke({"key": "val"})   # Asynchronous single call
chain.stream({"key": "val"})          # Generator yielding chunks
chain.batch([{"key": "1"}, {"key": "2"}]) # Parallel batch execution

# 3. Parallel & State Assignment
parallel = RunnableParallel(a=chain_a, b=chain_b)
enrich = RunnablePassthrough.assign(new_key=sub_chain)

# 4. Resilience
resilient_chain = chain.with_retry(stop_after_attempt=3).with_fallbacks([backup_chain])

# 5. Visualization
chain.get_graph().print_ascii()
```

### 🗺️ Learning Roadmap Summary
```mermaid
flowchart LR
    S1[1. Master Runnables<br/>Prompt, Model, Parser] --> S2[2. Linear Chains<br/>Pipe Operator]
    S2 --> S3[3. State & Concurrency<br/>Passthrough & Parallel]
    S3 --> S4[4. RAG & Memory<br/>Retrievers & History]
    S4 --> S5[5. Production & Agents<br/>Fallbacks & LangGraph]

    style S1 fill:#e3f2fd,stroke:#1565c0
    style S3 fill:#e8f5e9,stroke:#2e7d32
    style S5 fill:#fce4ec,stroke:#c2185b
```

---

## 14. Companion Scripts, Related Topics & Further Reading

### Scripts in This Directory

| File | Pattern Demonstrated |
| :--- | :--- |
| [`simple_chain.py`](./simple_chain.py) | Basic `prompt \| model \| parser` LCEL chain |
| [`sequential_chain.py`](./sequential_chain.py) | Multi-step sequential chaining |
| [`parallel_chain.py`](./parallel_chain.py) | Concurrent execution with `RunnableParallel` |
| [`conditional_chain.py`](./conditional_chain.py) | Branching/routing logic with `RunnableBranch` |

### Related Topics
- Parent Module: [Module 03 — LCEL & Runnables](../README.md)
- Next: [Module 04 — Memory & Persistence](../../04-memory-and-persistence/README.md)
- Full Handbook Index: [Root README](../../README.md)

### Further Reading
- [LangChain Official Documentation](https://docs.langchain.com/)
- [LangChain v1.0 `langchain-classic` Migration Guide](https://docs.langchain.com/)