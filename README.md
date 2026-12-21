<div align="center">

![Applied LangChain Handbook Banner](./assets/banner.jpg)

# Applied LangChain Handbook

**From first ChatModel call to production RAG, tool-calling agents, MCP middleware, and LangSmith evaluations — a structured, hands-on engineering handbook for modern LangChain.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain v0.3 | v1.0+](https://img.shields.io/badge/LangChain-v0.3%20%7C%20v1.0%2B-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://docs.langchain.com/)
[![Documentation](https://img.shields.io/badge/Docs-24%20Linked%20Files-0EA5E9?style=for-the-badge)](#complete-documentation-index)
[![Learning Handbook](https://img.shields.io/badge/Type-Learning%20Handbook-10B981?style=for-the-badge)](#learning-roadmap)
[![PRs Welcome](https://img.shields.io/badge/Contributions-Welcome-F59E0B?style=for-the-badge)](#contribution-guidelines)

[About](#about-the-repository) •
[Roadmap](#learning-roadmap) •
[Documentation Index](#complete-documentation-index) •
[Learning Path](#recommended-learning-path) •
[Setup](#practical-learning) •
[Structure](#repository-structure) •
[Author](#author)

</div>

---

## About the Repository

The **Applied LangChain Handbook** is a practical, beginner-to-advanced learning repository designed to bridge the gap between quick tutorials and production-ready LLM engineering.

- **What it covers:** Core model abstractions, structured outputs, LCEL pipelines, conversational memory, Retrieval-Augmented Generation (fundamentals and advanced hybrid/reranking patterns), tool calling, agents, Model Context Protocol (MCP) adapters, security middleware, LangSmith observability, testing, and three end-to-end capstone projects — plus a companion LangGraph guide.
- **Who should use it:** Python developers, AI/ML engineers, students, and builders transitioning from legacy `LLMChain` tutorials to modern LangChain (`v0.3` / `v1.0+`) practices.
- **What you will learn:** How to design composable, testable, observable, and safe LLM systems with deterministic offline fallbacks so every concept can be explored immediately—even without paid API keys.
- **Why it is useful:** Every module pairs deep theory guides (`README.md`) with self-contained runnable Python scripts, notebooks, architecture diagrams, trade-off tables, and interview preparation notes.

### LangChain vs. LangGraph vs. LangSmith

Understanding which tool solves which problem is the foundation of modern LangChain engineering:

| Layer | Responsibility | Key Primitives Covered in This Repo |
| :--- | :--- | :--- |
| **LangChain** (`langchain`, `langchain-core`) | Provider-agnostic model/tool/prompt abstractions, LCEL pipelines, structured outputs, `create_agent`, middleware | `init_chat_model`, `BaseMessage`, `ChatPromptTemplate`, `Runnable`, `@tool`, `with_structured_output` |
| **LangGraph** (`langgraph`) | Low-level stateful, cyclic, durable orchestration runtime for complex agents and multi-agent workflows | `StateGraph`, `add_messages`, checkpointers (`MemorySaver`, `SqliteSaver`), `interrupt_before` |
| **LangSmith** (`langsmith`) | Observability, distributed tracing, dataset evaluations, and production monitoring | `@traceable`, `LANGSMITH_TRACING`, trajectory evals, LLM-as-a-Judge |

---

## Learning Roadmap

Follow the handbook sequentially from core model primitives to production systems:

```mermaid
flowchart TD
    classDef core fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc
    classDef rag fill:#1e293b,stroke:#34d399,stroke-width:2px,color:#f8fafc
    classDef agent fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#f8fafc
    classDef prod fill:#1e293b,stroke:#ec4899,stroke-width:2px,color:#f8fafc

    subgraph Beginner["Beginner: Foundations"]
        M1["01 Foundations<br/>ChatModels & Streaming"]:::core --> M2["02 Prompts &<br/>Structured Outputs"]:::core
        M2 --> M3["03 LCEL & Runnables<br/>(+ Chains Deep-Dive)"]:::core
    end

    subgraph Intermediate["Intermediate: State & RAG"]
        M3 --> M4["04 Memory &<br/>Persistence"]:::core
        M3 --> M5["05 RAG Fundamentals<br/>(Loaders, Splitters, Stores, Retrievers)"]:::rag
        M5 --> M6["06 Advanced RAG<br/>Hybrid, HyDE & Reranking"]:::rag
    end

    subgraph Advanced["Advanced: Agents, MCP & Quality"]
        M2 --> M7["07 Tools & Agents<br/>(+ Tools & Tool Calling Guides)"]:::agent
        M7 --> M8["08 MCP & Security<br/>Middleware"]:::agent
        M7 --> M9["09 Observability,<br/>Testing & Evals"]:::prod
        M4 & M7 --> LG["Companion Guide:<br/>LangGraph & Multi-Agent"]:::agent
    end

    subgraph Practice["Applied Capstones"]
        M6 & M8 & M9 --> M10["10 Capstone Projects<br/>RAG API • NL-to-SQL • MCP Researcher"]:::prod
    end
```

---

## Complete Documentation Index

Every Markdown (`.md`) file in this repository is indexed below for direct navigation—including nested deep-dive guides, consolidated references, companion guides, and sample data fixtures.

### Core Learning Modules (`01` – `09`)

| Module | Guide Link | Description | Key Scripts / Notebooks |
| :---: | :--- | :--- | :--- |
| **01** | [Foundations](./01-foundations/README.md) | `init_chat_model()`, typed message hierarchy, multimodal content blocks, streaming & batching, LangChain/LangGraph/LangSmith roles | `01_init_chat_model.py`, `02_messages_and_blocks.py`, `03_streaming_and_batching.py`, `LangChain Models/` |
| **02** | [Prompts & Structured Output](./02-prompts-and-structured-output/README.md) | `ChatPromptTemplate`, `MessagesPlaceholder`, few-shot selectors, `.with_structured_output()`, Pydantic v2, Output Parsers | `01_prompt_templates.py` – `04_output_parsers.py`, `Prompt_Example/`, `Output Parsers in LangChain/`, `Structured Output in LangChain/` |
| **03** | [LCEL & Runnables](./03-lcel-and-runnables/README.md) | Pipe operator (`\|`), `RunnableParallel`, `RunnablePassthrough`, `RunnableLambda`, routing, fallbacks & `configurable_fields` | `01_sequential_chains.py` – `03_routing_and_fallbacks.py`, `langchain-runnables/` |
| **04** | [Memory & Persistence](./04-memory-and-persistence/README.md) | `RunnableWithMessageHistory` & `InMemoryChatMessageHistory`, LangGraph checkpointers, `trim_messages()`, rolling summarization | `01_thread_persistence.py`, `02_message_trimming.py`, `03_summarization_memory.py` |
| **05** | [RAG Fundamentals](./05-rag-fundamentals/README.md) | Two-phase RAG architecture, document ingestion, chunking, embeddings, FAISS/Chroma stores, grounded LCEL chains | `01_document_loaders.py` – `04_basic_rag_chain.py`, `Youtube_Chatbot.ipynb` |
| **06** | [Advanced RAG](./06-advanced-rag/README.md) | Hybrid search (BM25 + dense vectors), Reciprocal Rank Fusion (RRF), multi-query, step-back, HyDE, Cross-Encoder reranking | `01_hybrid_search.py`, `02_query_transformation.py`, `03_reranking_pipeline.py` |
| **07** | [Tools & Agents](./07-tools-and-agents/README.md) | `@tool` decorator, Pydantic `args_schema`, prebuilt tools, ReAct loops, v0.3 `AgentExecutor` vs. v1.0+ `create_agent` | `01_custom_tools.py`, `02_prebuilt_tools.py`, `03_create_agent_loop.py` |
| **08** | [MCP & Middleware](./08-mcp-and-middleware/README.md) | Model Context Protocol (MCP) client/server adapters, regex/NER PII redaction, input/output guardrails, circuit breakers | `01_mcp_server_tools.py`, `02_pii_redaction.py`, `03_custom_middleware.py` |
| **09** | [Observability & Evals](./09-observability-and-evals/README.md) | LangSmith tracing (`LANGSMITH_TRACING`), `GenericFakeChatModel` CI/CD unit tests, RAG metrics, trajectory evals, LLM-as-a-Judge | `01_langsmith_tracing.py`, `02_unit_testing_llms.py`, `03_agent_trajectory_evals.py` |

### Nested Deep-Dive Guides

| Parent Module | Nested Guide | What It Covers |
| :--- | :--- | :--- |
| Module 03 | [Chains in LangChain](./03-lcel-and-runnables/Chains%20in%20LangChain/README.md) | Deep-dive comparing modern LCEL pipelines vs. legacy chain classes, plus `simple_chain.py`, `sequential_chain.py`, `parallel_chain.py`, `conditional_chain.py` |
| Module 05 | [Document Loaders in LangChain](./05-rag-fundamentals/Document%20Loaders%20in%20LangChain/README.md) | `BaseLoader`, `Document` schema, `load()` vs. `lazy_load()`, PDF/CSV/JSON/Web/Directory loaders, and custom loader subclasses |
| Module 05 | [Text Splitters in LangChain](./05-rag-fundamentals/Text%20Splitters%20in%20LangChain/README.md) | Character, Recursive, Token (`tiktoken`), Markdown/HTML Header, Language-aware code, and Semantic splitters |
| Module 05 | [Vector Stores in LangChain](./05-rag-fundamentals/Vector%20Stores%20in%20LangChain/README.md) | Distance metrics, FAISS, Chroma, Pinecone, Qdrant, Weaviate, pgvector, MMR, and `langchain_chroma.ipynb` |
| Module 05 | [Retrievers in LangChain](./05-rag-fundamentals/Retrievers%20in%20LangChain/README.md) | `BaseRetriever`, Similarity, MMR, BM25, `EnsembleRetriever`, `MultiQueryRetriever`, compression, and `langchain_retrievers.ipynb` |
| Module 07 | [Tools in LangChain](./07-tools-and-agents/Tools%20in%20LangChain/README.md) | `@tool`, `StructuredTool`, `BaseTool`, `InjectedToolArg`, `content_and_artifact`, error handling, and `tools_in_langchain.ipynb` |
| Module 07 | [Tool Calling in LangChain](./07-tools-and-agents/Tool%20Calling%20in%20LangChain/README.md) | `bind_tools()`, `tool_choice`, `ToolMessage` handshake, parallel calling, streaming tool chunks, and `tool_calling_in_langchain.ipynb` |

### Capstone Projects (`10-capstone-projects/`)

| Capstone | Documentation | Architecture & Core Focus |
| :---: | :--- | :--- |
| **01** | [RAG Knowledge Assistant](./10-capstone-projects/01-rag-knowledge-assistant/README.md) | FastAPI REST microservice (`/health`, `/query`) with Pydantic validation, FAISS vector indexing, and deterministic source citations |
| **02** | [NL-to-SQL Analyst](./10-capstone-projects/02-nl-to-sql-analyst/README.md) | Self-correcting SQL analyst (`LangChainSQLAnalyst`) with bounded retry loops, SQLite seed database, and read-only guardrails |
| **03** | [MCP Research Agent](./10-capstone-projects/03-mcp-research-agent/README.md) | Multi-tool research assistant (`PureLangChainResearchAgent`) with decoupled tool suite and Human-in-the-Loop approval gate before publishing |

### Consolidated Handbooks, Companion Guide & Data Fixtures

| File | Category | Description |
| :--- | :--- | :--- |
| [HANDBOOK.md](./HANDBOOK.md) | Consolidated Handbook | Single-file consolidated engineering reference covering Modules 01–09 and LangGraph concepts |
| [MASTER_HANDBOOK.md](./MASTER_HANDBOOK.md) | Consolidated Handbook | Mirror copy of `HANDBOOK.md` retained for link compatibility |
| [LangGraph Companion Guide](./_langgraph_for_separate_repo/README.md) | Companion Guide | `StateGraph`, reducers, conditional edges, HITL breakpoints, and multi-agent supervisor workflows (staged for a standalone repo) |
| [sample.md](./05-rag-fundamentals/data/sample.md) | Sample Data Fixture | Short Markdown document consumed by Module 05 document-loader examples |
| [books/readme.md](./05-rag-fundamentals/Document%20Loaders%20in%20LangChain/books/readme.md) | Sample Data Fixture | Placeholder file inside `Document Loaders in LangChain/books/` directory (17 bytes) |

---

## Recommended Learning Path

| Stage | Goal | Recommended Reading Order |
| :--- | :--- | :--- |
| **1. Beginner** | Make your first provider-agnostic model call, format prompts, enforce schemas, and chain steps cleanly | [01 Foundations](./01-foundations/README.md) → [02 Prompts & Structured Output](./02-prompts-and-structured-output/README.md) → [03 LCEL & Runnables](./03-lcel-and-runnables/README.md) → [Chains in LangChain](./03-lcel-and-runnables/Chains%20in%20LangChain/README.md) |
| **2. Intermediate** | Build stateful chat apps and grounded RAG pipelines over local documents | [04 Memory & Persistence](./04-memory-and-persistence/README.md) → [05 RAG Fundamentals](./05-rag-fundamentals/README.md) → [Loaders](./05-rag-fundamentals/Document%20Loaders%20in%20LangChain/README.md) / [Splitters](./05-rag-fundamentals/Text%20Splitters%20in%20LangChain/README.md) / [Stores](./05-rag-fundamentals/Vector%20Stores%20in%20LangChain/README.md) / [Retrievers](./05-rag-fundamentals/Retrievers%20in%20LangChain/README.md) → [06 Advanced RAG](./06-advanced-rag/README.md) |
| **3. Advanced** | Create tool-calling agents, connect MCP tools, enforce guardrails, trace, and evaluate | [07 Tools & Agents](./07-tools-and-agents/README.md) → [Tools](./07-tools-and-agents/Tools%20in%20LangChain/README.md) / [Tool Calling](./07-tools-and-agents/Tool%20Calling%20in%20LangChain/README.md) → [08 MCP & Middleware](./08-mcp-and-middleware/README.md) → [09 Observability & Evals](./09-observability-and-evals/README.md) → [LangGraph Companion Guide](./_langgraph_for_separate_repo/README.md) |
| **4. Practical Projects** | Combine everything into end-to-end systems | [01 RAG Knowledge Assistant](./10-capstone-projects/01-rag-knowledge-assistant/README.md) → [02 NL-to-SQL Analyst](./10-capstone-projects/02-nl-to-sql-analyst/README.md) → [03 MCP Research Agent](./10-capstone-projects/03-mcp-research-agent/README.md) |

---

## Practical Learning

### 1. Clone the Repository

```bash
git clone https://github.com/swapnil3104/Applied-Langchain-Handbook.git
cd Applied-Langchain-Handbook
```

### 2. Create a Python Virtual Environment & Install Dependencies

Requires **Python 3.10+**.

```bash
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (cmd):
# .venv\Scripts\activate.bat
# Linux / macOS:
# source .venv/bin/activate

pip install -e .
```

<details>
<summary><strong>Optional Extra Packages (for nested guides & provider demos)</strong></summary>

```bash
# Additional model providers & local models
pip install langchain-anthropic langchain-google-genai langchain-ollama langchain-huggingface

# v1.0+ compatibility for classic retrievers/chains (e.g., EnsembleRetriever, AgentExecutor)
pip install langchain-classic

# Standalone Chroma integration, document loaders, MCP adapters, and evals
pip install langchain-chroma pypdf pymupdf pdfplumber beautifulsoup4 tiktoken langchain-mcp-adapters
```

</details>

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Fill in whichever provider keys you use (optional for most scripts):

```env
OPENAI_API_KEY="your-openai-api-key-here"
GROQ_API_KEY="your-groq-api-key-here"
ANTHROPIC_API_KEY="your-anthropic-api-key-here"

# LangSmith Tracing & Observability (modern variable names)
LANGSMITH_TRACING="true"
LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
LANGSMITH_API_KEY="your-langsmith-api-key-here"
LANGSMITH_PROJECT="langchain-learning-path"
```

> **Offline / Zero-Key Mode:** Core module scripts include deterministic mock fallbacks so you can run and learn the control flow without spending API credits.

### 4. Run Any Module or Capstone

```bash
# Core modules
python 01-foundations/01_init_chat_model.py
python 04-memory-and-persistence/01_thread_persistence.py
python 06-advanced-rag/01_hybrid_search.py
python 07-tools-and-agents/03_create_agent_loop.py
python 09-observability-and-evals/01_langsmith_tracing.py

# Capstone 01 (FastAPI RAG Assistant)
cd 10-capstone-projects/01-rag-knowledge-assistant
python -m uvicorn main:app --reload --port 8000

# Capstone 02 (NL-to-SQL Analyst)
cd 10-capstone-projects/02-nl-to-sql-analyst
python agent.py

# Capstone 03 (MCP Research Agent)
cd 10-capstone-projects/03-mcp-research-agent
python agent.py
```

> **LangChain v0.3 vs. v1.0+ Compatibility Note:** Several classic recipes in this repo use `langchain.retrievers.EnsembleRetriever`, `create_tool_calling_agent`, and `AgentExecutor`. On **LangChain v1.0+**, install `langchain-classic` and import those legacy helpers from `langchain_classic.*`, or adopt the modern `create_agent` API from `langchain.agents` documented in [Module 07](./07-tools-and-agents/README.md).

---

## Technologies and Tools

Technologies actively used or documented inside this repository:

| Category | Technologies |
| :--- | :--- |
| **Language & Runtime** | Python 3.10+, `asyncio`, `python-dotenv` |
| **Orchestration & Ecosystem** | LangChain (`v0.3` / `v1.0+`), LangChain Core, LangChain Community, LangGraph, LangSmith |
| **LLM Providers & Local Models** | OpenAI, Anthropic, Google Gemini, Hugging Face, Ollama (local inference patterns) |
| **RAG & Vector Databases** | FAISS (`faiss-cpu`), Chroma (`chromadb`), BM25 (`rank-bm25`), PyPDF, Cross-Encoder reranking |
| **Protocols, APIs & Validation** | Model Context Protocol (MCP), FastAPI, Uvicorn, Pydantic v2 |
| **Testing & CLI** | Pytest, Rich, Jupyter Notebooks (`.ipynb`) |

---

## Repository Structure

```text
Applied-Langchain-Handbook/
├── 01-foundations/                        # ChatModels, content blocks, streaming & batching
│   ├── 01_init_chat_model.py
│   ├── 02_messages_and_blocks.py
│   ├── 03_streaming_and_batching.py
│   ├── LangChain Models/                  # Provider-specific LLM, ChatModel & Embedding demos
│   └── README.md
├── 02-prompts-and-structured-output/      # Prompt templates, few-shot, Pydantic & parsers
│   ├── 01_prompt_templates.py
│   ├── 02_few_shot_prompting.py
│   ├── 03_structured_outputs.py
│   ├── 04_output_parsers.py
│   ├── Output Parsers in LangChain/
│   ├── Prompt_Example/
│   ├── Structured Output in LangChain/
│   └── README.md
├── 03-lcel-and-runnables/                 # LCEL pipe syntax, parallel, routing & fallbacks
│   ├── 01_sequential_chains.py
│   ├── 02_parallel_execution.py
│   ├── 03_routing_and_fallbacks.py
│   ├── Chains in LangChain/               # Nested guide + chain scripts
│   ├── langchain-runnables/               # Focused Runnable primitive scripts
│   └── README.md
├── 04-memory-and-persistence/             # Session history, checkpointers, trimming, summaries
│   ├── 01_thread_persistence.py
│   ├── 02_message_trimming.py
│   ├── 03_summarization_memory.py
│   └── README.md
├── 05-rag-fundamentals/                   # Loaders, splitters, embeddings, stores & LCEL RAG
│   ├── 01_document_loaders.py
│   ├── 02_text_splitters.py
│   ├── 03_embeddings_and_stores.py
│   ├── 04_basic_rag_chain.py
│   ├── Youtube_Chatbot.ipynb
│   ├── data/                              # sample.csv, sample.md, sample_doc.txt
│   ├── Document Loaders in LangChain/     # Nested guide + scripts + books/ fixture
│   ├── Text Splitters in LangChain/       # Nested guide + scripts
│   ├── Vector Stores in LangChain/        # Nested guide + langchain_chroma.ipynb
│   ├── Retrievers in LangChain/           # Nested guide + langchain_retrievers.ipynb
│   └── README.md
├── 06-advanced-rag/                       # Hybrid BM25+Dense, HyDE & Cross-Encoder reranking
│   ├── 01_hybrid_search.py
│   ├── 02_query_transformation.py
│   ├── 03_reranking_pipeline.py
│   └── README.md
├── 07-tools-and-agents/                   # @tool, prebuilt tools, ReAct & create_agent
│   ├── 01_custom_tools.py
│   ├── 02_prebuilt_tools.py
│   ├── 03_create_agent_loop.py
│   ├── Tools in LangChain/                # Nested guide + tools_in_langchain.ipynb
│   ├── Tool Calling in LangChain/         # Nested guide + tool_calling_in_langchain.ipynb
│   └── README.md
├── 08-mcp-and-middleware/                 # MCP adapters, PII redaction & guardrails
│   ├── 01_mcp_server_tools.py
│   ├── 02_pii_redaction.py
│   ├── 03_custom_middleware.py
│   └── README.md
├── 09-observability-and-evals/            # LangSmith tracing, fake-model tests, evals
│   ├── 01_langsmith_tracing.py
│   ├── 02_unit_testing_llms.py
│   ├── 03_agent_trajectory_evals.py
│   └── README.md
├── 10-capstone-projects/                  # End-to-end applied projects
│   ├── 01-rag-knowledge-assistant/        # main.py, rag_service.py, README.md
│   ├── 02-nl-to-sql-analyst/              # agent.py, db.py, README.md
│   └── 03-mcp-research-agent/             # agent.py, tools.py, README.md
├── _langgraph_for_separate_repo/          # Staged LangGraph & multi-agent companion guide
│   ├── 01_state_and_nodes.py
│   ├── 02_conditional_edges.py
│   ├── 03_human_in_the_loop.py
│   ├── 04_multi_agent_supervisor.py
│   └── README.md
├── .env.example                           # Environment variable template
├── assets/
│   └── banner.jpg                         # Root README header banner
├── HANDBOOK.md                            # Consolidated single-file handbook
├── MASTER_HANDBOOK.md                     # Mirror of HANDBOOK.md
├── pyproject.toml                         # Package metadata and dependencies
└── README.md                              # Root landing page and complete index
```

---

## Learning Resources

### Official Documentation & Courses
- **[LangChain Documentation](https://docs.langchain.com/)** — Official docs for LangChain, LangGraph, and LangSmith.
- **[LangChain Academy](https://academy.langchain.com/)** — Free hands-on courses covering LangChain, LangGraph, and LangSmith.
- **[Model Context Protocol](https://modelcontextprotocol.io/)** — Official MCP specification and server directory.
- **[Pydantic v2 Docs](https://docs.pydantic.dev/latest/)** — Schema modeling and validation reference.

### Companion & Community Repositories
- **[swapnil3104/RAG-Engineering](https://github.com/swapnil3104/RAG-Engineering)** — Companion deep-dive repository for production RAG pipelines, chunking benchmarks, and hybrid retrieval.
- **[langchain-ai/learning-langchain](https://github.com/langchain-ai/learning-langchain)** — Code examples accompanying *"Learning LangChain"* (O'Reilly).
- **[langchain-ai/langchain-academy](https://github.com/langchain-ai/langchain-academy)** — Companion notebooks for LangChain Academy.
- **[microsoft/langchain-for-beginners](https://github.com/microsoft/langchain-for-beginners)** — Structured beginner course covering agents, RAG, and MCP.

---

## Contribution Guidelines

Contributions that make this handbook clearer, more accurate, or more practical are welcome!

1. **Fork** the repository and create a descriptive branch:
   ```bash
   git checkout -b docs/improve-module-05-examples
   ```
2. **Make focused edits:** fix typos, update version notes, add runnable examples (with offline mock fallbacks where applicable), or refine diagrams.
3. **Verify your changes:** run any modified Python script and double-check that every Markdown link resolves to a real file.
4. **Commit** with a clear message (e.g., `docs(rag): clarify Chroma import path for v1.0`) and **push** to your fork.
5. **Open a Pull Request** explaining what changed and why.

Found a broken link, outdated API, or missing concept? [Open an issue](https://github.com/swapnil3104/Applied-Langchain-Handbook/issues).

---

## Author

**Swapnil Patil**

- GitHub: [github.com/swapnil3104](https://github.com/swapnil3104)
- Repository: [github.com/swapnil3104/Applied-Langchain-Handbook](https://github.com/swapnil3104/Applied-Langchain-Handbook)
- Companion RAG Repo: [github.com/swapnil3104/RAG-Engineering](https://github.com/swapnil3104/RAG-Engineering)

---

<div align="center">

**Learn deeply, experiment safely, and share what you build.**

If this handbook helped you master LangChain, consider starring the repository or contributing an improvement back to the community.

[![Star on GitHub](https://img.shields.io/github/stars/swapnil3104/Applied-Langchain-Handbook?style=social)](https://github.com/swapnil3104/Applied-Langchain-Handbook)

</div>
