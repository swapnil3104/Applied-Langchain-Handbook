# 🔍 Retrievers in LangChain: Complete Learning Guide

A **Retriever** in LangChain is a foundational interface that returns relevant documents given an unstructured query. Unlike a Vector Store (which stores data and performs similarity searches), a Retriever is purely a **read/fetch interface** designed to seamlessly integrate into Retrieval-Augmented Generation (RAG) pipelines using the LangChain Expression Language (LCEL).

> [!NOTE]
> **Part of [Module 05: RAG Fundamentals](../README.md)**
>
> **Prerequisites:** [Vector Stores in LangChain](../Vector%20Stores%20in%20LangChain/README.md) and [Module 03 — LCEL & Runnables](../../03-lcel-and-runnables/README.md).
>
> **LangChain v1.0+ Migration Note:** Wrapper retrievers formerly under `langchain.retrievers` (`MultiQueryRetriever`, `ContextualCompressionRetriever`, `EnsembleRetriever`, `ParentDocumentRetriever`) moved to **`langchain_classic.retrievers`** (`pip install langchain-classic`). Vector store `.as_retriever()` and `langchain_community.retrievers.BM25Retriever` remain unchanged.

## 📑 Table of Contents

1. [Fundamentals & Core Architecture](#1--fundamentals--core-architecture)
2. [Important Concepts & Terminology](#2--important-concepts--terminology)
3. [Retriever vs. Vector Store](#3--retriever-vs-vector-store)
4. [Types of Retrievers in LangChain](#4--types-of-retrievers-in-langchain)
5. [Practical Code Examples](#5--practical-code-examples)
6. [Advanced Retrieval Strategies](#6--advanced-retrieval-strategies)
7. [Real-World Use Cases](#7--real-world-use-cases)
8. [Advantages & Limitations](#8--advantages---limitations)
9. [Best Practices & Common Mistakes](#9--best-practices---common-mistakes)
10. [Interview Preparation Points](#10--interview-preparation-points)
11. [Mini-Project: Production-Grade Hybrid Retriever](#11--mini-project-production-grade-hybrid-retriever)
12. [Quick Revision & Roadmap](#12--quick-revision--roadmap)
13. [Official Documentation](#13--official-documentation)
14. [Detailed RAG Reference](#14--detailed-rag-reference)

## 1. 🧠 Fundamentals & Core Architecture

In LangChain, every retriever inherits from the `BaseRetriever` abstract class, which implements the `Runnable` interface. This means you can invoke retrievers using standard LCEL methods: `.invoke()`, `.batch()`, and `.stream()`.

### 🔄 How a Retriever Fits into RAG

```mermaid
flowchart LR
    A[User Query] --> B[Retriever]
    B --> C[(Knowledge Source / Vector DB / Web / SQL)]
    C --> B
    B --> D[Top-k Relevant Documents]
    D --> E[Prompt Template + Context]
    E --> F[LLM]
    F --> G[Grounded Final Answer]
```

### 🧩 Key Interface Definition

* **Input:** `str` (Natural language query)

* **Output:** `List[Document]` (Each `Document` contains `page_content` and `metadata`)

## 2. 📚 Important Concepts & Terminology

| Term | Description | Example / Role | 
| ----- | ----- | ----- | 
| **`Document`** | Core LangChain data object containing text and metadata. | `Document(page_content="...", metadata={"source": "doc.pdf"})` | 
| **`Top-k` ($k$)** | The number of most relevant documents returned by the retriever. | `search_kwargs={"k": 4}` | 
| **Similarity Search** | Finds documents closest to the query vector in embedding space. | Default retrieval mode | 
| **MMR (Maximal Marginal Relevance)** | Balances relevance to the query with diversity among returned documents. | Reduces redundant chunks | 
| **Hybrid Search** | Combines dense (semantic/vector) and sparse (keyword/BM25) retrieval. | Best for exact codes + semantic meaning | 
| **Reranking** | Re-scores retrieved documents using a Cross-Encoder model for higher precision. | Cohere Rerank, BGE-Reranker | 
| **Parent-Child Chunking** | Searches small chunks for accuracy, returns larger parent chunks for context. | `ParentDocumentRetriever` | 

### 📐 Core Mathematical Formulas

**1. Cosine Similarity (Dense Retrieval)**
Used by most vector-store-backed retrievers to measure semantic closeness between query vector $q$ and document vector $d$:

$$
\text{CosineSimilarity}(q, d) = \frac{q \cdot d}{\Vert{}q\Vert{} \Vert{}d\Vert{}}
$$

**2. Maximal Marginal Relevance (MMR)**
Selects the next document $d_i$ from remaining documents $R$ that maximizes relevance to query $q$ while minimizing similarity to already selected documents $S$:

$$
\text{MMR} = \arg\max_{d_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}_1(d_i, q) - (1 - \lambda) \cdot \max_{d_j \in S} \text{Sim}_2(d_i, d_j) \right]
$$

*(where $\lambda \in [0, 1]$ controls the relevance vs. diversity trade-off)*

**3. Reciprocal Rank Fusion (RRF)**
Used in `EnsembleRetriever` to combine rankings from multiple retrievers without needing score normalization:

$$
\text{RRFScore}(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d)}
$$

*(where $k$ is typically $60$, and $w_r$ is the weight of retriever $r$)*

## 3. ⚖️ Retriever vs. Vector Store

| Feature | Vector Store | Retriever | 
| ----- | ----- | ----- | 
| **Primary Purpose** | Store, index, and delete embeddings | Fetch relevant documents for a query | 
| **Data Source** | Only vector embeddings | Vector DBs, APIs, Web, SQL, BM25, Graphs | 
| **LCEL Runnable** | No (not directly chainable) | Yes (implements `BaseRetriever` / `Runnable`) | 
| **Write Operations** | Yes (`add_documents`, `delete`) | No (read-only interface) | 
| **Conversion** | Can be converted via `.as_retriever()` | N/A | 

## 4. 🗂️ Types of Retrievers in LangChain

```mermaid
graph TD
    A[LangChain Retrievers] --> B[Data-Source Retrievers]
    A --> C[Vector Store Retrievers]
    A --> D[Search Strategy Retrievers]
    A --> E[Composite / Wrapper Retrievers]

    B --> B1[WikipediaRetriever]
    B --> B2[ArxivRetriever]
    B --> B3[TavilySearchAPIRetriever]

    C --> C1[Similarity Search]
    C --> C2[MMR Search]
    C --> C3[Score Threshold]

    D --> D1[MultiQueryRetriever]
    D --> D2[SelfQueryRetriever]
    D --> D3[BM25Retriever]

    E --> E1[EnsembleRetriever]
    E --> E2[ContextualCompressionRetriever]
    E --> E3[ParentDocumentRetriever]
```

### 📊 Quick Comparison Table

| Retriever Type | Best For | Latency | Cost (LLM Calls) | 
| ----- | ----- | ----- | ----- | 
| **Vector Store (Similarity)** | General semantic search | Very Low | None (Embedding only) | 
| **Vector Store (MMR)** | Diverse results, avoiding duplicates | Low | None (Embedding only) | 
| **BM25 (Sparse)** | Exact keywords, IDs, part numbers | Very Low | None | 
| **EnsembleRetriever** | Hybrid search (Vector + BM25) | Low | None | 
| **MultiQueryRetriever** | Ambiguous or complex user queries | Medium | 1 extra LLM call | 
| **ContextualCompressionRetriever** | Long noisy documents, token saving | Medium-High | 1 LLM / Reranker call | 
| **SelfQueryRetriever** | Structured metadata filtering | Medium | 1 extra LLM call | 
| **ParentDocumentRetriever** | Preserving full context in RAG | Low | None | 

## 5. 💻 Practical Code Examples

### 5.1 Vector Store Retriever (Similarity, MMR, & Threshold)

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

docs = [
    Document(page_content="LangChain helps build LLM applications.", metadata={"topic": "langchain"}),
    Document(page_content="Retrievers fetch relevant documents for RAG.", metadata={"topic": "rag"}),
    Document(page_content="MMR balances relevance and diversity.", metadata={"topic": "search"}),
]

vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())

# 1. Standard Similarity Retriever
sim_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)

# 2. MMR Retriever (fetch_k = candidate pool, k = final returned)
mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "fetch_k": 3, "lambda_mult": 0.5}
)

# 3. Similarity Score Threshold Retriever
threshold_retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.75, "k": 2}
)

results = mmr_retriever.invoke("How do retrievers avoid duplicate chunks?")
for doc in results:
    print(doc.page_content, doc.metadata)
```

### 5.2 BM25 (Keyword-Based) Retriever

```python
from langchain_community.retrievers import BM25Retriever

bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 2

results = bm25_retriever.invoke("MMR")
print(results[0].page_content)
```

## 6. 🚀 Advanced Retrieval Strategies

### 6.1 MultiQueryRetriever

Uses an LLM to generate multiple perspectives of the user's question, executes retrieval for each, and returns the union of unique documents.

```mermaid
flowchart LR
    Q[User Query] --> LLM[LLM Query Generator]
    LLM --> Q1[Query Variation 1]
    LLM --> Q2[Query Variation 2]
    LLM --> Q3[Query Variation 3]
    Q1 & Q2 & Q3 --> V[(Vector Store)]
    V --> U[Unique Union of Documents]
```

```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm
)

unique_docs = multi_query_retriever.invoke("How does retrieval improve LLMs?")
```

### 6.2 ContextualCompressionRetriever

Wraps a base retriever and uses a compressor (LLM extractor or Reranker) to strip irrelevant sentences before sending documents to the final LLM.

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

compressor = LLMChainExtractor.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 4})
)

compressed_docs = compression_retriever.invoke("What is MMR?")
```

### 6.3 SelfQueryRetriever

Translates a natural language query like *"Find RAG papers published after 2023"* into both a semantic search query and structured metadata filters (e.g., `year > 2023`).

### 6.4 ParentDocumentRetriever

Indexes small chunks (e.g., 200 tokens) for high-precision embedding matching, then returns their larger parent documents (e.g., 1000 tokens) so the LLM receives complete surrounding context.

## 7. 🌍 Real-World Use Cases

* **Enterprise Knowledge Base:** `EnsembleRetriever` (BM25 + Dense Vector) to accurately retrieve internal policy numbers *and* conceptual HR answers.

* **Legal & Financial Analysis:** `ParentDocumentRetriever` + `ContextualCompressionRetriever` so clauses aren't cut off mid-sentence while minimizing token cost.

* **E-Commerce Product Search:** `SelfQueryRetriever` to parse queries like *"blue running shoes under \$100"* into structured metadata filters.

* **Research Assistants:** `ArxivRetriever` + `WikipediaRetriever` combined with custom vector stores for multi-source synthesis.

## 8. ✅ Advantages & ⚠️ Limitations

| ✅ Advantages | ⚠️ Limitations | 
| ----- | ----- | 
| **Standardized Interface:** Swap FAISS for Pinecone or BM25 with 1 line of code. | **Query Latency:** Advanced wrappers (`MultiQuery`, `Compression`) add extra LLM calls. | 
| **LCEL Native:** Directly pipe (`|`) into prompts and LLMs. | **Context Window Bloat:** Retrieving too many chunks hurts answer quality. |
| **Composability:** Easily wrap retrievers inside other retrievers. | **Embedding Dependency:** Vector retrievers are only as good as the chosen embedding model. | 
| **Reduced Hallucination:** Grounds LLM responses in verifiable source text. | **No Built-in Write API:** Cannot index or update documents directly via the retriever. | 

## 9. 🛠️ Best Practices & ❌ Common Mistakes

### 🛠️ Best Practices

1. **Always use Hybrid Search** (`BM25` + `Vector`) for production systems dealing with technical jargon, IDs, or acronyms.

2. **Add Reranking** (e.g., Cohere Rerank / BGE) after retrieving a broad candidate pool (`k=20` $\rightarrow$ top `5`).

3. **Preserve Rich Metadata** (`source`, `page`, `date`, `author`) during ingestion for filtering and citations.

4. **Tune `chunk_size` & `chunk_overlap`** alongside `k` rather than only changing `k`.

5. **Evaluate Retrieval Separately** using metrics like **Recall@k**, **MRR**, and **NDCG** before tuning the LLM prompt.

### ❌ Common Mistakes

1. Using pure semantic search for exact match queries (e.g., error code `ERR_504`).

2. Setting `k` too high, introducing noisy "Lost in the Middle" context.

3. Forgetting to use `temperature=0` on LLM-powered retrievers (`MultiQuery`, `SelfQuery`).

4. Not deduplicating documents when combining multiple retrievers.

## 10. 🎯 Interview Preparation Points

* **Q: What is the difference between a Vector Store and a Retriever in LangChain?**

  * *A:* A Vector Store manages storage, indexing, and similarity math for embeddings. A Retriever is a read-only `Runnable` interface that takes a query string and returns `List[Document]` from *any* source (vector DB, web, SQL, BM25).

* **Q: When would you choose MMR over standard Similarity Search?**

  * *A:* When your corpus contains redundant or near-duplicate chunks and you want diverse perspectives within your top-`k` context window.

* **Q: How does `EnsembleRetriever` combine scores from BM25 and FAISS?**

  * *A:* It uses **Reciprocal Rank Fusion (RRF)**, which merges ranked lists based on document positions rather than incompatible raw similarity scores.

* **Q: How do you solve the "small chunk for search vs. large chunk for context" trade-off?**

  * *A:* Use `ParentDocumentRetriever` (also known as Small-to-Big retrieval).

## 11. 🏗️ Mini-Project: Production-Grade Hybrid Retriever

This example combines **BM25 + FAISS** using `EnsembleRetriever` and plugs it directly into an LCEL RAG chain.

```python
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Sample Knowledge Base
docs = [
    Document(page_content="Error code X99 indicates a vector index corruption issue.", metadata={"id": 1}),
    Document(page_content="To rebuild the index, run `rag-cli reindex --force`.", metadata={"id": 2}),
    Document(page_content="Hybrid search combines keyword matching with semantic vectors.", metadata={"id": 3}),
]

# 2. Initialize Dense (Vector) & Sparse (BM25) Retrievers
vector_retriever = FAISS.from_documents(docs, OpenAIEmbeddings()).as_retriever(search_kwargs={"k": 2})
bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 2

# 3. Combine with EnsembleRetriever (RRF)
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)

# 4. Build LCEL RAG Chain
def format_docs(documents):
    return "\n\n".join(doc.page_content for doc in documents)

prompt = ChatPromptTemplate.from_template(
    "Answer based ONLY on the context below:\n\n{context}\n\nQuestion: {question}"
)

rag_chain = (
    {"context": hybrid_retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(model="gpt-4o-mini", temperature=0)
    | StrOutputParser()
)

# 5. Invoke
print(rag_chain.invoke("What causes Error code X99 and how do I fix it?"))
```

## 12. ⚡ Quick Revision & Roadmap

### 📌 Key Takeaways

* Retrievers implement `BaseRetriever` (`Runnable`): `str` $\rightarrow$ `List[Document]`.

* Use `.as_retriever(search_type=...)` to convert any Vector Store.

* **Similarity** = fastest; **MMR** = diverse; **BM25** = exact keywords; **Ensemble** = Hybrid RRF; **Compression/Reranking** = highest precision.

### 🗺️ Learning Roadmap

```mermaid
flowchart LR
    A[1. Basic Vector Retriever] --> B[2. MMR & Score Threshold]
    B --> C[3. BM25 & Hybrid Search]
    C --> D[4. MultiQuery & SelfQuery]
    D --> E[5. ParentDoc & Compression]
    E --> F[6. Reranking & RAG Evaluation]
```

### 🧮 Formula Cheat Sheet

* **Cosine Similarity:** 

  $$
  \text{Sim}(q, d) = \frac{q \cdot d}{\Vert{}q\Vert{} \Vert{}d\Vert{}}
  $$

* **RRF Fusion:** 

  $$
  \text{RRF}(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d)}
  $$

## 13. 📖 Official Documentation

* **LangChain Official Documentation:** [https://docs.langchain.com/](https://docs.langchain.com/)

* **LangChain Retrieval Concepts:** [https://docs.langchain.com/oss/python/langchain/rag](https://docs.langchain.com/oss/python/langchain/rag)

* **LangChain `BaseRetriever` API Reference:** [https://reference.langchain.com/python/langchain_core/retrievers/](https://reference.langchain.com/python/langchain_core/retrievers/)

## 14. 🔗 Detailed RAG Reference

For a complete, end-to-end deep dive into production RAG engineering, architectures, chunking strategies, evaluation, and implementations, refer to my RAG repository:

* **Repository:** [RAG-Engineering](https://github.com/swapnil3104/RAG-Engineering.git)

### Companion Notebook & Related Topics
- [`langchain_retrievers.ipynb`](./langchain_retrievers.ipynb) — hands-on notebook covering Wikipedia, Vector Store, MMR, MultiQuery, and Contextual Compression retrievers.
- Previous: [Vector Stores in LangChain](../Vector%20Stores%20in%20LangChain/README.md)
- Next Module: [Module 06 — Advanced RAG](../../06-advanced-rag/README.md)
- Parent Module: [Module 05 — RAG Fundamentals](../README.md)
- Full Handbook Index: [Root README](../../README.md)