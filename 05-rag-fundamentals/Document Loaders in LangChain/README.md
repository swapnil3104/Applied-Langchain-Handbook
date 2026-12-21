# 📚 Document Loaders in LangChain: Complete Master Guide

> **A comprehensive, production-grade learning resource covering fundamentals, architecture, code examples, advanced patterns, and RAG integration for LangChain Document Loaders.**

> [!NOTE]
> **Part of [Module 05: RAG Fundamentals](../README.md)**
>
> **Prerequisites:** Python 3.10+, [Module 01 — Foundations](../../01-foundations/README.md), and familiarity with generators/iterators.
>
> **Learning Objectives:** Understand the `Document` schema, compare eager (`load()`) vs. lazy (`lazy_load()`) ingestion, pick the right loader for text/PDF/CSV/JSON/web sources, and build custom `BaseLoader` subclasses.

---

## 📑 Table of Contents

1. [Introduction & Fundamentals](#1--introduction--fundamentals)
2. [Core Architecture & The `Document` Object](#2--core-architecture--the-document-object)
3. [Key Terminology & Concepts](#3--key-terminology--concepts)
4. [Taxonomy of Document Loaders](#4--taxonomy-of-document-loaders)
5. [Practical Code Examples](#5--practical-code-examples)
6. [Comparisons & Decision Matrices](#6--comparisons--decision-matrices)
7. [End-to-End Workflows & Diagrams](#7--end-to-end-workflows--diagrams)
8. [Real-World Use Cases](#8--real-world-use-cases)
9. [Advantages & Limitations](#9--advantages--limitations)
10. [Advanced Concepts & Custom Loaders](#10--advanced-concepts--custom-loaders)
11. [Practical Mini-Project: Multi-Source Knowledge Ingestion Pipeline](#11--practical-mini-project-multi-source-knowledge-ingestion-pipeline)
12. [Best Practices & Common Mistakes](#12--best-practices---common-mistakes)
13. [Interview Preparation Points](#13--interview-preparation-points)
14. [Quick Revision Sheet](#14--quick-revision-sheet)
15. [Detailed RAG Reference & Companion Files](#15--detailed-rag-reference--repository)

---

## 1. 🚀 Introduction & Fundamentals

**Document Loaders** are the foundational entry point of any **Retrieval-Augmented Generation (RAG)** or LLM data-ingestion pipeline in LangChain. Their primary responsibility is to read raw data from heterogeneous sources (local files, cloud storage, databases, web pages, APIs, SaaS apps) and normalize them into a unified, standardized Python representation called the **`Document`** object.

### Why Do We Need Document Loaders?
- **Format Fragmentation:** Real-world data lives in `.pdf`, `.docx`, `.csv`, `.json`, HTML, SQL tables, Notion, Confluence, S3 buckets, and YouTube transcripts.
- **Metadata Preservation:** Raw text alone loses context (page numbers, source URLs, timestamps, authors). Document Loaders preserve this context in structured dictionaries.
- **Unified Downstream Interface:** Text splitters, embedding models, and vector stores all expect `List[Document]`. Loaders decouple *data extraction* from *data processing*.

### Where Document Loaders Fit in the RAG Pipeline

```mermaid
flowchart LR
    A[Raw Data Sources<br/>PDF, Web, SQL, CSV, API] --> B[Document Loaders<br/>langchain_community]
    B --> C[List of Document Objects<br/>page_content + metadata]
    C --> D[Text Splitters<br/>Chunking]
    D --> E[Embedding Models<br/>Vectorization]
    E --> F[Vector Store<br/>FAISS / Chroma / Pinecone]
    F --> G[Retriever + LLM<br/>RAG Response]
```

---

## 2. 🏗️ Core Architecture & The `Document` Object

Every LangChain Document Loader inherits from the abstract base class **`BaseLoader`** (found in `langchain_core.document_loaders`).

### The `Document` Schema
```python
from langchain_core.documents import Document

doc = Document(
    page_content="LangChain simplifies building context-aware reasoning applications.",
    metadata={
        "source": "docs/intro.pdf",
        "page": 1,
        "author": "Engineering Team"
    }
)
```

| Attribute | Type | Description | Purpose |
| :--- | :--- | :--- | :--- |
| `page_content` | `str` | The extracted textual body of the document/chunk. | Passed to text splitters, embeddings, and LLM prompts. |
| `metadata` | `dict` | Key-value dictionary describing the document origin and attributes. | Enables metadata filtering, citations, access control (RBAC), and debugging. |
| `id` *(optional)* | `str` | Unique identifier for the document (newer `langchain-core`). | Deduplication and incremental upsert/deletion in vector DBs. |

### Core Methods of `BaseLoader`

| Method | Return Type | Execution Style | Best For |
| :--- | :--- | :--- | :--- |
| `load()` | `List[Document]` | Eager (loads all into RAM) | Small to medium datasets. |
| `lazy_load()` | `Iterator[Document]` | Lazy generator (streams 1 doc at a time) | Large datasets, GBs of files, memory-constrained systems. |
| `aload()` | `Awaitable[List[Document]]` | Asynchronous eager | I/O-bound concurrent loading. |
| `alazy_load()` | `AsyncIterator[Document]` | Asynchronous generator | High-throughput streaming ingestion pipelines. |
| `load_and_split()` | `List[Document]` | Eager + `RecursiveCharacterTextSplitter` | Quick prototyping. |

> **Formula — Total Memory Footprint of Eager Loading vs. Lazy Loading:**
>
> $$M_{\text{eager}} = \sum_{i=1}^{N} \text{size}(D_i) + \text{overhead}$$
>
> $$M_{\text{lazy}} = \max_{1 \le i \le N} \text{size}(D_i) + \text{overhead}$$
>
> Where $N$ is the total number of documents and $D_i$ is the $i$-th `Document` object.

---

## 3. 📖 Key Terminology & Concepts

| Term | Definition |
| :--- | :--- |
| **`BaseLoader`** | Abstract base class defining the contract (`lazy_load`, `load`) for all loaders. |
| **`BaseBlobParser`** | Separates raw binary data reading (`Blob`) from content parsing into `Document` objects. |
| **`Blob`** | A lightweight abstraction representing raw data in memory or on disk (like a file pointer with MIME type). |
| **Eager Loading** | Reading every document from the source into memory simultaneously via `.load()`. |
| **Lazy Loading** | Yielding one document at a time via Python generators (`.lazy_load()`) to keep memory $O(1)$ per item. |
| **Document Parsing** | Converting complex binary/markup structures (PDF layout, tables, HTML DOM) into clean text/Markdown. |
| **Metadata Enrichment** | Injecting custom tags (e.g., `department`, `ingestion_date`, `security_level`) into `doc.metadata`. |
| **GenericLoader** | A LangChain loader that pairs any `BlobLoader` (where files live) with any `BaseBlobParser` (how to parse them). |

---

## 4. 🗂️ Taxonomy of Document Loaders

LangChain provides **hundreds** of community and partner integrations, mostly under `langchain_community.document_loaders`.

| Category | Popular Loaders | Typical Use Case |
| :--- | :--- | :--- |
| **Plain Text & Markup** | `TextLoader`, `UnstructuredMarkdownLoader`, `BSHTMLLoader` | Notes, READMEs, logs, raw HTML files. |
| **PDF & Office Docs** | `PyPDFLoader`, `PyMuPDFLoader`, `PDFPlumberLoader`, `Docx2txtLoader`, `UnstructuredPowerPointLoader` | Contracts, research papers, SOPs, slide decks. |
| **Structured Data** | `CSVLoader`, `JSONLoader`, `DataFrameLoader`, `UnstructuredExcelLoader` | Spreadsheets, API payloads, exports, product catalogs. |
| **Directory & Cloud** | `DirectoryLoader`, `S3DirectoryLoader`, `GCSDirectoryLoader`, `AzureBlobStorageContainerLoader` | Batch ingestion from local folders or cloud buckets. |
| **Web & Scraping** | `WebBaseLoader`, `RecursiveUrlLoader`, `FireCrawlLoader`, `PlaywrightURLLoader` | Documentation sites, blogs, JS-rendered SPAs. |
| **SaaS & Collaboration** | `NotionDBLoader`, `ConfluenceLoader`, `SlackDirectoryLoader`, `GoogleDriveLoader`, `GitLoader` | Internal wikis, codebases, team knowledge bases. |
| **Media & Transcripts** | `YoutubeLoader`, `AssemblyAIAudioTranscriptLoader`, `OpenAIWhisperParser` | Video lectures, podcasts, meeting recordings. |
| **Databases** | `SQLDatabaseLoader`, `MongoDBLoader`, `BigQueryLoader` | Dynamic enterprise records and analytics tables. |

---

## 5. 💻 Practical Code Examples

### 5.1 Loading a Text File (`TextLoader`)
```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("notes.txt", encoding="utf-8")
docs = loader.load()

print(f"Loaded {len(docs)} document(s)")
print(docs[0].page_content[:200])
print(docs[0].metadata)  # {'source': 'notes.txt'}
```

### 5.2 Loading a PDF (`PyPDFLoader` & `PyMuPDFLoader`)
```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("research_paper.pdf")
pages = loader.load()  # One Document per PDF page

for page in pages[:2]:
    print(f"--- Page {page.metadata['page']} ---")
    print(page.page_content[:300])
```
> **Explanation:** `PyPDFLoader` automatically splits PDFs by page and records the 0-indexed `page` number inside `metadata`, which is essential for accurate RAG citations.

### 5.3 Loading Structured CSV Data (`CSVLoader`)
```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    file_path="products.csv",
    source_column="product_id",
    csv_args={"delimiter": ",", "quotechar": '"'}
)
docs = loader.load()
print(docs[0].page_content)
print(docs[0].metadata)  # {'source': '<product_id>', 'row': 0}
```

### 5.4 Loading JSON with `jq` Schema (`JSONLoader`)
```python
from langchain_community.document_loaders import JSONLoader

loader = JSONLoader(
    file_path="articles.json",
    jq_schema=".articles[]",
    content_key="body",
    text_content=True
)
docs = loader.load()
print(docs[0].metadata)
```

### 5.5 Loading Web Pages (`WebBaseLoader`)
```python
import bs4
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader(
    web_paths=("https://docs.langchain.com/",),
    bs_kwargs={
        "parse_only": bs4.SoupStrainer("main")
    }
)
docs = loader.load()
print(f"Extracted characters: {len(docs[0].page_content)}")
```
> **Explanation:** Passing `bs4.SoupStrainer` strips navigation bars, headers, and footers so only meaningful content is embedded.

### 5.6 Loading Multiple Files (`DirectoryLoader`)
```python
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path="./data",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True,
    use_multithreading=True
)
docs = loader.load()
print(f"Total pages loaded: {len(docs)}")
```

### 5.7 Memory-Efficient Streaming (`lazy_load`)
```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("massive_manual.pdf")

for doc in loader.lazy_load():
    # Process or push to vector store one page at a time
    print(f"Streaming page {doc.metadata['page']} ({len(doc.page_content)} chars)")
```

---

## 6. 📊 Comparisons & Decision Matrices

### 6.1 PDF Loaders Comparison

| Loader | Speed | Layout / Table Quality | OCR Support | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`PyPDFLoader`** | Fast | Basic | No | Simple text-based PDFs & prototyping. |
| **`PyMuPDFLoader`** | Very Fast | Good + Rich Metadata | Optional | High-speed production pipelines. |
| **`PDFPlumberLoader`** | Moderate | Very Good (Tables) | No | Financial reports & tabular PDFs. |
| **`UnstructuredPDFLoader`** | Slow | Excellent (Element-level) | Yes | Complex layouts, scanned PDFs, mixed elements. |
| **`Docling` / `LlamaParse`** | Moderate | State-of-the-Art (Markdown) | Yes | Production RAG with complex multi-column tables. |

### 6.2 `load()` vs `lazy_load()`

| Feature | `load()` | `lazy_load()` |
| :--- | :--- | :--- |
| **Return Type** | `List[Document]` | `Iterator[Document]` (Generator) |
| **Memory Usage** | High ($O(N)$) | Low ($O(1)$ per doc) |
| **Time to First Document** | Slow (waits for all) | Immediate |
| **Re-iterability** | Reusable list | Single-pass iterator |
| **Recommended Scale** | $< 100$ MB | $> 100$ MB / Production |

### 6.3 Web Loaders Comparison

| Loader | JavaScript Rendering | Crawling Depth | Anti-Bot Resilience |
| :--- | :--- | :--- | :--- |
| **`WebBaseLoader`** | No (Static HTML) | Single/List of URLs | Low |
| **`RecursiveUrlLoader`** | No | Configurable `max_depth` | Low |
| **`PlaywrightURLLoader`** | Yes (Headless Browser) | Single/List of URLs | Moderate |
| **`FireCrawlLoader`** | Yes (Managed API) | Full site crawl/map | High |

---

## 7. 🔄 End-to-End Workflows & Diagrams

### 7.1 `GenericLoader` (Blob + Parser Separation)
```mermaid
flowchart TD
    A[Storage Backend<br/>Local Disk / S3 / GCS] --> B[BlobLoader<br/>FileSystemBlobLoader]
    B -->|Yields Blob objects| C[BaseBlobParser<br/>PyPDFParser / WhisperParser]
    C -->|Yields Document objects| D[Downstream Pipeline<br/>Text Splitter & Embeddings]
```

### 7.2 Production Ingestion Flow with Error Handling
```mermaid
flowchart TD
    S[Start Ingestion Job] --> L[Initialize Loader]
    L --> G{lazy_load Next Doc}
    G -->|Document Ready| V{Valid Content?}
    V -->|Empty / Corrupted| E[Log Warning & Skip]
    V -->|Valid| M[Enrich Metadata<br/>hash, timestamp, tenant_id]
    M --> C[Chunking & Embedding]
    C --> U[Upsert to Vector DB]
    U --> G
    E --> G
    G -->|Exhausted| F[Job Complete]
```

---

## 8. 🎯 Real-World Use Cases

1. **Enterprise Policy Chatbot:** Ingest PDFs and Confluence pages with `department` and `role` metadata for permission-aware RAG.
2. **E-Commerce Support Assistant:** Use `CSVLoader` and `WebBaseLoader` to index product specs, FAQs, and return policies.
3. **Codebase Q&A Copilot:** Use `GitLoader` + `LanguageParser` to index source repositories with function-level boundaries.
4. **Legal & Financial Analysis:** Use `PDFPlumberLoader` or `UnstructuredPDFLoader` to extract clauses and financial tables accurately.
5. **Video/Podcast Search Engine:** Use `YoutubeLoader` to pull timestamped transcripts and enable jump-to-moment answers.

---

## 9. ⚖️ Advantages & Limitations

### ✅ Advantages
- **Massive Ecosystem:** 150+ out-of-the-box integrations save weeks of boilerplate scraping/parsing code.
- **Standardized Schema:** Every loader outputs `Document(page_content, metadata)`, making pipelines modular.
- **Streaming Support:** `lazy_load()` and `alazy_load()` allow processing datasets larger than RAM.
- **Extensible:** Easy to write custom loaders by subclassing `BaseLoader`.

### ❌ Limitations
- **Inconsistent Quality Across Community Loaders:** Some loaders drop tables, misread multi-column PDFs, or fail silently.
- **Dependency Bloat:** Heavy optional libraries (`unstructured`, `playwright`, `tesseract`, `poppler`).
- **Scanned PDFs / OCR Bottlenecks:** Basic loaders (`PyPDFLoader`) return empty strings for image-only PDFs.
- **No Built-in Incremental Sync:** Loaders extract data; tracking diffs/updates requires `RecordManager` or custom hashing.

---

## 10. 🧠 Advanced Concepts & Custom Loaders

### 10.1 Building a Custom Document Loader
Subclass `BaseLoader` and implement `lazy_load()`. (LangChain automatically provides `.load()` by wrapping `lazy_load()`.)

```python
from typing import Iterator
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


class CustomLogLoader(BaseLoader):
    """Streams server logs line-by-line as Document objects."""

    def __init__(self, file_path: str, service_name: str) -> None:
        self.file_path = file_path
        self.service_name = service_name

    def lazy_load(self) -> Iterator[Document]:
        with open(self.file_path, encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                cleaned = line.strip()
                if not cleaned:
                    continue
                yield Document(
                    page_content=cleaned,
                    metadata={
                        "source": self.file_path,
                        "service": self.service_name,
                        "line_number": line_num,
                    },
                )


# Usage
loader = CustomLogLoader("app.log", service_name="auth-api")
for doc in loader.lazy_load():
    print(doc.metadata, doc.page_content)
```

### 10.2 Content Hashing for Deduplication
To prevent re-embedding unchanged documents in RAG pipelines:

$$H(D) = \text{SHA-256}(\text{page\_content} \mathbin{\Vert} \text{canonical\_source})$$

```python
import hashlib

def compute_doc_hash(content: str, source: str) -> str:
    payload = f"{source}::{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
```

### 10.3 Async Loading for I/O-Bound Sources
```python
import asyncio
from langchain_community.document_loaders import WebBaseLoader

async def fetch_urls(urls: list[str]):
    loader = WebBaseLoader(urls)
    docs = []
    async for doc in loader.alazy_load():
        docs.append(doc)
    return docs

# docs = asyncio.run(fetch_urls(["https://example.com", "https://python.org"]))
```

---

## 11. 🛠️ Practical Mini-Project: Multi-Source Knowledge Ingestion Pipeline

A clean, production-inspired loader router that selects the right loader by file extension, enriches metadata, and yields clean documents.

```python
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Iterator

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
)


LOADER_MAP = {
    ".txt": lambda p: TextLoader(str(p), encoding="utf-8"),
    ".md": lambda p: TextLoader(str(p), encoding="utf-8"),
    ".pdf": lambda p: PyPDFLoader(str(p)),
    ".csv": lambda p: CSVLoader(file_path=str(p)),
}


def ingest_directory(directory: str) -> Iterator[Document]:
    root = Path(directory)
    for file_path in root.rglob("*"):
        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        factory = LOADER_MAP.get(ext)
        if not factory:
            continue

        try:
            loader = factory(file_path)
            for doc in loader.lazy_load():
                text = doc.page_content.strip()
                if not text:
                    continue

                doc.metadata.update({
                    "file_name": file_path.name,
                    "file_type": ext,
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                    "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                })
                yield doc
        except Exception as exc:
            print(f"[WARN] Failed to load {file_path}: {exc}")


if __name__ == "__main__":
    for d in ingest_directory("./knowledge_base"):
        print(d.metadata["file_name"], d.metadata["content_hash"], len(d.page_content))
```

---

## 12. ✅ Best Practices & ⚠️ Common Mistakes

### ✅ Best Practices
- **Always use `lazy_load()`** in production pipelines to avoid Out-Of-Memory (OOM) crashes.
- **Inspect extracted text** before chunking—garbage in, garbage out (GIGO).
- **Normalize metadata keys** across different loaders (e.g., always ensure `source`, `doc_type`, `timestamp` exist).
- **Filter HTML boilerplate** using `bs4.SoupStrainer` or Markdown conversion.
- **Use `pymupdf` (`PyMuPDFLoader`)** over `pypdf` when speed matters for large text PDFs.

### ⚠️ Common Mistakes
- **Blindly using `DirectoryLoader` with default `UnstructuredLoader`:** It is slow and pulls heavy dependencies. Always specify `loader_cls`.
- **Ignoring encoding errors:** Always set `encoding="utf-8"` or `autodetect_encoding=True` in `TextLoader`.
- **Assuming `PyPDFLoader` reads scanned images:** Scanned PDFs need OCR (`Unstructured`, Tesseract, or vision models).
- **Dropping metadata during custom processing:** Always copy `doc.metadata` when transforming documents.

---

## 13. 💼 Interview Preparation Points

1. **Q: What is the difference between `load()` and `lazy_load()`?**
   - *A:* `load()` eagerly loads all documents into memory as a `List[Document]`. `lazy_load()` returns a Python generator (`Iterator[Document]`) yielding one document at a time, keeping memory usage constant.
2. **Q: How does `Document` store data in LangChain?**
   - *A:* It uses `page_content` (`str`) for the text body and `metadata` (`dict`) for provenance, page numbers, source URLs, and filtering attributes.
3. **Q: How would you handle a 500-page scanned PDF containing tables?**
   - *A:* Standard `PyPDFLoader` will fail on images. Use an OCR/layout-aware loader like `UnstructuredPDFLoader(mode="elements")`, `Docling`, or a Vision LLM parser that converts pages to Markdown tables.
4. **Q: Why is metadata crucial in RAG?**
   - *A:* Metadata powers pre-retrieval filtering (tenant/RBAC security), hybrid filtering, accurate source citations, and document deduplication/updating.
5. **Q: How do you build a custom loader in LangChain?**
   - *A:* Subclass `BaseLoader` from `langchain_core.document_loaders` and implement `lazy_load(self) -> Iterator[Document]`.

---

## 14. ⚡ Quick Revision Sheet

### Key Takeaways
- Document Loaders convert **heterogeneous raw sources** into standardized **`Document(page_content, metadata)`** objects.
- Inherit from **`BaseLoader`**; implement **`lazy_load()`** for custom loaders.
- Choose the loader based on **file complexity** (text vs. tables vs. scanned OCR vs. JS-heavy web).
- Always enrich metadata with `source`, `timestamp`, and a **content hash** for RAG traceability and deduplication.

### Essential Formula Recap
- **Eager vs. Lazy Memory:**
  $$M_{\text{eager}} = \sum_{i=1}^{N} \text{size}(D_i), \qquad M_{\text{lazy}} = \max_{1 \le i \le N} \text{size}(D_i)$$
- **Document Fingerprint (Deduplication):**
  $$H(D) = \text{SHA-256}(\text{page\_content} \mathbin{\Vert} \text{canonical\_source})$$

### Essential Install Commands
```bash
pip install langchain-core langchain-community
pip install pypdf pymupdf pdfplumber beautifulsoup4 jq
```

### Visual Learning Roadmap
```mermaid
flowchart LR
    A[1. Document Object<br/>page_content + metadata] --> B[2. Basic Loaders<br/>Text, PDF, CSV, JSON]
    B --> C[3. Web & Directory<br/>WebBaseLoader, DirectoryLoader]
    C --> D[4. Streaming & Scale<br/>lazy_load, alazy_load]
    D --> E[5. Custom Loaders<br/>BaseLoader + BlobParser]
    E --> F[6. Production RAG<br/>Hashing, OCR, RBAC Metadata]
```

---

## 15. 🔗 Detailed RAG Reference & Repository

To explore how **Document Loaders** integrate into complete, end-to-end **Retrieval-Augmented Generation (RAG)** architectures—including chunking strategies, embeddings, vector databases, hybrid retrieval, reranking, and evaluation—refer to my dedicated RAG repository:

- **Repository:** [swapnil3104/RAG-Engineering](https://github.com/swapnil3104/RAG-Engineering.git)
- **Clone Command:**
  ```bash
  git clone https://github.com/swapnil3104/RAG-Engineering.git
  ```
- **What You Will Find Inside:**
  - Modular RAG pipeline implementations (from Naive RAG to Advanced/Production RAG).
  - Practical ingestion workflows using Document Loaders and Text Splitters.
  - Indexing, retrieval optimization, and end-to-end engineering patterns.

### Companion Scripts in This Directory
- [`text_loader.py`](./text_loader.py) — loads `cricket.txt`
- [`csv_loader.py`](./csv_loader.py) — loads `Social_Network_Ads.csv`
- [`pdf_loader.py`](./pdf_loader.py) — loads `dl-curriculum.pdf`
- [`directory_loader.py`](./directory_loader.py) — batch loads PDFs from [`books/`](./books/) *(contains `books/readme.md` fixture)*
- [`webbase_loader.py`](./webbase_loader.py) — scrapes web documentation

### Related Topics
- Parent Module: [Module 05 — RAG Fundamentals](../README.md)
- Next Step: [Text Splitters in LangChain](../Text%20Splitters%20in%20LangChain/README.md)
- Full Handbook Index: [Root README](../../README.md)
- Official Docs: [LangChain Document Loaders](https://docs.langchain.com/)