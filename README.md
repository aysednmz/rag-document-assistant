# RAG Document Assistant

A local, terminal-based Retrieval-Augmented Generation (RAG) prototype for answering questions about PDF documents in Turkish. Developed as an academic Big Data project at Sakarya University, using the university's education regulations as the original use case.

The application retrieves relevant document passages before asking a local language model to generate an answer. It displays the retrieved chunk IDs, PDF page numbers, article labels and cosine similarity scores so the retrieval process can be inspected.

## Features

- Native PDF text extraction with Docling and page-level metadata.
- Recursive text chunking with LangChain (target size: 1,100 characters; overlap: 180).
- Local embedding generation with Qwen3 Embedding (0.6B).
- Persistent vector storage and cosine similarity search with ChromaDB.
- Retrieval of up to five relevant passages per question.
- Turkish answer generation with Llama 3.2 (3B), served locally through Ollama.
- Source-grounded prompting that instructs the model to abstain when evidence is insufficient.
- RAG on/off modes and inspection of individual document records and embeddings.
- Index reuse based on the PDF hash, embedding model and indexing configuration.
- PowerShell launcher for Windows setup and execution.

## Architecture

```mermaid
flowchart TD
    A[Text-based PDF] --> B[Docling: page extraction]
    B --> C[LangChain: text chunking]
    C --> D[Qwen3 Embedding via Ollama]
    D --> E[(Persistent ChromaDB)]
    Q[User question] --> F[Query embedding]
    F --> E
    E --> G[Top matching passages and metadata]
    G --> H[Llama 3.2 via Ollama]
    Q --> H
    H --> I[Turkish answer]
    G --> J[Displayed source metadata]
```

## Technology stack

| Component | Technology |
| --- | --- |
| Application | Python 3.11 |
| Document parsing | Docling |
| Text splitting | LangChain Text Splitters |
| Embedding model | `qwen3-embedding:0.6b` |
| Language model | `llama3.2:3b` |
| Vector database | ChromaDB |
| Local model runtime | Ollama |
| Model integration | HTTP API, JSON, Python `urllib.request` |
| Setup | PowerShell, uv |

## Getting started (Windows x64)

1. Install [Ollama for Windows](https://ollama.com/download/windows) and make sure it is available locally.
2. Download or clone this repository and open PowerShell in the project folder.
3. Place a text-based PDF in the project folder or have its full path available. The original sample was the SAU education regulations PDF; obtain an authorized copy from the university if needed.
4. Run:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\Baslat.ps1
   ```

   This setting applies to the launched PowerShell process only. Review the script before running it. The launcher checks the local Ollama service, pulls missing models, downloads uv when needed, creates a Python 3.11 virtual environment, and installs the supplied dependency lock file. The first run requires an internet connection and sufficient disk space for dependencies and models. Later runs can reuse the installed resources and index.

The application uses Ollama at `http://127.0.0.1:11434`. The supplied `requirements.txt` targets Windows x64 / Python 3.11; Linux or macOS dependency installation is not covered by this package.

## Usage

The application starts in `RAG OFF` mode.

| Command | Action |
| --- | --- |
| `/rag on` | Select a PDF and build or reuse its index. Press Enter to use the default SAU PDF if present. |
| `/rag off` | Disable document retrieval. |
| `/db K0001` | Inspect a retrieved document record and its embedding. |
| `/cik` | Exit the application. |

After enabling RAG, enter a question in Turkish, for example:

```text
Uygulamalı derslerde devam zorunluluğu nedir?
```

The terminal prints query embedding information, matching chunk IDs, page/article metadata and cosine similarity scores, followed by the generated answer. Actual matches and answers depend on the PDF and installed models.

To demonstrate retrieval, ask the same question before and after `/rag on`. In the supplied implementation, the model receives the same source-only instructions in both modes: with RAG off it receives no passages and may respond with `Bilmiyorum.` (I don't know). This is a no-retrieval baseline, not model training or fine-tuning.

## Repository structure

```text
rag-document-assistant/
├── rag.py                # Indexing, retrieval, local API calls and CLI
├── Baslat.ps1             # Windows setup and launcher
├── requirements.txt      # Supplied Windows/Python 3.11 dependency pins
├── README.md
├── .gitignore
└── tests/
    └── test_rag.py        # Lightweight tests with mocked external services
```

The local package also includes the original sample PDF. The PDF and generated `calisma/`, `.venv/` and `.araclar/` folders are excluded from Git by default. If uploading through the GitHub web interface, manually omit the PDF unless you have permission to redistribute it. Use the original PDF locally or provide another authorized document.

## Tests

Run the lightweight standard-library tests from the project root:

```powershell
python -m unittest discover -s tests -v
```

Alternatively, after the launcher has created the environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These tests use mocked API/database responses to exercise embedding validation, retrieval metadata, input validation and the answer request. They do not measure retrieval accuracy, verify model output or replace an end-to-end run with Ollama and the real PDF.

## Scope and limitations

- Academic prototype; not a production service or an autonomous AI agent.
- Uses existing models through RAG; no model training or fine-tuning is performed.
- Intended for text-based PDFs. Scanned/image-only documents and complex layouts may require additional processing.
- Source labels and retrieved chunks help inspect answers, but do not guarantee that every generated claim is correct. Verify important answers against the original document.
- The source-only prompt can lead to abstention even when retrieval is disabled.
- Full dependency installation and model-backed execution need to be verified in the target Windows environment.
