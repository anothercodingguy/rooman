# Research Agent (with Citations)

This repository contains the **Research Agent (with Citations)** built for the **Rooman AI Challenge** (Junior AI Research Associate Selection Round). 

The agent takes a user's question, retrieves relevant context from local source documents using vector embeddings and cosine similarity, and synthesizes an accurate answer. Most importantly, it **cites the exact sources** used for each claim and explicitly refuses to answer if the provided context lacks the necessary information.

## Included Deliverables
- **Code**: `main.py`, `agent.py`, `retriever.py`, `document_processor.py`
- **Source Documents**: Located in the `data/` folder (`.txt` and `.md` formats supported).
- **A Question Set**: Found in `questions.txt`.
- **Cited Answers**: Found in `sample_outputs.md`.
- **Environment Template**: `.env.example`.
- **Tradeoff & Architectural Notes**: Detailed below.

---

## Setup & Quick Start

### 1. Prerequisites
Ensure you have **Python 3.8+** installed on your system.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Key
Create a `.env` file in the root directory (or copy from `.env.example`):

```bash
cp .env.example .env
```

Add your OpenAI API key to `.env`:
```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```
*(Alternatively, export it in your shell: `export OPENAI_API_KEY=sk-...`)*

---

## Execution Modes

### Mode 1: Interactive Mode (CLI)
To start the interactive research loop:
```bash
python main.py
```
You can type any question, and the agent will retrieve context, synthesize an answer with citations, and state sources used.

### Mode 2: Automated Batch Evaluation (For Reviewers)
To automatically execute all sample questions in `questions.txt` and review outputs in one go:
```bash
python main.py --batch
```

---

## Design Choices & Retrieval Approach

### 1. Retrieval-Augmented Generation (RAG) Architecture
- **Document Ingestion & Chunking**: `document_processor.py` loads `.txt` and `.md` files from `data/` and chunks them by paragraph units (target size ~500 chars). This preserves semantic coherence per chunk.
- **Embeddings**: Uses OpenAI's `text-embedding-3-small` model. It offers state-of-the-art retrieval accuracy with minimal latency and low token costs.
- **Vector Indexing & Similarity**: Instead of introducing heavy external vector database dependencies (e.g., Pinecone/ChromaDB), vector search is performed in-memory using **NumPy Cosine Similarity**. This keeps setup 100% reproducible and zero-maintenance for reviewers.

### 2. Prompt Engineering & Citation Enforcement
The system prompt in `agent.py` establishes strict behavioral constraints:
- Facts and claims **must** be accompanied by inline parenthetical citations `(source_filename.ext)`.
- If context is missing, the agent outputs: `"I don't know based on the provided sources."`
- Temperature is locked to `0.2` to ensure high accuracy and minimize hallucination risk.

### 3. Tradeoffs & Future Enhancements
- **In-Memory Embedding Computation**: Embeddings are calculated on startup. For large enterprise datasets, persistent vector stores (e.g., Qdrant, FAISS, ChromaDB) with disk caching should be used.
- **Advanced Chunking**: Paragraph chunking is effective for simple text, but hybrid semantic chunking (or parent-child chunking) would better preserve long-range dependencies across complex PDFs.
- **Multi-Hop Reasoning**: Currently performs single-step retrieval (top-3 chunks). Future iterations could incorporate an agentic ReAct loop for iterative querying across multiple source collections.

Thank you for reviewing!
