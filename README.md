# Research Agent (with Citations)

This repository contains the **Research Agent (with Citations)** for the **Rooman AI Challenge**. 
The agent takes a user's question, retrieves relevant context from a set of local source documents, and synthesizes an answer. Most importantly, it **cites the sources** it used for each claim and gracefully refuses to answer if the context does not contain the answer.

## Included Deliverables
- **Code**: `main.py`, `agent.py`, `retriever.py`, `document_processor.py`
- **Source Documents**: Located in the `data/` folder (Sample topic: Project Artemis & Space Exploration).
- **A Question Set**: Found in `questions.txt`.
- **Cited Answers**: Found in `sample_outputs.md`.
- **Tradeoff Notes**: Explained below in the Design section.

---

## Setup Instructions

### 1. Prerequisites
Ensure you have **Python 3.8+** installed on your system.

### 2. Install Dependencies
Clone this repository or navigate to the directory in your terminal, then install the required Python packages:

```bash
pip install -r requirements.txt
```

### 3. Configure API Keys
This agent relies on the OpenAI API for both text embeddings (retrieval) and chat completions (synthesis). 
You must provide a valid OpenAI API key.

Create a file named `.env` in the root directory of the project and add your key:

```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```
*(Alternatively, you can just export it in your terminal: `export OPENAI_API_KEY=sk-...`)*

### 4. Run the Agent
Once the dependencies are installed and the API key is configured, run the main script:

```bash
python main.py
```
The agent will ingest the documents in the `data/` folder, generate embeddings in memory, and present you with an interactive prompt where you can ask questions. Try asking the questions found in `questions.txt`!

---

## Design Choices & Retrieval Approach

### 1. Retrieval Approach (RAG)
I implemented a simple, in-memory **Retrieval-Augmented Generation (RAG)** system:
- **Chunking**: The `document_processor.py` splits text files by paragraphs and groups them into manageable chunks (approx. 500 characters). This ensures that distinct facts stay grouped together without passing excessively long texts to the embedding model.
- **Embeddings**: I chose `text-embedding-3-small` via the OpenAI API. It is incredibly cheap, fast, and provides high-quality semantic representations of text compared to traditional TF-IDF approaches.
- **Vector Search**: Instead of a heavy vector database like Pinecone or Chroma, I used pure **Numpy** to compute Cosine Similarity between the query vector and document vectors. Since this is a lightweight challenge with a few documents, an in-memory Numpy array is vastly faster and reduces the burden of installing complex dependencies for reviewers.

### 2. Prompt Engineering
The system prompt in `agent.py` acts as the "glue". It explicitly forces the LLM to:
- Rely *strictly* on the provided context.
- Format its citations inline using `(source_file.txt)`.
- Explicitly state "I don't know based on the provided sources" if the information isn't present, virtually eliminating hallucinations.

### 3. Tradeoffs & Limitations
Given the 24-hour constraint, a few tradeoffs were made:
- **In-Memory Storage**: The embeddings are calculated every time the script runs. For a larger dataset, this would be slow and costly. 
  - *Improvement*: Use a local vector database (like ChromaDB or FAISS) to cache embeddings to disk.
- **Naive Chunking**: The text is chunked blindly by paragraphs and character limits. This can sometimes cut a sentence or thought in half.
  - *Improvement*: Use a semantic chunker or `RecursiveCharacterTextSplitter` from LangChain to ensure overlap and logical boundaries between chunks.
- **Hardcoded File Types**: The agent currently only reads `.txt` files.
  - *Improvement*: Add a tool like `PyPDF2` or `pdfplumber` to extract text directly from messy PDFs.
- **Monolithic Context**: The agent fetches the top 3 chunks and stuffs them into the prompt. If the user's question requires synthesizing information across 10 different documents, the context window might fill up or the model might lose focus.
  - *Improvement*: Implement map-reduce summarization or a multi-step "Agentic" reasoning loop (like ReAct) where the agent can search multiple times before answering.

Thank you for reviewing!
