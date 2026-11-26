---
name: docchat-rag
description: >-
  Run, query, customize, and troubleshoot the DocChat local multi-agent document
  Question-Answering (RAG) application powered by Docling, hybrid BM25 + ChromaDB
  retrieval, LangGraph verification workflows, and local Ollama models. Use this
  skill when the user asks to analyze or query local documents (.pdf, .docx,
  .txt, .md) with verified fact-checking, launch or configure the DocChat Gradio
  server, run the DocChat Python pipeline headlessly, swap local LLM or embedding
  models, or integrate DocChat into an agentic workflow.
---

# DocChat Local Multi-Agent RAG Skill

DocChat (`chat-docs`) is a privacy-first, 100% local document Question-Answering (QA) engine. It converts complex documents into Markdown using **Docling**, indexes them with a **Hybrid Ensemble Retriever** (BM25 lexical + ChromaDB dense vectors), and executes a self-correcting **LangGraph multi-agent pipeline** (Relevance Checker -> Research Agent -> Verification Agent) backed by local **Ollama** models.

---

## When to Activate This Skill

Use this skill whenever the user wants to:
1. **Query Local Documents with Fact Verification**: Run questions against `.pdf`, `.docx`, `.txt`, or `.md` files and get both a grounded answer and a structured verification audit (supported claims, unsupported claims, contradictions).
2. **Launch or Operate the DocChat Web UI**: Start, stop, or configure the Gradio interface on `http://127.0.0.1:5000`.
3. **Run Headless / Programmatic Document QA**: Invoke `DocumentProcessor`, `RetrieverBuilder`, and `AgentWorkflow` directly from Python scripts or agent tool calls without opening the Gradio browser UI.
4. **Customize Models, Retrieval, or Caching**: Change Ollama models (`LLM_MODEL`, `EMBEDDING_MODEL`), tune hybrid retriever weights (`HYBRID_RETRIEVER_WEIGHTS`, `VECTOR_SEARCH_K`), or manage the SHA-256 chunk cache (`document_cache/`).

---

## Step 1: Verify Environment & Prerequisites

Before running DocChat (via UI or headlessly), verify that the runtime dependencies and local Ollama server are ready:

1. **Check Python Environment (`>= 3.12`)**:
   ```bash
   uv sync
   # Or if using standard venv:
   # source .venv/bin/activate && pip install -r requirements.txt
   ```

2. **Verify Ollama Service & Required Models**:
   DocChat defaults to `llama3:latest` for agent reasoning and `nomic-embed-text:latest` for embeddings at `http://localhost:11434`.
   ```bash
   curl -s http://localhost:11434/api/tags
   ```
   If either model is missing, pull them:
   ```bash
   ollama pull llama3:latest
   ollama pull nomic-embed-text:latest
   ```

---

## Step 2: Choose an Execution Mode

### Mode A: Headless / Programmatic Execution (Recommended for AI Agents)

When an agent needs to answer questions over local files directly inside a workflow or terminal task, invoke the pipeline programmatically without starting the Gradio server.

Run the following one-liner or script from the project root (`/path/to/chat_docs`):

```python
from types import SimpleNamespace
from document_processor.file_handler import DocumentProcessor
from retriever.builder import RetrieverBuilder
from agents.workflow import AgentWorkflow

def query_documents(file_paths: list[str], question: str) -> dict[str, str]:
    """
    Ingest documents, build the hybrid BM25 + ChromaDB retriever,
    and run the LangGraph relevance -> research -> verification pipeline.
    """
    # Wrap file paths in objects with a `.name` attribute expected by DocumentProcessor
    files = [SimpleNamespace(name=p) for p in file_paths]

    processor = DocumentProcessor()
    chunks = processor.process(files)
    if not chunks:
        raise ValueError("No valid document chunks were extracted. Check file paths and formats (.pdf, .docx, .txt, .md).")

    retriever = RetrieverBuilder().build_hybrid_retriever(chunks)
    workflow = AgentWorkflow()

    result = workflow.full_pipeline(question=question, retriever=retriever)
    return {
        "draft_answer": result["draft_answer"],
        "verification_report": result["verification_report"],
    }

if __name__ == "__main__":
    output = query_documents(
        file_paths=["README.md"],
        question="How does the hybrid retrieval system weight BM25 and ChromaDB?",
    )
    print("=== ANSWER ===\n", output["draft_answer"])
    print("\n=== VERIFICATION REPORT ===\n", output["verification_report"])
```

### Mode B: Interactive Gradio Web Application

When the user wants to interact with DocChat visually in their browser:

1. **Start the Server**:
   ```bash
   uv run python app.py
   # Or: python app.py
   ```
2. **Access the UI**:
   - Local URL: `http://127.0.0.1:5000`
   - Public Share Link: `app.py` launches with `share=True` by default. To keep traffic strictly local/offline, edit `app.py` line 190 to `demo.launch(server_name="127.0.0.1", server_port=5000, share=False)`.
3. **UI Workflow**:
   - Upload one or more `.pdf`, `.docx`, `.txt`, or `.md` files (up to `50 MB` per file, `200 MB` total batch size), or pick a preset from **Select an Example** and click **Load Example**.
   - Enter a question in the **Question** box and click **Submit**.
   - Review the synthesized response in **Answer** and the fact-check audit in **Verification Report**.

---

## Step 3: Understand the Multi-Agent Architecture

When debugging or extending DocChat, inspect the relevant module in the codebase:

| Component | File Path | Responsibility |
| :--- | :--- | :--- |
| **Configuration** | `config/settings.py`, `config/constants.py` | Pydantic `Settings` loaded from `.env` + upload size/extension constants. |
| **Ingestion & Cache** | `document_processor/file_handler.py` | Converts files to Markdown via Docling `DocumentConverter`, splits on `#` and `##` headers (`MarkdownHeaderTextSplitter`), deduplicates chunks by SHA-256, and caches `.pkl` chunk lists in `document_cache/` for 7 days. |
| **Hybrid Retriever** | `retriever/builder.py` | Combines `BM25Retriever` and ChromaDB (`OllamaEmbeddings`) via `EnsembleRetriever` using weights `[0.4, 0.6]` and top-`k=10` vector search. |
| **LangGraph Orchestrator** | `agents/workflow.py` | Compiles `StateGraph(AgentState)` connecting `check_relevance` -> `research` -> `verify` (with conditional re-research loop). |
| **Relevance Checker** | `agents/relevance_checker.py` | Uses `ChatOllama(temperature=0.0)` to classify top chunks as `CAN_ANSWER`, `PARTIAL`, or `NO_MATCH`. `NO_MATCH` exits early without hallucinating. |
| **Research Agent** | `agents/research_agent.py` | Uses `ChatOllama(temperature=0.3)` to synthesize a factual draft answer strictly from retrieved context. |
| **Verification Agent** | `agents/verification_agent.py` | Uses `ChatOllama(temperature=0.0)` to audit the draft answer against retrieved chunks and output `Supported`, `Unsupported Claims`, `Contradictions`, `Relevant`, and `Additional Details`. |

### Self-Correction Loop Guardrail

In `agents/workflow.py`, `_decide_next_step` checks the verification report:
- If `"Supported: NO"` or `"Relevant: NO"` appears in the report, the graph routes back to `"research"` (`re_research`).
- **Note for Agent Customizations**: If a smaller local model repeatedly fails strict formatting in `VerificationAgent.parse_verification_response()`, it defaults to `Supported: NO`, which can trigger a recursion loop in LangGraph. When switching to smaller models (`1B–3B`), either add a `retry_count` field to `AgentState` in `agents/workflow.py` or pass `{"recursion_limit": 10}` to `self.compiled_workflow.invoke(initial_state, config={"recursion_limit": 10})`.

---

## Step 4: Configure via `.env` or Environment Variables

Create or update `.env` in the project root to override defaults in `config/settings.py`:

```dotenv
# Local Ollama endpoint and models
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=llama3:latest
EMBEDDING_MODEL=nomic-embed-text:latest

# Vector database & hybrid retrieval tuning
CHROMA_DB_PATH=./chroma_db
CHROMA_COLLECTION_NAME=documents
VECTOR_SEARCH_K=10
HYBRID_RETRIEVER_WEIGHTS=[0.4, 0.6]

# Upload & cache controls
MAX_FILE_SIZE=52428800
MAX_TOTAL_SIZE=209715200
CACHE_DIR=document_cache
CACHE_EXPIRE_DAYS=7
LOG_LEVEL=INFO
```

---

## Step 5: Validation & Troubleshooting Runbook

1. **Verify Document Parsing**:
   - Run the parser benchmark test to confirm Docling works properly on your machine:
     ```bash
     uv run python test/test1.py
     ```
2. **Troubleshooting Common Errors**:
   - **`ConnectionError` / Failed to connect to Ollama**: Confirm Ollama is running (`ollama serve`) and `OLLAMA_BASE_URL` matches the listening host/port.
   - **`Total size exceeds 200MB limit`**: Increase `MAX_TOTAL_SIZE` and `MAX_FILE_SIZE` in `.env` or split large PDFs before ingestion.
   - **Stale Chunks After Changing Splitter Logic**: Delete cached `.pkl` files in `document_cache/` and reset `./chroma_db` so documents are re-parsed and re-embedded:
     ```bash
     rm -rf document_cache/*.pkl chroma_db/
     ```
   - **Verification Agent Key Casing Mismatch**: Note that in `agents/verification_agent.py`, `parse_verification_response()` normalizes line keys with `.capitalize()` (producing `"Unsupported claims"` and `"Additional details"`), while the fallback dictionary check looks for Title Case keys (`"Unsupported Claims"`, `"Additional Details"`). If unsupported claims are not displaying in the formatted report, align the key casing in `parse_verification_response()` (`lines 74–96`).
