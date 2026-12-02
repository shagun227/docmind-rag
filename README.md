# DocMind RAG

Portfolio project by Shagun Sharma. A FastAPI question-answering service over your own documents, built with LangChain, LangGraph and ChromaDB. Original sample code.

Every answer comes with citations. If no indexed chunk is relevant enough, the service says it can't find the answer instead of letting the model guess.

## How it works

```
POST /ask -> LangGraph: retrieve -> grade -> generate (LLM, cited)
                                          \-> refuse (nothing relevant)
```

- **Ingest:** `RecursiveCharacterTextSplitter` (500 chars, 80 overlap) -> embeddings -> ChromaDB (cosine). Chunk ids are stable, so re-ingesting a file replaces it.
- **Retrieve:** top-k similarity search with relevance scores.
- **Grade:** drops chunks below a relevance threshold (`min_score`, default 0.3).
- **Generate:** a grounded prompt that only answers from context and cites `[source#chunk]`.
- **Models:** with `OPENAI_API_KEY` set, it uses OpenAI embeddings and `gpt-4o-mini`. Without a key, it uses local Hugging Face `all-MiniLM-L6-v2` embeddings and returns the best chunk verbatim (extractive mode).

## Stack

Python 3.11 · FastAPI · LangChain · LangGraph · ChromaDB · OpenAI · Hugging Face sentence-transformers · Pydantic · pytest

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export OPENAI_API_KEY=...        # optional
.venv/bin/uvicorn app.main:app --reload
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How long do refunds take?"}'
```

## Test

Tests run offline with deterministic embeddings and a scripted chat model, so they need no API key:

```bash
.venv/bin/python -m pytest -q
```
