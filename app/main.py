"""FastAPI service: POST /ingest to index text, POST /ask to query with citations."""
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.graph import build_graph
from app.providers import get_chat_model, get_embeddings
from app.store import DocStore


class IngestRequest(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Citation(BaseModel):
    source: str
    chunk: int
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


def create_app(store: DocStore | None = None, llm=None, seed_dir: str | None = None) -> FastAPI:
    if store is None:
        store = DocStore(get_embeddings(), persist_dir=os.getenv("CHROMA_DIR", ".chroma"))
        llm = get_chat_model()
    if seed_dir:
        store.add_folder(seed_dir)
    graph = build_graph(store, llm)
    app = FastAPI(title="DocMind RAG")

    @app.get("/health")
    def health():
        return {"status": "ok", "llm": llm is not None}

    @app.post("/ingest")
    def ingest(req: IngestRequest):
        n = store.add_text(req.text, source=req.source)
        if n == 0:
            raise HTTPException(422, "No content to index")
        return {"source": req.source, "chunks": n}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        out = graph.invoke({"question": req.question})
        kept = {id(d) for d in out.get("context", [])}
        cites = [
            Citation(source=d.metadata["source"], chunk=d.metadata["chunk"], score=round(s, 3))
            for d, s in out["hits"] if id(d) in kept
        ]
        return AskResponse(answer=out["answer"], citations=cites)

    return app


app = create_app(seed_dir=os.getenv("SEED_DIR", "data/docs")) if os.getenv("DOCMIND_AUTOSTART", "1") == "1" else None
