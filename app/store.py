"""Document ingestion: split text into chunks and index them in ChromaDB."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SPLITTER = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)


class DocStore:
    def __init__(self, embeddings: Embeddings, persist_dir: str | None = None, collection: str = "docmind"):
        self.db = Chroma(collection_name=collection, embedding_function=embeddings, persist_directory=persist_dir,
                         collection_metadata={"hnsw:space": "cosine"})  # relevance = 1 - cosine distance

    def add_text(self, text: str, source: str) -> int:
        chunks = SPLITTER.split_documents([Document(page_content=text, metadata={"source": source})])
        for i, c in enumerate(chunks):
            c.metadata["chunk"] = i
        if chunks:
            ids = [f"{source}::{i}" for i in range(len(chunks))]
            self.db.add_documents(chunks, ids=ids)  # stable ids -> re-ingesting a file replaces it
        return len(chunks)

    def add_folder(self, folder: str | Path) -> int:
        total = 0
        for path in sorted(Path(folder).glob("**/*")):
            if path.suffix.lower() in {".md", ".txt"}:
                total += self.add_text(path.read_text(encoding="utf-8"), source=path.name)
        return total

    def search(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        """Return (chunk, relevance 0..1) pairs, best first."""
        return self.db.similarity_search_with_relevance_scores(query, k=k)
