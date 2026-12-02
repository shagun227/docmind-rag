"""Offline tests: deterministic embeddings and a scripted chat model, no API keys."""
import os
import uuid

os.environ["DOCMIND_AUTOSTART"] = "0"

import hashlib
import math

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.main import create_app
from app.store import DocStore


class WordEmbeddings(Embeddings):
    """Hashed bag-of-words vectors: shared words -> similar vectors."""

    dim = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in text.lower().split():
            w = "".join(ch for ch in w if ch.isalnum())
            if w:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def store():
    s = DocStore(WordEmbeddings(), collection=f"t{uuid.uuid4().hex}")
    s.add_folder("data/docs")
    return s


def test_ask_returns_cited_answer(store):
    llm = FakeListChatModel(responses=["Unused items can be returned within 30 days [returns-policy.md#0]."])
    client = TestClient(create_app(store=store, llm=llm))
    r = client.post("/ask", json={"question": "how many days to return unused items"})
    assert r.status_code == 200
    body = r.json()
    assert "30 days" in body["answer"]
    assert body["citations"][0]["source"] == "returns-policy.md"


def test_extractive_mode_without_llm(store):
    client = TestClient(create_app(store=store, llm=None))
    body = client.post("/ask", json={"question": "how long does express shipping take"}).json()
    assert "Express shipping" in body["answer"]


def test_refuses_when_nothing_relevant(store):
    client = TestClient(create_app(store=store, llm=None))
    body = client.post("/ask", json={"question": "quantum chromodynamics lattice gauge"}).json()
    assert body["citations"] == []
    assert "couldn't find" in body["answer"]


def test_ingest_then_ask(store):
    client = TestClient(create_app(store=store, llm=None))
    r = client.post("/ingest", json={"source": "warranty.md", "text": "Electronics carry a one year warranty."})
    assert r.json()["chunks"] == 1
    body = client.post("/ask", json={"question": "what warranty do electronics carry"}).json()
    assert body["citations"][0]["source"] == "warranty.md"
