"""LangGraph RAG pipeline: retrieve -> grade -> (generate | refuse).

The grade step drops chunks below a relevance threshold. If nothing survives,
the graph refuses instead of letting the model guess, so every answer is tied
to cited source chunks.
"""
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from app.store import DocStore

NO_ANSWER = "I couldn't find that in the indexed documents."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer only from the context below. If the context does not contain the answer, "
     "say you don't know. Cite sources as [source#chunk].\n\nContext:\n{context}"),
    ("human", "{question}"),
])


class RagState(TypedDict, total=False):
    question: str
    hits: list[tuple[Document, float]]
    context: list[Document]
    answer: str


def build_graph(store: DocStore, llm: BaseChatModel | None, k: int = 4, min_score: float = 0.3):
    def retrieve(state: RagState) -> RagState:
        return {"hits": store.search(state["question"], k=k)}

    def grade(state: RagState) -> RagState:
        return {"context": [doc for doc, score in state["hits"] if score >= min_score]}

    def route(state: RagState) -> str:
        return "generate" if state["context"] else "refuse"

    def generate(state: RagState) -> RagState:
        docs = state["context"]
        if llm is None:  # no model configured: return the best chunk verbatim (extractive mode)
            return {"answer": docs[0].page_content}
        context = "\n\n".join(f"[{d.metadata['source']}#{d.metadata['chunk']}] {d.page_content}" for d in docs)
        msg = (PROMPT | llm).invoke({"context": context, "question": state["question"]})
        return {"answer": msg.content}

    def refuse(state: RagState) -> RagState:
        return {"answer": NO_ANSWER}

    g = StateGraph(RagState)
    for name, fn in [("retrieve", retrieve), ("grade", grade), ("generate", generate), ("refuse", refuse)]:
        g.add_node(name, fn)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route, {"generate": "generate", "refuse": "refuse"})
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()
