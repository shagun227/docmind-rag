"""Pick the embedding model and chat model from environment variables.

OPENAI_API_KEY set  -> OpenAI embeddings + chat model (OPENAI_MODEL, default gpt-4o-mini)
otherwise           -> local Hugging Face sentence-transformers embeddings, and
                       no chat model (answers fall back to extractive mode).
"""
import os

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel


def get_embeddings() -> Embeddings:
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=os.getenv("EMBED_MODEL", "text-embedding-3-small"))
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))


def get_chat_model() -> BaseChatModel | None:
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return None
