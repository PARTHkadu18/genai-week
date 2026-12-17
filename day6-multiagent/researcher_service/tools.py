"""Standalone Chroma vector-store RAG (PDF/MD/TXT ingestion) and Web Search tools."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from ddgs import DDGS
from pypdf import PdfReader

load_dotenv()

KNOWLEDGE_BASE_DIR = Path(__file__).parent / "knowledge_base"
DEFAULT_CHROMA_DIR = Path(__file__).parent / ".chroma"
COLLECTION_NAME = "researcher_knowledge_base"
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".md", ".txt"})

_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)


def load_document_text(path: Path) -> str:
    """Extract plain text from a PDF, Markdown, or text file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        for ligature, replacement in (
            ("\ufb00", "ff"),
            ("\ufb01", "fi"),
            ("\ufb02", "fl"),
            ("\ufb03", "ffi"),
            ("\ufb04", "ffl"),
        ):
            text = text.replace(ligature, replacement)
        return text
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8").strip()
    raise ValueError(f"Unsupported file type: {path}")


def _load_kb_chunks(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> list[dict[str, str]]:
    """Load supported documents from the knowledge base and split with RecursiveCharacterTextSplitter."""
    chunks: list[dict[str, str]] = []
    if not kb_dir.exists():
        return chunks

    for doc_path in sorted(kb_dir.iterdir()):
        if not doc_path.is_file() or doc_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = load_document_text(doc_path)
        if not text:
            continue
        doc_title = doc_path.stem.replace("_", " ").title()
        for idx, snippet in enumerate(_TEXT_SPLITTER.split_text(text), start=1):
            cleaned = snippet.strip()
            if not cleaned:
                continue
            chunks.append(
                {
                    "title": f"{doc_title} (chunk {idx})",
                    "source": f"kb:{doc_path.name}#chunk={idx}",
                    "snippet": cleaned,
                }
            )
    return chunks


def _get_embeddings():
    """Return an OpenRouter-backed OpenAIEmbeddings client, or raise if unconfigured."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for vector embedding RAG search."
        )

    return OpenAIEmbeddings(
        model=os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small"),
        api_key=openrouter_key,
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        check_embedding_ctx_length=False,
    )


def _chunk_id(chunk: dict[str, str], embedding_model: str, index: int) -> str:
    payload = f"{embedding_model}\0{index}\0{chunk['source']}\0{chunk['snippet']}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def get_vector_store(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    persist_directory: Path | None = None,
    embeddings: Any | None = None,
) -> Chroma:
    """Return a persisted Chroma vector store synced with the knowledge base."""
    embedder = embeddings if embeddings is not None else _get_embeddings()
    chroma_dir = persist_directory or Path(
        os.getenv("CHROMA_PERSIST_DIR", str(DEFAULT_CHROMA_DIR))
    )
    chroma_dir.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedder,
        persist_directory=str(chroma_dir),
    )

    chunks = _load_kb_chunks(kb_dir)
    if not chunks:
        return vector_store

    model_name = str(
        getattr(embedder, "model", os.getenv("OPENROUTER_EMBEDDING_MODEL", "custom"))
    )
    expected_ids = [_chunk_id(chunk, model_name, idx) for idx, chunk in enumerate(chunks)]
    existing = vector_store.get(include=[])
    existing_ids = set(existing.get("ids") or [])

    if existing_ids != set(expected_ids):
        if existing_ids:
            vector_store.delete(ids=list(existing_ids))
        docs = [
            Document(
                page_content=f"{chunk['title']}\n\n{chunk['snippet']}",
                metadata={
                    "title": chunk["title"],
                    "source": chunk["source"],
                    "snippet": chunk["snippet"],
                },
            )
            for chunk in chunks
        ]
        vector_store.add_documents(documents=docs, ids=expected_ids)

    return vector_store


def rag_search(
    query: str,
    top_k: int = 3,
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    persist_directory: Path | None = None,
    embeddings: Any | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-k knowledge-base chunks using Chroma's vector store retriever."""
    chunks = _load_kb_chunks(kb_dir)
    if not chunks:
        return []

    vector_store = get_vector_store(
        kb_dir=kb_dir,
        persist_directory=persist_directory,
        embeddings=embeddings,
    )
    k = min(top_k, len(chunks))
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    docs = retriever.invoke(query)

    return [
        {
            "title": str(doc.metadata.get("title", "")),
            "source": str(doc.metadata.get("source", "")),
            "snippet": str(doc.metadata.get("snippet") or doc.page_content),
            "tool": "local_rag",
            "retrieval": "chroma_vector_store",
        }
        for doc in docs
    ]


def web_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Search the web using DuckDuckGo (ddgs)."""
    
    results: list[dict[str, Any]] = []
    with DDGS(timeout=8) as ddgs:
        for item in ddgs.text(query, max_results=max_results):
            title = (item.get("title") or "").strip()
            href = (item.get("href") or "").strip()
            body = (item.get("body") or "").strip()
            if title and body:
                results.append(
                    {
                        "title": title,
                        "source": href or title,
                        "snippet": body,
                        "tool": "web_search",
                    }
                )
    return results


def gather_sources(topic: str, enable_web: bool = True) -> list[dict[str, Any]]:
    """Collect research evidence using web search and Chroma vector-store RAG tools."""
    evidence: list[dict[str, Any]] = []
    seen_sources: set[str] = set()

    if enable_web:
        for item in web_search(topic, max_results=4):
            src = item["source"]
            if src not in seen_sources:
                seen_sources.add(src)
                evidence.append(item)

    rag_hits = rag_search(topic, top_k=3)
    for item in rag_hits:
        src = item["source"]
        if src not in seen_sources:
            seen_sources.add(src)
            evidence.append(item)

    return evidence
