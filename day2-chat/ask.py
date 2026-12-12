"""Retrieve top-4 chunks from ChromaDB and answer strictly from context."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from ingest import EMBEDDING_MODEL_NAME, load_embedder

BASE_DIR = Path(__file__).parent
DEFAULT_DB_DIR = BASE_DIR / "chroma_db"
DEFAULT_COLLECTION = "docs"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are a precise assistant for a Retrieval-Augmented Generation system. "
    "Answer ONLY using the facts explicitly stated in the provided context blocks. "
    "Do not use outside knowledge or extrapolate. "
    'If the answer is missing or cannot be determined from the context, say "I don\'t know" and nothing else.'
)


def load_env() -> None:
    """Load environment variables from local .env or parent workspace .env."""
    load_dotenv(BASE_DIR / ".env")
    load_dotenv(BASE_DIR.parent / ".env")


def retrieve_top_k(
    question: str,
    k: int = 4,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embedder: SentenceTransformer | None = None,
) -> list[dict]:
    """Retrieve the top-k matching chunks and metadata from ChromaDB."""
    model = embedder or load_embedder(EMBEDDING_MODEL_NAME)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_collection(name=collection_name)

    query_embedding = model.encode(
        [question], normalize_embeddings=True, show_progress_bar=False
    ).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[dict] = []
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    dists = results["distances"][0] if results["distances"] else []

    for doc, meta, dist in zip(docs, metas, dists):
        chunks.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "chunk_number": meta.get("chunk_number", -1),
                "distance": dist,
            }
        )
    return chunks


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    """Format retrieved chunks and question into a grounded user prompt."""
    context_blocks = [
        f"[{idx + 1}] Source: {c['source']} (chunk {c['chunk_number']})\n{c['text']}"
        for idx, c in enumerate(chunks)
    ]
    context_str = "\n\n".join(context_blocks)
    return (
        "Answer only from the context below. "
        'If the answer is not in the context, reply exactly: "I don\'t know"\n\n'
        f"Context:\n{context_str}\n\n"
        f"Question: {question}"
    )


def ask(
    question: str,
    k: int = 4,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    model_name: str | None = None,
    embedder: SentenceTransformer | None = None,
) -> dict:
    """Retrieve top-k chunks and generate a grounded answer with source citations."""
    load_env()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to .env in this folder or parent folder."
        )

    chunks = retrieve_top_k(
        question=question,
        k=k,
        db_dir=db_dir,
        collection_name=collection_name,
        embedder=embedder,
    )
    user_prompt = build_user_prompt(question, chunks)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    chat_model = model_name or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    response = client.chat.completions.create(
        model=chat_model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer_text = (response.choices[0].message.content or "").strip()

    # Preserve order of retrieved source filenames without duplicates.
    unique_sources = list(dict.fromkeys(c["source"] for c in chunks))
    return {
        "answer": answer_text,
        "sources": unique_sources,
        "chunks": chunks,
    }


def format_response(result: dict) -> str:
    """Format answer and source filenames for CLI output."""
    answer = result["answer"]
    sources = result["sources"]
    if answer.lower().strip(".!") == "i don't know":
        return f"{answer}\nSources used: None (answer missing from retrieved sources: {', '.join(sources)})"
    return f"{answer}\nSources used: {', '.join(sources)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question over ingested docs.")
    parser.add_argument("question", nargs="*", help="Question to ask.")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    embedder = load_embedder(EMBEDDING_MODEL_NAME)

    if args.question:
        q = " ".join(args.question)
        result = ask(
            question=q,
            k=args.top_k,
            db_dir=args.db_dir,
            collection_name=args.collection,
            model_name=args.model,
            embedder=embedder,
        )
        print(format_response(result))
        return

    print("Interactive RAG mode. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        result = ask(
            question=q,
            k=args.top_k,
            db_dir=args.db_dir,
            collection_name=args.collection,
            model_name=args.model,
            embedder=embedder,
        )
        print(format_response(result))


if __name__ == "__main__":
    main()
