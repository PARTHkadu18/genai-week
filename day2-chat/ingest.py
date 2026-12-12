"""Load, chunk, embed, and store docs/ into a persistent ChromaDB collection."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DEFAULT_DOCS_DIR = Path(__file__).parent / "docs"
DEFAULT_DB_DIR = Path(__file__).parent / "chroma_db"
DEFAULT_COLLECTION = "docs"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


def load_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the local SentenceTransformer model, preferring the local cache."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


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


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping character chunks, preferring clean boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    if not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer splitting on paragraph, line, sentence, or word boundaries.
            min_break = start + max(1, chunk_size // 2)
            window = text[min_break:end]
            for sep in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(sep)
                if pos != -1:
                    end = min_break + pos + (len(sep) if sep == ". " else 0)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - overlap, start + 1)
        # Snap overlap start forward to a word boundary when not at a newline.
        if next_start > 0 and next_start < text_len and not text[next_start - 1].isspace():
            space_pos = text.find(" ", next_start, end)
            if space_pos != -1:
                next_start = space_pos + 1
        start = next_start

    return chunks


def iter_doc_files(docs_dir: Path) -> Iterable[Path]:
    """Yield supported document files in deterministic order."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")
    files = [
        p
        for p in sorted(docs_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def ingest(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    chunk_size: int = 500,
    overlap: int = 50,
    reset: bool = False,
    model: SentenceTransformer | None = None,
) -> dict[str, int]:
    """Ingest all supported documents into a persistent Chroma collection."""
    files = list(iter_doc_files(docs_dir))
    if not files:
        raise RuntimeError(f"No .pdf, .md, or .txt files found in {docs_dir}")

    embedder = model or load_embedder(EMBEDDING_MODEL_NAME)
    client = chromadb.PersistentClient(path=str(db_dir))

    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    total_chunks = 0
    for file_path in files:
        source_name = file_path.name
        text = load_document_text(file_path)
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            continue

        ids = [f"{source_name}::chunk_{idx}" for idx in range(len(chunks))]
        metadatas = [
            {"source": source_name, "chunk_number": idx}
            for idx in range(len(chunks))
        ]
        embeddings = embedder.encode(
            chunks, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        # Remove tail chunks if this source previously had more chunks under another setting.
        existing = collection.get(where={"source": source_name}, include=[])
        stale_ids = [eid for eid in existing["ids"] if eid not in set(ids)]
        if stale_ids:
            collection.delete(ids=stale_ids)

        collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        total_chunks += len(chunks)

    return {
        "files_processed": len(files),
        "chunks_upserted": total_chunks,
        "collection_count": collection.count(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB.")
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate the target collection before ingesting.",
    )
    args = parser.parse_args()

    stats = ingest(
        docs_dir=args.docs_dir,
        db_dir=args.db_dir,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        reset=args.reset,
    )
    print(
        f"Ingested {stats['files_processed']} files "
        f"({stats['chunks_upserted']} chunks upserted). "
        f"Collection '{args.collection}' total chunks: {stats['collection_count']}."
    )


if __name__ == "__main__":
    main()
