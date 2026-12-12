"""Evaluate retrieval hit@3 on eval_set.json and run chunk-size experiments."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from ingest import (
    DEFAULT_COLLECTION,
    DEFAULT_DB_DIR,
    DEFAULT_DOCS_DIR,
    EMBEDDING_MODEL_NAME,
    ingest,
    load_embedder,
)

BASE_DIR = Path(__file__).parent
DEFAULT_EVAL_SET = BASE_DIR / "eval_set.json"


def load_eval_set(path: Path) -> list[dict]:
    """Load evaluation questions and expected sources from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_hit_at_k(
    eval_items: list[dict],
    k: int = 3,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embedder: SentenceTransformer | None = None,
    verbose: bool = True,
) -> float:
    """Compute hit@k: share of questions whose expected_source is in top k chunks."""
    model = embedder or load_embedder(EMBEDDING_MODEL_NAME)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_collection(name=collection_name)

    hits = 0
    for idx, item in enumerate(eval_items, start=1):
        question = item["question"]
        expected = item["expected_source"]

        query_embedding = model.encode(
            [question], normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=k,
            include=["metadatas"],
        )
        metas = results["metadatas"][0] if results["metadatas"] else []
        top_sources = [m.get("source", "") for m in metas]
        is_hit = expected in top_sources
        if is_hit:
            hits += 1

        if verbose:
            status = "HIT " if is_hit else "MISS"
            print(
                f"[{status}] Q{idx:02d}: expected={expected} | top@{k}={top_sources}"
            )

    score = hits / len(eval_items) if eval_items else 0.0
    if verbose:
        print(f"\nhit@{k}: {score:.2f} ({hits}/{len(eval_items)})")
    return score


def run_chunk_experiment(
    chunk_sizes: list[int],
    overlap: int = 50,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    eval_items: list[dict] | None = None,
    k: int = 3,
    embedder: SentenceTransformer | None = None,
) -> list[dict]:
    """Ingest and evaluate multiple chunk sizes in isolated temporary ChromaDBs."""
    items = eval_items or load_eval_set(DEFAULT_EVAL_SET)
    model = embedder or load_embedder(EMBEDDING_MODEL_NAME)
    results: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="chroma_exp_") as tmpdir:
        for size in chunk_sizes:
            effective_overlap = min(overlap, size - 1)
            exp_db = Path(tmpdir) / f"db_{size}"
            col_name = f"exp_{size}"
            stats = ingest(
                docs_dir=docs_dir,
                db_dir=exp_db,
                collection_name=col_name,
                chunk_size=size,
                overlap=effective_overlap,
                reset=True,
                model=model,
            )
            print(f"\n=== Chunk size: {size} (overlap: {effective_overlap}) ===")
            score = evaluate_hit_at_k(
                eval_items=items,
                k=k,
                db_dir=exp_db,
                collection_name=col_name,
                embedder=model,
                verbose=True,
            )
            results.append(
                {
                    "chunk_size": size,
                    "overlap": effective_overlap,
                    "total_chunks": stats["collection_count"],
                    "hit_at_3": score,
                }
            )

    print("\n--- Chunk Size Experiment Summary ---")
    print("| Chunk Size | Overlap | Total Chunks | hit@3 |")
    print("|------------|---------|--------------|-------|")
    for r in results:
        print(
            f"| {r['chunk_size']} | {r['overlap']} | {r['total_chunks']} | {r['hit_at_3']:.2f} |"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval hit@3.")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        help="Run chunk-size comparison experiment (e.g., --chunk-sizes 300 800).",
    )
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()

    eval_items = load_eval_set(args.eval_set)
    embedder = load_embedder(EMBEDDING_MODEL_NAME)

    if args.chunk_sizes:
        run_chunk_experiment(
            chunk_sizes=args.chunk_sizes,
            overlap=args.overlap,
            docs_dir=args.docs_dir,
            eval_items=eval_items,
            k=args.k,
            embedder=embedder,
        )
    else:
        evaluate_hit_at_k(
            eval_items=eval_items,
            k=args.k,
            db_dir=args.db_dir,
            collection_name=args.collection,
            embedder=embedder,
            verbose=True,
        )


if __name__ == "__main__":
    main()
