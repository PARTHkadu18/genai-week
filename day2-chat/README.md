# day2-rag

A local Retrieval-Augmented Generation (RAG) pipeline built with **ChromaDB**, **sentence-transformers** (`all-MiniLM-L6-v2` local embeddings), **pypdf**, and **OpenRouter** for grounded Q&A.

## Files

- `ingest.py` — Loads `.pdf`, `.md`, and `.txt` files from `docs/`, splits them into overlapping chunks (default `500` characters, `50` overlap), embeds locally with `all-MiniLM-L6-v2`, and upserts with deterministic IDs (`{filename}::chunk_{idx}`) into a persistent ChromaDB collection (`./chroma_db`). Running `ingest.py` twice creates zero duplicate chunks.
- `ask.py` — Embeds a question with `all-MiniLM-L6-v2`, retrieves the top 4 chunks, prompts the LLM to answer strictly from the retrieved context (or reply `"I don't know"` if missing), and prints the source filenames used.
- `eval.py` — Evaluates `eval_set.json` (10 questions with expected source files) and reports `hit@3` (share of questions whose expected source appears in the top 3 retrieved chunks). Supports `--chunk-sizes` for isolated chunk-size experiments.
- `eval_set.json` — 10 evaluation questions mapped to the 5 PDFs in `docs/`.
- `docs/` — 5 AI/NLP research PDFs (`attention_is_all_you_need.pdf`, `bert_paper.pdf`, `chain_of_thought.pdf`, `lora_paper.pdf`, `rag_paper.pdf`).

## Setup & Usage

1. Install dependencies:
   ```bash
   uv sync --python 3.12
   ```
2. Ensure `OPENROUTER_API_KEY` is set in `.env` (in this directory or the parent directory).
3. Ingest documents (default 500-char chunks, 50-char overlap):
   ```bash
   .venv/bin/python ingest.py --reset
   ```
   Verify idempotency by running `.venv/bin/python ingest.py` a second time—the total chunk count stays unchanged (`953` chunks across the 5 PDFs).
4. Ask a question:
   ```bash
   .venv/bin/python ask.py "What BLEU scores did the Transformer achieve on the WMT 2014 English-to-German and English-to-French translation tasks?"
   ```
5. Run evaluation (`hit@3`):
   ```bash
   .venv/bin/python eval.py
   ```
6. Run the chunk-size comparison experiment:
   ```bash
   .venv/bin/python eval.py --chunk-sizes 300 800
   ```

## Chunk Size Experiment

Evaluated against `eval_set.json` (10 questions across the 5 PDFs in `docs/`, overlap = 50 characters, `all-MiniLM-L6-v2` cosine similarity):

| Chunk Size (chars) | Overlap (chars) | Total Chunks | hit@3 |
|--------------------|-----------------|--------------|-------|
| 300                | 50              | 1857         | 0.90  |
| 800                | 50              | 550          | 1.00  |

*(Baseline default of `500` characters with `50` overlap produced `953` chunks and achieved `hit@3 = 1.00`.)*

**Winner & Why:** **800 characters** won (`1.00` vs. `0.90` on `hit@3`, with 3.4x fewer chunks) because larger windows keep surrounding section context and parameter details (such as `d_model` and `d_ff` in the Transformer paper) together instead of fragmenting short phrases that match a neighboring paper (`lora_paper.pdf`).
