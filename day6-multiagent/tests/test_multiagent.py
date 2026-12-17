"""Automated tests for A2A researcher service, writer, orchestrator, and demo CLI."""

from __future__ import annotations

import ast
import socket
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from orchestrator import (
    MAX_STEPS,
    MaxStepsExceededError,
    NextStep,
    SupervisorDecision,
    _default_decide_next,
    run_workflow,
)
from researcher_service.app import app as researcher_app
from run_demo import main as demo_main
from writer import run_writer


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeEmbeddings(Embeddings):
    model = "fake-embed-v1"

    def __init__(self) -> None:
        self.doc_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [[float(idx + 1), 1.0] for idx, _ in enumerate(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 1.0]


class _FakeResearcherLLM:
    def invoke(self, messages):
        return SimpleNamespace(
            content=(
                "- A2A defines Agent Cards at /.well-known/agent.json. [Source: kb:a2a_and_multiagent.md]\n"
                "- MCP connects a single agent to tools. [Source: kb:a2a_and_multiagent.md]\n\n"
                "Sources:\n- kb:a2a_and_multiagent.md"
            )
        )


class _FakeWriterLLM:
    def invoke(self, messages):
        body_words = " ".join(["multi-agent orchestration synthesis"] * 70)
        return SimpleNamespace(
            content=(
                "# Research Report: A2A and MCP\n\n"
                "## Overview\n\n"
                f"{body_words}\n\n"
                "## Key Findings\n\n"
                f"{body_words}\n\n"
                "## Conclusion\n\n"
                "Sources: kb:a2a_and_multiagent.md"
            )
        )


class _FakeSupervisorStructuredLLM:
    def invoke(self, messages):
        prompt = messages[-1].content
        if "Has notes: False" in prompt:
            return SupervisorDecision(next=NextStep.RESEARCHER, reason="Need notes")
        if "Has report: False" in prompt:
            return SupervisorDecision(next=NextStep.WRITER, reason="Need report")
        return SupervisorDecision(next=NextStep.FINISH, reason="Done")


class _FakeSupervisorLLM:
    def with_structured_output(self, schema):
        assert schema is SupervisorDecision
        return _FakeSupervisorStructuredLLM()


def _install_fake_ai_clients(
    monkeypatch: pytest.MonkeyPatch, chroma_dir: Path | None = None
) -> None:
    import orchestrator
    import researcher_service.agent as researcher_agent
    import researcher_service.tools as researcher_tools
    import writer

    target_dir = chroma_dir or Path(tempfile.mkdtemp(prefix="chroma-test-"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(target_dir))
    monkeypatch.setenv("RESEARCHER_ENABLE_WEB", "0")
    monkeypatch.setattr(researcher_tools, "_get_embeddings", lambda: _FakeEmbeddings())
    monkeypatch.setattr(researcher_agent, "_get_llm", lambda: _FakeResearcherLLM())
    monkeypatch.setattr(writer, "_get_llm", lambda: _FakeWriterLLM())
    monkeypatch.setattr(orchestrator, "_get_llm", lambda: _FakeSupervisorLLM())


def test_agent_card_endpoint() -> None:
    client = TestClient(researcher_app)
    resp = client.get("/.well-known/agent.json")
    assert resp.status_code == 200
    card = resp.json()
    assert card["name"]
    assert card["description"]
    assert card["url"]
    assert card["version"]
    assert isinstance(card["skills"], list) and len(card["skills"]) >= 1
    assert card["skills"][0]["id"] == "topic_research"


def test_jsonrpc_message_send(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_ai_clients(monkeypatch)
    client = TestClient(researcher_app)
    payload = {
        "jsonrpc": "2.0",
        "id": "test-1",
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "messageId": "m-1",
                "parts": [{"kind": "text", "text": "Agent2Agent protocol and MCP"}],
            }
        },
    }
    resp = client.post("/", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["jsonrpc"] == "2.0"
    assert data["id"] == "test-1"
    result = data["result"]
    assert result["status"]["state"] == "completed"
    text = result["artifacts"][0]["parts"][0]["text"]
    assert "- " in text
    assert "[Source:" in text


def test_jsonrpc_unknown_method() -> None:
    client = TestClient(researcher_app)
    resp = client.post(
        "/",
        json={"jsonrpc": "2.0", "id": 99, "method": "tasks/unknown", "params": {}},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["error"]["code"] == -32601


def test_orchestrator_does_not_import_researcher_service() -> None:
    source = Path("orchestrator.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    assert not any(mod.startswith("researcher_service") for mod in imported_modules)


def test_writer_outputs_headings_and_target_length(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_ai_clients(monkeypatch)
    notes = "- A2A enables agent discovery. [Source: kb:a2a]"
    report = run_writer("A2A and MCP in multi-agent systems", notes)
    assert "# " in report
    assert "## " in report
    word_count = len(report.split())
    assert 250 <= word_count <= 450


def test_end_to_end_http_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_ai_clients(monkeypatch)
    port = _find_free_port()
    config = uvicorn.Config(researcher_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(40):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started

        final_state = run_workflow(
            request="How A2A and MCP work together in LangGraph supervisors",
            researcher_url=f"http://127.0.0.1:{port}",
            print_output=False,
        )
        agents_ran = [entry["agent"] for entry in final_state["trace"]]
        assert agents_ran == ["researcher", "writer", "finish"]
        assert final_state["notes"]
        assert "## " in final_state["report"]
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def test_max_steps_limit_stops_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_ai_clients(monkeypatch)
    port = _find_free_port()
    config = uvicorn.Config(researcher_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(40):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started

        def always_research(_state):
            return SupervisorDecision(next=NextStep.RESEARCHER, reason="looping")

        with pytest.raises(MaxStepsExceededError, match=str(MAX_STEPS)):
            run_workflow(
                request="Loop test",
                researcher_url=f"http://127.0.0.1:{port}",
                decide_fn=always_research,
                print_output=False,
            )
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def test_demo_fails_cleanly_when_researcher_stopped(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install_fake_ai_clients(monkeypatch)
    unused_port = _find_free_port()
    start = time.monotonic()
    exit_code = demo_main(["--researcher-url", f"http://127.0.0.1:{unused_port}"])
    elapsed = time.monotonic() - start

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Could not connect to researcher service" in captured.err
    assert elapsed < 5.0


def test_openrouter_llm_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    import orchestrator
    import researcher_service.agent as researcher_agent
    import writer

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "anthropic/claude-3.5-haiku")

    for module in (orchestrator, writer, researcher_agent):
        llm = module._get_llm()
        assert llm.model_name == "anthropic/claude-3.5-haiku"
        assert str(llm.openai_api_base) == "https://openrouter.ai/api/v1"


def test_missing_openrouter_key_raises_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import researcher_service.agent as researcher_agent
    import researcher_service.tools as researcher_tools

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        researcher_tools.rag_search("A2A")

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        researcher_agent.run_researcher("A2A", enable_web=False)

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        run_writer("A2A", "- A2A note [Source: kb]")

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        _default_decide_next(
            {"request": "A2A", "notes": "", "report": "", "next": "", "trace": []}
        )


def _write_minimal_pdf(path: Path, page_texts: list[str]) -> None:
    """Write a valid multi-page PDF without extra dependencies."""
    objects: list[bytes] = []
    page_ids = [3 + idx * 2 for idx in range(len(page_texts))]
    font_id = 3 + len(page_texts) * 2

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>\nendobj\n".encode(
            "ascii"
        )
    )

    for idx, text in enumerate(page_texts):
        page_id = 3 + idx * 2
        content_id = page_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>\nendobj\n".encode(
                "ascii"
            )
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )

    objects.append(
        f"{font_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode(
            "ascii"
        )
    )

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(bytes(buf))


def test_chroma_vector_store_persistence_and_retrieval(tmp_path: Path) -> None:
    from researcher_service import tools

    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    _write_minimal_pdf(kb_dir / "alpha.pdf", ["Alpha topic page one."])
    _write_minimal_pdf(kb_dir / "semantic.pdf", ["Semantic match page one."])
    chroma_dir = tmp_path / "chroma_db"

    class SemanticFakeEmbeddings(Embeddings):
        model = "fake-embed-v1"

        def __init__(self) -> None:
            self.doc_calls = 0

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.doc_calls += 1
            return [[1.0, 0.0], [0.0, 1.0]]

        def embed_query(self, text: str) -> list[float]:
            return [0.1, 0.99]

    embedder = SemanticFakeEmbeddings()

    hits_first = tools.rag_search(
        "query with no keyword overlap",
        top_k=2,
        kb_dir=kb_dir,
        persist_directory=chroma_dir,
        embeddings=embedder,
    )
    hits_second = tools.rag_search(
        "second query",
        top_k=2,
        kb_dir=kb_dir,
        persist_directory=chroma_dir,
        embeddings=embedder,
    )

    assert embedder.doc_calls == 1
    assert hits_first[0]["title"] == "Semantic (chunk 1)"
    assert hits_first[0]["source"] == "kb:semantic.pdf#chunk=1"
    assert hits_first[0]["retrieval"] == "chroma_vector_store"
    assert hits_second[0]["title"] == "Semantic (chunk 1)"
    assert chroma_dir.exists()


def test_openrouter_embeddings_client_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from researcher_service import tools

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-large")

    embedder = tools._get_embeddings()
    assert embedder.model == "openai/text-embedding-3-large"
    assert str(embedder.openai_api_base) == "https://openrouter.ai/api/v1"
    assert embedder.check_embedding_ctx_length is False


def test_load_document_text_and_recursive_splitter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researcher_service import tools

    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    long_body = " ".join(["Multi-agent systems coordinate specialists."] * 30)
    _write_minimal_pdf(kb_dir / "doc.pdf", ["Page one PDF content.", long_body])
    (kb_dir / "notes.md").write_text("# Notes\nA2A markdown note.", encoding="utf-8")
    (kb_dir / "extra.txt").write_text("Plain text note.", encoding="utf-8")
    bad_file = kb_dir / "ignore.bin"
    bad_file.write_bytes(b"\x00\x01")

    pdf_text = tools.load_document_text(kb_dir / "doc.pdf")
    assert "Page one PDF content." in pdf_text
    assert tools.load_document_text(kb_dir / "notes.md") == "# Notes\nA2A markdown note."
    assert tools.load_document_text(kb_dir / "extra.txt") == "Plain text note."
    with pytest.raises(ValueError, match="Unsupported file type"):
        tools.load_document_text(bad_file)

    chunks = tools._load_kb_chunks(kb_dir)
    doc_chunks = [c for c in chunks if c["source"].startswith("kb:doc.pdf")]
    assert len(doc_chunks) >= 2
    assert all(len(c["snippet"]) <= 500 for c in doc_chunks)
    assert any(c["source"] == "kb:notes.md#chunk=1" for c in chunks)
    assert any(c["source"] == "kb:extra.txt#chunk=1" for c in chunks)
    assert not any("ignore.bin" in c["source"] for c in chunks)

    # Verify the real downloaded A2A PDF loads without ligatures and chunks cleanly
    real_chunks = tools._load_kb_chunks()
    assert len(real_chunks) > 50
    assert real_chunks[0]["source"].startswith("kb:agent_interoperability_protocols.pdf#chunk=")
    assert all(len(c["snippet"]) <= 500 for c in real_chunks)
    assert not any(
        lig in c["snippet"]
        for c in real_chunks
        for lig in ("\ufb00", "\ufb01", "\ufb02", "\ufb03", "\ufb04")
    )

    # Verify ligature normalization explicitly
    class _LigaturePage:
        def extract_text(self) -> str:
            return "Con\ufb01g o\ufb03ce \ufb02ow o\ufb00 ba\ufb04e"

    class _LigatureReader:
        def __init__(self, _path: str) -> None:
            self.pages = [_LigaturePage()]

    monkeypatch.setattr(tools, "PdfReader", _LigatureReader)
    assert tools.load_document_text(kb_dir / "doc.pdf") == "Config office flow off baffle"
