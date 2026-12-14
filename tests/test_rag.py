from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
import pytest
from langchain_chroma import Chroma
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src import rag
from src.ingest import (
    COLLECTION,
    DB_PATH,
    PDF_NAME,
    ROOT,
    find_pdf,
    get_vector_store,
    load_chunks,
)
from src.questions import CASES, AssessmentCase


@pytest.fixture(scope="module")
def store() -> Chroma:
    return get_vector_store()


def test_pdf_locations(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_pdf(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / PDF_NAME).touch()
    assert find_pdf(tmp_path) == data / PDF_NAME
    (tmp_path / PDF_NAME).touch()
    assert find_pdf(tmp_path) == tmp_path / PDF_NAME


def test_ingestion_and_metadata(store: Chroma) -> None:
    chunks = load_chunks()
    stored = store.get()
    assert len(stored["ids"]) == len(chunks) > 0
    assert len(set(stored["ids"])) == len(chunks)
    assert stored["metadatas"] is not None
    assert {meta["page"] for meta in stored["metadatas"]} == set(range(1, 51))
    for meta in stored["metadatas"]:
        assert set(meta) == {"source", "page", "chunk_id"}
        assert meta["source"] == PDF_NAME
        assert isinstance(meta["page"], int)
        assert meta["chunk_id"].startswith(f"p{meta['page']}_c")
    with fitz.open(find_pdf()) as manual:
        for chunk in chunks:
            assert len(chunk.page_content) <= 1000
            assert " ".join(chunk.page_content.split()) in " ".join(
                manual[chunk.metadata["page"] - 1].get_text("text", sort=True).split()
            )


@pytest.mark.parametrize(
    "case", [CASES[0], CASES[2], CASES[3]], ids=["LED", "RTH", "wind"]
)
def test_live_top_five_retrieval(case: AssessmentCase, store: Chroma) -> None:
    hits = store.similarity_search(case["question"], k=5)
    assert len(hits) == 5
    assert case["page"] in {doc.metadata["page"] for doc in hits}


def test_fresh_process_persistence_without_reembedding(store: Chroma) -> None:
    code = """
from unittest.mock import patch
from src.ingest import get_vector_store
with patch("langchain_huggingface.HuggingFaceEmbeddings.embed_documents", side_effect=AssertionError("Document embeddings regenerated")):
    store = get_vector_store()
    print(len(store.get()["ids"]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(result.stdout.strip()) == len(store.get()["ids"])
    assert (DB_PATH / "chroma.sqlite3").is_file()


def test_manifest(store: Chroma) -> None:
    import chromadb
    from chromadb.config import Settings

    collection = chromadb.PersistentClient(
        path=str(DB_PATH), settings=Settings(anonymized_telemetry=False)
    ).get_collection(COLLECTION, embedding_function=None)
    metadata = collection.metadata
    assert metadata is not None
    assert metadata["ingestion_complete"] is True
    assert metadata["chunk_count"] == len(store.get()["ids"])


@pytest.mark.parametrize(
    "text",
    ["[not found]", "[NOT FOUND]", "Explanation: [Not Found].", "\n[not found]\n"],
)
def test_abstention_guardrail(text: str) -> None:
    assert rag.normalize_output(text, ["Page 12 (p12_c1)"]) == {
        "answer": "[not found]",
        "sources": [],
    }


def test_empty_provider_response_is_error() -> None:
    with pytest.raises(RuntimeError):
        rag.normalize_output("  ", [])


@pytest.mark.parametrize("question", ["", "  ", "x" * 2001])
def test_invalid_question(question: str) -> None:
    with pytest.raises(ValueError):
        rag.answer(question)


def test_missing_credentials_is_not_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag, "load_dotenv", lambda _: False)
    for key in ["GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"]:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(rag.ConfigurationError):
        rag.provider_config()


@pytest.mark.parametrize(
    "key, provider",
    [
        ("GOOGLE_API_KEY", "google"),
        ("GROQ_API_KEY", "groq"),
        ("OPENAI_API_KEY", "openai"),
    ],
)
def test_provider_selection(
    key: str, provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rag, "load_dotenv", lambda _: False)
    for name in ["GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(key, "test-only-placeholder")
    assert rag.provider_config()[0] == provider


def test_public_function_with_mocked_generation(store: Chroma) -> None:
    # This verifies orchestration and the output guardrail, not live provider quality.
    model = FakeListChatModel(responses=["[NOT FOUND] No relevant fact."])
    with (
        patch.object(rag, "get_llm", return_value=model),
        patch.object(rag, "get_store", return_value=store),
    ):
        assert rag.answer(CASES[4]["question"]) == {
            "answer": "[not found]",
            "sources": [],
        }


def test_success_sources_match_all_five_retrieved_chunks(store: Chroma) -> None:
    query = CASES[2]["question"]
    model = FakeListChatModel(responses=["3.45 Volts per cell."])
    hits = store.similarity_search(query, k=5)
    with (
        patch.object(rag, "get_llm", return_value=model),
        patch.object(rag, "get_store", return_value=store),
    ):
        actual = rag.answer(query)
    assert actual == {
        "answer": "3.45 Volts per cell.",
        "sources": [
            f"Page {doc.metadata['page']} ({doc.metadata['chunk_id']})" for doc in hits
        ],
    }
    assert json.loads(json.dumps(actual)) == actual


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_live_generation(case: AssessmentCase) -> None:
    try:
        rag.provider_config()
    except rag.ConfigurationError:
        pytest.skip("Live generation requires a configured provider API key.")
    actual = rag.answer(case["question"])
    if case["page"] is None:
        assert actual == {"answer": "[not found]", "sources": []}
    else:
        text = actual["answer"].lower()
        expected_terms = {
            "Q1": ["magnetometer", "compass", "err_imu_mag_07"],
            "Q3": ["3.45"],
            "Q4": ["38"],
        }
        assert all(term in text for term in expected_terms[case["id"]])
        assert any(
            source.startswith(f"Page {case['page']} (") for source in actual["sources"]
        )
        assert len(actual["sources"]) == 5


@pytest.mark.parametrize(
    "provider, target",
    [
        ("google", "langchain_google_genai.ChatGoogleGenerativeAI"),
        ("groq", "langchain_groq.ChatGroq"),
        ("openai", "langchain_openai.ChatOpenAI"),
    ],
)
def test_provider_temperature_zero(provider: str, target: str) -> None:
    rag.get_llm.cache_clear()
    model = FakeListChatModel(responses=["test response"])
    try:
        with (
            patch.object(rag, "provider_config", return_value=(provider, "test-model")),
            patch(target, return_value=model) as constructor,
        ):
            assert rag.get_llm() is model
            constructor.assert_called_once_with(
                model="test-model", temperature=0, timeout=60, max_retries=2
            )
    finally:
        rag.get_llm.cache_clear()
