from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pymupdf as fitz
import pytest
from langchain_chroma import Chroma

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


@pytest.mark.parametrize("question", ["", "  ", "x" * 2001])
def test_invalid_question(question: str) -> None:
    with pytest.raises(ValueError):
        rag.answer(question)


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_actual_extractive_assessment(case: AssessmentCase) -> None:
    actual = rag.answer(case["question"])
    assert set(actual) == {"answer", "sources"}
    assert isinstance(actual["answer"], str)
    assert isinstance(actual["sources"], list)
    if case["page"] is None:
        assert actual == {"answer": "[not found]", "sources": []}
    else:
        assert all(term in actual["answer"] for term in case["required_terms"])
        assert len(actual["sources"]) == 1
        assert actual["sources"][0].startswith(f"Page {case['page']} (")
        with fitz.open(find_pdf()) as manual:
            assert actual["answer"] in " ".join(
                manual[case["page"] - 1].get_text().split()
            )
        chunk_id = actual["sources"][0].split("(")[1].removesuffix(")")
        documents = rag.get_store().get(ids=[chunk_id])["documents"]
        assert documents is not None
        assert actual["answer"] in " ".join(documents[0].split())


@pytest.mark.parametrize(
    "question, term",
    [
        ("What causes the red and amber flashes?", "ERR_IMU_MAG_07"),
        ("What voltage triggers forced emergency RTH?", "3.45"),
        ("What is the sustained wind speed limit?", "38 knots"),
        ("What is the critical auto-land voltage?", "3.30"),
        ("What is the low voltage warning?", "3.60"),
    ],
)
def test_other_pdf_queries(question: str, term: str) -> None:
    assert term in rag.answer(question)["answer"]


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of France?",
        "Who founded DJI Innovations?",
        "What is the underwater sonar depth rating?",
        "What do four rapid red flashes followed by two solid amber flashes mean?",
    ],
)
def test_unsupported_questions(question: str) -> None:
    assert rag.answer(question) == {"answer": "[not found]", "sources": []}


def test_runs_without_network_api_keys_or_local_llm() -> None:
    import os

    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"}
    }
    environment.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "LANGSMITH_TRACING": "false",
        }
    )
    code = """
import json
from unittest.mock import patch
from src.rag import answer
from src.questions import CASES
with patch("socket.socket.connect", side_effect=AssertionError("Network connection attempted")):
    results = [answer(case["question"]) for case in CASES]
    print(json.dumps(results))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    actual = json.loads(result.stdout)
    assert actual[1] == actual[4] == {"answer": "[not found]", "sources": []}
    assert "3.45" in actual[2]["answer"]
    assert "38 knots" in actual[3]["answer"]
