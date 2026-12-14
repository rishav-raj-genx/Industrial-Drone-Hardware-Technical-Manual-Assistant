from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from pypdf import PdfReader

from assessment import CASES, AssessmentCase
from rag import (
    MAX_WORDS,
    OVERLAP_WORDS,
    PDF,
    ROOT,
    ManualAssistant,
    answer,
    get_assistant,
    load_chunks,
)


@pytest.fixture(scope="module")
def assistant() -> ManualAssistant:
    return get_assistant()


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_assessment(case: AssessmentCase, assistant: ManualAssistant) -> None:
    result = assistant.answer(case["question"])
    if case["page"] is None:
        assert result == {"answer": "[not found]", "sources": []}
        return
    assert all(term in result["answer"] for term in case["required_terms"])
    assert any(
        source.startswith(f"page {case['page']} (") for source in result["sources"]
    )
    assert result["answer"] in " ".join(
        PdfReader(PDF).pages[case["page"] - 1].extract_text().split()
    )
    for source in result["sources"]:
        chunk_id = re.search(r"\((p\d+-c\d+)\)", source)
        assert chunk_id is not None
        stored = assistant.collection.get(
            ids=[chunk_id.group(1)], include=["documents"]
        )
        assert stored["documents"] is not None
        assert result["answer"] in stored["documents"][0]


def test_chunking_all_pages_and_overlap() -> None:
    chunks = load_chunks()
    assert {chunk.page for chunk in chunks} == set(range(1, 51))
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(len(chunk.passage.split()) <= MAX_WORDS for chunk in chunks)
    assert all(
        len(chunk.document.split()) <= MAX_WORDS + OVERLAP_WORDS for chunk in chunks
    )
    for previous, current in zip(chunks, chunks[1:], strict=False):
        if previous.page == current.page:
            overlap = " ".join(previous.passage.split()[-OVERLAP_WORDS:])
            assert current.document.startswith(overlap + " ")


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_invalid_input(question: str, assistant: ManualAssistant) -> None:
    with pytest.raises(ValueError):
        assistant.answer(question)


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
def test_additional_pdf_questions(
    question: str, term: str, assistant: ManualAssistant
) -> None:
    assert term in assistant.answer(question)["answer"]


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of France?",
        "Who founded DJI Innovations?",
        "What is the underwater sonar depth rating?",
    ],
)
def test_outside_corpus(question: str, assistant: ManualAssistant) -> None:
    assert assistant.answer(question) == {"answer": "[not found]", "sources": []}


def test_fresh_process_reload_without_document_embeddings(
    assistant: ManualAssistant,
) -> None:
    code = """
from unittest.mock import patch
from rag import ManualAssistant
with patch("rag.ONNXMiniLM_L6_V2._forward", side_effect=AssertionError("Embedding executed during reload")):
    assistant = ManualAssistant()
    print(assistant.collection.count())
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(result.stdout.strip()) == assistant.collection.count()


def test_public_function_contract() -> None:
    result = answer(CASES[2]["question"])
    assert set(result) == {"answer", "sources"}
    assert isinstance(result["answer"], str)
    assert isinstance(result["sources"], list)
    assert json.loads(json.dumps(result)) == result


@pytest.mark.parametrize("case", [CASES[1], CASES[4]], ids=["underwater", "ceo"])
def test_cli_exact_not_found(case: AssessmentCase) -> None:
    result = subprocess.run(
        [sys.executable, str(Path(ROOT) / "rag.py"), case["question"]],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == "[not found]\n"


def test_assistant_entry_point() -> None:
    from assistant import answer as public_answer

    assert public_answer(CASES[2]["question"]) == answer(CASES[2]["question"])
