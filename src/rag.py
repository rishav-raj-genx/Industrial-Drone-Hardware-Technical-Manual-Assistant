"""Extractive RAG: retrieve PDF chunks and return only verbatim evidence, without an LLM."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TypedDict

from langchain_chroma import Chroma

from src.ingest import get_vector_store

STOPWORDS = frozenset(
    "a an the of for to in on at is are be does do what which who how can "
    "it its and or with from by as this that used use indicate indicates "
    "x9 aerovantage volts volt minimum maximum current followed".split()
)
NUMBER_WORDS = dict(
    zip(
        "zero one two three four five six seven eight nine ten".split(),
        map(str, range(11)),
        strict=True,
    )
)


class Answer(TypedDict):
    answer: str
    sources: list[str]


def tokens(text: str) -> set[str]:
    return {
        token.rstrip("s")
        for token in re.findall(r"[a-z]+", text.lower())
        if token not in STOPWORDS and token not in NUMBER_WORDS and len(token) > 1
    }


def numbers(text: str) -> list[str]:
    return [
        NUMBER_WORDS.get(token, token)
        for token in re.findall(
            r"\b\d+(?:\.\d+)?\b|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten)\b",
            text.lower(),
        )
    ]


def passages(text: str) -> list[str]:
    """Repair line wraps, preserve bullet boundaries, and exclude document boilerplate."""
    blocks: list[str] = []
    current: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Operational Compliance Note"):
            break
        if not line or re.match(
            r"^(AeroVantage .*Official Reference Corpus|Document Page|Page \d+ of|=+)",
            line,
        ):
            continue
        starts_block = bool(re.match(r"^(CHAPTER|SECTION|\d+\. |-[ ])", line))
        heading_ended = bool(current) and (
            (current[0].startswith(("CHAPTER", "SECTION")) and line != line.upper())
            or (
                bool(re.match(r"^\d+\. ", current[0]))
                and not line.startswith("(Reference Clause")
            )
        )
        if (starts_block or heading_ended) and current:
            blocks.append(" ".join(current).removeprefix("- "))
            current = []
        current.append(line)
    if current:
        blocks.append(" ".join(current).removeprefix("- "))
    return [
        block
        for block in blocks
        if not block.startswith(("CHAPTER", "SECTION", "Operational Compliance Note"))
    ]


@lru_cache(maxsize=1)
def get_store() -> Chroma:
    return get_vector_store()


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}. No LLM is used."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if len(question) > 2000:
        raise ValueError("Question must be at most 2000 characters.")
    wanted = tokens(question)
    requested_numbers = numbers(question)
    if not wanted:
        return {"answer": "[not found]", "sources": []}
    hits = get_store().similarity_search_with_score(question, k=5)
    candidates: list[tuple[float, str, str]] = []
    for document, distance in hits:
        for passage in passages(document.page_content):
            coverage = len(wanted & tokens(passage)) / len(wanted)
            if coverage < 0.5 or distance > 0.75:
                continue
            observed = iter(numbers(passage))
            if not all(
                any(value == requested for value in observed)
                for requested in requested_numbers
            ):
                continue
            # The passage itself, not overlapping context, must support the query.
            score = coverage + 0.25 * (1 - distance)
            source = (
                f"Page {document.metadata['page']} ({document.metadata['chunk_id']})"
            )
            candidates.append((score, passage, source))
    if not candidates:
        return {"answer": "[not found]", "sources": []}
    _, passage, source = max(candidates)
    return {"answer": passage, "sources": [source]}
