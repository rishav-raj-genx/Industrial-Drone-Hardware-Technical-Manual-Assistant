"""Local, extractive RAG over the assigned AeroVantage X9 PDF only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from dotenv import load_dotenv
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "aerovantage_x9_drone_manual_50p.pdf"
load_dotenv(ROOT / ".env")
MAX_WORDS = 100
OVERLAP_WORDS = 20
SCHEMA = "extractive-minilm-v1"
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "is",
        "are",
        "be",
        "does",
        "do",
        "what",
        "which",
        "who",
        "how",
        "can",
        "it",
        "its",
        "and",
        "or",
        "with",
        "from",
        "by",
        "as",
        "this",
        "that",
        "used",
        "use",
        "indicate",
        "indicates",
        "x9",
        "aerovantage",
        "volts",
        "volt",
        "minimum",
        "maximum",
        "current",
        "followed",
        "three",
        "two",
        "3",
        "2",
    ]
)


class Answer(TypedDict):
    answer: str
    sources: list[str]


@dataclass(frozen=True)
class Chunk:
    id: str
    page: int
    document: str
    passage: str


def tokens(text: str) -> set[str]:
    return {
        token.rstrip("s")
        for token in re.findall(r"[a-z]+", text.lower())
        if token not in STOPWORDS and len(token) > 1
    }


def page_blocks(text: str) -> list[str]:
    """Repair PDF line wraps while preserving headings and individual bullets."""
    blocks: list[str] = []
    current: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or re.match(
            r"^(AeroVantage .*Official Reference Corpus|Document Page|Page \d+ of|=+)",
            line,
        ):
            continue
        starts_block = bool(
            re.match(
                r"^(CHAPTER|SECTION|Operational Compliance Note|\d+\. | - |-[ ])", line
            )
        )
        heading_ended = bool(current) and (
            (current[0].startswith(("CHAPTER", "SECTION")) and line != line.upper())
            or (
                bool(re.match(r"^\d+\. ", current[0]))
                and not line.startswith("(Reference Clause")
            )
        )
        if (starts_block or heading_ended) and current:
            blocks.append(" ".join(current))
            current = []
        current.append(line)
    if current:
        blocks.append(" ".join(current))
    return blocks


def load_chunks(pdf: Path = PDF) -> list[Chunk]:
    reader = PdfReader(pdf)
    if len(reader.pages) != 50:
        raise ValueError("The assigned PDF must contain exactly 50 pages.")
    chunks: list[Chunk] = []
    for page_number, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        if not text or not text.strip():
            raise ValueError(f"No extractable text on page {page_number}.")
        previous: list[str] = []
        sequence = 0
        for block in page_blocks(text):
            words = block.split()
            for start in range(0, len(words), MAX_WORDS):
                passage = " ".join(words[start : start + MAX_WORDS])
                sequence += 1
                chunks.append(
                    Chunk(
                        id=f"p{page_number:03d}-c{sequence:03d}",
                        page=page_number,
                        document=" ".join(previous[-OVERLAP_WORDS:] + passage.split()),
                        passage=passage,
                    )
                )
                previous = passage.split()
    return chunks


class ManualAssistant:
    def __init__(self, db_path: Path | None = None) -> None:
        self.pdf_hash = hashlib.sha256(PDF.read_bytes()).hexdigest()
        self.client = chromadb.PersistentClient(
            path=str(db_path or ROOT / os.getenv("CHROMA_PATH", ".chroma")),
            settings=Settings(anonymized_telemetry=False),
        )
        self.embedding = ONNXMiniLM_L6_V2()
        identity = hashlib.sha256(f"{self.pdf_hash}:{SCHEMA}".encode()).hexdigest()[:20]
        self.collection = self.client.get_or_create_collection(
            name=f"x9-{identity}",
            embedding_function=self.embedding,
            metadata={
                "pdf_sha256": self.pdf_hash,
                "schema": SCHEMA,
                "hnsw:space": "cosine",
            },
        )
        if self.collection.count() == 0:
            chunks = load_chunks()
            # Bound embedding batches to keep memory use predictable.
            for offset in range(0, len(chunks), 64):
                batch = chunks[offset : offset + 64]
                self.collection.upsert(
                    ids=[chunk.id for chunk in batch],
                    documents=[chunk.document for chunk in batch],
                    metadatas=[
                        {"page": chunk.page, "passage": chunk.passage}
                        for chunk in batch
                    ],
                )
        # An incomplete index must never be accepted as a complete manual.
        expected = len(load_chunks())
        if self.collection.count() != expected:
            raise RuntimeError(
                "Incomplete index: remove the collection and ingest again."
            )

    def answer(self, question: str) -> Answer:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")
        if len(question) > 2000:
            raise ValueError("Question must be at most 2000 characters.")
        query_tokens = tokens(question)
        if not query_tokens:
            return {"answer": "[not found]", "sources": []}
        result = self.collection.query(
            query_texts=[question.strip()],
            n_results=min(8, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"]
        metadata = result["metadatas"]
        distances = result["distances"]
        if documents is None or metadata is None or distances is None:
            raise RuntimeError("ChromaDB returned an incomplete retrieval result.")
        candidates: list[tuple[float, str, str]] = []
        for chunk_id, _document, meta, distance in zip(
            result["ids"][0], documents[0], metadata[0], distances[0], strict=True
        ):
            if meta is None or not isinstance(meta.get("passage"), str):
                raise RuntimeError("Invalid chunk metadata.")
            passage = str(meta["passage"])
            coverage = len(query_tokens & tokens(passage)) / len(query_tokens)
            if distance > 0.65 or coverage < 0.5:
                continue
            # Headings and document governance notes are context, not technical answers.
            if passage.startswith(
                ("CHAPTER", "SECTION", "Operational Compliance Note")
            ):
                continue
            score = (1 - distance) + 0.25 * coverage
            candidates.append(
                (score, passage.removeprefix("- "), f"page {meta['page']} ({chunk_id})")
            )
        if not candidates:
            return {"answer": "[not found]", "sources": []}
        _, passage, source = max(candidates)
        return {"answer": passage, "sources": [source]}


@lru_cache(maxsize=1)
def get_assistant() -> ManualAssistant:
    return ManualAssistant()


def answer(question: str) -> dict[str, str | list[str]]:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}."""
    result = get_assistant().answer(question)
    return {"answer": result["answer"], "sources": result["sources"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--ingest", action="store_true")
    args = parser.parse_args()
    try:
        if args.ingest:
            assistant = get_assistant()
            print(
                json.dumps(
                    {
                        "chunks": assistant.collection.count(),
                        "pdf_sha256": assistant.pdf_hash,
                    },
                    indent=2,
                )
            )
        elif args.question:
            result = answer(args.question)
            if result["answer"] == "[not found]":
                print("[not found]")
            else:
                print(json.dumps(result, indent=2))
        else:
            parser.error("Provide a question or --ingest.")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
