"""Ingest the assigned PDF into a persistent, version-checked Chroma collection."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import chromadb
import pymupdf as fitz
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from huggingface_hub import try_to_load_from_cache
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
PDF_NAME = "aerovantage_x9_drone_manual_50p.pdf"
DB_PATH = ROOT / "chroma_db"
COLLECTION = "aerovantage_x9_manual"
MODEL = "all-MiniLM-L6-v2"
SCHEMA = "pymupdf-recursive-1000-200-v1"


def find_pdf(root: Path = ROOT) -> Path:
    for candidate in (root / PDF_NAME, root / "data" / PDF_NAME):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Place {PDF_NAME} in {root} or its data/ directory.")


def load_chunks(pdf: Path | None = None) -> list[Document]:
    pdf = pdf or find_pdf()
    pages: list[Document] = []
    with fitz.open(pdf) as manual:
        if len(manual) != 50:
            raise ValueError("The assigned manual must contain 50 pages.")
        for page in manual:
            text = page.get_text("text", sort=True).strip()
            if not text:
                raise ValueError(f"No extractable text on page {page.number + 1}.")
            pages.append(
                Document(
                    page_content=text,
                    metadata={"source": PDF_NAME, "page": page.number + 1},
                )
            )
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks: list[Document] = []
    for page in pages:
        for index, chunk in enumerate(splitter.split_documents([page]), 1):
            chunk.metadata["chunk_id"] = f"p{page.metadata['page']}_c{index}"
            chunks.append(chunk)
    return chunks


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    cached = all(
        isinstance(
            try_to_load_from_cache(f"sentence-transformers/{MODEL}", filename), str
        )
        for filename in ["config.json", "model.safetensors"]
    )
    return HuggingFaceEmbeddings(
        model_name=MODEL,
        model_kwargs={"device": "cpu", "local_files_only": cached},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store(db_path: Path = DB_PATH, *, rebuild: bool = False) -> Chroma:
    pdf = find_pdf()
    fingerprint = hashlib.sha256(pdf.read_bytes()).hexdigest()
    client = chromadb.PersistentClient(
        path=str(db_path), settings=Settings(anonymized_telemetry=False)
    )
    try:
        collection = client.get_collection(COLLECTION, embedding_function=None)
    except NotFoundError:
        collection = None
    if collection is not None and rebuild:
        client.delete_collection(COLLECTION)
        collection = None
    if collection is not None:
        metadata = collection.metadata or {}
        if (
            metadata.get("ingestion_complete") is True
            and metadata.get("pdf_sha256") == fingerprint
            and metadata.get("schema") == SCHEMA
            and metadata.get("embedding_model") == MODEL
            and collection.count() == metadata.get("chunk_count")
            and collection.count() > 0
        ):
            return Chroma(
                client=client,
                collection_name=COLLECTION,
                embedding_function=get_embeddings(),
            )
        raise RuntimeError(
            "Incomplete or stale index. Run uv run python -m src.ingest --rebuild."
        )
    chunks = load_chunks(pdf)
    manifest = {
        "pdf_sha256": fingerprint,
        "schema": SCHEMA,
        "embedding_model": MODEL,
        "chunk_count": len(chunks),
        "ingestion_complete": False,
        "hnsw:space": "cosine",
    }
    store = Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        collection_metadata=manifest,
    )
    for start in range(0, len(chunks), 64):
        batch = chunks[start : start + 64]
        store.add_documents(batch, ids=[str(doc.metadata["chunk_id"]) for doc in batch])
    collection = client.get_collection(COLLECTION, embedding_function=None)
    if collection.count() != len(chunks):
        raise RuntimeError("Ingestion did not persist all chunks.")
    collection.modify(
        metadata={
            **{key: value for key, value in manifest.items() if key != "hnsw:space"},
            "ingestion_complete": True,
        }
    )
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="Replace this manual's collection."
    )
    args = parser.parse_args()
    store = get_vector_store(rebuild=args.rebuild)
    print(
        json.dumps(
            {
                "collection": COLLECTION,
                "chunks": len(store.get()["ids"]),
                "persist_directory": str(DB_PATH),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
