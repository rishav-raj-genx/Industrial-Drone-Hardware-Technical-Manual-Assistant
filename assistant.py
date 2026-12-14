"""Local, extractive retrieval-augmented QA for the assigned X9 manual."""

import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "aerovantage_x9_drone_manual_50p.pdf"
DB = ROOT / ".chroma"
SHA256 = "231ddba4668ab657db79b9a992c1d0fe70036296989c2e128356d37d807114eb"
COLLECTION = f"x9-v1-{SHA256[:16]}"

STOP = set(
    "a an the and or for by of at on in to with from per is are was can be do does "
    "what which when where who how much many it its this that x9 aerovantage".split()
)
NUMBERS = dict(zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11))))


def terms(text):
    """Use the same vocabulary for spelled-out counts and numeric LED codes."""
    words = re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower())
    return [NUMBERS.get(w, w.removesuffix("s")) for w in words if w not in STOP]


def chunks(reader):
    """Yield (page, heading, text) with two adjacent statements and one in common."""
    for number, page in enumerate(reader.pages, 1):
        raw = page.extract_text()
        body = re.split(r"={10,}", raw)[-1].strip()
        body = re.split(r"Operational Compliance Note|Page \d+ of \d+ \|", body)[0]
        heading = ""
        if body.startswith("SECTION "):
            heading, _, body = body.partition("\n")

        # Keep each bullet's label attached to its definition and preserve decimals.
        body = re.sub(r"(?m)^\d+\. .*?\(Reference Clause [\d.]+\)\s*", "", body, flags=re.S)
        units = []
        for block in re.split(r"\n\s*-\s+", body):
            line = " ".join(block.split())
            if line:
                units.extend(re.split(r"(?<=[.!?])\s+(?=[A-Z])", line))
        if not units:
            raise ValueError(f"No extractable text on page {number}")
        for start in range(max(1, len(units) - 1)):
            yield number, heading, "\n".join(units[start : start + 2])


def embed(words, idf):
    """Return an L2-normalized TF-IDF embedding in the stored vocabulary order."""
    counts = Counter(words)
    vector = [counts[word] * weight for word, weight in idf.items()]
    norm = math.hypot(*vector) or 1.0
    return [v / norm for v in vector]


def read_manual():
    if not PDF.is_file():
        raise FileNotFoundError(f"Place the assigned PDF at {PDF}")
    if hashlib.sha256(PDF.read_bytes()).hexdigest() != SHA256:
        raise ValueError("The file differs from the assigned AeroVantage X9 PDF")
    reader = PdfReader(PDF)
    if len(reader.pages) != 50:
        raise ValueError("Expected the assigned 50-page manual")
    return list(chunks(reader))


def build_index(client):
    rows = read_manual()
    tokens = [terms(f"{title} {body}") for _, title, body in rows]
    df = Counter(word for words in tokens for word in set(words))
    idf = {w: 1 + math.log((1 + len(rows)) / (1 + df[w])) for w in sorted(df)}
    collection = client.create_collection(
        name=COLLECTION,
        embedding_function=None,
        metadata={"idf": json.dumps(idf), "chunks": len(rows), "sha256": SHA256},
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[f"p{page}-c{i}" for i, (page, _, _) in enumerate(rows)],
        documents=[body for _, _, body in rows],
        metadatas=[{"page": page, "heading": title} for page, title, _ in rows],
        embeddings=[embed(words, idf) for words in tokens],
    )
    return collection, idf


@lru_cache(maxsize=1)
def index():
    client = chromadb.PersistentClient(
        path=str(DB), settings=Settings(anonymized_telemetry=False)
    )
    if any(c.name == COLLECTION for c in client.list_collections()):
        collection = client.get_collection(COLLECTION, embedding_function=None)
        meta = collection.metadata
        if meta["sha256"] == SHA256 and collection.count() == meta["chunks"]:
            return collection, json.loads(meta["idf"])
        # A prior run may have stopped before completing the batch.
        client.delete_collection(COLLECTION)
    return build_index(client)


def extract(question, sentence):
    """Shorten a retrieved definition or measurement using verbatim spans only."""
    if re.search(r"\bindicate\b", question, re.I):
        definition = re.search(r": Indicates (?:an? )?(.+)", sentence)
        if definition:
            return definition.group(1)
    if re.search(r"\b(minimum|maximum|threshold|speed|voltage)\b", question, re.I):
        value = re.search(r"\bof (\d[\d,]*(?:\.\d+)? [a-zA-Z/]+(?: per \w+)?(?: \([^)]+\))?\.)$", sentence)
        if value:
            return value.group(1)
    return sentence


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    missing = {"answer": "[not found]", "sources": []}
    query = terms(question)
    if not query:
        return missing
    collection, idf = index()
    vector = embed(query, idf)
    if not any(vector):
        return missing
    hits = collection.query(
        query_embeddings=[vector],
        n_results=min(8, collection.count()),
        include=["documents", "metadatas"],
    )
    # Unknown words count against coverage even when they have no vector dimension.
    wanted = set(query)
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(query))
    best_score = 0
    result = missing
    for document, meta in zip(hits["documents"][0], hits["metadatas"][0]):
        heading = set(terms(meta["heading"]))
        for sentence in document.splitlines():
            words = terms(sentence)
            matched = wanted.intersection(words)
            covered = matched | (wanted & heading)
            if len(matched) < min(2, len(wanted)) or len(covered) / len(wanted) < 0.7:
                continue
            if numbers and numbers != [w for w in words if w in numbers]:
                continue
            score = sum(idf[w] for w in matched) / math.sqrt(len(words))
            if score > best_score:
                best_score = score
                result = {"answer": extract(question, sentence), "sources": [meta["page"]]}
    return result
