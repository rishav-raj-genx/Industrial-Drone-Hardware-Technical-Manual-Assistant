# Industrial Drone & Hardware Technical Manual Assistant

**PDF-grounded extractive RAG with persistent ChromaDB.** The system embeds each question, retrieves relevant manual chunks, and returns a verbatim passage with its page and chunk citation.

The only knowledge source is `aerovantage_x9_drone_manual_50p.pdf` (50 pages). The confidential PDF stays local; place it in the root or `data/`.

## Architecture and workflow

```mermaid
flowchart TD
    P["Assigned PDF"] --> V["Compute fingerprint and check collection manifest"]
    V -->|Valid saved index| L["Reload persisted document embeddings"]
    V -->|No index| I["PyMuPDF: extract text and one-based page numbers"]
    V -->|Stale or incomplete| E["Explicit index error: rebuild required"]
    I --> C["RecursiveCharacterTextSplitter: 1000 characters, 200 overlap"]
    C --> H["MiniLM document embeddings"]
    H --> D[("chroma_db / aerovantage_x9_manual")]
    D --> L
    Q["User question"] --> B["Question embedding"]
    L --> R["ChromaDB cosine retrieval: top 5 chunks"]
    B --> R
    R --> S["Separate passages and bullets; remove document boilerplate"]
    S --> F["Check passage relevance, term coverage, and requested numbers"]
    F -->|Supported passage| A["Return verbatim PDF text with its page and chunk citation"]
    F -->|Insufficient evidence| N["Return answer: not found; sources: empty list"]
    A --> O["Print dictionaries and save results.json"]
    N --> O
```

Missing evidence is represented exactly as `{"answer": "[not found]", "sources": []}`.

## Setup and run

Requires Python 3.12+ and uv. The project is already initialized with `uv init`.

```bash
uv sync --locked
uv run python -m src.ingest
uv run python main.py
uv run python main.py
uv run pytest -v
```

The first run downloads the public MiniLM embedding weights. Subsequent runs use cached weights and persisted document embeddings. No `.env` setup is needed.

**Confidential PDF & CI Boundary:** The assigned 50-page manual (`aerovantage_x9_drone_manual_50p.pdf`) is intentionally excluded from Git via `.gitignore`. Without the local PDF, `ruff check .`, `ruff format --check .`, CLI help (`python -m src.ingest --help`), and the 4 PDF-independent input-validation tests pass; the remaining 21 end-to-end tests require placing `aerovantage_x9_drone_manual_50p.pdf` in the repository root or `data/`.

**Deployment Scope:** Local Python CLI/RAG pipeline dependent on a confidential local PDF and persistent ChromaDB storage; public web deployment is intentionally omitted.

The original PDF is needed to validate the index fingerprint. `.env`, `.venv/`, `chroma_db/`, caches, and the confidential PDF are excluded from Git. Existing local secrets are not read by the pipeline.

## Implementation details

- **PDF ingestion:** `src/ingest.py` locates the PDF in the root or `data/`. PyMuPDF extracts every page separately, with exact one-based page numbers. Empty pages and a page count other than 50 raise errors.
- **Text chunking:** `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` splits pages independently. Every chunk contains `source`, `page`, and `chunk_id`, for example `{"source": "aerovantage_x9_drone_manual_50p.pdf", "page": 12, "chunk_id": "p12_c1"}`.
- **Embeddings:** `HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")` computes normalized 384-dimensional vectors on CPU for document and question retrieval. Answer text comes directly from the retrieved PDF passage.
- **Persistent ChromaDB:** `chroma_db/` contains collection `aerovantage_x9_manual`, with 100 chunks covering all 50 pages. The manifest records the PDF SHA-256, embedding model, splitter schema, expected chunk count, and completion status. A valid populated index reloads without regenerating document embeddings. A stale or incomplete index fails explicitly; deliberately rebuild with `uv run python -m src.ingest --rebuild`.
- **Retrieval:** `src/rag.py` embeds the question and retrieves five chunks by cosine distance. It repairs wrapped lines, separates bullets and paragraphs, and excludes headings and compliance notes from answer candidates.
- **Extractive answer construction:** A candidate must cover at least half the question's non-stopword terms and have cosine distance at most 0.75. Requested numeric counts must occur in order. Candidates are ranked using passage term coverage and retrieval distance. The selected text is copied verbatim with normalized whitespace. Query relevance is measured on the candidate passage itself so adjacent voltage stages cannot supply each other's matching terms.
- **Grounding and references:** Supported answers contain only a retrieved PDF passage and its actual `Page N (pN_cI)` citation. Other retrieved chunks are not presented as supporting sources. Unsupported queries return exactly `[not found]` and no sources. Conservative lexical rules can miss unusual paraphrases; this method does not claim universal semantic entailment.
- **Assessment runner:** `main.py` invokes `answer` sequentially, prints each raw dictionary, writes `results.json` atomically after all five complete, and refreshes the actual-output table below. The expected values in `src/questions.py` are evaluation fixtures only; `src/rag.py` does not import them.

## Required function

```python
from src.rag import answer

result = answer(
    "What is the maximum sustained wind speed at which the X9 is certified to operate safely?"
)
```

The interface is `def answer(question: str) -> dict`, with exactly `answer` (string) and `sources` (list). Empty questions or questions exceeding 2,000 characters raise `ValueError`.

## Assessment questions

1. **Q1:** What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?
2. **Q2:** Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?
3. **Q3:** At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?
4. **Q4:** What is the maximum sustained wind speed at which the X9 is certified to operate safely?
5. **Q5:** Who is the current Chief Executive Officer of DJI Innovations?

## Actual RAG outputs: expected versus actual

The actual answers below are populated from execution of `answer`, not copied from expected fixtures. Expected values were checked independently against pages 12, 29, and 44. Underwater sonar and DJI executive information are absent from the full PDF.

<!-- GENERATED_RESULTS_START -->

| Question | Expected from PDF | Actual generated answer | Retrieved sources |
| --- | --- | --- | --- |
| Q1 | Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (ERR_IMU_MAG_07). | 3 Rapid Red Flashes followed by 2 Solid Amber Flashes: Indicates a Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (Error Code ERR_IMU_MAG_07). Do not arm motors; relocate the aircraft at least 15 meters away from steel structures and run 6-axis compass calibration. | Page 12 (p12_c1) |
| Q2 | [not found] | [not found] | None |
| Q3 | 3.45 Volts per cell (Stage 2 forced emergency RTH). | Stage 2 Forced Emergency Return-to-Home (RTH): Triggered automatically when any cell drops to a minimum threshold of 3.45 Volts per cell. | Page 29 (p29_c1) |
| Q4 | 38 knots (equivalent to 70 km/h or 19.5 m/s). | The AeroVantage X9 is certified for safe industrial flight operations in maximum sustained wind speeds of 38 knots (equivalent to 70 km/h or 19.5 m/s). Operations must be aborted immediately if wind gusts exceed this certified limit. | Page 44 (p44_c1) |
| Q5 | [not found] | [not found] | None |

<!-- GENERATED_RESULTS_END -->

All five actual dictionaries are saved in [results.json](results.json). Two separately executed assessment runs are saved in [pass 1](outputs/assessment-pass-1.json) and [pass 2](outputs/assessment-pass-2.json).

## Verification and execution evidence

Both verification passes completed with **25 tests passed and zero skipped**. The two actual assessment runs returned identical dictionaries, and persisted document embeddings were unchanged.

The test suite checks ingestion of all 50 pages, metadata and source-text equality, top-five retrieval, fresh-process database reuse with document embedding calls forbidden, all five actual answers, exact abstention, voltage-stage distinctions, unsupported LED counts, and operation with all network connections blocked. All assessment tests execute actual PDF retrieval and passage extraction.

- [Runtime test output](outputs/validation.txt)
- [Database persistence proof](outputs/persistence.txt)
- [Captured execution output](outputs/execution.txt)

## Execution output screenshot

![Extractive RAG Execution Output](outputs/execution.png)

To regenerate the screenshot from a fresh actual execution:

```bash
uv run playwright install chromium
uv run python scripts/capture_output.py
```
