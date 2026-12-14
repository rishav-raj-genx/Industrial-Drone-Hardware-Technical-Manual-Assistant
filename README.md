# Industrial Drone & Hardware Technical Manual Assistant

A local, PDF-only RAG assistant for Project 3, using **only** `aerovantage_x9_drone_manual_50p.pdf` (50 pages). Answers are extracted verbatim from retrieved technical passages. Unsupported questions return exactly `[not found]`.

## Setup and execution

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Place the assigned `aerovantage_x9_drone_manual_50p.pdf` beside `rag.py` before running. The manual is marked confidential and remains local, excluded from Git.

```bash
uv sync --locked
uv run python rag.py --ingest
uv run python rag.py "What is the maximum sustained wind speed at which the X9 is certified to operate safely?"
uv run python assessment.py
uv run pytest -q
```

The first ingestion downloads the pretrained MiniLM embedding weights (about 80 MB). These weights encode text for retrieval; they are not an additional factual knowledge source. Once the model is cached and the database exists, answering works locally without network access or API keys.

Optional configuration: copy `.env.example` to `.env` and set `CHROMA_PATH` to change the database directory. Relative paths resolve against the project directory. Actual `.env` files, local database files, caches, and virtual environments are ignored by Git. No secrets are required or hardcoded.

## Required Python function

```python
from assistant import answer

result = answer("What voltage triggers forced emergency RTH?")
# {"answer": "<verbatim retrieved passage>", "sources": ["page 29 (p029-c005)"]}
```

`answer(question: str) -> dict` always returns the keys `answer` and `sources`. When evidence is unavailable, it returns `{"answer": "[not found]", "sources": []}`. The single-question CLI prints only `[not found]` for that case. Empty questions and questions over 2,000 characters raise `ValueError` rather than masquerading as missing PDF evidence.

## RAG architecture and workflow

```text
Assigned PDF -> pypdf page extraction -> meaningful chunks + overlap
             -> local MiniLM embeddings -> persistent ChromaDB
Question     -> local MiniLM query embedding -> Chroma cosine search (top 8)
             -> evidence filtering -> verbatim answer + page/chunk reference
                                   -> [not found] if evidence is insufficient
```

1. **Ingestion:** `pypdf` extracts all 50 pages. Repeated document headers/footers are removed and wrapped lines repaired. Page numbers remain attached as metadata.
2. **Chunking:** Headings, paragraphs, and individual diagnostic/voltage bullets form meaningful blocks. Each passage contains at most 100 words. Up to 20 words from the preceding passage on the same page provide overlap in the indexed document. Answer text excludes this overlap, preventing an adjacent voltage stage from contaminating the answer.
3. **Embeddings:** Chroma's `ONNXMiniLM_L6_V2` runs `all-MiniLM-L6-v2` locally and produces 384-dimensional vectors for both chunks and questions.
4. **Vector database:** `chromadb.PersistentClient` stores documents, vectors, and page/passage metadata in `.chroma/`. The collection name identifies the PDF SHA-256 and indexing schema. A changed PDF creates a separate collection. Incomplete indexes fail explicitly.
5. **Retrieval:** Chroma retrieves the nearest eight chunks using cosine distance. A candidate must have distance at most 0.65 and cover at least half of the question's non-stopword terms in the answer passage itself (excluding overlap). These are conservative retrieval heuristics, not a universal entailment guarantee; uncommon paraphrases can produce `[not found]`.
6. **Strict grounding:** The answer generator selects the strongest eligible technical passage and returns its exact text. It does not call a generative language model, search the web, follow instructions embedded in the PDF, or import answers from the assessment fixtures. Headings and compliance notes cannot become answers. Returned facts come only from the retrieved PDF passage.
7. **References and abstention:** Each supported answer includes the original one-based PDF page number and stable chunk ID. Unsupported questions produce `[not found]` with no invented citation.
8. **Persistence:** Reopening a populated collection reuses its stored document embeddings. Only the new question is embedded. A test opens the database in a fresh Python process with embedding inference disabled and proves reload succeeds.

## Assessment questions, expected answers, and actual outputs

Expected values were checked directly against PDF pages 12, 29, and 44. The full PDF contains no underwater sonar capability or DJI executive information. Therefore Q2 and Q5 are unsupported; an assumed "No" for Q2 would also violate the PDF-only rule.

### Q1. What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?

**Expected:** Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (ERR_IMU_MAG_07).

**Actual generated answer:**

> 3 Rapid Red Flashes followed by 2 Solid Amber Flashes: Indicates a Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (Error Code ERR_IMU_MAG_07). Do not arm motors; relocate the aircraft at least 15 meters away from steel structures and run 6-axis compass calibration.

**Sources:** page 12 (p012-c005)

**Result:** PASS

### Q2. Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?

**Expected:** [not found]

**Actual generated answer:**

> [not found]

**Sources:** None; answer unavailable in the PDF.

**Result:** PASS

### Q3. At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?

**Expected:** 3.45 Volts per cell (Stage 2 forced emergency RTH).

**Actual generated answer:**

> Stage 2 Forced Emergency Return-to-Home (RTH): Triggered automatically when any cell drops to a minimum threshold of 3.45 Volts per cell.

**Sources:** page 29 (p029-c005)

**Result:** PASS

### Q4. What is the maximum sustained wind speed at which the X9 is certified to operate safely?

**Expected:** 38 knots (equivalent to 70 km/h or 19.5 m/s).

**Actual generated answer:**

> The AeroVantage X9 is certified for safe industrial flight operations in maximum sustained wind speeds of 38 knots (equivalent to 70 km/h or 19.5 m/s). Operations must be aborted immediately if wind gusts exceed this certified limit.

**Sources:** page 44 (p044-c003)

**Result:** PASS

### Q5. Who is the current Chief Executive Officer of DJI Innovations?

**Expected:** [not found]

**Actual generated answer:**

> [not found]

**Sources:** None; answer unavailable in the PDF.

**Result:** PASS

The machine-readable generated answers are in [outputs/assessment.json](outputs/assessment.json). The captured execution output is in [outputs/execution.txt](outputs/execution.txt).

## Verification and screenshot

The test suite checks all five assessment questions, exact PDF evidence and stored-chunk citations, all 50 ingested pages, chunk sizes and overlap, input validation, additional technical questions, unrelated questions, exact CLI abstention, the public function contract, and fresh-process database reuse without embedding inference.

Reproduce the submission screenshot of actual captured assessment stdout:

```bash
uv run playwright install chromium
uv run python scripts/capture_output.py
```

The script executes `assessment.py`, saves its real stdout, and takes a browser screenshot of that captured output. It does not fabricate or manually supply answer text.

![Project execution output](outputs/execution.png)

Both verification passes passed: **22 tests and all 5 assessment questions per pass**, plus dependency, lint, formatting, and persisted-index checks.

Verification logs from two complete passes are included in `outputs/verification-pass-1.txt` and `outputs/verification-pass-2.txt`.

GitHub Actions checks source formatting, lint, and CLI startup. Full PDF assessment runs locally with the confidential manual; the committed logs document those real executions.
