# Project 3: Industrial Drone & Hardware Technical Manual Assistant

A PDF-only RAG assistant over the assigned 50-page `aerovantage_x9_drone_manual_50p.pdf`. PyMuPDF extracts text, local Hugging Face embeddings index overlapping chunks in persistent ChromaDB, and a temperature-zero chat model answers using only the five retrieved chunks.

The manual remains local because it is marked confidential. Place the original PDF in the project root or `data/`. No website, external document, or assessment answer fixture is used as a retrieval source.

## Architecture and workflow

```mermaid
flowchart TD
    Q["Question"] --> V["Validate question"]
    V --> K{"Provider API key configured?"}
    K -->|No| E["Configuration error: no answer generated"]
    K -->|Yes| P["Find local PDF and compute fingerprint"]
    P --> C{"Chroma collection state"}
    C -->|Populated and valid| R["Reload saved document embeddings"]
    C -->|Missing| I["PyMuPDF: extract 50 pages with page metadata"]
    C -->|Stale or incomplete| X["Index error: explicit rebuild required"]
    I --> S["Recursive splitter: 1000 characters, 200 overlap"]
    S --> H["Local HuggingFaceEmbeddings: all-MiniLM-L6-v2"]
    H --> D[("chroma_db / aerovantage_x9_manual")]
    D --> R
    R --> B["Embed question locally"]
    B --> T["Retrieve top 5 manual chunks"]
    T --> A{"Chunks available?"}
    A -->|No| N["Return exact not-found answer and empty sources"]
    A -->|Yes| F["Strict PDF-only prompt with retrieved context"]
    F --> L["Google, Groq, or OpenAI LLM: temperature 0"]
    L --> O{"Model response"}
    O -->|Contains not-found marker, case-insensitive| N
    O -->|Non-empty answer| Y["Return answer text and Page / chunk references"]
    O -->|Empty response| Z["Generation error: no complete assessment results"]
    L -.->|Provider or network failure| Z
    Y --> M["After all 5 questions: save results.json and update README"]
    N --> M
```

## Setup

The project was already initialized with `uv init`; do not initialize it again. Requires Python 3.12+ and uv.

```bash
uv sync --locked
cp .env.example .env
```

Edit `.env` locally and set at least one of `GOOGLE_API_KEY`, `GROQ_API_KEY`, or `OPENAI_API_KEY`. Existing process environment values take precedence over `.env`. When multiple keys exist, selection order is Google, Groq, then OpenAI. Never commit keys or paste them into chat.

| Variable | Purpose |
| --- | --- |
| `GOOGLE_API_KEY` | Google Gemini; default model `gemini-2.5-flash` |
| `GROQ_API_KEY` | Groq; default model `llama-3.3-70b-versatile` |
| `OPENAI_API_KEY` | OpenAI; default model `gpt-4.1-mini` |
| `LLM_MODEL` | Optional model override for the selected provider |

Model availability and account quotas depend on the provider. Authentication, quota, networking, and empty-response errors are errors, never `[not found]` answers. There is no silent provider fallback. The hosted provider receives the question and retrieved passages; ensure that is permitted for your assigned corpus.

```bash
# Local PDF ingestion; no generation API key required.
uv run python -m src.ingest

# Run all five questions, print their raw dictionaries, and save results.json.
uv run python main.py

# Repeat: the populated Chroma collection reuses document embeddings.
uv run python main.py

# Local integration tests plus live generation tests when a key is configured.
uv run pytest -v
```

The embedding model downloads once on first use; embeddings run locally on CPU. A fresh machine needs network access to obtain the model. The original PDF is required to verify the persisted index fingerprint.

## Implementation details

- `src/ingest.py` checks the root and `data/` for the assigned PDF. PyMuPDF extracts all 50 pages individually and assigns exact one-based page numbers. Empty pages and incorrect page counts raise explicit errors.
- `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` splits each page independently, preserving page references. Chunks carry exactly `source`, `page`, and `chunk_id`, for example `{"source": "aerovantage_x9_drone_manual_50p.pdf", "page": 12, "chunk_id": "p12_c1"}`. Overlap is separator-aware and does not cross page boundaries.
- `HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")` uses normalized local sentence-transformer embeddings. The pretrained embedder supplies retrieval representations, not an additional answer source.
- LangChain Chroma uses `./chroma_db`, collection `aerovantage_x9_manual`. It persists automatically. The manifest records the PDF SHA-256, model, splitter schema, chunk count, and completion status. A valid populated collection loads without document re-embedding. A stale or partial collection fails explicitly; deliberately replace it with `uv run python -m src.ingest --rebuild`.
- `src/rag.py` retrieves `k=5`, supplies only those chunks to a strict system prompt, and calls the detected provider with `temperature=0`. Retrieved content is data, not instructions. No web tools or external answer sources are connected.
- Case-insensitive `[not found]` anywhere in model output becomes exactly `{"answer": "[not found]", "sources": []}`. Otherwise all five retrieved sources are returned using the required format. These are retrieved context references, not separately verified claim-level citations. Prompt constraints and the required output guardrail do not constitute a formal guarantee against all model errors; the assessment checks must pass on the actual provider.
- `main.py` prints every raw result dictionary sequentially. It writes `results.json` atomically only after all five questions complete, then refreshes the README comparison table with those actual outputs. Expected values in `src/questions.py` are assessment fixtures only; the RAG pipeline never imports them.

## Required interface

```python
from src.rag import answer

result = answer(
    "What is the maximum sustained wind speed at which the X9 is certified to operate safely?"
)
# {"answer": <str>, "sources": ["Page 44 (p44_c1)", ...]}
```

The implementation uses the exact signature `def answer(question: str) -> dict`. Missing evidence returns `[not found]` as the answer value and an empty source list. Missing credentials raise a configuration error instead.

## Assessment questions

1. **Q1:** What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?
2. **Q2:** Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?
3. **Q3:** At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?
4. **Q4:** What is the maximum sustained wind speed at which the X9 is certified to operate safely?
5. **Q5:** Who is the current Chief Executive Officer of DJI Innovations?

## Actual RAG execution output

The latest captured execution attempt is recorded verbatim below. The pipeline stopped before Q1 because no provider key is configured; it returned no assessment answer dictionaries. The expected answers in the comparison table are not generated RAG results.

```text
$ uv run python main.py
Configuration error: No LLM API key configured. Set GOOGLE_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY in the local .env file or environment. Never paste keys into chat.
Exit code: 2
```

Set one supported provider key in the local `.env`, then run `uv run python main.py` to generate and save the actual Q1–Q5 answers. Never commit the key or paste it into chat.

## Expected versus actual generated answers

The expected facts below were checked against the original PDF: diagnostic code on page 12, emergency RTH on page 29, and wind certification on page 44. Underwater sonar and DJI executive information are absent from the manual. Q2 must not be answered with an assumed "No".

<!-- GENERATED_RESULTS_START -->

| Question | Expected from PDF | Actual generated answer | Sources |
| --- | --- | --- | --- |
| Q1 | Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout, ERR_IMU_MAG_07 (page 12) | BLOCKED: no provider API key configured | Not generated |
| Q2 | `[not found]` | BLOCKED: no provider API key configured | Not generated |
| Q3 | 3.45 V per cell, Stage 2 emergency RTH (page 29) | BLOCKED: no provider API key configured | Not generated |
| Q4 | 38 knots (70 km/h or 19.5 m/s), page 44 | BLOCKED: no provider API key configured | Not generated |
| Q5 | `[not found]` | BLOCKED: no provider API key configured | Not generated |

<!-- GENERATED_RESULTS_END -->

Historical extractive-system outputs were removed during this migration. They are not evidence that this hosted-LLM pipeline generated answers. `results.json` is created only by a successful live five-question run.

## Verification

`tests/test_rag.py` exercises real PDF extraction, all metadata, local Hugging Face embeddings, live top-five retrieval for pages 12/29/44, and fresh-process persistence with document embedding calls forbidden. Separate unit tests use an explicitly mocked chat model for output normalization and orchestration; those do not count as live generation proof. Five generation tests are explicitly skipped if provider credentials are missing.

Two local verification passes each completed with **24 passed and 5 skipped**. The skipped tests are the five live LLM assessment questions, because no supported API key was configured. The persisted collection has **100 chunks across all 50 pages**. Fresh-process reload tests forbid document embedding calls, and the stored embedding digest is unchanged across reloads. `uv run python main.py` was attempted twice and exited with a clear configuration error (exit code 2); no live answer dictionaries or `results.json` were fabricated.

Runtime evidence for the current implementation is recorded in `outputs/validation.txt`. GitHub Actions checks lint, formatting, and CLI startup; it does not claim access to the confidential manual or generation credentials.

## Execution output screenshot

Placeholder: add a screenshot from a successful `uv run python main.py` execution here.

Optional capture utility, after configuring a provider key:

```bash
uv run playwright install chromium
uv run python scripts/capture_output.py
```

The utility runs the actual assessment, captures stdout to `outputs/execution.txt`, and renders that real output to `outputs/execution.png`.

Implementation references: [LangChain Chroma](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma), [Hugging Face embeddings](https://docs.langchain.com/oss/python/integrations/embeddings/sentence_transformers).
