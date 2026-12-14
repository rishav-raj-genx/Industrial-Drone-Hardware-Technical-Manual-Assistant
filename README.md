# Industrial Drone & Hardware Technical Manual Assistant

This local Python assistant answers questions using only the 50-page AeroVantage X9 manual. It retrieves evidence from ChromaDB and extracts the answer from that evidence. It requires no API keys, hosted model, or network access after installation.

## Run

Use Python 3.12. Place the assigned `aerovantage_x9_drone_manual_50p.pdf` beside `assistant.py`. The manual is marked confidential, so the PDF and the local database are excluded from Git.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python assessment.py
python -m unittest -v test_assistant
```

The first assessment run builds `.chroma/`. Later runs reuse it. For a single question, import the required function.

```python
from assistant import answer

print(answer("What is the maximum sustained wind speed at which the X9 is certified to operate safely?"))
```

## RAG workflow

1. **Ingest the PDF.** Verify the assigned file’s SHA-256 digest. Read its 50 pages with pypdf and retain one-based page numbers.
2. **Chunk by meaning.** Remove running headers, footers and repeated notes. Keep a bullet label with its definition. Group consecutive statements in pairs with one statement of overlap, without crossing page boundaries.
3. **Generate embeddings.** Normalize number words and compute L2-normalized TF-IDF vectors from the manual’s section headings and chunk text. The vocabulary and weights come entirely from this PDF.
4. **Persist and retrieve.** ChromaDB stores vectors, chunk text, headings and page numbers on disk. The collection stores the vocabulary and IDF weights. On reload, only the query needs a new embedding. Retrieve up to eight chunks by cosine similarity.
5. **Generate an extractive answer.** Score individual sentences by matching terms, check query coverage and numeric order, then return a verbatim definition, measurement or sentence. The confidence check counts unknown terms against coverage. This conservative lexical method can miss paraphrases that use different vocabulary.

The return value is a dictionary with `answer` and `sources`. When evidence is insufficient the function returns `{"answer": "[not found]", "sources": []}`. The assessment runner prints only `[not found]` for the answer in that case.

## Assessment questions

1. What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?
2. Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?
3. At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?
4. What is the maximum sustained wind speed at which the X9 is certified to operate safely?
5. Who is the current Chief Executive Officer of DJI Innovations?

## Expected and generated answers

| Question | Expected from the manual | Generated answer | PDF page |
| --- | --- | --- | --- |
| Q1 | Magnetometer calibration fault with compass interference lockout, ERR_IMU_MAG_07 | Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (Error Code `ERR_IMU_MAG_07`). | 12 |
| Q2 | [not found] | [not found] | — |
| Q3 | 3.45 V per cell | 3.45 Volts per cell. | 29 |
| Q4 | 38 knots (70 km/h or 19.5 m/s) | 38 knots (equivalent to 70 km/h or 19.5 m/s). | 44 |
| Q5 | [not found] | [not found] | — |

The RTH question refers to Stage 2 on page 29. The Stage 1 warning and Stage 3 auto-land have different thresholds. The manual gives no answer for underwater sonar mapping or DJI leadership.

## Verification

The test runs the five questions in two separate Python processes using a temporary database. It checks all 50 page numbers, exact answers and source lists, and verifies that every positive answer occurs on its cited page. The second process raises an error if it attempts to rebuild the index.

The table records two matching runs of an independent check of the retrieval and extraction logic over text from all 50 pages. The Python/ChromaDB integration test still needs to run with the original PDF.
