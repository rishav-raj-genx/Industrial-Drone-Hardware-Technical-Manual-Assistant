"""Check both the first build and a new Python process using the same ChromaDB."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import fill
from unittest.mock import patch

import assistant
from assessment import QUESTIONS

EXPECTED = [
    {
        "answer": "Primary IMU Magnetometer Calibration Fault and Compass Interference "
                  "Lockout (Error Code ERR_IMU_MAG_07).",
        "sources": [12],
    },
    {"answer": "[not found]", "sources": []},
    {"answer": "3.45 Volts per cell.", "sources": [29]},
    {"answer": "38 knots (equivalent to 70 km/h or 19.5 m/s).", "sources": [44]},
    {"answer": "[not found]", "sources": []},
]

# Only these three public assessment facts are used for an isolated DB smoke test.
# They are never read by the assistant, or by the full 50-page assessment test.
EXAMPLES = [
    (12, "Flight controller diagnostic LED",
     "3 Rapid Red Flashes followed by 2 Solid Amber Flashes: Indicates a Primary IMU "
     "Magnetometer Calibration Fault and Compass Interference Lockout (Error Code ERR_IMU_MAG_07)."),
    (29, "Voltage", "Stage 2 Forced Emergency Return-to-Home (RTH): Triggered automatically "
     "when any cell drops to a minimum threshold of 3.45 Volts per cell."),
    (44, "Wind speed", "The AeroVantage X9 is certified for safe industrial flight operations "
     "in maximum sustained wind speeds of 38 knots (equivalent to 70 km/h or 19.5 m/s)."),
]


def check_process(directory, mode, scope):
    """Exercise the public API in an isolated Python process."""
    assistant.DB = Path(directory)
    if scope == "examples":
        patch.object(assistant, "read_manual", return_value=EXAMPLES).start()
    if mode == "reload":
        patch.object(assistant, "build_index", side_effect=AssertionError("Index rebuilt")).start()

    collection, _ = assistant.index()
    pages = {m["page"] for m in collection.get(include=["metadatas"])["metadatas"]}
    expected_pages = {row[0] for row in EXAMPLES} if scope == "examples" else set(range(1, 51))
    if pages != expected_pages:
        raise AssertionError(f"Unexpected indexed pages: {pages}")

    print("Fresh database" if mode == "build" else "Reopened database (rebuilding disabled)")
    for i, question in enumerate(QUESTIONS, 1):
        result = assistant.answer(question)
        if result != EXPECTED[i - 1]:
            raise AssertionError(f"Q{i}: {result!r} != {EXPECTED[i - 1]!r}")
        for page in result["sources"]:
            docs = collection.get(where={"page": page}, include=["documents"])["documents"]
            if not any(result["answer"] in doc for doc in docs):
                raise AssertionError(f"Q{i}: missing evidence on page {page}")
        page = f"p. {result['sources'][0]}" if result["sources"] else ""
        label = f"  Q{i}  PASS  {page:<7} "
        print(fill(result["answer"], 100, initial_indent=label, subsequent_indent=" " * len(label)))
    print()


class AssessmentTest(unittest.TestCase):
    def check_both_runs(self, scope):
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("build", "reload"):
                subprocess.run(
                    [sys.executable, __file__, "--check", directory, mode, scope],
                    check=True,
                )

    def test_full_manual(self):
        self.check_both_runs("manual")

    def test_public_examples(self):
        self.check_both_runs("examples")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        check_process(*sys.argv[2:])
    else:
        unittest.main()
