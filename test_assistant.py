"""Check both the first build and a new Python process using the same ChromaDB."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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

RUN = """
import json, sys
from pathlib import Path
from unittest.mock import patch

import assistant
from assessment import QUESTIONS

assistant.DB = Path(sys.argv[1])
if sys.argv[2] == "reload":
    patch.object(assistant, "build_index", side_effect=AssertionError("Index rebuilt")).start()

results = [assistant.answer(q) for q in QUESTIONS]
collection, _ = assistant.index()
assert {m["page"] for m in collection.get(include=["metadatas"])["metadatas"]} == set(range(1, 51))
for result in results:
    for page in result["sources"]:
        documents = collection.get(where={"page": page}, include=["documents"])["documents"]
        assert any(result["answer"] in text for text in documents)

print(json.dumps(results))
"""


class AssessmentTest(unittest.TestCase):
    def test_fresh_and_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("build", "reload"):
                output = subprocess.check_output(
                    [sys.executable, "-c", RUN, directory, mode],
                    cwd=Path(__file__).resolve().parent,
                    text=True,
                )
                results = json.loads(output)
                self.assertEqual(len(results), len(QUESTIONS))
                for i, (result, expected) in enumerate(zip(results, EXPECTED), 1):
                    with self.subTest(run=mode, question=i):
                        self.assertEqual(result, expected)
                        print(f"{mode:6} Q{i}  PASS  {result}")


if __name__ == "__main__":
    unittest.main()
