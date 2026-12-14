"""Run all five assessment questions through the live PDF-only RAG pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.questions import CASES
from src.rag import ConfigurationError, answer, provider_config

ROOT = Path(__file__).resolve().parent


def main() -> None:
    try:
        provider, model = provider_config()
        print(f"Provider: {provider}; model: {model}", flush=True)
        results: list[dict[str, object]] = []
        for case in CASES:
            result = answer(case["question"])
            print(f"\n{case['id']}: {case['question']}", flush=True)
            print(json.dumps(result, indent=2), flush=True)
            results.append({"id": case["id"], "question": case["question"], **result})
        temporary = ROOT / "results.json.tmp"
        temporary.write_text(json.dumps(results, indent=2) + "\n")
        temporary.replace(ROOT / "results.json")
        update_readme(results)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    except Exception as exc:
        # SDK errors may contain request credentials; print only the error type.
        print(
            f"Execution failed ({type(exc).__name__}). No complete results.json was written. Check the provider configuration, network, and local index.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None


def update_readme(results: list[dict[str, object]]) -> None:
    path = ROOT / "README.md"
    text = path.read_text()
    lines = [
        "| Question | Expected from PDF | Actual generated answer | Retrieved sources |",
        "| --- | --- | --- | --- |",
    ]
    for case, result in zip(CASES, results, strict=True):
        actual = str(result["answer"]).replace("|", "\\|").replace("\n", "<br>")
        sources = result["sources"]
        if not isinstance(sources, list):
            raise ValueError("Sources must be a list.")
        lines.append(
            f"| {case['id']} | {case['expected']} | {actual} | {', '.join(sources) or 'None'} |"
        )
    start = "<!-- GENERATED_RESULTS_START -->"
    end = "<!-- GENERATED_RESULTS_END -->"
    before, marker, tail = text.partition(start)
    _, closing, after = tail.partition(end)
    if not marker or not closing:
        raise RuntimeError("README generated results markers are missing.")
    path.write_text(before + start + "\n\n" + "\n".join(lines) + "\n\n" + end + after)


if __name__ == "__main__":
    main()
