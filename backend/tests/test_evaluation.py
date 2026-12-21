import asyncio
import json
from pathlib import Path

from eval.run_eval import evaluate

ROOT = Path(__file__).resolve().parents[2]


def test_evaluation_set_contains_30_questions_and_five_abstentions() -> None:
    questions = [
        json.loads(line)
        for line in (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert len(questions) == 30
    assert sum(question["unanswerable"] for question in questions) == 5


def test_hybrid_benchmark_improves_mrr_without_false_accepts() -> None:
    result = asyncio.run(evaluate())
    baseline = result["results"]["vector_only"]
    improved = result["results"]["hybrid_reranked"]

    assert improved["mrr_at_5"] > baseline["mrr_at_5"]
    assert improved["unanswerable_false_accept_rate"] == 0
    assert set(improved) >= {
        "hit_rate_at_5",
        "mrr_at_5",
        "faithfulness_support_proxy",
        "latency_ms_median",
        "latency_ms_p95",
    }
