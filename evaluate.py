"""Run the fixed English acceptance set on local weights; emit inspectable per-question traces."""

import argparse
import json
from pathlib import Path
import sqlite3
import statistics
import time
from tempfile import TemporaryDirectory
import platform
from importlib.metadata import version

from index_store import Encoder, ScopeIndex, rebuild
from workflow import Assistant, LocalWriter

BASE = Path(__file__).parent


def run(models, out):
    cases = json.loads((BASE / "evaluation/questions.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, sqlite3.connect(Path(tmp) / "eval.sqlite") as db:
        encoder = Encoder(models)
        n = rebuild(db, BASE / "corpus", encoder)
        api = Assistant(db, encoder, LocalWriter(models))
        rows = []
        for item in cases:
            scope = item["scope"]
            index = ScopeIndex(db, scope, encoder)
            docs = {d["key"]: d for d in index.docs}
            ids = set(item["sources"])
            assert ids <= docs.keys()
            started = time.perf_counter()
            state = api.ask(scope, item["question"])
            ms = (time.perf_counter() - started) * 1000
            result = state["result"]
            metrics = {}
            for mode in ["lexical", "semantic", "hybrid"]:
                top = [d["key"] for d in index.search(item["question"], mode)]
                hits = [i + 1 for i, key in enumerate(top) if key in ids]
                metrics[mode] = {
                    "top3": top,
                    "precision": len(hits) / 3 if ids else None,
                    "recall": len(hits) / len(ids) if ids else None,
                    "rr": 1 / min(hits) if hits else (0 if ids else None),
                }
            refs = result["citations"]
            correct_cites = sum(
                c["key"] in ids
                and c["key"] in docs
                and c["quote"] == docs[c["key"]]["text"]
                for c in refs
            )
            supported = sum(
                c["key"] in docs and c["quote"] == docs[c["key"]]["text"] for c in refs
            )
            exact = (
                result["status"] == item["status"] and {c["key"] for c in refs} == ids
            )
            rows.append(
                {
                    **item,
                    "result": result,
                    "trace": state["trace"],
                    "tokens": state["usage"],
                    "latency_ms": round(ms, 2),
                    "retrieval": metrics,
                    "exact_outcome": exact,
                    "correct_citations": correct_cites,
                    "verbatim_citations": supported,
                }
            )
    evaluable = [r for r in rows if r["sources"]]
    returned = sum(len(r["result"]["citations"]) for r in rows)
    answered = [r for r in rows if r["result"]["status"] == "answered"]
    faithful = sum(
        r["result"]["answer"] == " ".join(c["quote"] for c in r["result"]["citations"])
        and r["verbatim_citations"] == len(r["result"]["citations"])
        for r in answered
    )
    summary = {
        "fixture_questions": len(rows),
        "current_sections": n,
        "retrieval_questions": len(evaluable),
        "exact_outcomes": sum(r["exact_outcome"] for r in rows),
        "retrieval": {
            mode: {
                key: round(
                    statistics.mean(r["retrieval"][mode][key] for r in evaluable), 4
                )
                for key in ["precision", "recall", "rr"]
            }
            for mode in ["lexical", "semantic", "hybrid"]
        },
        "citation_accuracy": {
            "correct": sum(r["correct_citations"] for r in rows),
            "issued": returned,
        },
        "verbatim_faithfulness": {
            "supported_answers": faithful,
            "answered": len(answered),
        },
        "answer_relevance_proxy": {
            "correctly_scoped_answers": sum(r["exact_outcome"] for r in answered),
            "answered": len(answered),
        },
        "local_tokens": {
            k: sum(r["tokens"][k] for r in rows) for k in ["input", "output"]
        },
        "latency_ms": {
            "median": round(statistics.median(r["latency_ms"] for r in rows), 2),
            "p95_nearest_rank": sorted(r["latency_ms"] for r in rows)[
                int(0.95 * len(rows) + 0.99999) - 1
            ],
        },
        "disagreements": [r["id"] for r in rows if not r["exact_outcome"]],
        "runtime": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "packages": {
                p: version(p)
                for p in [
                    "mlx-lm",
                    "langgraph",
                    "langchain-core",
                    "faiss-cpu",
                    "onnxruntime",
                ]
            },
        },
    }
    for name, obj in [("traces", rows), ("summary", summary)]:
        (out / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path(".models"))
    p.add_argument("--out", type=Path, default=BASE / "evaluation/run")
    args = p.parse_args()
    run(args.models, args.out)
