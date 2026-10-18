"""Run the synthetic RAG retrieval benchmark without database writes or Ollama."""

import argparse
import json
from pathlib import Path

from backend.app.services.rag_evaluation import (
    DEFAULT_DATASET_PATH,
    evaluate_retrieval,
    load_evaluation_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthetic RAG retrieval Recall@K")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")

    report = evaluate_retrieval(load_evaluation_dataset(args.dataset), top_k=args.top_k)
    report_json = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(report_json + "\n", encoding="utf-8")
        print(f"JSON report: {args.output}")
    else:
        print(report_json)

    retrieval = report["retrieval"]
    print(
        "Summary: "
        f"queries={report['evaluated_queries']} "
        f"Recall@{report['top_k']}={retrieval['hits']}/"
        f"{retrieval['denominator_answerable_queries']} "
        f"({retrieval['recall_at_k']})"
    )
    print(
        "Safety checks: "
        f"citation_integrity={report['safety_checks']['citation_integrity_passed']} "
        f"fabricated_citations_rejected="
        f"{report['safety_checks']['fabricated_citations_rejected']} "
        f"insufficient_abstentions="
        f"{report['safety_checks']['insufficient_evidence_abstentions']}/"
        f"{report['safety_checks']['insufficient_evidence_queries']}"
    )


if __name__ == "__main__":
    main()
