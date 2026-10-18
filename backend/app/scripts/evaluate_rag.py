"""Run the synthetic in-memory or isolated-PostgreSQL retrieval benchmark."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from backend.app.services.rag_evaluation import (
    DEFAULT_DATASET_PATH,
    evaluate_retrieval,
    evaluate_retrieval_comparison,
    evaluate_retrieval_comparison_postgres,
    load_evaluation_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthetic RAG retrieval Recall@K")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--postgres",
        action="store_true",
        help="compare production retrieval against the isolated nexus_test database",
    )
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")

    dataset = load_evaluation_dataset(args.dataset)
    if args.postgres:
        database_url = os.environ.get("POSTGRES_INTEGRATION_DATABASE_URL")
        if database_url is None:
            parser.error(
                "--postgres requires POSTGRES_INTEGRATION_DATABASE_URL; "
                "there is no in-memory fallback"
            )
        report = {
            "retrieval_comparison": asyncio.run(
                evaluate_retrieval_comparison_postgres(
                    dataset,
                    database_url=database_url,
                    top_k=args.top_k,
                )
            )
        }
    else:
        report = evaluate_retrieval(dataset, top_k=args.top_k)
        report["retrieval_comparison"] = evaluate_retrieval_comparison(
            dataset,
            top_k=args.top_k,
        )
    report_json = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(report_json + "\n", encoding="utf-8")
        print(f"JSON report: {args.output}")
    else:
        print(report_json)

    comparison = report["retrieval_comparison"]
    print(f"Evaluation backend: {comparison.get('backend', 'in-memory approximation')}")
    print(f"Dataset: {comparison['dataset_version']} Recall@{comparison['top_k']}")
    print(
        f"Retrieval comparison: "
        f"semantic_only={comparison['semantic_only']['hits']}/"
        f"{comparison['answerable_queries']} "
        f"({comparison['semantic_only']['recall_at_k']}); "
        f"hybrid={comparison['hybrid']['hits']}/"
        f"{comparison['answerable_queries']} "
        f"({comparison['hybrid']['recall_at_k']})"
    )
    if not args.postgres:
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
