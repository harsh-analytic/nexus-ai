"""End-to-end RAG evaluation script against a live NEXUS API instance.

Measures real, unfabricated retrieval and grounded-generation metrics:
- Hybrid vs semantic Hit@1, Hit@3, Hit@5, MRR@5
- Answerable answered rate, false abstentions, citation presence, evidence-cited rate, keyword accuracy
- Unanswerable abstention accuracy and abstention-reason breakdown
- Client-measured /answers latency (p50/p95/max) and mean server-reported timings
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "evaluation" / "corpus"
QUESTIONS_PATH = REPO_ROOT / "evaluation" / "questions.json"
DEFAULT_OUTPUT = REPO_ROOT / "evaluation" / "results" / "latest.json"


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 1)


def _validate_dataset(questions: list[dict], corpus_texts: dict[str, str]) -> list[str]:
    errors: list[str] = []
    for item in questions:
        if item.get("unanswerable"):
            continue
        expected_file = item.get("expected_file")
        evidence = item.get("evidence", "")
        if expected_file not in corpus_texts:
            errors.append(f"{item['id']}: missing corpus file {expected_file}")
            continue
        if not evidence or _norm(evidence) not in _norm(corpus_texts[expected_file]):
            errors.append(f"{item['id']}: evidence substring not found in {expected_file}")
    return errors


def _first_relevant_rank(results: list[dict], expected_file: str, evidence: str) -> int | None:
    target = _norm(evidence)
    for rank, item in enumerate(results, start=1):
        if item.get("filename") == expected_file and target in _norm(item.get("chunk_text", "")):
            return rank
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end NEXUS RAG evaluation")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("NEXUS_EVAL_BASE_URL", "http://localhost:8001"),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--keep-docs", action="store_true")
    args = parser.parse_args()

    if not QUESTIONS_PATH.exists():
        print(f"ERROR: Missing {QUESTIONS_PATH}", file=sys.stderr)
        return 2

    dataset = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions: list[dict] = dataset["questions"]

    corpus_files = sorted(CORPUS_DIR.glob("*.txt"))
    corpus_texts = {path.name: path.read_text(encoding="utf-8") for path in corpus_files}

    validation_errors = _validate_dataset(questions, corpus_texts)
    if validation_errors:
        print("Dataset validation failed:", file=sys.stderr)
        for err in validation_errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    base_url = args.base_url.rstrip("/")
    uploaded_ids: list[str] = []
    total_chunks = 0

    with httpx.Client(base_url=base_url, timeout=180.0) as client:
        health_res = client.get("/health")
        if health_res.status_code != 200:
            print(f"ERROR: /health returned {health_res.status_code}: {health_res.text}", file=sys.stderr)
            return 1
        health = health_res.json()

        email = f"eval-{uuid4().hex[:10]}@example.com"
        password = "EvalStrongPassword123!"
        reg = client.post("/auth/register", json={"email": email, "password": password})
        reg.raise_for_status()
        login = client.post("/auth/login", data={"username": email, "password": password})
        login.raise_for_status()
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        try:
            print(f"Uploading {len(corpus_files)} corpus documents to {base_url} ...")
            for path in corpus_files:
                with path.open("rb") as fh:
                    up = client.post(
                        "/documents/",
                        headers=headers,
                        files={"file": (path.name, fh, "text/plain")},
                    )
                up.raise_for_status()
                payload = up.json()
                uploaded_ids.append(payload["id"])
                chunk_count = int(payload.get("chunk_count", 0))
                embedded_count = int(payload.get("embedded_chunk_count", 0))
                total_chunks += chunk_count
                if chunk_count == 0 or embedded_count != chunk_count:
                    raise RuntimeError(
                        f"Embedding incomplete for {path.name}: {embedded_count}/{chunk_count}"
                    )
                print(f"  - {path.name}: {embedded_count}/{chunk_count} chunks embedded")

            rows: list[dict] = []
            latencies_ms: list[float] = []
            server_retrieval_ms: list[float] = []
            server_generation_ms: list[float] = []

            for q in questions:
                qid = q["id"]
                text_query = q["question"]
                unanswerable = bool(q.get("unanswerable", False))

                hyb = client.post(
                    "/search/hybrid",
                    headers=headers,
                    json={"query": text_query, "top_k": args.top_k},
                )
                hyb.raise_for_status()
                hyb_results = hyb.json()["results"]

                sem = client.post(
                    "/search/semantic",
                    headers=headers,
                    json={"query": text_query, "top_k": args.top_k},
                )
                sem.raise_for_status()
                sem_results = sem.json()["results"]

                best_sem_dist = (
                    min(float(r["cosine_distance"]) for r in sem_results)
                    if sem_results
                    else None
                )
                hyb_has_lexical = any(r.get("keyword_rank") is not None for r in hyb_results)

                if unanswerable:
                    hyb_rank = None
                    sem_rank = None
                else:
                    hyb_rank = _first_relevant_rank(hyb_results, q["expected_file"], q["evidence"])
                    sem_rank = _first_relevant_rank(sem_results, q["expected_file"], q["evidence"])

                row: dict = {
                    "id": qid,
                    "question": text_query,
                    "unanswerable": unanswerable,
                    "hybrid_rank": hyb_rank,
                    "semantic_rank": sem_rank,
                    "best_semantic_distance": round(best_sem_dist, 4) if best_sem_dist is not None else None,
                    "hybrid_has_lexical": hyb_has_lexical,
                }

                if not args.skip_generation:
                    t0 = time.perf_counter()
                    ans_res = client.post(
                        "/answers",
                        headers=headers,
                        json={"query": text_query, "top_k": args.top_k},
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    ans_res.raise_for_status()
                    ans = ans_res.json()

                    latencies_ms.append(elapsed_ms)
                    timings = ans.get("timings") or {}
                    if timings.get("retrieval_ms") is not None:
                        server_retrieval_ms.append(float(timings["retrieval_ms"]))
                    if timings.get("generation_ms") is not None:
                        server_generation_ms.append(float(timings["generation_ms"]))

                    citations = ans.get("citations") or []
                    sources_by_id = {s["chunk_id"]: s for s in (ans.get("sources") or [])}
                    answer_text = ans.get("answer", "")
                    abstained = bool(ans.get("abstained"))

                    row.update(
                        {
                            "abstained": abstained,
                            "abstention_reason": ans.get("abstention_reason"),
                            "citation_count": len(citations),
                            "latency_ms": round(elapsed_ms, 1),
                            "retrieval_ms": timings.get("retrieval_ms"),
                            "generation_ms": timings.get("generation_ms"),
                            "answer_preview": answer_text[:160],
                        }
                    )

                    if not unanswerable:
                        evidence_norm = _norm(q["evidence"])
                        evidence_cited = any(
                            c.get("filename") == q["expected_file"]
                            and evidence_norm
                            in _norm(
                                sources_by_id.get(c["chunk_id"], {}).get("chunk_text", c.get("excerpt", ""))
                            )
                            for c in citations
                        )
                        keywords = q.get("answer_keywords") or []
                        answer_lower = answer_text.lower()
                        keyword_hit = (
                            all(kw.lower() in answer_lower for kw in keywords)
                            if (not abstained and keywords)
                            else False
                        )
                        row["evidence_cited"] = evidence_cited
                        row["keyword_hit"] = keyword_hit

                rows.append(row)
                status_tag = "ABS" if row.get("abstained") else ("ANS" if not args.skip_generation else "RET")
                print(
                    f"  [{qid}] {status_tag} hyb_rank={hyb_rank} sem_rank={sem_rank} "
                    f"dist={row['best_semantic_distance']} reason={row.get('abstention_reason')}"
                )
        finally:
            if not args.keep_docs:
                for doc_id in uploaded_ids:
                    client.delete(f"/documents/{doc_id}", headers=headers)

    answerable_rows = [r for r in rows if not r["unanswerable"]]
    unanswerable_rows = [r for r in rows if r["unanswerable"]]
    n_ans = len(answerable_rows)
    n_unans = len(unanswerable_rows)

    def retrieval_metrics(key: str) -> dict:
        ranks = [r[key] for r in answerable_rows]
        hit1 = sum(1 for rk in ranks if rk is not None and rk <= 1) / n_ans
        hit3 = sum(1 for rk in ranks if rk is not None and rk <= 3) / n_ans
        hit5 = sum(1 for rk in ranks if rk is not None and rk <= 5) / n_ans
        mrr = sum((1.0 / rk) for rk in ranks if rk is not None and rk <= 5) / n_ans
        return {
            "hit_at_1": round(hit1, 4),
            "hit_at_3": round(hit3, 4),
            "hit_at_5": round(hit5, 4),
            "mrr_at_5": round(mrr, 4),
        }

    hyb_metrics = retrieval_metrics("hybrid_rank")
    sem_metrics = retrieval_metrics("semantic_rank")

    gen_summary: dict | None = None
    if not args.skip_generation:
        answered = [r for r in answerable_rows if not r.get("abstained")]
        false_abstentions = [r for r in answerable_rows if r.get("abstained")]
        citation_present = sum(1 for r in answered if r.get("citation_count", 0) > 0)
        evidence_cited = sum(1 for r in answered if r.get("evidence_cited"))
        keyword_hits = sum(1 for r in answered if r.get("keyword_hit"))
        abstained_unans = [r for r in unanswerable_rows if r.get("abstained")]
        unans_reasons = dict(Counter(r.get("abstention_reason") or "none" for r in abstained_unans))
        ans_reasons = dict(Counter(r.get("abstention_reason") or "none" for r in false_abstentions))

        gen_summary = {
            "answerable_answered": len(answered),
            "answerable_total": n_ans,
            "answered_rate": round(len(answered) / n_ans, 4),
            "false_abstentions": len(false_abstentions),
            "false_abstention_reasons": ans_reasons,
            "citation_presence_among_answered": round(citation_present / len(answered), 4) if answered else None,
            "evidence_cited_rate": round(evidence_cited / n_ans, 4),
            "keyword_accuracy": round(keyword_hits / n_ans, 4),
            "unanswerable_abstained": len(abstained_unans),
            "unanswerable_total": n_unans,
            "abstention_accuracy": round(len(abstained_unans) / n_unans, 4) if n_unans else None,
            "abstention_reasons": unans_reasons,
            "latency_ms": {
                "p50": _percentile(latencies_ms, 0.50),
                "p95": _percentile(latencies_ms, 0.95),
                "max": round(max(latencies_ms), 1) if latencies_ms else None,
                "mean_server_retrieval_ms": round(sum(server_retrieval_ms) / len(server_retrieval_ms), 1)
                if server_retrieval_ms
                else None,
                "mean_server_generation_ms": round(sum(server_generation_ms) / len(server_generation_ms), 1)
                if server_generation_ms
                else None,
            },
        }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset["version"],
        "base_url": base_url,
        "top_k": args.top_k,
        "corpus_documents": len(corpus_files),
        "corpus_chunks": total_chunks,
        "answerable_questions": n_ans,
        "unanswerable_questions": n_unans,
        "models": health.get("models", {}),
        "rag_max_semantic_distance_note": os.environ.get("RAG_MAX_SEMANTIC_DISTANCE", "server default (0.45)"),
        "retrieval": {
            "hybrid": hyb_metrics,
            "semantic": sem_metrics,
        },
        "generation": gen_summary,
        "results": rows,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n## NEXUS RAG Evaluation Summary\n")
    print(f"- Dataset: `{dataset['version']}` ({len(corpus_files)} docs, {total_chunks} chunks, {n_ans} answerable, {n_unans} unanswerable)")
    print(f"- Models: embedding=`{report['models'].get('embedding')}`, generation=`{report['models'].get('generation')}`")
    print(f"- Top K: `{args.top_k}` · Output: `{args.output}`\n")
    print("| Metric | Hybrid (RRF) | Semantic Only |")
    print("| --- | ---: | ---: |")
    print(f"| Hit@1 | {hyb_metrics['hit_at_1']*100:.1f}% | {sem_metrics['hit_at_1']*100:.1f}% |")
    print(f"| Hit@3 | {hyb_metrics['hit_at_3']*100:.1f}% | {sem_metrics['hit_at_3']*100:.1f}% |")
    print(f"| Hit@5 | {hyb_metrics['hit_at_5']*100:.1f}% | {sem_metrics['hit_at_5']*100:.1f}% |")
    print(f"| MRR@5 | {hyb_metrics['mrr_at_5']:.3f} | {sem_metrics['mrr_at_5']:.3f} |")

    if gen_summary:
        print("\n| Generation / Safety Metric | Result |")
        print("| --- | ---: |")
        print(f"| Answered rate (answerable) | {gen_summary['answerable_answered']}/{n_ans} ({gen_summary['answered_rate']*100:.1f}%) |")
        print(f"| False abstentions | {gen_summary['false_abstentions']} ({gen_summary['false_abstention_reasons']}) |")
        cit_pct = (
            f"{gen_summary['citation_presence_among_answered']*100:.1f}%"
            if gen_summary["citation_presence_among_answered"] is not None
            else "n/a"
        )
        print(f"| Citation presence (among answered) | {cit_pct} |")
        print(f"| Evidence chunk cited | {gen_summary['evidence_cited_rate']*100:.1f}% |")
        print(f"| Keyword accuracy | {gen_summary['keyword_accuracy']*100:.1f}% |")
        print(f"| Abstention accuracy (unanswerable) | {gen_summary['unanswerable_abstained']}/{n_unans} ({(gen_summary['abstention_accuracy'] or 0)*100:.1f}%) |")
        print(f"| Abstention reasons (unanswerable) | `{gen_summary['abstention_reasons']}` |")
        lat = gen_summary["latency_ms"]
        print(f"| Client `/answers` latency p50 / p95 / max | {lat['p50']} / {lat['p95']} / {lat['max']} ms |")
        print(f"| Mean server retrieval / generation | {lat['mean_server_retrieval_ms']} / {lat['mean_server_generation_ms']} ms |")

    print("\n| ID | Type | Hyb Rank | Sem Rank | Best Dist | Lex? | Abstained | Reason | Cited | KW | Latency ms |")
    print("| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | --- | ---: |")
    for r in rows:
        kind = "unans" if r["unanswerable"] else "ans"
        print(
            f"| {r['id']} | {kind} | {r['hybrid_rank'] or '—'} | {r['semantic_rank'] or '—'} | "
            f"{r['best_semantic_distance'] if r['best_semantic_distance'] is not None else '—'} | "
            f"{'yes' if r['hybrid_has_lexical'] else 'no'} | "
            f"{'—' if 'abstained' not in r else r['abstained']} | "
            f"{r.get('abstention_reason') or '—'} | "
            f"{r.get('citation_count', '—')} | "
            f"{'—' if 'keyword_hit' not in r else ('yes' if r['keyword_hit'] else 'no')} | "
            f"{r.get('latency_ms', '—')} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
