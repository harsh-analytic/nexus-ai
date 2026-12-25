"""One-command end-to-end smoke test for a running NEXUS API."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from uuid import uuid4

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOC = REPO_ROOT / "evaluation" / "corpus" / "incident-response-runbook.txt"


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test a live NEXUS API")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("NEXUS_EVAL_BASE_URL", "http://localhost:8001"),
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    passed = 0
    failed = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))

    doc_id: str | None = None
    owner_headers: dict[str, str] = {}

    with httpx.Client(base_url=base_url, timeout=180.0) as client:
        # 1. Health
        res = client.get("/health")
        check("GET /health returns 200", res.status_code == 200, f"status={res.status_code}")

        # 2. Register & login user 1
        email = f"smoke-{uuid4().hex[:8]}@example.com"
        password = "SmokePassword123!"
        reg = client.post("/auth/register", json={"email": email, "password": password})
        check("POST /auth/register (owner)", reg.status_code == 201, f"status={reg.status_code}")

        login = client.post("/auth/login", data={"username": email, "password": password})
        ok_login = login.status_code == 200 and "access_token" in login.json()
        check("POST /auth/login (owner)", ok_login, f"status={login.status_code}")
        if not ok_login:
            print(f"\nSummary: {passed} passed, {failed} failed")
            return 1
        owner_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # 3. /auth/me
        me = client.get("/auth/me", headers=owner_headers)
        check("GET /auth/me", me.status_code == 200 and me.json().get("email") == email)

        # 4. Upload document
        with SAMPLE_DOC.open("rb") as fh:
            up = client.post(
                "/documents/",
                headers=owner_headers,
                files={"file": (SAMPLE_DOC.name, fh, "text/plain")},
            )
        ok_up = up.status_code == 201
        if ok_up:
            body = up.json()
            doc_id = body["id"]
            check(
                "POST /documents/ upload & embed",
                body.get("chunk_count", 0) > 0 and body.get("embedded_chunk_count") == body.get("chunk_count"),
                f"{body.get('embedded_chunk_count')}/{body.get('chunk_count')} chunks embedded",
            )
        else:
            check("POST /documents/ upload & embed", False, f"status={up.status_code} {up.text}")

        # 5. List documents
        listing = client.get("/documents/", headers=owner_headers)
        check(
            "GET /documents/ includes uploaded doc",
            listing.status_code == 200 and any(d["id"] == doc_id for d in listing.json()),
        )

        # 6. Hybrid search
        search = client.post(
            "/search/hybrid",
            headers=owner_headers,
            json={"query": "who should be paged for a Sev1 incident", "top_k": 3},
        )
        s_results = search.json().get("results", []) if search.status_code == 200 else []
        check(
            "POST /search/hybrid returns uploaded doc",
            search.status_code == 200 and any(r["document_id"] == doc_id for r in s_results),
            f"results={len(s_results)}",
        )

        # 7. Grounded in-scope RAG answer
        in_scope = client.post(
            "/answers",
            headers=owner_headers,
            json={"query": "Who must be paged immediately for a Sev1 incident?", "top_k": 5},
        )
        if in_scope.status_code == 200:
            ans = in_scope.json()
            source_ids = {s["chunk_id"] for s in ans.get("sources", [])}
            citations = ans.get("citations", [])
            valid_citations = len(citations) >= 1 and all(c["chunk_id"] in source_ids for c in citations)
            check(
                "POST /answers (in-scope) cited & grounded",
                ans.get("abstained") is False and valid_citations,
                f"abstained={ans.get('abstained')} citations={len(citations)} reason={ans.get('abstention_reason')}",
            )
        else:
            check("POST /answers (in-scope) cited & grounded", False, f"status={in_scope.status_code}")

        # 8. Out-of-scope abstention
        oos = client.post(
            "/answers",
            headers=owner_headers,
            json={"query": "Who won the 2018 FIFA World Cup?", "top_k": 5},
        )
        if oos.status_code == 200:
            ans = oos.json()
            check(
                "POST /answers (out-of-scope) abstains",
                ans.get("abstained") is True,
                f"abstained={ans.get('abstained')} reason={ans.get('abstention_reason')}",
            )
        else:
            check("POST /answers (out-of-scope) abstains", False, f"status={oos.status_code}")

        # 9. Cross-user isolation
        email2 = f"smoke-other-{uuid4().hex[:8]}@example.com"
        client.post("/auth/register", json={"email": email2, "password": password})
        login2 = client.post("/auth/login", data={"username": email2, "password": password})
        other_headers = {"Authorization": f"Bearer {login2.json()['access_token']}"}
        if doc_id:
            denied = client.get(f"/documents/{doc_id}", headers=other_headers)
            check("GET /documents/{id} denied to non-owner", denied.status_code == 404, f"status={denied.status_code}")

            # 10. Owner delete
            deleted = client.delete(f"/documents/{doc_id}", headers=owner_headers)
            check("DELETE /documents/{id} by owner", deleted.status_code == 204, f"status={deleted.status_code}")

    print(f"\nSummary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
