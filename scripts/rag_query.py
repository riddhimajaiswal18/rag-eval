#!/usr/bin/env python3
"""Run text, visual, or combined retrieval followed by local answer generation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import httpx
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="Question to retrieve live, or to confirm the question in --retrieval-report.")
    parser.add_argument("--mode", choices=("both", "text", "visual"), default="both")
    parser.add_argument("--text-mode", choices=("dense", "bm25", "hybrid", "colbert"), default="hybrid")
    parser.add_argument("--top-k", type=int, help="Compatibility override for all retrieval K values.")
    parser.add_argument("--text-top-k", type=int, default=10, help="Text RAG result count (default: 10).")
    parser.add_argument("--visual-top-k", type=int, default=5, help="ColPali result count (default: 5).")
    parser.add_argument("--fused-top-k", type=int, default=10, help="Combined RRF evidence count (default: 10).")
    parser.add_argument("--dense-candidates", type=int, default=5, help="Hybrid dense prefetch count (default: 5).")
    parser.add_argument("--bm25-candidates", type=int, default=5, help="Hybrid BM25 prefetch count (default: 5).")
    parser.add_argument("--decompose", action="store_true",
                        help="Split the question into subqueries, retrieve each, then fuse results (provider selected below).")
    parser.add_argument("--decomposition-model",
                        help="Override the selected provider's decomposition model.")
    parser.add_argument("--decomposition-provider", choices=("auto", "openai", "nvidia", "gemini", "local"),
                        help="Defaults to DECOMPOSITION_PROVIDER or auto (OpenAI -> NVIDIA -> Gemini -> cached local Qwen).")
    parser.add_argument("--answer-model", help="Defaults to provider model env var or Qwen/Qwen3-VL-2B-Instruct for local")
    parser.add_argument("--answer-provider", choices=("auto", "openai", "nvidia", "gemini", "local"),
                        help="Defaults to GENERATION_PROVIDER or auto (OpenAI -> NVIDIA -> Gemini -> local Qwen; Gemini before NVIDIA for visual crops).")
    parser.add_argument("--server", help="Send this query to a running persistent server, e.g. http://127.0.0.1:8765.")
    parser.add_argument("--retrieval-report", type=Path,
                        help="Generate from saved ranked chunk IDs in a per-query evaluation report; skips Qdrant retrieval.")
    parser.add_argument("--query-id", help="Query ID within --retrieval-report, e.g. single_004.")
    parser.add_argument("--saved-top-k", type=int, default=30,
                        help="Number of saved ranked chunks to use (default: 30).")
    parser.add_argument("--no-generate", action="store_true", help="Return fused evidence without loading the answer VLM")
    parser.add_argument("--no-stream", action="store_true", help="Wait for the complete answer before printing output")
    parser.add_argument("--show-details", action="store_true",
                        help="Also print retrieved chunks and run metadata after the answer")
    args = parser.parse_args()
    if args.retrieval_report:
        if args.server or args.no_generate:
            parser.error("saved-report mode does not support --server or --no-generate")
        if args.saved_top_k < 1:
            parser.error("--saved-top-k must be positive")
        query, evidence, saved_query_id = _load_saved_evidence(
            args.retrieval_report, args.query_id, args.saved_top_k, parser
        )
        if args.query and args.query.strip() != query.strip():
            parser.error("the supplied question must exactly match the question stored in the saved report")
        from generation.local_answer import LocalAnswerer
        print(f"Generating from {len(evidence)} saved chunks; no new Qdrant retrieval will run.", flush=True)
        answerer = LocalAnswerer(args.answer_model, provider=args.answer_provider)
        if args.no_stream:
            generation = answerer.answer(query, evidence)
            print("\nAnswer:\n" + generation.get("answer", ""), flush=True)
        else:
            print("\nAnswer (streaming):\n", end="", flush=True)
            generation = answerer.answer(
                query, evidence, on_token=lambda token: print(token, end="", flush=True)
            )
            print("\n", flush=True)
        generation_ms = generation.get("generation_ms")
        if generation_ms is not None:
            print(f"Answer generation latency: {generation_ms:.3f} ms", flush=True)
        detailed_result = {
            "query": query,
            "retrieval_report": str(args.retrieval_report),
            "evidence_count": len(evidence),
            "evidence": evidence,
            "generation": generation,
        }
        details_file = _save_detailed_result(detailed_result, "saved_report")
        print(f"Full retrieved chunks and metadata saved to: {details_file}", flush=True)
        _log_saved_generation(saved_query_id, query, args.retrieval_report, evidence, generation, details_file)
        if args.show_details:
            print(json.dumps(detailed_result, ensure_ascii=False, indent=2))
        return
    if not args.query:
        parser.error("provide a query or pass --retrieval-report with --query-id")
    limits = [args.text_top_k, args.visual_top_k, args.fused_top_k, args.dense_candidates, args.bm25_candidates]
    if args.top_k is not None:
        limits.append(args.top_k)
    if min(limits) < 1:
        parser.error("all K and candidate values must be positive")
    request = {
        "query": args.query,
        "top_k": args.top_k,
        "text_top_k": args.text_top_k if args.top_k is None else None,
        "visual_top_k": args.visual_top_k if args.top_k is None else None,
        "fused_top_k": args.fused_top_k if args.top_k is None else None,
        "dense_candidate_limit": args.dense_candidates,
        "bm25_candidate_limit": args.bm25_candidates,
        "decompose_query": args.decompose,
        "decomposition_model": args.decomposition_model,
        "decomposition_provider": args.decomposition_provider,
        "mode": args.mode,
        "text_mode": args.text_mode,
        "generate": not args.no_generate,
        "answer_model": args.answer_model,
        "answer_provider": args.answer_provider,
        "stream": not args.no_stream and not args.no_generate,
    }
    if args.server:
        endpoint = args.server.rstrip("/") + "/query"
        print(f"Sending query to persistent RAG server at {endpoint}...", flush=True)
        if request["stream"]:
            result = _stream_server_response(endpoint, request, parser)
        else:
            response = httpx.post(endpoint, json=request, timeout=900.0)
            if response.is_error:
                try:
                    error_payload = response.json()
                    detail = error_payload.get("error", error_payload) if isinstance(error_payload, dict) else error_payload
                except ValueError:
                    detail = response.text.strip()[:1000]
                parser.exit(1, f"RAG server returned HTTP {response.status_code}: {detail}\n")
            result = response.json()
    else:
        print("Running RAG pipeline locally; the first query may load model weights.", flush=True)
        from retrieval.multimodal_rag import run_rag
        if request["stream"]:
            request.pop("stream")
            print("\nAnswer (streaming):\n", end="", flush=True)
            result = run_rag(**request, on_answer_token=lambda token: print(token, end="", flush=True))
            print("\n", flush=True)
        else:
            request.pop("stream")
            result = run_rag(**request)
    details_file = _save_detailed_result(result, "qdrant" if not args.server else "server")
    print(f"Full retrieved chunks and metadata saved to: {details_file}", flush=True)
    generation = result.get("generation") or {}
    if generation:
        if args.no_stream:
            print("\nAnswer:\n" + generation.get("answer", ""), flush=True)
        generation_ms = generation.get("generation_ms")
    else:
        generation_ms = None
    if generation_ms is None:
        generation_ms = result.get("cost", {}).get("generation_ms")
    if generation_ms is not None:
        print(f"\nAnswer generation latency: {generation_ms:.3f} ms", flush=True)
    if args.show_details:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif not generation:
        print(f"Retrieved {result.get('evidence_count', 0)} chunks. See {details_file} for their text and metadata.", flush=True)
    elif request.get("stream"):
        generation.pop("answer", None)


def _stream_server_response(endpoint: str, request: dict, parser: argparse.ArgumentParser) -> dict:
    result = None
    print("\nAnswer (streaming):\n", end="", flush=True)
    with httpx.stream("POST", endpoint, json=request, timeout=900.0) as response:
        if response.is_error:
            parser.exit(1, f"RAG server returned HTTP {response.status_code}: {response.read().decode('utf-8', 'replace')[:1000]}\n")
        event = "message"
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
                if event == "token":
                    print(json.loads(data), end="", flush=True)
                elif event == "result":
                    result = json.loads(data)
                elif event == "error":
                    parser.exit(1, f"RAG server failed: {data}\n")
                event = "message"
    if result is None:
        parser.exit(1, "RAG server closed its stream before returning a result.\n")
    print("\n", flush=True)
    return result


def _load_saved_evidence(report_path: Path, query_id: str | None, top_k: int,
                         parser: argparse.ArgumentParser) -> tuple[str, list[dict], str]:
    if report_path.is_dir():
        if not query_id:
            parser.error("a report filename or --query-id is required when --retrieval-report is a directory")
        report_path = report_path / f"{query_id}.json"
    if not report_path.is_file():
        parser.error(f"retrieval report not found: {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"could not read retrieval report {report_path}: {exc}")
    report_query_id = report.get("query_identifier")
    if not isinstance(report_query_id, str) or not report_query_id:
        parser.error("report must contain its query_identifier field")
    if query_id and report_query_id != query_id:
        parser.error(f"report query ID is {report_query_id!r}, expected {query_id!r}")
    query = report.get("original_query")
    ranking = report.get("rrf_ranking_top30")
    if not isinstance(query, str) or not isinstance(ranking, list) or not ranking:
        parser.error("report must contain original_query and a nonempty rrf_ranking_top30 list")

    chunks_dir = (ROOT / "preprocessing" / "data" / "chunks").resolve()
    evidence = []
    for hit in ranking[:top_k]:
        chunk_id = hit.get("chunk_id")
        document_id = hit.get("document_id") or (chunk_id.split("::", 1)[0] if isinstance(chunk_id, str) else None)
        if not isinstance(chunk_id, str) or not isinstance(document_id, str):
            parser.error("saved ranking contains a row without a chunk_id/document_id")
        chunk_path = (chunks_dir / f"{document_id}_chunks.json").resolve()
        if not chunk_path.is_relative_to(chunks_dir) or not chunk_path.is_file():
            parser.error(f"local chunk file is missing or invalid for document {document_id!r}")
        try:
            chunk_doc = json.loads(chunk_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"could not read chunk file {chunk_path}: {exc}")
        chunk = next((row for row in chunk_doc.get("chunks", []) if row.get("chunk_id") == chunk_id), None)
        if chunk is None:
            parser.error(f"chunk {chunk_id!r} from the saved report is not present in the local chunk cache")
        report_version = hit.get("corpus_version")
        cache_version = chunk.get("corpus_version")
        if report_version and cache_version and report_version != cache_version:
            parser.error(f"corpus version mismatch for saved chunk {chunk_id!r}")
        evidence.append({
            "chunk_id": chunk_id,
            "document_id": document_id,
            "section_title": chunk.get("section_title", hit.get("section_title", "unknown")),
            "text": chunk.get("text", ""),
            "score": hit.get("score"),
            "rrf_score": hit.get("rrf_score"),
        })
    return query, evidence, report_query_id


def _save_detailed_result(result: dict, retrieval_source: str) -> str:
    now = datetime.now(timezone.utc)
    query = str(result.get("query", ""))
    digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:10]
    details_dir = ROOT / "outputs" / "llm_generated_ans"
    details_dir.mkdir(parents=True, exist_ok=True)
    details_path = details_dir / f"{now.strftime('%Y%m%dT%H%M%S_%fZ')}_{digest}.json"
    payload = {
        "timestamp_utc": now.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "retrieval_source": retrieval_source,
        **result,
    }
    temporary_path = details_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(details_path)
    return str(details_path.relative_to(ROOT))


def _log_saved_generation(query_id: str, query: str, report_path: Path,
                          evidence: list[dict], generation: dict, details_file: str) -> None:
    generation_ms = generation.get("generation_ms")
    run_log = ROOT / "outputs" / "rag_runs.jsonl"
    run_log.parent.mkdir(parents=True, exist_ok=True)
    with run_log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "query_id": query_id,
            "query": query,
            "retrieval_source": "saved_report",
            "retrieval_report": str(report_path),
            "evidence_count": len(evidence),
            "evidence_ids": [item["chunk_id"] for item in evidence],
            "generation_provider": generation.get("generation_provider"),
            "generation_model": generation.get("generation_model"),
            "generation_ms": generation_ms,
            "details_file": details_file,
            "latency_scope": "answer generation only; saved retrieval excluded",
        }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
