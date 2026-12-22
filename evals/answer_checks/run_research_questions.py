"""Generate answers to four research questions and audit their citations."""
import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
from evals.experiments import compare_custom_decompositions_qc44 as comparison
from evals.experiments import decomposed_retrieval_pipeline as decomposition


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def release_cuda_cache():
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safe_provider_error(exc):
    """Keep useful API diagnostics while removing configured credential values."""
    message = str(exc)
    for name, value in os.environ.items():
        if value and name.upper().endswith(("_KEY", "_TOKEN", "_SECRET")):
            message = message.replace(value, "[redacted]")
    message = re.sub(r"(?i)bearer\s+[^\s\"']+", "Bearer [redacted]", message)
    return (message or type(exc).__name__)[:1200]


class ResearchAnswerRouter:
    """Try configured cloud providers, then stay with local Qwen after fallback."""

    def __init__(self, provider, model, answerer_class, groq_batch=False, batch_checkpoint_dir=None,
                 max_new_tokens=None, openrouter_no_reasoning=False):
        self.provider = provider
        self.local_model = model
        self.answerer_class = answerer_class
        self.answerers = {}
        self.groq_batch = groq_batch
        self.batch_checkpoint_dir = batch_checkpoint_dir
        self.local_only = provider == "local"
        self.max_new_tokens = max_new_tokens
        self.openrouter_no_reasoning = openrouter_no_reasoning

    def _answerer(self, provider):
        if provider not in self.answerers:
            model = self.local_model if provider == "local" or self.provider != "nvidia-first" else None
            self.answerers[provider] = self.answerer_class(
                model, provider=provider, allow_provider_fallback=False,
                local_reference_quotes=self.provider == "nvidia-first" and provider == "local",
                reference_quotes=provider in {"groq", "openrouter"},
                **({"max_new_tokens": self.max_new_tokens} if self.max_new_tokens is not None else {}),
                **({"openrouter_no_reasoning": True} if provider == "openrouter" and self.openrouter_no_reasoning else {}))
        return self.answerers[provider]

    def answer(self, query, evidence):
        if self.provider == "nvidia-first" and not self.local_only:
            providers = ["nvidia"]
            if os.getenv("OPENAI_API_KEY"):
                providers.append("openai")
            if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
                providers.append("gemini")
            providers.append("local")
        else:
            providers = ["local" if self.local_only else self.provider]
        attempts = []
        for provider in providers:
            answerer = self._answerer(provider)
            print(f"Generating with {provider}.", flush=True)
            if provider == "local" and self.provider == "nvidia-first":
                self.local_only = True
            try:
                if provider == "groq" and self.groq_batch:
                    result = dict(answerer.answer_groq_batched(query, evidence, self.batch_checkpoint_dir))
                else:
                    result = dict(answerer.answer(query, evidence, offload_local=False))
                status = result.get("generation_validation_status")
                if status not in {"invalid_json", "partial_json"}:
                    result["generation_attempts"] = attempts + [{
                        "provider": result.get("generation_provider", provider),
                        "model": result.get("generation_model"), "status": status}]
                    return result
                attempts.append({"provider": provider, "model": result.get("generation_model"),
                                 "status": status, "raw_output": answerer.last_raw_output})
                if provider == "local":
                    result["generation_attempts"] = attempts
                    return result
            except Exception as exc:
                error = safe_provider_error(exc)
                attempts.append({"provider": provider, "model": answerer.last_model, "status": "error",
                                 "error": error, "raw_output": answerer.last_raw_output})
                print(f"{provider} generation failed ({type(exc).__name__}): {error}", flush=True)
        return {"answer": "Answer generation failed. See the recorded attempts.",
                "claims": [], "generation_provider": attempts[-1]["provider"],
                "generation_model": attempts[-1]["model"], "generation_validation_status": "generation_failed",
                "generation_raw_output": attempts[-1].get("raw_output"), "generation_attempts": attempts}

    def close(self):
        for answerer in self.answerers.values():
            answerer._offload_local()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decomposition-provider", choices=("openai", "nvidia", "gemini", "local"))
    parser.add_argument("--decomposition-model")
    parser.add_argument("--decompositions-file", type=Path,
                        help="Use saved blind subqueries instead of generating them")
    parser.add_argument("--answer-provider", choices=("openai", "nvidia", "gemini", "groq", "openrouter", "local", "nvidia-first"), required=True)
    parser.add_argument("--answer-model")
    parser.add_argument("--max-new-tokens", type=int, help="Override the generation output-token budget")
    parser.add_argument("--openrouter-no-reasoning", action="store_true",
                        help="Ask OpenRouter to disable reasoning when the endpoint supports it")
    parser.add_argument("--groq-batch", action="store_true",
                        help="Split oversized Groq requests and synthesize claims across all evidence batches")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evals/reports/research_answer_checks")
    parser.add_argument("--reuse-checkpoints", type=Path,
                        help="Reuse matching decomposition, retrieval and reranking checkpoints from another output directory")
    args = parser.parse_args()
    if args.openrouter_no_reasoning and args.answer_provider != "openrouter":
        parser.error("--openrouter-no-reasoning requires --answer-provider openrouter")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.groq_batch and args.answer_provider != "groq":
        parser.error("--groq-batch requires --answer-provider groq")
    if args.decompositions_file:
        if args.decomposition_provider or args.decomposition_model:
            parser.error("Choose a decompositions file or a decomposition provider and model")
    elif not args.decomposition_provider or not args.decomposition_model:
        parser.error("Supply --decompositions-file or both decomposition provider and model")
    load_dotenv(ROOT / ".env")
    questions = json.loads((Path(__file__).parent / "research_questions.json").read_text(encoding="utf-8"))
    from retrieval import qdrant_setup
    from retrieval.search import Retriever, rerank, _load_reranker, RERANKER_MODEL, RERANKER_MAX_LENGTH
    from retrieval.multimodal_rag import _release_text_models
    from generation.local_answer import LocalAnswerer

    supplied = {}
    if args.decompositions_file:
        entries = json.loads(args.decompositions_file.read_text(encoding="utf-8-sig"))["queries"]
        for entry in entries:
            qid, sq = entry["query_id"], entry["subqueries"]
            if qid in supplied or not isinstance(sq, list) or not 2 <= len(sq) <= 3:
                raise ValueError(f"Invalid subqueries for {qid}")
            if any(not isinstance(q, str) or not q.strip() for q in sq):
                raise ValueError(f"Empty subquery for {qid}")
            if len({q.strip().casefold() for q in sq}) != len(sq):
                raise ValueError(f"Duplicate subquery for {qid}")
            supplied[qid] = sq
        if set(supplied) != {row["id"] for row in questions}:
            raise ValueError("Subquery IDs must match the research questions")
    chunks, vectors, metadata = qdrant_setup.load_and_validate_cache(
        comparison.DEFAULT_CHUNKS_DIR, comparison.DEFAULT_EMBEDDING_DIR)
    del vectors
    version = qdrant_setup.corpus_version(chunks, metadata)
    text_by_id = {c["chunk_id"]: c for c in chunks}
    collection = comparison.DEFAULT_COLLECTION
    os.environ["QDRANT_COLLECTION"] = collection
    checkpoint = args.output_dir / "_checkpoints"
    manifest = {
        "questions": questions, "corpus_version": version, "collection": collection,
        "supplied_subqueries": supplied,
        "decomposition_provider": args.decomposition_provider,
        "decomposition_model": args.decomposition_model,
        "answer_provider": args.answer_provider, "answer_model": args.answer_model,
        "dense_k": 30, "bm25_k": 10, "alpha": 0.65, "rrf_k": 30,
        "rerank_model": RERANKER_MODEL, "rerank_max_length": RERANKER_MAX_LENGTH,
        "rerank_k": 30, "output_k": 25, "checkpoint_version": 1,
    }
    if args.answer_provider == "nvidia-first":
        manifest["generation_protocol"] = "numbered_evidence_v1"
        manifest["nvidia_bolt_thinking"] = False
        manifest["nvidia_request_timeout_seconds"] = float(os.getenv("NVIDIA_REQUEST_TIMEOUT_SECONDS", "120"))
    if args.answer_provider == "groq":
        from generation.local_answer import DEFAULT_GROQ_MODEL
        manifest["generation_protocol"] = "groq_batch_reasoning_low_schema_object_text_v3"
        manifest["groq_model"] = args.answer_model or os.getenv("GROQ_GENERATION_MODEL", DEFAULT_GROQ_MODEL)
        manifest["groq_batch"] = args.groq_batch
        manifest["groq_reasoning_effort"] = "low" if manifest["groq_model"] in {
            "openai/gpt-oss-120b", "openai/gpt-oss-20b"} else None
    if args.answer_provider == "openrouter":
        from generation.local_answer import DEFAULT_OPENROUTER_MODEL, GENERATION_MAX_NEW_TOKENS
        manifest["openrouter_model"] = args.answer_model or os.getenv(
            "OPENROUTER_GENERATION_MODEL", DEFAULT_OPENROUTER_MODEL)
        manifest["generation_protocol"] = "openrouter_numbered_evidence_single_request_v1"
        manifest["openrouter_max_new_tokens"] = args.max_new_tokens or GENERATION_MAX_NEW_TOKENS
        manifest["openrouter_no_reasoning"] = args.openrouter_no_reasoning
    elif args.max_new_tokens is not None:
        manifest["generation_max_new_tokens"] = args.max_new_tokens
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
    manifest_path = checkpoint / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError("Checkpoint settings differ. Use a new output directory.")
        print("Resuming matching checkpoints.", flush=True)
    else:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            parser.error("Existing output has no matching checkpoint manifest. Choose a new output directory.")
        save_json(manifest_path, {"signature": signature, "configuration": manifest})

    if args.reuse_checkpoints:
        source = args.reuse_checkpoints / "_checkpoints"
        previous = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["configuration"]
        generation_keys = {"answer_provider", "answer_model", "generation_protocol", "nvidia_bolt_thinking",
                           "nvidia_request_timeout_seconds", "groq_model", "groq_batch", "groq_reasoning_effort",
                           "openrouter_model", "openrouter_max_new_tokens", "generation_max_new_tokens",
                           "openrouter_no_reasoning"}
        if ({k: v for k, v in previous.items() if k not in generation_keys} !=
                {k: v for k, v in manifest.items() if k not in generation_keys}):
            raise ValueError("Source checkpoints have different retrieval or dataset settings.")
        if source.resolve() != checkpoint.resolve():
            for row in questions:
                for stage in ("decomposition", "retrieval", "reranked"):
                    origin = source / f"{row['id']}_{stage}.json"
                    target = checkpoint / origin.name
                    if origin.exists() and not target.exists():
                        save_json(target, json.loads(origin.read_text(encoding="utf-8")))
            print("Reused matching retrieval-stage checkpoints.", flush=True)

    expanded = []
    local = None
    try:
        for row in questions:
            path = checkpoint / f"{row['id']}_decomposition.json"
            if path.exists():
                expanded.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            if supplied:
                entry = {**row, "subqueries": supplied[row["id"]],
                         "decomposition_validation": {"validation_status": "external_validated"}}
            else:
                print(f"Decomposing {row['id']}", flush=True)
                if args.decomposition_provider == "local" and local is None:
                    local = decomposition.LocalDecomposer(args.decomposition_model)
                items, _, _, validation, _ = decomposition.decompose_with_chain(
                    row["query"], [args.decomposition_provider],
                    {args.decomposition_provider: args.decomposition_model}, local, 90.0)
                entry = {**row, "subqueries": [
                    item["expanded_query"] if item["expand"] else item["subquery"] for item in items
                ], "decomposition_validation": validation}
            save_json(path, entry)
            expanded.append(entry)
    finally:
        del local
        release_cuda_cache()

    missing = [row for row in expanded if not (checkpoint / f"{row['id']}_retrieval.json").exists()]
    if missing:
        retriever = Retriever(collection, version)
        try:
            for row in missing:
                print(f"Retrieving {row['id']}", flush=True)
                lists = []
                for i, query in enumerate([row["query"], *row["subqueries"]]):
                    dense = retriever.client.query_points(
                        collection_name=collection, query=retriever.encode_query(query),
                        using="dense", query_filter=retriever._filter(document_id=None),
                        limit=30, with_payload=["chunk_id"])
                    bm25 = retriever._text_search(query, 10, document_id=None)
                    lists.extend([(f"{i}_dense", 0.65, [str(p.payload["chunk_id"]) for p in dense.points]),
                                  (f"{i}_bm25", 0.35, [str(h["chunk_id"]) for h in bm25])])
                fused = comparison.rrf_fuse_untruncated(lists, rrf_k=30)[:30]
                save_json(checkpoint / f"{row['id']}_retrieval.json", [h["chunk_id"] for h in fused])
        finally:
            _release_text_models(retriever)
            retriever.close()
            del retriever
            release_cuda_cache()

    missing = [row for row in expanded if not (checkpoint / f"{row['id']}_reranked.json").exists()]
    if missing:
        model = _load_reranker(RERANKER_MODEL, RERANKER_MAX_LENGTH)
        try:
            for row in missing:
                print(f"Reranking {row['id']}", flush=True)
                ids = json.loads((checkpoint / f"{row['id']}_retrieval.json").read_text(encoding="utf-8"))
                evidence = rerank(row["query"], [text_by_id[cid] for cid in ids])[:25]
                save_json(checkpoint / f"{row['id']}_reranked.json", evidence)
        finally:
            model.to("cpu")
            del model
            release_cuda_cache()

    answerer = ResearchAnswerRouter(args.answer_provider, args.answer_model, LocalAnswerer, args.groq_batch,
                                    checkpoint / "groq_batches" if args.groq_batch else None,
                                    max_new_tokens=args.max_new_tokens,
                                    openrouter_no_reasoning=args.openrouter_no_reasoning)
    try:
        for row in expanded:
            output = args.output_dir / f"{row['id']}.json"
            if output.exists():
                previous = json.loads(output.read_text(encoding="utf-8"))
                generation = previous.get("generation", {})
                if generation.get("generation_validation_status") not in {"invalid_json", "generation_failed"}:
                    if args.answer_provider == "nvidia-first" and generation.get("generation_provider") == "local":
                        answerer.local_only = True
                    print(f"Skipping completed {row['id']}", flush=True)
                    continue
                print(f"Retrying previously failed generation for {row['id']}", flush=True)
            print(f"Generating {row['id']}", flush=True)
            start = time.perf_counter()
            evidence = json.loads((checkpoint / f"{row['id']}_reranked.json").read_text(encoding="utf-8"))
            generation = answerer.answer(row["query"], evidence)
            sources = {c["chunk_id"]: c["text"] for c in evidence}
            norm = lambda text: re.sub(r"\s+", " ", str(text)).strip()
            checks = [{
                "source_id": claim.get("source_id"),
                "source_exists": claim.get("source_id") in sources,
                "quote_matches": bool(norm(claim.get("exact_quote", ""))) and
                    norm(claim.get("exact_quote", "")) in norm(sources.get(claim.get("source_id"), "")),
            } for claim in generation.get("claims", [])]
            result = {"id": row["id"], "query": row["query"], "subqueries": row["subqueries"],
                      "decomposition_validation": row["decomposition_validation"],
                      "corpus_version": version, "evidence": evidence, "generation": generation,
                      "citation_checks": checks, "elapsed_seconds": time.perf_counter() - start}
            save_json(output, result)
            print(f"Saved {row['id']}", flush=True)
    finally:
        answerer.close()
        release_cuda_cache()
    print("Review answers against research_questions_reviewer_rubric.md.", flush=True)


if __name__ == "__main__":
    main()
