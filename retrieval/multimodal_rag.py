"""Text/visual retrieval, rank fusion, answer generation, and telemetry."""
from __future__ import annotations

import gc
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from generation.local_answer import LocalAnswerer
from retrieval import qdrant_setup
from retrieval.search import RERANKER_MODEL, RERANKER_MAX_LENGTH, Retriever, _load_reranker
from retrieval.visual_search import VisualRetriever

ROOT = Path(__file__).resolve().parents[1]
RUN_LOG = ROOT / "outputs" / "rag_runs.jsonl"
def _release_text_models(retriever: Retriever) -> None:
    """Keep retrieval weights in RAM while freeing GPU space for ColQwen3."""
    for model in (retriever.encoder,):
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                retriever.encoder = None
    if _load_reranker.cache_info().currsize:
        try:
            reranker = _load_reranker(RERANKER_MODEL, RERANKER_MAX_LENGTH)
            if reranker.device.type == "cuda":
                reranker.to("cpu")
        except Exception:
            _load_reranker.cache_clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _release_visual_model(retriever: VisualRetriever) -> None:
    if retriever.encoder is not None:
        try:
            retriever.encoder.to("cpu")
        except Exception:
            retriever.encoder = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


@lru_cache(maxsize=2)
def _get_text_retriever(collection: str, version: str) -> Retriever:
    return Retriever(collection, version)


@lru_cache(maxsize=2)
def _get_visual_retriever() -> VisualRetriever:
    return VisualRetriever()


@lru_cache(maxsize=4)
def _get_answerer(model_name: str | None, provider: str | None) -> LocalAnswerer:
    return LocalAnswerer(model_name, provider=provider)


def _rrf(lists: list[tuple[str, list[dict[str, Any]]]], limit: int, constant: int = 60) -> list[dict[str, Any]]:
    fused: dict[str, dict[str, Any]] = {}
    for source, rows in lists:
        for rank, row in enumerate(rows, start=1):
            key = str(row.get("chunk_id") or row.get("region_id") or row.get("id"))
            current = fused.setdefault(key, {**row, "sources": [], "rrf_score": 0.0})
            current["rrf_score"] += 1.0 / (constant + rank)
            current["sources"].append(source)
    return sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)[:limit]


def run_rag(
    query: str,
    top_k: int | None = None,
    mode: str = "both",
    text_mode: str = "hybrid",
    generate: bool = True,
    answer_model: str | None = None,
    answer_provider: str | None = None,
    text_top_k: int | None = None,
    visual_top_k: int | None = None,
    fused_top_k: int | None = None,
    dense_candidate_limit: int = 5,
    bm25_candidate_limit: int = 5,
    decompose_query: bool = False,
    decomposition_model: str | None = None,
    decomposition_provider: str | None = None,
    log: bool = True,
    on_answer_token: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if mode not in {"both", "text", "visual"}:
        raise ValueError("mode must be both, text, or visual")
    # The controlled single-paper comparison used text@10, ColPali@5, and
    # fused@10. Keep --top-k as a compatibility override for older callers.
    default_k = top_k if top_k is not None else 10
    text_k = text_top_k if text_top_k is not None else default_k
    visual_k = visual_top_k if visual_top_k is not None else (5 if top_k is None else default_k)
    fused_k = fused_top_k if fused_top_k is not None else default_k
    if min(text_k, visual_k, fused_k, dense_candidate_limit, bm25_candidate_limit) < 1:
        raise ValueError("retrieval K and candidate limits must be positive")
    started = time.perf_counter()
    retrieval_queries = [query]
    decomposition: dict[str, Any] | None = None
    if decompose_query:
        from evals.experiments.decomposed_retrieval_pipeline import (
            DEFAULT_GEMINI_MODEL,
            DEFAULT_LOCAL_MODEL,
            DEFAULT_NVIDIA_MODEL,
            DEFAULT_OPENAI_MODEL,
            LocalDecomposer,
            decompose_with_chain,
            resolve_provider_chain,
        )

        decomposition_started = time.perf_counter()
        requested_provider = (decomposition_provider or os.getenv("DECOMPOSITION_PROVIDER", "auto")).lower()
        chain = resolve_provider_chain(
            requested_provider,
            allow_fallback=(requested_provider == "auto"),
        )
        models_by_provider = {
            "openai": (
                decomposition_model
                if requested_provider == "openai" and decomposition_model
                else os.getenv("OPENAI_DECOMPOSITION_MODEL", DEFAULT_OPENAI_MODEL)
            ),
            "nvidia": (
                decomposition_model
                if requested_provider == "nvidia" and decomposition_model
                else os.getenv("NVIDIA_DECOMPOSITION_MODEL", DEFAULT_NVIDIA_MODEL)
            ),
            "gemini": (
                decomposition_model
                if requested_provider == "gemini" and decomposition_model
                else os.getenv(
                    "GEMINI_DECOMPOSITION_MODEL",
                    os.getenv("GEMINI_GENERATION_MODEL", DEFAULT_GEMINI_MODEL),
                )
            ),
            "local": (
                decomposition_model
                if requested_provider == "local" and decomposition_model
                else os.getenv(
                    "LOCAL_DECOMPOSITION_MODEL",
                    os.getenv("QUERY_DECOMPOSITION_LOCAL_MODEL", DEFAULT_LOCAL_MODEL),
                )
            ),
        }
        if requested_provider == "auto" and decomposition_model:
            for key in models_by_provider:
                models_by_provider[key] = decomposition_model

        local_decomposer = LocalDecomposer(models_by_provider["local"]) if "local" in chain else None
        subqueries, used_provider, used_model, validation_meta, fallbacks = decompose_with_chain(
            query=query,
            providers=chain,
            models_by_provider=models_by_provider,
            local=local_decomposer,
            timeout=120.0,
        )
        retrieval_queries = [
            item["expanded_query"] if item["expand"] else item["subquery"]
            for item in subqueries
        ]
        decomposition = {
            "provider": used_provider.split("_after_", 1)[0],
            "provider_resolution": used_provider,
            "model": used_model,
            "subqueries": subqueries,
            "retrieval_queries": retrieval_queries,
            "provider_fallbacks": fallbacks,
            **validation_meta,
        }
        cost_decomposition_ms = round((time.perf_counter() - decomposition_started) * 1000, 3)
    else:
        cost_decomposition_ms = None
    requested_route = mode
    results: list[tuple[str, list[dict[str, Any]]]] = []
    cost: dict[str, Any] = {}
    if cost_decomposition_ms is not None:
        cost["decomposition_ms"] = cost_decomposition_ms
    text_retriever = None

    if requested_route in {"both", "text"}:
        chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
        text_version = qdrant_setup.corpus_version(chunks, metadata)
        text_retriever = _get_text_retriever(qdrant_setup.collection_name_for(), text_version)
        text_started = time.perf_counter()
        text_lists = []
        for index, retrieval_query in enumerate(retrieval_queries, start=1):
            hits = text_retriever.search(
                retrieval_query, mode=text_mode, limit=text_k,
                dense_candidate_limit=dense_candidate_limit,
                bm25_candidate_limit=bm25_candidate_limit,
            )
            text_lists.append((f"text_subquery_{index}", hits))
        text_hits = _rrf(text_lists, text_k) if len(text_lists) > 1 else text_lists[0][1]
        cost["text_retrieval_ms"] = round((time.perf_counter() - text_started) * 1000, 3)
        cost["text_candidates"] = len(text_hits)
        results.append(("text", text_hits))
        # The existing 8B Qwen text encoder cannot share 6 GB VRAM with the
        # visual model and generation VLM, so release it between modalities.
        _release_text_models(text_retriever)

    if requested_route in {"both", "visual"}:
        visual_started = time.perf_counter()
        visual_retriever = _get_visual_retriever()
        visual_lists = []
        for index, retrieval_query in enumerate(retrieval_queries, start=1):
            hits = visual_retriever.search(retrieval_query, limit=visual_k)
            visual_lists.append((f"visual_subquery_{index}", hits))
        visual_hits = _rrf(visual_lists, visual_k) if len(visual_lists) > 1 else visual_lists[0][1]
        cost["visual_retrieval_ms"] = round((time.perf_counter() - visual_started) * 1000, 3)
        cost["visual_candidates"] = len(visual_hits)
        results.append(("visual", visual_hits))
        _release_visual_model(visual_retriever)

    if requested_route == "both":
        # Preserve up to K candidates from each source for the answer model.
        evidence = _rrf(results, fused_k)
    else:
        evidence = results[0][1][:text_k if requested_route == "text" else visual_k] if results else []

    payload: dict[str, Any] = {
        "query": query,
        "mode": mode,
        "text_mode": text_mode,
        "top_k": fused_k if requested_route == "both" else (text_k if requested_route == "text" else visual_k),
        "text_top_k": text_k,
        "visual_top_k": visual_k,
        "fused_top_k": fused_k,
        "dense_candidate_limit": dense_candidate_limit,
        "bm25_candidate_limit": bm25_candidate_limit,
        "query_decomposition": decomposition,
        "evidence_count": len(evidence),
        "evidence": evidence,
        "cost": cost,
    }
    if generate:
        generation = _get_answerer(answer_model, answer_provider).answer(
            query, evidence, on_token=on_answer_token
        )
        payload["generation"] = generation
        cost.update({key: value for key, value in generation.items()
                     if key.startswith("generation_")})
    cost["total_ms"] = round((time.perf_counter() - started) * 1000, 3)
    cost["monetary_cost_usd"] = None
    cost["cost_note"] = "Generation is timed; dollar cost is not reported by this path."
    if log:
        RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
        with RUN_LOG.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "query": query,
                "mode": mode,
                "top_k": top_k,
                "text_top_k": text_k,
                "visual_top_k": visual_k,
                "fused_top_k": fused_k,
                "decomposition_model": decomposition["model"] if decomposition else None,
                "decomposed_queries": retrieval_queries if decomposition else None,
                "cost": cost,
                "evidence_ids": [item.get("chunk_id") or item.get("region_id") for item in evidence],
            }, ensure_ascii=False) + "\n")
    return payload
