"""Text/visual retrieval, rank fusion, answer generation, and telemetry."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from generation.local_answer import LocalAnswerer
from retrieval import qdrant_setup
from retrieval.search import Retriever, _load_reranker
from retrieval.visual_search import VisualRetriever

ROOT = Path(__file__).resolve().parents[1]
RUN_LOG = ROOT / "outputs" / "rag_runs.jsonl"
def _release_text_models(retriever: Retriever) -> None:
    """Free GPU space before loading ColQwen3 and the answer VLM on a 6 GB GPU."""
    retriever.encoder = None
    _load_reranker.cache_clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _release_visual_model(retriever: VisualRetriever) -> None:
    retriever.encoder = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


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
    top_k: int = 5,
    mode: str = "both",
    text_mode: str = "hybrid",
    generate: bool = True,
    answer_model: str | None = None,
    log: bool = True,
) -> dict[str, Any]:
    if mode not in {"both", "text", "visual"}:
        raise ValueError("mode must be both, text, or visual")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    started = time.perf_counter()
    requested_route = mode
    results: list[tuple[str, list[dict[str, Any]]]] = []
    cost: dict[str, Any] = {}
    text_retriever = None

    if requested_route in {"both", "text"}:
        chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
        text_version = qdrant_setup.corpus_version(chunks, metadata)
        text_retriever = Retriever(qdrant_setup.collection_name_for(), text_version)
        text_started = time.perf_counter()
        text_hits = text_retriever.search(query, mode=text_mode, limit=top_k)
        cost["text_retrieval_ms"] = round((time.perf_counter() - text_started) * 1000, 3)
        cost["text_candidates"] = len(text_hits)
        results.append(("text", text_hits))
        # The existing 8B Qwen text encoder cannot share 6 GB VRAM with the
        # visual model and generation VLM, so release it between modalities.
        _release_text_models(text_retriever)

    if requested_route in {"both", "visual"}:
        visual_started = time.perf_counter()
        visual_retriever = VisualRetriever()
        visual_hits = visual_retriever.search(query, limit=top_k)
        cost["visual_retrieval_ms"] = round((time.perf_counter() - visual_started) * 1000, 3)
        cost["visual_candidates"] = len(visual_hits)
        results.append(("visual", visual_hits))
        _release_visual_model(visual_retriever)

    if requested_route == "both":
        # Preserve up to K candidates from each source for the answer model.
        evidence = _rrf(results, 2 * top_k)
    else:
        evidence = results[0][1][:top_k] if results else []

    payload: dict[str, Any] = {
        "query": query,
        "mode": mode,
        "text_mode": text_mode,
        "top_k": top_k,
        "top_k_per_source": top_k,
        "evidence_count": len(evidence),
        "evidence": evidence,
        "cost": cost,
    }
    if generate:
        generation = LocalAnswerer(answer_model).answer(query, evidence)
        payload["generation"] = generation
        cost.update({key: value for key, value in generation.items()
                     if key.startswith("generation_")})
    cost["total_ms"] = round((time.perf_counter() - started) * 1000, 3)
    cost["monetary_cost_usd"] = None
    cost["cost_note"] = "Local inference is timed; dollar cost is not reported without a configured hardware rate."
    if log:
        RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
        with RUN_LOG.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "query": query,
                "mode": mode,
                "top_k": top_k,
                "cost": cost,
                "evidence_ids": [item.get("chunk_id") or item.get("region_id") for item in evidence],
            }, ensure_ascii=False) + "\n")
    return payload
