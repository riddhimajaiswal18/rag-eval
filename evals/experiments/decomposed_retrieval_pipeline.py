"""Run selective query decomposition and retrieval over complete v3 query sets.

The decomposition prompt receives only the original query. Golden labels are
read after generation and are used only for retrieval metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from retrieval.search import Retriever

DEFAULT_DATASETS = (
    ROOT / "evals/datasets/golden_single_paper_v3.jsonl",
    ROOT / "evals/datasets/golden_cross_paper_v3.jsonl",
)
REPORT_DIR = ROOT / "evals/reports/decomposed_retrieval_pipeline"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
PROVIDER_ORDER = ("openai", "nvidia", "gemini", "local")
BM25_K = 5
DENSE_K = 20
RRF_K = 15
FINAL_KS = (15, 30)
DECOMPOSITION_MAX_NEW_TOKENS = 800
MAX_DECOMPOSITION_RETRIES = 3
PIPELINE_VERSION = 1

SYSTEM_PROMPT = """You decompose retrieval questions under strict evidence-neutral rules.
Return only JSON with the schema {"subqueries":[{"subquery":string,"expand":boolean,"reason":string,"expanded_query":string|null}]}.

Given the original retrieval query:
1. Decompose it into 2–3 independent subqueries covering its distinct information requirements.
2. Preserve meaning and intent. Add no assumptions or unrelated concepts.
3. For each subquery decide whether terminology expansion is useful.

Expand only when terminology is broad or informal, literature may use meaning-equivalent alternatives, and the alternatives can improve vocabulary coverage without changing intent.
Do not expand precise terminology, add redundant terms, resolve ambiguity unsupported by the query, or introduce concepts not implied by it.
Preserve each original subquery. Add only meaning-equivalent terminology and closely related retrieval vocabulary. Do not add explanations, answers, hypotheses, or conclusions. Do not force a fixed number of expanded subqueries.
The only input is the original query. Never request or use labels, documents, retrieval results, or evaluation outcomes.

For each item: subquery is the original decomposed question; expand is Boolean; reason is brief; expanded_query contains the expanded version when expand is true and null otherwise."""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["subqueries"],
    "properties": {
        "subqueries": {
            "type": "array",
            "minItems": 2,
            "maxItems": 3,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["subquery", "expand", "reason", "expanded_query"],
                "properties": {
                    "subquery": {"type": "string"},
                    "expand": {"type": "boolean"},
                    "reason": {"type": "string"},
                    "expanded_query": {"type": ["string", "null"]},
                },
            },
        }
    },
}


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model response did not contain a JSON object")
        value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model response must be a JSON object")
    return value


def validate_decomposition(value: dict[str, Any]) -> list[dict[str, Any]]:
    rows = value.get("subqueries")
    if not isinstance(rows, list) or not 2 <= len(rows) <= 3:
        raise ValueError("Expected 2–3 subqueries")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each subquery must be an object")
        if set(row) != {"subquery", "expand", "reason", "expanded_query"}:
            raise ValueError("Subquery fields do not match the required JSON structure")
        if not isinstance(row["subquery"], str) or not row["subquery"].strip():
            raise ValueError("Subquery text must be non-empty")
        key = row["subquery"].strip().casefold()
        if key in seen:
            raise ValueError("Subqueries must be independent and non-duplicate")
        seen.add(key)
        if not isinstance(row["expand"], bool) or not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError("Each subquery needs a Boolean expand value and a reason")
        expanded = row["expanded_query"]
        if row["expand"] and (not isinstance(expanded, str) or not expanded.strip()):
            raise ValueError("expanded_query must contain text when expand is true")
        if not row["expand"] and expanded is not None:
            raise ValueError("expanded_query must be null when expand is false")
    return rows


def openai_generate(query: str, model: str, timeout: float,
                    repair_feedback: str | None = None) -> dict[str, Any]:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not configured")
    base_url = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/")
    response = httpx.post(
        base_url + "/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(
                    {"query": query, **({"format_feedback": repair_feedback} if repair_feedback else {})},
                    ensure_ascii=False,
                )},
            ],
            "temperature": 0,
            "max_completion_tokens": DECOMPOSITION_MAX_NEW_TOKENS,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "query_decomposition", "strict": True, "schema": OUTPUT_SCHEMA},
            },
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return parse_json_object(response.json()["choices"][0]["message"]["content"])


def nvidia_generate(query: str, model: str, timeout: float,
                    repair_feedback: str | None = None) -> dict[str, Any]:
    key = os.getenv("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("NVIDIA_API_KEY is not configured")
    base_url = os.getenv("NVIDIA_API_BASE", "https://integrate.api.nvidia.com/v1").rstrip("/")
    response = httpx.post(
        base_url + "/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(
                    {"query": query, **({"format_feedback": repair_feedback} if repair_feedback else {})},
                    ensure_ascii=False,
                )},
            ],
            "temperature": 0,
            "max_tokens": DECOMPOSITION_MAX_NEW_TOKENS,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "query_decomposition", "strict": True, "schema": OUTPUT_SCHEMA},
            },
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return parse_json_object(response.json()["choices"][0]["message"]["content"])


class LocalDecomposer:
    """Lazy, local-cache-only Transformers fallback, loaded at most once per run."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.processor = None
        self.model = None

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("Local model fallback requires CUDA with the configured 4-bit loader")
        print(f"Loading local decomposition model {self.model_name} from cache...", flush=True)
        self.processor = AutoProcessor.from_pretrained(self.model_name, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            local_files_only=True,
            device_map="auto",
            torch_dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
        ).eval()
        print("Local decomposition model ready.", flush=True)

    def generate(self, query: str, repair_feedback: str | None = None) -> dict[str, Any]:
        import torch
        import gc

        self._load()
        if next(self.model.parameters()).device.type != "cuda":
            self.model.to("cuda")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(
                {"query": query, **({"format_feedback": repair_feedback} if repair_feedback else {})},
                ensure_ascii=False,
            )},
        ]
        inputs = self.processor.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=False,
        )
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        try:
            with torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=DECOMPOSITION_MAX_NEW_TOKENS, do_sample=False)
            generated = output[:, inputs["input_ids"].shape[1]:]
            content = self.processor.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )[0]
            return parse_json_object(content)
        finally:
            # The embedding model also needs CUDA; do not keep both large models resident.
            try:
                self.model.to("cpu")
            except Exception:
                self.model = None
            gc.collect()
            torch.cuda.empty_cache()


def gemini_generate(query: str, model: str, timeout: float,
                    repair_feedback: str | None = None) -> dict[str, Any]:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured")
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    user_payload = json.dumps(
        {"query": query, **({"format_feedback": repair_feedback} if repair_feedback else {})},
        ensure_ascii=False,
    )
    response = httpx.post(
        endpoint,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json={
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": DECOMPOSITION_MAX_NEW_TOKENS,
                "responseMimeType": "application/json",
            },
        },
        timeout=timeout,
    )
    response.raise_for_status()
    parts = response.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
    content = "".join(part.get("text", "") for part in parts).strip()
    return parse_json_object(content)


def probe_openai(model: str, timeout: float) -> tuple[bool, str]:
    """Probe OpenAI once before any query so provider choice applies cleanly."""
    try:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            return False, "OPENAI_API_KEY is not set"
        base_url = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/")
        response = httpx.post(
            base_url + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "Return the requested JSON health check."},
                    {"role": "user", "content": "Return {\"ok\":true}."},
                ],
                "temperature": 0,
                "max_completion_tokens": 16,
                "stream": False,
                "response_format": {"type": "json_object"},
            },
            timeout=timeout,
        )
        response.raise_for_status()
        if parse_json_object(response.json()["choices"][0]["message"]["content"]).get("ok") is True:
            return True, "OpenAI provider passed startup check"
        return False, "OpenAI startup check returned unexpected JSON"
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def probe_gemini(model: str, timeout: float) -> tuple[bool, str]:
    """Probe Gemini once before any query."""
    try:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            return False, "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set"
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        response = httpx.post(
            endpoint,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json={
                "contents": [{"role": "user", "parts": [{"text": "Return JSON {\"ok\":true}."}]}],
                "generationConfig": {
                    "temperature": 0,
                    "maxOutputTokens": 16,
                    "responseMimeType": "application/json",
                },
            },
            timeout=timeout,
        )
        response.raise_for_status()
        parts = response.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
        content = "".join(part.get("text", "") for part in parts).strip()
        if parse_json_object(content).get("ok") is True:
            return True, "Gemini provider passed startup check"
        return False, "Gemini startup check returned unexpected JSON"
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def probe_nvidia(model: str, timeout: float) -> tuple[bool, str]:
    """Probe once before any query so provider choice applies to the full run."""
    try:
        if not os.getenv("NVIDIA_API_KEY"):
            return False, "NVIDIA_API_KEY is not set"
        base_url = os.getenv("NVIDIA_API_BASE", "https://integrate.api.nvidia.com/v1").rstrip("/")
        response = httpx.post(
            base_url + "/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "Return the requested JSON health check."},
                    {"role": "user", "content": "Return {\"ok\":true}."},
                ],
                "temperature": 0,
                "max_tokens": 16,
                "stream": False,
                "response_format": {"type": "json_object"},
            },
            timeout=timeout,
        )
        response.raise_for_status()
        if parse_json_object(response.json()["choices"][0]["message"]["content"]).get("ok") is True:
            return True, "NVIDIA provider passed startup check"
        return False, "NVIDIA startup check returned unexpected JSON"
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def offload_retriever_encoder(retriever: Retriever) -> None:
    if retriever.encoder is None:
        return
    import gc
    import torch

    retriever.encoder.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def salvage_subqueries(value: Any) -> list[dict[str, Any]]:
    """Keep usable subqueries from a malformed decomposition response."""
    if not isinstance(value, dict):
        return []
    raw_rows = value.get("subqueries")
    if not isinstance(raw_rows, list):
        return []

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        subquery = row.get("subquery")
        if not isinstance(subquery, str) or not subquery.strip():
            continue
        subquery = subquery.strip()
        key = subquery.casefold()
        if key in seen:
            continue
        seen.add(key)

        # Expansion is optional. If its fields are inconsistent, retain the
        # original subquery and retrieve with that wording.
        expand = row.get("expand") is True
        expanded_query = row.get("expanded_query")
        if not expand or not isinstance(expanded_query, str) or not expanded_query.strip():
            expand = False
            expanded_query = None
        rows.append({
            "subquery": subquery,
            "expand": expand,
            "reason": row.get("reason", "") if isinstance(row.get("reason"), str) else "",
            "expanded_query": expanded_query.strip() if isinstance(expanded_query, str) else None,
        })
        if len(rows) == 3:
            break
    return rows


def generate_validated(generator: Any, query: str, provider_name: str
                       ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    feedback = None
    best_partial: list[dict[str, Any]] = []
    last_error = "unknown validation error"
    for attempt in range(MAX_DECOMPOSITION_RETRIES + 1):
        response: Any = None
        try:
            response = generator(query, feedback)
            return validate_decomposition(response), {
                "validation_status": "valid",
                "attempts": attempt + 1,
                "repair_retries": attempt,
            }
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            last_error = str(exc)
            partial = salvage_subqueries(response)
            if len(partial) > len(best_partial):
                best_partial = partial
            if attempt == MAX_DECOMPOSITION_RETRIES:
                break
            feedback = (
                f"Your previous JSON failed validation: {exc}. Return a corrected JSON object with exactly 2 or 3 "
                "distinct, non-duplicate, independent subqueries. Follow every required field and set expanded_query "
                "to null when expand is false. Use only the original query; do not add answer content."
            )
            print(
                f"{provider_name} output failed validation (attempt {attempt + 1}/"
                f"{MAX_DECOMPOSITION_RETRIES + 1}); requesting format repair.",
                flush=True,
            )

    if best_partial:
        print(
            f"{provider_name} still returned an invalid decomposition after "
            f"{MAX_DECOMPOSITION_RETRIES} repair retries; using {len(best_partial)} "
            "usable subquery/subqueries from its responses.",
            flush=True,
        )
        return best_partial, {
            "validation_status": "partial_subqueries_used",
            "attempts": MAX_DECOMPOSITION_RETRIES + 1,
            "repair_retries": MAX_DECOMPOSITION_RETRIES,
            "fallback_subquery_count": len(best_partial),
            "last_validation_error": last_error,
        }

    # A malformed response can contain no usable subquery at all. The original
    # query remains a safe retrieval query, so this one-query fallback prevents
    # a single bad generation from aborting the full evaluation batch.
    print(
        f"{provider_name} returned no usable subqueries after "
        f"{MAX_DECOMPOSITION_RETRIES} repair retries; retrieving with the original query.",
        flush=True,
    )
    return [{
        "subquery": query,
        "expand": False,
        "reason": "Fallback to the original query because no usable decomposition was returned.",
        "expanded_query": None,
    }], {
        "validation_status": "original_query_fallback",
        "attempts": MAX_DECOMPOSITION_RETRIES + 1,
        "repair_retries": MAX_DECOMPOSITION_RETRIES,
        "fallback_subquery_count": 1,
        "last_validation_error": last_error,
    }


def resolve_provider_chain(provider: str, allow_fallback: bool = True) -> list[str]:
    """Return ordered decomposition providers; `auto` cascades OpenAI -> NVIDIA -> Gemini -> local Qwen."""
    normalized = (provider or "auto").lower()
    if normalized not in {"auto", *PROVIDER_ORDER}:
        raise ValueError("DECOMPOSITION_PROVIDER must be auto, openai, nvidia, gemini, or local")
    if normalized == "auto":
        chain: list[str] = []
        if os.getenv("OPENAI_API_KEY"):
            chain.append("openai")
        if os.getenv("NVIDIA_API_KEY"):
            chain.append("nvidia")
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            chain.append("gemini")
        chain.append("local")
        return chain
    if not allow_fallback or normalized == "local":
        return [normalized]
    start_idx = PROVIDER_ORDER.index(normalized)
    tail: list[str] = [normalized]
    for cand in PROVIDER_ORDER[start_idx + 1:]:
        if cand == "nvidia" and not os.getenv("NVIDIA_API_KEY"):
            continue
        if cand == "gemini" and not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            continue
        tail.append(cand)
    return tail


def decompose_with_chain(
    query: str,
    providers: list[str],
    models_by_provider: dict[str, str],
    local: LocalDecomposer | None,
    timeout: float,
    on_before_local: Any | None = None,
) -> tuple[list[dict[str, Any]], str, str, dict[str, Any], list[dict[str, str]]]:
    """Try ordered providers (OpenAI -> NVIDIA -> Gemini -> local Qwen) until one succeeds."""
    failures: list[dict[str, str]] = []
    for idx, current in enumerate(providers):
        model = models_by_provider[current]
        try:
            if current == "openai":
                rows, validation = generate_validated(
                    lambda q, fb, m=model: openai_generate(q, m, timeout, fb),
                    query,
                    "OpenAI",
                )
            elif current == "nvidia":
                rows, validation = generate_validated(
                    lambda q, fb, m=model: nvidia_generate(q, m, timeout, fb),
                    query,
                    "NVIDIA",
                )
            elif current == "gemini":
                rows, validation = generate_validated(
                    lambda q, fb, m=model: gemini_generate(q, m, timeout, fb),
                    query,
                    "Gemini",
                )
            elif current == "local":
                if on_before_local is not None:
                    on_before_local()
                active_local = local or LocalDecomposer(model)
                rows, validation = generate_validated(active_local.generate, query, "Local model")
            else:
                raise ValueError(f"Unsupported provider: {current}")
            used_label = current if idx == 0 else f"{current}_after_{providers[0]}_failure"
            return rows, used_label, model, validation, failures
        except Exception as exc:
            failures.append({"provider": current, "error": f"{type(exc).__name__}: {exc}"})
            if idx + 1 < len(providers):
                print(
                    f"Decomposition provider {current!r} failed ({type(exc).__name__}); "
                    f"falling back to {providers[idx + 1]!r}.",
                    flush=True,
                )
    details = "; ".join(f"{item['provider']}: {item['error']}" for item in failures)
    raise RuntimeError(f"All configured decomposition providers failed ({details})")


def decompose(query: str, provider: str, nvidia_model: str, local: LocalDecomposer | None,
              timeout: float, retriever: Retriever | None = None,
              openai_model: str | None = None, gemini_model: str | None = None,
              allow_fallback: bool = True
              ) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    chain = resolve_provider_chain(provider, allow_fallback=allow_fallback and (local is not None or provider == "auto"))
    if local is None and "local" in chain and provider != "local":
        chain = [p for p in chain if p != "local"]
    models = {
        "openai": openai_model or os.getenv("OPENAI_DECOMPOSITION_MODEL", DEFAULT_OPENAI_MODEL),
        "nvidia": nvidia_model or os.getenv("NVIDIA_DECOMPOSITION_MODEL", DEFAULT_NVIDIA_MODEL),
        "gemini": gemini_model or os.getenv(
            "GEMINI_DECOMPOSITION_MODEL",
            os.getenv("GEMINI_GENERATION_MODEL", DEFAULT_GEMINI_MODEL),
        ),
        "local": local.model_name if local is not None else os.getenv(
            "QUERY_DECOMPOSITION_LOCAL_MODEL",
            os.getenv("LOCAL_DECOMPOSITION_MODEL", os.getenv("GENERATION_MODEL", DEFAULT_LOCAL_MODEL)),
        ),
    }
    rows, used_label, _used_model, validation, _failures = decompose_with_chain(
        query=query,
        providers=chain,
        models_by_provider=models,
        local=local,
        timeout=timeout,
        on_before_local=(lambda: offload_retriever_encoder(retriever)) if retriever is not None else None,
    )
    return rows, used_label, validation


def read_dataset(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        query_id = row.get("query_id")
        query = row.get("query")
        gold = row.get("gold_chunk_ids")
        if not isinstance(query_id, str) or not query_id or query_id in seen:
            raise ValueError(f"{path.name}:{line_no} has a missing or duplicate query_id")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{path.name}:{line_no} has no query text")
        if not isinstance(gold, list) or any(not isinstance(cid, str) or not cid for cid in gold):
            raise ValueError(f"{path.name}:{line_no} has an invalid gold_chunk_ids list")
        if not gold and row.get("answerability") != "unanswerable" and row.get(
            "gold_chunk_annotation_status"
        ) not in {"not_applicable_unanswerable", "not_applicable_visual_only"}:
            raise ValueError(
                f"{path.name}:{line_no} has no chunk labels but is not marked unanswerable or visual-only"
            )
        seen.add(query_id)
        records.append({**row, "dataset_filename": path.name})
    if not records:
        raise ValueError(f"Dataset has no query records: {path}")
    return records


def raw_dense_search(retriever: Retriever, query: str) -> list[dict[str, Any]]:
    vector = retriever.encode_query(query)
    response = retriever.client.query_points(
        collection_name=retriever.collection,
        query=vector,
        using="dense",
        query_filter=retriever._filter(),
        limit=DENSE_K,
        with_payload=True,
    )
    return [
        {"chunk_id": str(point.payload.get("chunk_id", "")), "score": float(point.score),
         "document_id": point.payload.get("document_id"), "section_title": point.payload.get("section_title")}
        for point in response.points
    ]


def rrf(lists: list[tuple[str, list[dict[str, Any]]]], limit: int) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}
    first_seen: dict[str, int] = {}
    order = 0
    for source, rows in lists:
        seen: set[str] = set()
        for rank, row in enumerate(rows, 1):
            cid = str(row.get("chunk_id", ""))
            if not cid or cid in seen:
                continue
            seen.add(cid)
            if cid not in scores:
                scores[cid] = 0.0
                records[cid] = {**row, "sources": []}
                first_seen[cid] = order
                order += 1
            scores[cid] += 1.0 / (RRF_K + rank)
            records[cid]["sources"].append(source)
    ids = sorted(scores, key=lambda cid: (-scores[cid], first_seen[cid]))[:limit]
    return [{**records[cid], "chunk_id": cid, "rrf_score": scores[cid]} for cid in ids]


def unique_chunk_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        chunk_id = str(row.get("chunk_id", ""))
        if chunk_id and chunk_id not in seen:
            seen.add(chunk_id)
            unique.append(row)
    return unique


def chunk_metrics_at_k(rows: list[dict[str, Any]], gold: set[str], k: int) -> dict[str, Any]:
    if not gold:
        return {
            "k": k,
            "relevant_found": [],
            "relevant_count": 0,
            "retrieved_count": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "metric_status": "not_applicable_no_golden_chunks",
        }
    selected = unique_chunk_rows(rows)[:k]
    retrieved = {str(row["chunk_id"]) for row in selected}
    found = retrieved & gold
    precision = len(found) / len(retrieved) if retrieved else 0.0
    recall = len(found) / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "k": k,
        "relevant_found": sorted(found),
        "relevant_count": len(found),
        "retrieved_count": len(retrieved),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "metric_status": "measured_against_available_golden_labels",
        "precision_note": "Unlabeled retrieved chunks are treated as non-matches; labels may be incomplete.",
    }


def enrich_report_metrics(report: dict[str, Any], gold_ids: list[str]) -> dict[str, Any]:
    """Compute requested chunk metrics from the already saved raw retrieval lists."""
    gold = set(gold_ids)
    modality_union: dict[str, list[dict[str, Any]]] = {"bm25": [], "dense": []}
    for subquery in report.get("subqueries", []):
        row_metrics: dict[str, Any] = {}
        retrieval_lists = subquery.get("retrieval_lists", {})
        for modality, depth in (("bm25", BM25_K), ("dense", DENSE_K)):
            raw_rows = retrieval_lists.get(modality, [])
            if not isinstance(raw_rows, list):
                raise ValueError(f"Saved {modality} results are not a list")
            modality_union[modality].extend(raw_rows)
            row_metrics[f"{modality}_at_{depth}"] = chunk_metrics_at_k(raw_rows, gold, depth)
        subquery["retrieval_list_metrics"] = row_metrics

    for modality, depth in (("bm25", BM25_K), ("dense", DENSE_K)):
        combined = unique_chunk_rows(modality_union[modality])
        metric = chunk_metrics_at_k(combined, gold, len(combined))
        metric["per_subquery_candidate_depth"] = depth
        metric["aggregation"] = "unique union across all decomposed subqueries"
        report.setdefault("candidate_retriever_metrics", {})[f"{modality}_at_{depth}_union"] = metric

    ranking = report.get("rrf_ranking_top30", [])
    if not isinstance(ranking, list):
        raise ValueError("Saved RRF ranking is not a list")
    ranking = unique_chunk_rows(ranking)
    for rank, item in enumerate(ranking, 1):
        item["rank"] = rank
        item["gold_match"] = str(item["chunk_id"]) in gold
    report["rrf_ranking_top30"] = ranking[:30]
    at30 = chunk_metrics_at_k(ranking, gold, 30)
    if gold:
        hits = [rank for rank, item in enumerate(ranking[:30], 1) if str(item["chunk_id"]) in gold]
        at30["mrr"] = 1.0 / hits[0] if hits else 0.0
        at30["dcg"] = sum(1.0 / math.log2(rank + 1) for rank in hits)
        at30["mrr_definition"] = "reciprocal rank of the first golden chunk within top 30; zero if none"
        at30["dcg_definition"] = "binary-relevance DCG@30: sum(1/log2(rank+1)) for golden chunks"
    else:
        at30["mrr"] = None
        at30["dcg"] = None
        at30["mrr_definition"] = "not applicable because the query has no golden chunks"
        at30["dcg_definition"] = "not applicable because the query has no golden chunks"
    report["chunk_metrics_at_30"] = at30
    report["ranking_metrics_at_30"] = {
        "chunk_precision_at_30": at30["precision"],
        "chunk_recall_at_30": at30["recall"],
        "mrr_at_30": at30["mrr"],
        "dcg_at_30": at30["dcg"],
        "chunk_f1_at_30": at30["f1"],
        "metric_status": at30["metric_status"],
    }
    # Keep the original recall-only convenience fields while ensuring they
    # agree with the requested complete metric set.
    recall30 = report.get("recall_at_30", {})
    recall30.update({
        "recall": at30["recall"],
        "golden_found": at30["relevant_found"],
        "golden_missed": sorted(gold - set(at30["relevant_found"])),
        "metric_status": at30["metric_status"],
    })
    report["recall_at_30"] = recall30
    report.setdefault("retrieval", {})["metric_definitions"] = {
        "chunk_precision_at_30": "golden chunks among distinct returned top-30 chunks; unlabeled results are treated as non-matches",
        "chunk_recall_at_30": "golden chunks in top 30 divided by the distinct golden chunk count",
        "chunk_f1_at_30": "harmonic mean of chunk precision@30 and chunk recall@30",
        "mrr_at_30": at30["mrr_definition"],
        "dcg_at_30": at30["dcg_definition"],
        "dcg_relevance": "binary: 1 for a golden chunk, 0 otherwise",
        "raw_candidate_metrics": "BM25@5 and dense@20 per subquery; union metrics combine unique chunks across subqueries",
    }
    return report


def run_record(record: dict[str, Any], retriever: Retriever, provider: str,
               nvidia_model: str, local: LocalDecomposer | None, timeout: float,
               openai_model: str | None = None, gemini_model: str | None = None,
               allow_fallback: bool = True) -> dict[str, Any]:
    query = record["query"]
    decomposed, used_provider, decomposition_validation = decompose(
        query, provider, nvidia_model, local, timeout, retriever,
        openai_model=openai_model, gemini_model=gemini_model, allow_fallback=allow_fallback,
    )
    lists: list[tuple[str, list[dict[str, Any]]]] = []
    subquery_reports = []
    for index, item in enumerate(decomposed, 1):
        effective = item["expanded_query"] if item["expand"] else item["subquery"]
        print(f"  {record['query_id']} subquery {index}/{len(decomposed)}: BM25@{BM25_K} + dense@{DENSE_K}", flush=True)
        bm25 = retriever._text_search(effective, BM25_K, document_id=None)
        dense = raw_dense_search(retriever, effective)
        for mode, rows in (("bm25", bm25), ("dense", dense)):
            lists.append((f"subquery_{index}_{mode}", rows))
        subquery_reports.append({
            **item,
            "retrieval_query": effective,
            "retrieval_lists": {"bm25": bm25, "dense": dense},
        })
    gold = set(record["gold_chunk_ids"])
    unique_candidates = {
        str(row.get("chunk_id", "")) for _source, rows in lists for row in rows
        if row.get("chunk_id")
    }
    found = unique_candidates & gold
    ranked = rrf(lists, max(FINAL_KS))
    metrics = {}
    for k in FINAL_KS:
        selected = ranked[:k]
        retrieved_gold = {str(row["chunk_id"]) for row in selected} & gold
        metrics[str(k)] = {
            "k": k,
            "golden_found": sorted(retrieved_gold),
            "golden_missed": sorted(gold - retrieved_gold),
            "recall": len(retrieved_gold) / len(gold) if gold else None,
            "metric_status": "measured" if gold else "not_applicable_no_golden_chunks",
        }
    report = {
        "query_identifier": record["query_id"],
        "dataset_filename": record["dataset_filename"],
        "label_source": f"{record['dataset_filename']} exact query_id={record['query_id']} row, field=gold_chunk_ids",
        "dataset_version": record.get("dataset_version"),
        "original_query": query,
        "decomposition_provider": used_provider,
        "decomposition": {
            "subqueries": decomposed,
            "validation": decomposition_validation,
        },
        "gold_chunk_ids": record["gold_chunk_ids"],
        "golden_chunk_count": len(gold),
        "candidate_summary": {
            "unique_candidate_count": len(unique_candidates),
            "golden_found": sorted(found),
            "golden_missed": sorted(gold - found),
            "recall": len(found) / len(gold) if gold else None,
            "metric_status": "measured" if gold else "not_applicable_no_golden_chunks",
        },
        "retrieval": {
            "bm25_depth": BM25_K,
            "dense_depth": DENSE_K,
            "rrf_k": RRF_K,
            "final_k": list(FINAL_KS),
            "reranking": False,
            "answer_generation": False,
        },
        "subqueries": subquery_reports,
        "rrf_ranking_top30": [
            {"rank": rank, **row, "gold_match": row["chunk_id"] in gold}
            for rank, row in enumerate(ranked, 1)
        ],
        "recall_at_15": metrics["15"],
        "recall_at_30": metrics["30"],
        **{f"recall_at_{k}": metrics[str(k)] for k in FINAL_KS if k not in (15, 30)},
    }
    return enrich_report_metrics(report, record["gold_chunk_ids"])


def format_metric(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "N/A"


def checkpoint_signature(record: dict[str, Any], corpus_version: str, args: argparse.Namespace) -> str:
    signature_data = {
        "pipeline_version": PIPELINE_VERSION,
        "corpus_version": corpus_version,
        "dataset_filename": record["dataset_filename"],
        "query_identifier": record["query_id"],
        "original_query": record["query"],
        "gold_chunk_ids": record["gold_chunk_ids"],
        "dataset_version": record.get("dataset_version"),
        "provider_selection": args.provider,
        "fallback_provider": args.fallback_provider,
        "nvidia_model": args.nvidia_model,
        "local_model": args.local_model,
        "timeout": args.timeout,
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "output_schema": OUTPUT_SCHEMA,
        "retrieval": {
            "bm25_depth": BM25_K,
            "dense_depth": DENSE_K,
            "rrf_k": RRF_K,
            "final_k": list(FINAL_KS),
            "reranking": False,
            "answer_generation": False,
        },
    }
    encoded = json.dumps(signature_data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_checkpoint(path: Path, record: dict[str, Any], expected_signature: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Checkpoint {path.name} is unreadable ({type(exc).__name__}); recomputing.", flush=True)
        return None
    required = ("candidate_summary", "recall_at_15", "recall_at_30", "rrf_ranking_top30", "subqueries")
    valid = (
        isinstance(report, dict)
        and report.get("checkpoint_status") == "complete"
        and report.get("checkpoint_signature") == expected_signature
        and report.get("query_identifier") == record["query_id"]
        and report.get("dataset_filename") == record["dataset_filename"]
        and report.get("original_query") == record["query"]
        and report.get("gold_chunk_ids") == record["gold_chunk_ids"]
        and report.get("golden_chunk_count") == len(set(record["gold_chunk_ids"]))
        and all(key in report for key in required)
        and isinstance(report.get("subqueries"), list)
        and 2 <= len(report["subqueries"]) <= 3
        and isinstance(report.get("rrf_ranking_top30"), list)
        and all(
            isinstance(sub.get("retrieval_lists"), dict)
            and isinstance(sub["retrieval_lists"].get("bm25"), list)
            and isinstance(sub["retrieval_lists"].get("dense"), list)
            for sub in report.get("subqueries", [])
        )
    )
    if valid:
        return report
    print(f"Checkpoint {path.name} is stale or incomplete; recomputing.", flush=True)
    return None


def save_checkpoint(path: Path, report: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", type=Path,
                        help="JSONL dataset; repeat to process multiple files (defaults to both v3 datasets)")
    parser.add_argument("--provider", choices=("auto", "openai", "nvidia", "gemini", "local"),
                        default=os.getenv("DECOMPOSITION_PROVIDER", "auto"),
                        help="Default 'auto' tries OpenAI -> NVIDIA -> Gemini -> local Qwen")
    parser.add_argument("--fallback-provider", choices=("auto", "local", "none"), default="auto",
                        help="Cascade down OpenAI -> NVIDIA -> Gemini -> local on unavailable provider (or 'none' to disable)")
    parser.add_argument("--openai-model", default=os.getenv("OPENAI_DECOMPOSITION_MODEL", DEFAULT_OPENAI_MODEL))
    parser.add_argument("--nvidia-model", default=os.getenv("NVIDIA_DECOMPOSITION_MODEL", DEFAULT_NVIDIA_MODEL))
    parser.add_argument("--gemini-model", default=os.getenv(
        "GEMINI_DECOMPOSITION_MODEL", os.getenv("GEMINI_GENERATION_MODEL", DEFAULT_GEMINI_MODEL)
    ))
    parser.add_argument("--local-model", default=os.getenv(
        "QUERY_DECOMPOSITION_LOCAL_MODEL",
        os.getenv("LOCAL_DECOMPOSITION_MODEL", os.getenv("GENERATION_MODEL", DEFAULT_LOCAL_MODEL)),
    ))
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--final-k", type=int, default=30,
                        help="Final RRF cutoff to report in addition to the standard K=15 and K=30 metrics")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--chunks-dir", type=Path, default=ROOT / "preprocessing/data/chunks",
                        help="Chunk directory used to validate the selected corpus cache")
    parser.add_argument("--embedding-dir", type=Path,
                        default=ROOT / "preprocessing/data/embeddings/qwen3-8B-4bit",
                        help="Embedding cache directory for this corpus")
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "qwen3_embeddings"),
                        help="Qdrant collection containing this corpus")
    parser.add_argument("--rerun-completed", action="store_true",
                        help="Ignore matching completed checkpoints and recompute all selected queries")
    args = parser.parse_args()
    if args.final_k < 1:
        parser.error("--final-k must be positive")
    global FINAL_KS
    FINAL_KS = tuple(sorted({15, args.final_k, 30}))
    dataset_paths = [path.resolve() for path in args.dataset] if args.dataset else list(DEFAULT_DATASETS)
    datasets: list[tuple[Path, list[dict[str, Any]]]] = []
    identifiers: set[str] = set()
    for path in dataset_paths:
        rows = read_dataset(path)
        overlap = identifiers & {row["query_id"] for row in rows}
        if overlap:
            raise ValueError(f"Duplicate query IDs across input datasets: {sorted(overlap)}")
        identifiers.update(row["query_id"] for row in rows)
        datasets.append((path, rows))
    print(f"Validated {len(identifiers)} queries across {len(datasets)} dataset(s).", flush=True)

    allow_fallback = args.fallback_provider != "none"
    candidates = resolve_provider_chain(args.provider, allow_fallback=allow_fallback)
    if args.fallback_provider == "local" and args.provider != "local":
        candidates = [args.provider, "local"] if args.provider != "auto" else candidates
    local = LocalDecomposer(args.local_model) if ("local" in candidates) else None

    probes = {
        "openai": lambda: probe_openai(args.openai_model, args.timeout),
        "nvidia": lambda: probe_nvidia(args.nvidia_model, args.timeout),
        "gemini": lambda: probe_gemini(args.gemini_model, args.timeout),
    }
    provider: str | None = None
    for cand in candidates:
        if cand == "local":
            provider = "local"
            print(f"Selected local model {args.local_model} for the entire run.", flush=True)
            break
        ok, status = probes[cand]()
        print(f"{cand.upper()} startup check: {status}", flush=True)
        if ok:
            provider = cand
            print(f"Selected {cand} for the run.", flush=True)
            break
    if provider is None:
        parser.error(f"Requested provider {args.provider!r} is unavailable and --fallback-provider is none")
    run_provider = provider

    print("Loading validated corpus cache metadata...", flush=True)
    from retrieval import qdrant_setup
    from retrieval.search import Retriever

    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache(args.chunks_dir, args.embedding_dir)
    corpus_version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(args.collection, corpus_version)
    reports: list[dict[str, Any]] = []
    skipped = 0
    try:
        for _path, rows in datasets:
            for record in rows:
                output = args.output_dir / f"{record['query_id']}.json"
                signature = checkpoint_signature(record, corpus_version, args)
                cached = None if args.rerun_completed else load_checkpoint(output, record, signature)
                if cached is not None:
                    enrich_report_metrics(cached, record["gold_chunk_ids"])
                    save_checkpoint(output, cached)
                    reports.append(cached)
                    skipped += 1
                    if cached.get("decomposition_provider") == "local_after_nvidia_failure" or cached.get("run_provider") == "local":
                        provider = "local"
                    print(f"Skipping {record['query_id']}: matching completed checkpoint.", flush=True)
                    continue
                print(f"Processing {record['query_id']} ({record['dataset_filename']})", flush=True)
                report = run_record(
                    record, retriever, provider, args.nvidia_model, local, args.timeout,
                    openai_model=args.openai_model, gemini_model=args.gemini_model,
                    allow_fallback=allow_fallback,
                )
                report["run_provider"] = run_provider
                report["checkpoint_signature"] = signature
                report["checkpoint_status"] = "complete"
                reports.append(report)
                args.output_dir.mkdir(parents=True, exist_ok=True)
                save_checkpoint(output, report)
                used_base = str(report["decomposition_provider"]).split("_after_", 1)[0]
                if used_base in PROVIDER_ORDER and used_base != provider:
                    provider = used_base
    finally:
        retriever.close()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = [
        "# Runtime query decomposition and retrieval", "",
        f"Corpus version: `{corpus_version}`. Provider selection was made once for the run; a mid-run NVIDIA failure switches all remaining decompositions to the local fallback.", "",
        "Each original query alone was sent to the decomposition model. Gold IDs were loaded from the exact input row after decomposition and used only for retrieval scoring. Empty gold lists (for example, unanswerable or visual-only questions) remain in the reports; chunk Recall is N/A because its denominator is zero.", "",
        "| Dataset | Query ID | Gold | BM25@5 union Recall | Dense@20 union Recall | Candidate Recall | Chunk P@30 | Chunk R@30 | MRR@30 | DCG@30 | F1@30 | Provider |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        bm25 = report["candidate_retriever_metrics"]["bm25_at_5_union"]
        dense = report["candidate_retriever_metrics"]["dense_at_20_union"]
        ranked = report["chunk_metrics_at_30"]
        summary.append(
            f"| `{report['dataset_filename']}` | `{report['query_identifier']}` | {report['golden_chunk_count']} | "
            f"{format_metric(bm25['recall'])} | {format_metric(dense['recall'])} | "
            f"{format_metric(report['candidate_summary']['recall'])} | "
            f"{format_metric(ranked['precision'])} | {format_metric(ranked['recall'])} | "
            f"{format_metric(ranked['mrr'])} | {format_metric(ranked['dcg'])} | "
            f"{format_metric(ranked['f1'])} | {report['decomposition_provider']} |"
        )
    summary.extend([
        "",
        "BM25 and dense union recall combine unique chunks from each decomposed subquery's BM25@5 or dense@20 list. Chunk P@30 uses distinct returned chunks as the denominator; the verified gold evidence IDs define positive relevance, and chunks outside that set count as non-matches for these metrics. MRR@30 uses the first golden chunk's reciprocal rank; DCG@30 uses binary relevance and gain 1/log2(rank+1). Rows with zero golden chunks show N/A for label-dependent metrics. Reranking and answer generation are disabled.",
        "",
    ])
    summary_path = args.output_dir / "summary.md"
    summary_path.write_text("\n".join(summary), encoding="utf-8")
    print(f"Skipped {skipped} completed queries; wrote {len(reports)} total per-query reports and {summary_path}", flush=True)
if __name__ == "__main__":
    main()
