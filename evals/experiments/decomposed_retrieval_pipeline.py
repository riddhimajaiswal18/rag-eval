"""Run selective query decomposition and retrieval over complete v3 query sets.

The decomposition prompt receives only the original query. Golden labels are
read after generation and are used only for retrieval metrics.
"""
from __future__ import annotations

import argparse
import json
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
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
BM25_K = 5
DENSE_K = 20
RRF_K = 15
FINAL_KS = (15, 30)
DECOMPOSITION_MAX_NEW_TOKENS = 800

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


def nvidia_generate(query: str, model: str, timeout: float) -> dict[str, Any]:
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
                {"role": "user", "content": json.dumps({"query": query}, ensure_ascii=False)},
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

    def generate(self, query: str) -> dict[str, Any]:
        import torch
        import gc

        self._load()
        if next(self.model.parameters()).device.type != "cuda":
            self.model.to("cuda")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"query": query}, ensure_ascii=False)},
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


def decompose(query: str, provider: str, nvidia_model: str, local: LocalDecomposer,
              timeout: float, retriever: Retriever) -> tuple[list[dict[str, Any]], str]:
    if provider == "nvidia":
        try:
            rows = validate_decomposition(nvidia_generate(query, nvidia_model, timeout))
            return rows, "nvidia"
        except Exception as exc:
            if local is None:
                raise
            print(f"NVIDIA failed; switching the rest of this run to local ({type(exc).__name__}).", flush=True)
            offload_retriever_encoder(retriever)
            rows = validate_decomposition(local.generate(query))
            return rows, "local_after_nvidia_failure"
    offload_retriever_encoder(retriever)
    rows = validate_decomposition(local.generate(query))
    return rows, "local"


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
        if not isinstance(gold, list) or not gold or any(not isinstance(cid, str) or not cid for cid in gold):
            raise ValueError(f"{path.name}:{line_no} has no valid gold_chunk_ids list")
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


def run_record(record: dict[str, Any], retriever: Retriever, provider: str,
               nvidia_model: str, local: LocalDecomposer, timeout: float) -> dict[str, Any]:
    query = record["query"]
    decomposed, used_provider = decompose(query, provider, nvidia_model, local, timeout, retriever)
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
            "recall": len(retrieved_gold) / len(gold),
        }
    return {
        "query_identifier": record["query_id"],
        "dataset_filename": record["dataset_filename"],
        "label_source": f"{record['dataset_filename']} exact query_id={record['query_id']} row, field=gold_chunk_ids",
        "dataset_version": record.get("dataset_version"),
        "original_query": query,
        "decomposition_provider": used_provider,
        "decomposition": {"subqueries": decomposed},
        "gold_chunk_ids": record["gold_chunk_ids"],
        "golden_chunk_count": len(gold),
        "candidate_summary": {
            "unique_candidate_count": len(unique_candidates),
            "golden_found": sorted(found),
            "golden_missed": sorted(gold - found),
            "recall": len(found) / len(gold),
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
    }


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", type=Path,
                        help="JSONL dataset; repeat to process multiple files (defaults to both v3 datasets)")
    parser.add_argument("--provider", choices=("nvidia", "local"), default="nvidia",
                        help="Choose once for the run; NVIDIA is preflighted once before processing")
    parser.add_argument("--fallback-provider", choices=("local", "none"), default="local",
                        help="Whole-run fallback if NVIDIA is unavailable at startup or during the batch")
    parser.add_argument("--nvidia-model", default=os.getenv("NVIDIA_DECOMPOSITION_MODEL", DEFAULT_NVIDIA_MODEL))
    parser.add_argument("--local-model", default=os.getenv("QUERY_DECOMPOSITION_LOCAL_MODEL",
                                                              os.getenv("GENERATION_MODEL", DEFAULT_LOCAL_MODEL)))
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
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

    provider = args.provider
    local = LocalDecomposer(args.local_model) if args.fallback_provider == "local" or provider == "local" else None
    if provider == "nvidia":
        ok, status = probe_nvidia(args.nvidia_model, args.timeout)
        print(f"NVIDIA startup check: {status}", flush=True)
        if not ok:
            if args.fallback_provider == "local":
                provider = "local"
                print(f"Selected local model {args.local_model} for the entire run.", flush=True)
            else:
                parser.error("NVIDIA is unavailable and --fallback-provider is none")
    else:
        print(f"Selected local model {args.local_model} for the entire run.", flush=True)

    print("Loading validated corpus cache metadata...", flush=True)
    from retrieval import qdrant_setup
    from retrieval.search import Retriever

    chunks, _vectors, metadata = qdrant_setup.load_and_validate_cache()
    corpus_version = qdrant_setup.corpus_version(chunks, metadata)
    retriever = Retriever(qdrant_setup.collection_name_for(), corpus_version)
    reports: list[dict[str, Any]] = []
    try:
        for _path, rows in datasets:
            for record in rows:
                print(f"Processing {record['query_id']} ({record['dataset_filename']})", flush=True)
                report = run_record(record, retriever, provider, args.nvidia_model, local, args.timeout)
                reports.append(report)
                args.output_dir.mkdir(parents=True, exist_ok=True)
                output = args.output_dir / f"{report['query_identifier']}.json"
                output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                if report["decomposition_provider"] == "local_after_nvidia_failure":
                    provider = "local"
    finally:
        retriever.close()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for report in reports:
        output = args.output_dir / f"{report['query_identifier']}.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        json.loads(output.read_text(encoding="utf-8"))
    summary = [
        "# Runtime query decomposition and retrieval", "",
        f"Corpus version: `{corpus_version}`. Provider selection was made once for the run; a mid-run NVIDIA failure switches all remaining decompositions to the local fallback.", "",
        "Each original query alone was sent to the decomposition model. Gold IDs were loaded from the exact input row after decomposition and used only for retrieval scoring.", "",
        "| Dataset | Query ID | Gold chunks | Candidate Recall | Recall@15 | Recall@30 | Provider |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        summary.append(
            f"| `{report['dataset_filename']}` | `{report['query_identifier']}` | {report['golden_chunk_count']} | "
            f"{report['candidate_summary']['recall']:.3f} | {report['recall_at_15']['recall']:.3f} | "
            f"{report['recall_at_30']['recall']:.3f} | {report['decomposition_provider']} |"
        )
    summary.extend(["", "Precision and answer quality are not measured: non-golden candidates are unjudged, reranking is disabled, and this pipeline does not generate answers.", ""])
    summary_path = args.output_dir / "summary.md"
    summary_path.write_text("\n".join(summary), encoding="utf-8")
    print(f"Wrote {len(reports)} per-query reports and {summary_path}", flush=True)
if __name__ == "__main__":
    main()
