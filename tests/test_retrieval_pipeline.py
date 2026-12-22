from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from preprocessing import embeddings
from retrieval import qdrant_setup, search
from evals import evaluate_golden_retrieval
from evals.experiments import query_decomposition_rrf
from generation.local_answer import LocalAnswerer


class RetrievalPipelineTests(unittest.TestCase):
    def test_answer_claim_quotes_are_whitespace_normalized_and_invalid_claims_dropped(self):
        evidence = [{"chunk_id": "paper::s001::section::c000", "text": "A claim is supported\nby this exact passage."}]
        sources = [{"source_id": evidence[0]["chunk_id"]}]
        raw = json.dumps({"claims": [
            {"claim": "Supported.", "source_id": sources[0]["source_id"], "exact_quote": "supported by this exact passage."},
            {"claim": "Unsupported.", "source_id": sources[0]["source_id"], "exact_quote": "invented passage"},
        ], "answer": "Unsupported prose", "evidence_gap": None})
        answer, claims, rejected, gap = LocalAnswerer._validate_grounded_output(raw, evidence, sources)
        self.assertEqual(answer, f"Supported. [{sources[0]['source_id']}]")
        self.assertEqual(len(claims), 1)
        self.assertEqual(rejected[0]["reason"], "quote_not_found")
        self.assertIsNone(gap)

    def test_hierarchical_rrf_inspection_matches_fusion_scores_ranks_and_provenance(self):
        raw = {
            ("subquery_1", "bm25"): [{"chunk_id": "gold", "score": 9.0}, {"chunk_id": "other"}],
            ("subquery_1", "dense"): [{"chunk_id": "other", "score": 0.9}, {"chunk_id": "gold"}],
            ("subquery_2", "bm25"): [{"chunk_id": "gold"}],
            ("subquery_2", "dense"): [{"chunk_id": "gold"}],
        }
        bm25 = query_decomposition_rrf.rrf(
            [("subquery_1_bm25", raw[("subquery_1", "bm25")]),
             ("subquery_2_bm25", raw[("subquery_2", "bm25")])], 3,
        )
        dense = query_decomposition_rrf.rrf(
            [("subquery_1_dense", raw[("subquery_1", "dense")]),
             ("subquery_2_dense", raw[("subquery_2", "dense")])], 3,
        )
        final = query_decomposition_rrf.rrf(
            [("decomposed_bm25_rrf", bm25), ("decomposed_dense_rrf", dense)], 3,
        )

        rows = query_decomposition_rrf.inspection_rows("q1", raw, bm25, dense, final, {"gold"})
        gold = next(row for row in rows if row["chunk_id"] == "gold")
        expected_final = next(item for item in final if item["chunk_id"] == "gold")
        self.assertEqual(gold["original_bm25_ranks"], {"subquery_1_bm25": 1, "subquery_2_bm25": 1})
        self.assertEqual(gold["original_dense_ranks"], {"subquery_1_dense": 2, "subquery_2_dense": 1})
        self.assertEqual(len(gold["subquery_provenance"]), 4)
        self.assertEqual(gold["intermediate_bm25"]["rrf_score"], next(x for x in bm25 if x["chunk_id"] == "gold")["rrf_score"])
        self.assertEqual(gold["final_fusion"]["rank"], next(i for i, x in enumerate(final, 1) if x["chunk_id"] == "gold"))
        self.assertEqual(gold["final_fusion"]["rrf_score"], expected_final["rrf_score"])
        self.assertEqual(gold["final_fusion"]["contributions"], expected_final["rrf_contributions"])
        self.assertEqual(gold["gold_relevance_grade"], 1)

    def test_query_decomposition_runner_supports_variable_subquery_counts(self):
        experiment = {
            "query_id": "q-variable",
            "dataset": query_decomposition_rrf.CROSS_DATASET,
            "query": "original question",
            "subqueries": ["first subquery", "second subquery"],
            "selection_basis": {"prior_recall_at_15": 0.5},
        }

        def bm25(_retriever, query):
            return [{"chunk_id": f"{query}-bm25", "score": 0.7}]

        def dense(_retriever, query):
            return [{"chunk_id": f"{query}-dense", "score": 0.8}]

        with patch.object(query_decomposition_rrf, "raw_bm25_search", side_effect=bm25), \
             patch.object(query_decomposition_rrf, "raw_dense_search", side_effect=dense):
            report = query_decomposition_rrf.run_experiment(
                experiment,
                {"gold_chunk_ids": ["second subquery-bm25"]},
                object(),
                "test-version",
            )

        self.assertEqual(len(report["experiment_a"]["retrieval_lists"]), 6)
        self.assertEqual(len(report["experiment_a"]["subquery_analysis"]), 2)
        self.assertEqual(report["selection_basis"], {"prior_recall_at_15": 0.5})
        self.assertEqual(report["experiment_a"]["decomposed_candidate_summary"]["golden_found"], ["second subquery-bm25"])

    def test_embedding_chunk_loader_only_reads_chunk_files(self):
        with tempfile.TemporaryDirectory() as temp:
            chunk_dir = Path(temp)
            (chunk_dir / "paper_chunks.json").write_text(
                json.dumps({"chunks": [{"chunk_id": "chunk-1", "text": "chunk text"}]}),
                encoding="utf-8",
            )
            (chunk_dir / "metadata.json").write_text(
                json.dumps({"chunks": [{"chunk_id": "wrong-file", "text": "ignore me"}]}),
                encoding="utf-8",
            )

            with patch.object(embeddings, "CHUNKS_DIR", chunk_dir):
                chunks = embeddings.load_chunks()

        self.assertEqual(chunks, [{"chunk_id": "chunk-1", "text": "chunk text", "token_count": None}])

    def test_embedding_chunk_loader_rejects_duplicate_chunk_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            chunk_dir = Path(temp)
            (chunk_dir / "paper_chunks.json").write_text(
                json.dumps({"chunks": [
                    {"chunk_id": "duplicate-id", "text": "first"},
                    {"chunk_id": "duplicate-id", "text": "second"},
                ]}),
                encoding="utf-8",
            )

            with patch.object(embeddings, "CHUNKS_DIR", chunk_dir):
                with self.assertRaisesRegex(ValueError, "duplicate-id"):
                    embeddings.load_chunks()

    def test_embedding_cache_rejects_duplicate_ids_before_encoding(self):
        chunks = [
            {"chunk_id": "duplicate-id", "text": "first"},
            {"chunk_id": "duplicate-id", "text": "second"},
        ]
        encoder_called = False

        def encoder(_texts):
            nonlocal encoder_called
            encoder_called = True
            return np.zeros((2, 4), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "duplicate-id"):
            embeddings.encode_corpus(chunks, encoder, 4)
        self.assertFalse(encoder_called)

    def test_collection_setup_configures_bm25_text_index(self):
        class FakeClient:
            def __init__(self):
                self.index_calls = []

            def collection_exists(self, _collection_name):
                return False

            def create_collection(self, **_kwargs):
                pass

            def create_payload_index(self, **kwargs):
                self.index_calls.append(kwargs)

        client = FakeClient()
        qdrant_setup.ensure_collection(
            client,
            "test_collection",
            4096,
            qdrant_setup.models.Distance.COSINE,
        )

        text_index = next(call for call in client.index_calls if call["field_name"] == "text")
        self.assertEqual(text_index["field_schema"].tokenizer, qdrant_setup.models.TokenizerType.WORD)
        self.assertTrue(text_index["field_schema"].scoring)

    def test_embedding_cache_does_not_reencode_unchanged_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            paths = {
                "CACHE_DIR": cache,
                "EMBEDDINGS_FILE": cache / "embeddings.npy",
                "METADATA_FILE": cache / "metadata.json",
                "PROGRESS_FILE": cache / "progress.json",
                "PARTIAL_EMBEDDINGS_FILE": cache / "embeddings.partial.npy",
                "PARTIAL_METADATA_FILE": cache / "metadata.partial.json",
                "PENDING_BATCH_FILE": cache / "pending_batch.npz",
            }
            chunks = [{
                "chunk_id": "2005.11401::s000::introduction::c000",
                "text": "A reproducible evidence sentence.",
                "token_count": 5,
            }]
            encoded_texts = []

            def encoder(texts):
                encoded_texts.extend(texts)
                return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

            with patch.multiple(embeddings, **paths), patch.object(embeddings, "BATCH_SIZE", 1):
                first = embeddings.encode_corpus(chunks, encoder, 4)
                second = embeddings.encode_corpus(chunks, encoder, 4)

            self.assertEqual(first.shape, (1, 4))
            self.assertTrue(np.array_equal(first, second))
            self.assertEqual(encoded_texts, ["A reproducible evidence sentence."])

    def test_retrieval_filter_can_scope_to_a_document(self):
        retriever = object.__new__(search.Retriever)
        retriever.collection = "qwen3_embeddings"
        retriever.version = "version-123"

        query_filter = retriever._filter("2005.11401")

        self.assertEqual(len(query_filter.must), 2)
        self.assertEqual(query_filter.must[0].key, "corpus_version")
        self.assertEqual(query_filter.must[1].key, "document_id")
        self.assertEqual(query_filter.must[1].match.value, "2005.11401")

    def test_bm25_retrieval_returns_ranked_chunk_payload(self):
        payload = {
            "chunk_id": "2005.11401::s000::introduction::c000",
            "document_id": "2005.11401",
            "section_title": "Introduction",
            "text": "A passage relevant to the query.",
        }
        retriever = object.__new__(search.Retriever)
        retriever.collection = "qwen3_embeddings"
        retriever.version = "version-123"
        bodies = []
        retriever._query_text_api = lambda body: (bodies.append(body) or [{"id": "point-1", "score": 0.75, **payload}])

        with patch.object(search, "rerank", side_effect=lambda _query, candidates: candidates) as reranker:
            hits = retriever.search("what happened?", mode="bm25", limit=3, document_id="2005.11401")

        reranker.assert_called_once_with("what happened?", [{"id": "point-1", "score": 0.75, **payload}])
        self.assertEqual(hits[0]["chunk_id"], payload["chunk_id"])
        self.assertEqual(hits[0]["text"], payload["text"])
        self.assertEqual(hits[0]["score"], 0.75)
        self.assertEqual(bodies[0]["query"], {"text": "what happened?"})
        self.assertEqual(bodies[0]["filter"]["must"][1]["key"], "document_id")

    def test_hybrid_retrieval_fuses_dense_and_bm25_with_document_scope(self):
        retriever = object.__new__(search.Retriever)
        retriever.collection = "qwen3_embeddings"
        retriever.version = "version-123"
        retriever.encode_query = lambda _query: [0.1, 0.2]
        bodies = []
        retriever._query_text_api = lambda body: (bodies.append(body) or [])

        with patch.object(search, "rerank", side_effect=lambda _query, candidates: candidates) as reranker:
            retriever.search("what happened?", mode="hybrid", limit=5, document_id="2005.11401")

        reranker.assert_called_once_with("what happened?", [])
        self.assertEqual(bodies[0]["query"], {"fusion": "rrf"})
        self.assertEqual(len(bodies[0]["prefetch"]), 2)
        self.assertEqual(bodies[0]["prefetch"][0]["using"], "dense")
        self.assertEqual(bodies[0]["prefetch"][1]["query"], {"text": "what happened?"})
        self.assertEqual(bodies[0]["filter"]["must"][1]["match"]["value"], "2005.11401")

    def test_retrieval_can_rerank_a_deeper_pool_and_return_unique_papers(self):
        retriever = object.__new__(search.Retriever)
        retriever.collection = "qwen3_embeddings"
        retriever.version = "version-123"
        retriever.encode_query = lambda _query: [0.1, 0.2]
        bodies = []
        candidates = [
            {"id": "chunk-1", "document_id": "paper-a", "text": "first"},
            {"id": "chunk-2", "document_id": "paper-a", "text": "second"},
            {"id": "chunk-3", "document_id": "paper-b", "text": "third"},
        ]
        retriever._query_text_api = lambda body: (bodies.append(body) or candidates)

        with patch.object(search, "rerank", side_effect=lambda _query, items: items):
            hits = retriever.search(
                "compare these papers",
                mode="hybrid",
                limit=2,
                candidate_limit=3,
                unique_documents=True,
            )

        self.assertEqual(len(hits), 2)
        self.assertEqual([hit["document_id"] for hit in hits], ["paper-a", "paper-b"])
        self.assertEqual(bodies[0]["limit"], 3)
        self.assertEqual(bodies[0]["prefetch"][0]["limit"], 3)

    def test_retrieval_rejects_candidate_pool_smaller_than_result_k(self):
        retriever = object.__new__(search.Retriever)
        with self.assertRaisesRegex(ValueError, "candidate_limit must be at least limit"):
            retriever.search("question", limit=5, candidate_limit=4)

    def test_evaluation_counts_distinct_relevant_papers_not_duplicate_chunks(self):
        record = {
            "query_id": "cross_1",
            "relevant_doc_ids": ["arxiv:paper-a", "arxiv:paper-b"],
        }
        hits = [
            {"document_id": "paper-a"},
            {"document_id": "paper-a"},
            {"document_id": "paper-b"},
            {"document_id": "paper-b"},
            {"document_id": "paper-b"},
        ]

        result = evaluate_golden_retrieval.score_record(record, hits, 5)

        self.assertEqual(result["retrieved_paper_ids"], ["paper-a", "paper-b"])
        self.assertEqual(result["precision_at_k"], 2 / 5)
        self.assertEqual(result["recall_at_k"], 1.0)

    def test_evaluation_scores_verified_gold_chunk_ids_and_paper_ids(self):
        record = {
            "query_id": "single_1",
            "relevant_doc_ids": ["incorrect-legacy-value"],
            "gold_paper_ids": ["paper-a"],
            "gold_chunk_ids": ["paper-a::s001::results::c000", "paper-a::s002::discussion::c000"],
            "gold_chunk_annotation_status": "reviewed",
        }
        hits = [
            {"document_id": "paper-a", "chunk_id": "paper-a::s001::results::c000"},
            {"document_id": "paper-b", "chunk_id": "paper-b::s001::intro::c000"},
        ]

        result = evaluate_golden_retrieval.score_record(record, hits, 2)

        self.assertEqual(result["precision_at_k"], 0.5)
        self.assertEqual(result["recall_at_k"], 1.0)
        self.assertEqual(result["chunk_precision_at_k"], 0.5)
        self.assertEqual(result["chunk_recall_at_k"], 0.5)
        self.assertEqual(result["retrieved_chunk_ids"], [
            "paper-a::s001::results::c000",
            "paper-b::s001::intro::c000",
        ])

    def test_unreviewed_chunk_labels_are_not_scored(self):
        record = {
            "query_id": "single_2",
            "relevant_doc_ids": ["paper-a"],
            "gold_paper_ids": ["paper-a"],
            "gold_chunk_ids": None,
            "gold_chunk_annotation_status": "needs_manual_evidence_review",
        }

        result = evaluate_golden_retrieval.score_record(
            record,
            [{"document_id": "paper-a", "chunk_id": "paper-a::s001::intro::c000"}],
            1,
        )

        self.assertNotIn("chunk_precision_at_k", result)

    def test_unanswerable_evaluation_records_retrieval_without_relevance_scores(self):
        record = {
            "query_id": "no_evidence_1",
            "answerability": "unanswerable",
            "relevant_doc_ids": [],
        }

        result = evaluate_golden_retrieval.score_record(
            record,
            [{"document_id": "2005.11401", "text": "candidate"}],
            5,
        )

        self.assertTrue(result["retrieved_anything_at_k"])
        self.assertNotIn("precision_at_k", result)

    def test_evaluation_checkpoint_is_written_atomically_as_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            signature = {"mode": "hybrid", "k": 5}
            completed = {"dataset.jsonl::q1": {"query_id": "q1", "f1_at_k": 0.5}}

            evaluate_golden_retrieval.save_checkpoint(path, signature, completed)

            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["signature"], signature)
            self.assertEqual(saved["completed"], completed)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_qdrant_setup_honors_rag_chunks_dir_env_override(self):
        with tempfile.TemporaryDirectory() as temp:
            chunk_dir = Path(temp)
            (chunk_dir / "2005.11401_chunks.json").write_text(
                json.dumps({
                    "document_id": "2005.11401",
                    "chunks": [{"chunk_id": "2005.11401::s000::abstract::c000", "text": "hello world"}],
                }),
                encoding="utf-8",
            )
            with patch.dict("os.environ", {"RAG_CHUNKS_DIR": str(chunk_dir)}, clear=False):
                loaded = qdrant_setup.load_chunks()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["chunk_id"], "2005.11401::s000::abstract::c000")

    def test_run_rag_decompose_unpacks_validated_subqueries(self):
        from unittest.mock import MagicMock
        from evals.experiments import decomposed_retrieval_pipeline as drp
        from retrieval import multimodal_rag

        fake_subqueries = [
            {"subquery": "first sub", "expand": False, "reason": "precise", "expanded_query": None},
            {"subquery": "second sub", "expand": True, "reason": "broad", "expanded_query": "second sub expanded"},
        ]
        fake_retriever = MagicMock()
        fake_retriever.encoder = None
        fake_retriever.search.side_effect = [
            [{"chunk_id": "c1", "document_id": "2005.11401", "text": "evidence 1"}],
            [{"chunk_id": "c2", "document_id": "2310.11511", "text": "evidence 2"}],
        ]
        with (
            patch.object(drp, "generate_validated", return_value=(fake_subqueries, {"validation_status": "valid"})),
            patch.object(multimodal_rag.qdrant_setup, "load_and_validate_cache", return_value=([], np.zeros((0, 4)), {})),
            patch.object(multimodal_rag.qdrant_setup, "corpus_version", return_value="ver123"),
            patch.object(multimodal_rag, "_get_text_retriever", return_value=fake_retriever),
        ):
            result = multimodal_rag.run_rag(
                "Compare X and Y",
                mode="text",
                text_mode="hybrid",
                generate=False,
                decompose_query=True,
                decomposition_provider="nvidia",
                log=False,
            )

        self.assertEqual(result["query_decomposition"]["retrieval_queries"], ["first sub", "second sub expanded"])
        self.assertEqual(result["query_decomposition"]["validation_status"], "valid")
        self.assertEqual(fake_retriever.search.call_count, 2)

    def test_rerank_preserves_logit_and_sigmoid_without_mutating_inputs(self):
        from unittest.mock import MagicMock

        fake_model = MagicMock()
        fake_model.device.type = "cuda"
        fake_model.predict.return_value = [-1000.0, 2.0, 0.0]

        inputs = [
            {"chunk_id": "c_low", "score": 0.91, "text": "irrelevant"},
            {"chunk_id": "c_high", "score": 0.42, "text": "best match"},
            {"chunk_id": "c_mid", "score": 0.65, "text": "borderline"},
        ]
        with patch.object(search, "_load_reranker", return_value=fake_model):
            ranked = search.rerank("test query", inputs)

        self.assertEqual([r["chunk_id"] for r in ranked], ["c_high", "c_mid", "c_low"])
        self.assertEqual(ranked[0]["score"], 0.42)
        self.assertAlmostEqual(ranked[0]["rerank_score"], 2.0)
        self.assertAlmostEqual(ranked[0]["rerank_prob"], 1.0 / (1.0 + np.exp(-2.0)), places=6)
        self.assertAlmostEqual(ranked[1]["rerank_score"], 0.0)
        self.assertAlmostEqual(ranked[1]["rerank_prob"], 0.5, places=6)
        self.assertAlmostEqual(ranked[2]["rerank_score"], -1000.0)
        self.assertEqual(ranked[2]["rerank_prob"], 0.0)
        self.assertNotIn("rerank_score", inputs[0])

    def test_decomposition_auto_cascades_openai_nvidia_gemini_local(self):
        from evals.experiments import decomposed_retrieval_pipeline as drp

        valid_payload = {
            "subqueries": [
                {"subquery": "sub 1", "expand": False, "reason": "ok", "expanded_query": None},
                {"subquery": "sub 2", "expand": False, "reason": "ok", "expanded_query": None},
            ]
        }
        env = {
            "OPENAI_API_KEY": "sk-test",
            "NVIDIA_API_KEY": "nvapi-test",
            "GEMINI_API_KEY": "gem-test",
        }
        with patch.dict("os.environ", env, clear=True):
            chain = drp.resolve_provider_chain("auto")
            self.assertEqual(chain, ["openai", "nvidia", "gemini", "local"])

            with (
                patch.object(drp, "openai_generate", side_effect=RuntimeError("openai 503")),
                patch.object(drp, "nvidia_generate", side_effect=RuntimeError("nvidia 429")),
                patch.object(drp, "gemini_generate", return_value=valid_payload) as gem_mock,
            ):
                rows, used_label, used_model, validation, failures = drp.decompose_with_chain(
                    query="Compare Self-RAG and CRAG",
                    providers=chain,
                    models_by_provider={
                        "openai": "gpt-4o-mini",
                        "nvidia": "nvidia/nemotron-3.5-bolt-e4b",
                        "gemini": "gemini-3.8-flash",
                        "local": "Qwen/Qwen3-VL-2B-Instruct",
                    },
                    local=None,
                    timeout=5.0,
                )
        self.assertEqual(len(rows), 2)
        self.assertEqual(used_label, "gemini_after_openai_failure")
        self.assertEqual(used_model, "gemini-3.8-flash")
        self.assertEqual(validation["validation_status"], "valid")
        self.assertEqual([f["provider"] for f in failures], ["openai", "nvidia"])
        gem_mock.assert_called_once()

    def test_local_answerer_auto_cascades_openai_nvidia_gemini_local(self):
        evidence = [{"chunk_id": "2005.11401::s000::abstract::c000", "text": "RAG combines parametric and non-parametric memory."}]
        grounded_json = json.dumps({
            "claims": [{
                "claim": "RAG combines memories.",
                "source_id": "2005.11401::s000::abstract::c000",
                "exact_quote": "combines parametric and non-parametric memory.",
            }],
            "answer": "RAG combines memories. [2005.11401::s000::abstract::c000]",
            "evidence_gap": None,
        })
        env = {
            "OPENAI_API_KEY": "sk-test",
            "NVIDIA_API_KEY": "nvapi-test",
            "GEMINI_API_KEY": "gem-test",
        }
        answerer = LocalAnswerer(provider="auto")
        with (
            patch.dict("os.environ", env, clear=True),
            patch.object(answerer, "_openai", side_effect=RuntimeError("openai unavailable")),
            patch.object(answerer, "_nvidia", side_effect=RuntimeError("nvidia unavailable")),
            patch.object(answerer, "_gemini", return_value=(grounded_json, "gemini-3.8-flash", 0)),
        ):
            res = answerer.answer("What does RAG combine?", evidence)

        self.assertEqual(res["generation_provider"], "gemini")
        self.assertEqual(
            [item["provider"] for item in res["generation_provider_fallbacks"]],
            ["openai", "nvidia"],
        )
        self.assertIn("[2005.11401::s000::abstract::c000]", res["answer"])


if __name__ == "__main__":
    unittest.main()
