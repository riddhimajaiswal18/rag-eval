import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from evals.answer_checks.run_research_questions import ResearchAnswerRouter, safe_provider_error, save_json
from generation.local_answer import GroqRequestTooLarge, LocalAnswerer, _from_pretrained_cache_first


class ResearchCheckpointTests(unittest.TestCase):
    def test_groq_retries_json_object_failure_as_text(self):
        failed = Mock(status_code=400, is_error=True)
        failed.json.return_value = {"error": {"code": "json_validate_failed"}}
        success = Mock(status_code=200, is_error=False)
        success.json.return_value = {"choices": [{"message": {"content": '{"claims":[],"evidence_gap":"Gap"}'}}]}
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True), \
                patch("generation.local_answer.httpx.post", side_effect=[failed, failed, success]) as post:
            LocalAnswerer(provider="groq")._groq("Question", use_references=True)
        requests = [c.kwargs["json"] for c in post.call_args_list]
        self.assertEqual([r["response_format"]["type"] for r in requests], ["json_schema", "json_object", "text"])
        self.assertEqual(requests[0]["reasoning_effort"], "low")
        self.assertFalse(requests[0]["include_reasoning"])

    def test_groq_reuses_successful_batch_checkpoint(self):
        evidence = [{"chunk_id": "c1", "text": "A sentence."}]
        batch = {"generation_validation_status": "valid", "generation_model": "groq-model",
                 "claims": [{"claim": "A claim", "source_id": "c1", "exact_quote": "A sentence."}]}
        final = json.dumps({"claims": [{"claim": "A claim", "source_id": "E1", "quote_index": 1}],
                            "evidence_gap": None})
        answerer = LocalAnswerer(provider="groq", reference_quotes=True)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(answerer, "answer", return_value=batch) as generate, \
                patch.object(answerer, "_groq", return_value=(final, "groq-model")):
            answerer.answer_groq_batched("Question", evidence, Path(directory))
            result = answerer.answer_groq_batched("Question", evidence, Path(directory))
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(result["claims"][0]["source_id"], "c1")

    def test_groq_retries_schema_failure_in_json_object_mode(self):
        failed = Mock(status_code=400, is_error=True)
        failed.json.return_value = {"error": {"code": "json_validate_failed"}}
        success = Mock(status_code=200, is_error=False)
        success.json.return_value = {"choices": [{"message": {"content": '{"claims":[],"evidence_gap":"No evidence"}'}}]}
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True), \
                patch("generation.local_answer.httpx.post", side_effect=[failed, success]) as post:
            answerer = LocalAnswerer(provider="groq", reference_quotes=True)
            answer, _ = answerer._groq("Question", use_references=True)
        self.assertIn("evidence_gap", answer)
        self.assertEqual(post.call_args_list[0].kwargs["json"]["response_format"]["type"], "json_schema")
        self.assertEqual(post.call_args_list[1].kwargs["json"]["response_format"]["type"], "json_object")

    def test_groq_batch_splits_413_and_preserves_all_chunks(self):
        evidence = [{"chunk_id": f"c{i}", "text": f"Sentence {i}."} for i in range(5)]
        answerer = LocalAnswerer(provider="groq", reference_quotes=True)

        def generate(query, items, **kwargs):
            if len(items) > 2:
                raise GroqRequestTooLarge("too large")
            return {"generation_validation_status": "valid", "claims": [
                {"claim": item["text"], "source_id": item["chunk_id"], "exact_quote": item["text"]}
                for item in items]}

        final = json.dumps({"claims": [{"claim": "First", "source_id": "E1", "quote_index": 1}],
                            "evidence_gap": None})
        with patch.object(answerer, "answer", side_effect=generate), \
                patch.object(answerer, "_groq", return_value=(final, "groq-model")):
            result = answerer.answer_groq_batched("Question", evidence)
        ids = [cid for batch in result["generation_batches"] for cid in batch["chunk_ids"]]
        self.assertEqual(ids, [item["chunk_id"] for item in evidence])
        self.assertEqual(result["claims"][0]["source_id"], "c0")
        self.assertEqual(result["generation_validation_status"], "valid")

    def test_groq_413_is_preserved_for_batching(self):
        response = Mock(status_code=413, is_error=True, text="too large")
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True), \
                patch("generation.local_answer.httpx.post", return_value=response):
            with self.assertRaises(GroqRequestTooLarge):
                LocalAnswerer(provider="groq", reference_quotes=True).answer(
                    "Question", [{"chunk_id": "c1", "text": "Sentence."}])

    def test_groq_strict_schema_and_reference_resolution(self):
        evidence = [{"chunk_id": "paper::chunk", "text": "A supporting sentence."}]
        raw = json.dumps({"claims": [{"claim": "A claim", "source_id": "E1", "quote_index": 1}],
                          "evidence_gap": None})
        response = Mock(is_error=False)
        response.json.return_value = {"choices": [{"message": {"content": raw}}]}
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True), \
                patch("generation.local_answer.httpx.post", return_value=response) as post:
            result = LocalAnswerer(provider="groq", reference_quotes=True).answer("Question", evidence)
        request = post.call_args.kwargs["json"]
        self.assertEqual(request["model"], "openai/gpt-oss-120b")
        self.assertTrue(request["response_format"]["json_schema"]["strict"])
        self.assertEqual(result["generation_provider"], "groq")
        self.assertEqual(result["claims"][0]["exact_quote"], "A supporting sentence.")
        self.assertIn("[paper::chunk]", result["answer"])

    def test_nvidia_bolt_disables_thinking(self):
        response = Mock(is_error=False)
        response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "test-key", "NVIDIA_REQUEST_TIMEOUT_SECONDS": "30"}, clear=True), \
                patch("generation.local_answer.httpx.post", return_value=response) as post:
            answerer = LocalAnswerer("nvidia/nemotron-3.5-bolt-e4b", provider="nvidia")
            answer, _ = answerer._nvidia("Question")
        self.assertEqual(answer, "ok")
        self.assertEqual(post.call_args.kwargs["json"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(post.call_args.kwargs["timeout"], 30)

    def test_provider_errors_redact_credentials(self):
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "secret-value"}, clear=True):
            message = safe_provider_error(RuntimeError("NVIDIA HTTP 401 Bearer secret-value"))
        self.assertIn("HTTP 401", message)
        self.assertNotIn("secret-value", message)

    def test_numbered_evidence_resolves_to_original_quote_and_id(self):
        evidence = [{"chunk_id": "paper::chunk", "text": "First sentence. Second sentence!"}]
        answerer = LocalAnswerer(provider="local", local_reference_quotes=True)
        raw = json.dumps({"claims": [{"claim": "Second claim", "source_id": "E1", "quote_index": 2}],
                          "evidence_gap": None})
        with patch.object(answerer, "_local", return_value=(raw, "qwen", 0, 10, None)) as generate:
            result = answerer.answer("Question", evidence, offload_local=False)
        self.assertIn("2. Second sentence!", generate.call_args.args[0])
        self.assertEqual(result["claims"][0]["exact_quote"], "Second sentence!")
        self.assertEqual(result["answer"], "Second claim [paper::chunk]")

    def test_unknown_numbered_reference_is_not_accepted(self):
        evidence = [{"chunk_id": "c1", "text": "A sentence."}]
        answerer = LocalAnswerer(provider="local", local_reference_quotes=True)
        raw = json.dumps({"claims": [{"claim": "Invented", "source_id": "E9", "quote_index": 1}]})
        with patch.object(answerer, "_local", return_value=(raw, "qwen", 0, 10, None)):
            result = answerer.answer("Question", evidence, offload_local=False)
        self.assertEqual(result["generation_validation_status"], "invalid_json")
        self.assertEqual(result["claims"], [])

    def test_cloud_failure_switches_to_local_for_remaining_questions(self):
        instances = {}

        def factory(model, provider, **kwargs):
            answerer = Mock(last_raw_output="bad output", last_model="cloud-model")
            if provider == "nvidia":
                answerer.answer.side_effect = RuntimeError("unavailable")
            else:
                answerer.answer.return_value = {"generation_provider": "local", "generation_model": model,
                                                "generation_validation_status": "valid"}
            instances[provider] = answerer
            return answerer

        with patch.dict("os.environ", {}, clear=True):
            router = ResearchAnswerRouter("nvidia-first", "qwen", factory)
            first = router.answer("q1", [])
            second = router.answer("q2", [])
        self.assertEqual(first["generation_attempts"][0]["raw_output"], "bad output")
        self.assertEqual(second["generation_model"], "qwen")
        self.assertEqual(instances["nvidia"].answer.call_count, 1)
        self.assertEqual(instances["local"].answer.call_count, 2)

    def test_failed_local_keeps_last_raw_output(self):
        answerer = LocalAnswerer(provider="local")
        broken = ('{"claims":', "qwen", 0, 10, None)
        with patch.object(answerer, "_local", return_value=broken):
            result = answerer.answer("Question", [], offload_local=False)
        self.assertEqual(result["generation_raw_output"], '{"claims":')

    def test_partial_json_recovers_only_complete_quote_checked_claims(self):
        evidence = [{"chunk_id": "c1", "text": "A supporting quote."}]
        broken = ('{"claims":[{"claim":"Supported","source_id":"c1",'
                  '"exact_quote":"A supporting quote."},{"claim":"unfinished')
        answerer = LocalAnswerer(provider="local")
        with patch.object(answerer, "_local", return_value=(broken, "qwen", 0, 10, None)) as generate:
            result = answerer.answer("Question", evidence, offload_local=False)
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(result["generation_validation_status"], "partial_json")
        self.assertEqual(result["answer"], "Supported [c1]")
        self.assertEqual(len(result["claims"]), 1)

    def test_local_answer_exhausted_json_retries_returns_failure_status(self):
        answerer = LocalAnswerer(provider="local")
        broken = ('{"claims":[{"claim":"unfinished', "qwen", 0, 10, None)
        with patch.object(answerer, "_local", return_value=broken) as generate:
            result = answerer.answer("Question", [], offload_local=False)
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(result["generation_json_repair_attempts"], 3)
        self.assertEqual(result["generation_validation_status"], "invalid_json")
        self.assertEqual(result["claims"], [])

    def test_pretrained_uses_local_files_without_hub_when_cached(self):
        loader = Mock()
        self.assertIs(_from_pretrained_cache_first(loader, "model", option=True),
                      loader.from_pretrained.return_value)
        loader.from_pretrained.assert_called_once_with("model", local_files_only=True, option=True)

    def test_pretrained_falls_back_for_missing_cache(self):
        loader = Mock()
        loader.from_pretrained.side_effect = [OSError("missing"), "loaded"]
        self.assertEqual(_from_pretrained_cache_first(loader, "model"), "loaded")
        self.assertEqual(loader.from_pretrained.call_args_list,
                         [call("model", local_files_only=True), call("model")])

    def test_existing_gpu_model_is_reused(self):
        answerer = LocalAnswerer(provider="local")
        answerer.local_model = SimpleNamespace(hf_device_map={"first": "cpu", "last": 0})
        with patch("generation.local_answer._from_pretrained_cache_first") as loader:
            answerer._load_local("model")
        loader.assert_not_called()

    def test_local_answer_repairs_invalid_json_without_offloading(self):
        evidence = [{"chunk_id": "c1", "text": "The source supports this claim."}]
        valid = json.dumps({"claims": [{"claim": "A supported claim", "source_id": "c1",
                                        "exact_quote": "The source supports this claim."}],
                            "evidence_gap": None})
        answerer = LocalAnswerer(provider="local")
        with patch.object(answerer, "_local", side_effect=[
            ('{"claims":[{"claim":"unfinished', "qwen", 0, 10, None),
            (valid, "qwen", 0, 10, None),
        ]) as generate, patch.object(answerer, "_offload_local") as offload:
            result = answerer.answer("Question", evidence, offload_local=False)
        self.assertEqual(generate.call_count, 2)
        offload.assert_not_called()
        self.assertIn("[c1]", result["answer"])

    def test_checkpoint_replaces_existing_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "_checkpoints" / "q1.json"
            save_json(path, {"stage": "retrieval"})
            save_json(path, {"stage": "reranking"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"stage": "reranking"})
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_release_uses_rerank_cache_key(self):
        from retrieval import multimodal_rag

        model = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        moved = []
        model.to = moved.append
        with patch.object(multimodal_rag, "_load_reranker") as loader:
            loader.cache_info.return_value = SimpleNamespace(currsize=1)
            loader.return_value = model
            with patch("torch.cuda.is_available", return_value=False):
                multimodal_rag._release_text_models(SimpleNamespace(encoder=None))
            loader.assert_called_once_with(
                multimodal_rag.RERANKER_MODEL, multimodal_rag.RERANKER_MAX_LENGTH)
        self.assertEqual(moved, ["cpu"])


if __name__ == "__main__":
    unittest.main()
