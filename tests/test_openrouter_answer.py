import json
import unittest
from unittest.mock import Mock, patch

from generation.local_answer import LocalAnswerer, DEFAULT_OPENROUTER_MODEL


class OpenRouterAnswerTests(unittest.TestCase):
    def test_free_model_sends_all_evidence_once_and_resolves_references(self):
        evidence = [{"chunk_id": f"paper::{i}", "text": f"Evidence sentence {i}."}
                    for i in range(25)]
        content = json.dumps({"claims": [{"claim": "A supported claim.",
                                         "source_id": "E25", "quote_index": 1}],
                              "evidence_gap": None})
        response = Mock(is_error=False)
        response.json.return_value = {"choices": [{"message": {"content": content}}]}
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}, clear=True), \
                patch("generation.local_answer.httpx.post", return_value=response) as post:
            result = LocalAnswerer(provider="openrouter", reference_quotes=True).answer("Question", evidence)
        post.assert_called_once()
        request = post.call_args.kwargs["json"]
        self.assertEqual(request["model"], DEFAULT_OPENROUTER_MODEL)
        self.assertIn("Question", request["messages"][1]["content"])
        self.assertIn("Evidence sentence 24.", request["messages"][1]["content"])
        self.assertEqual(result["claims"][0]["source_id"], "paper::24")

    def test_paid_model_is_rejected_before_request(self):
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}, clear=True), \
                patch("generation.local_answer.httpx.post") as post:
            with self.assertRaises(ValueError):
                LocalAnswerer("qwen/model", provider="openrouter")._openrouter("Question")
        post.assert_not_called()

    def test_length_failure_reports_configured_budget(self):
        response = Mock(is_error=False)
        response.json.return_value = {"choices": [{"finish_reason": "length",
                                                    "message": {"content": None}}]}
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}, clear=True), \
                patch("generation.local_answer.httpx.post", return_value=response) as post:
            with self.assertRaisesRegex(RuntimeError, "2048 tokens"):
                LocalAnswerer(provider="openrouter", max_new_tokens=2048)._openrouter("Question")
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 2048)

    def test_optional_reasoning_disable_is_sent(self):
        response = Mock(is_error=False)
        response.json.return_value = {"choices": [{"finish_reason": "stop",
                                                    "message": {"content": "{}"}}]}
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}, clear=True), \
                patch("generation.local_answer.httpx.post", return_value=response) as post:
            LocalAnswerer(provider="openrouter", openrouter_no_reasoning=True)._openrouter("Question")
        self.assertEqual(post.call_args.kwargs["json"]["reasoning"], {"enabled": False})

    def test_invalid_json_is_repaired_with_original_evidence(self):
        valid = json.dumps({"claims": [{"claim": "A supported claim.", "source_id": "E1",
                                        "quote_index": 1}], "evidence_gap": None})
        with patch.object(LocalAnswerer, "_openrouter", side_effect=[
                ('{"claims" broken', DEFAULT_OPENROUTER_MODEL), (valid, DEFAULT_OPENROUTER_MODEL)]) as generate:
            result = LocalAnswerer(provider="openrouter", reference_quotes=True).answer(
                "Question", [{"chunk_id": "c1", "text": "Supporting sentence."}])
        self.assertEqual(result["generation_validation_status"], "valid")
        self.assertEqual(result["generation_json_repair_attempts"], 1)
        self.assertIn("Supporting sentence.", generate.call_args.args[0])
        self.assertEqual(result["claims"][0]["source_id"], "c1")

    def test_invalid_json_stops_after_three_repairs(self):
        with patch.object(LocalAnswerer, "_openrouter", return_value=("{", DEFAULT_OPENROUTER_MODEL)) as generate:
            result = LocalAnswerer(provider="openrouter", reference_quotes=True).answer(
                "Question", [{"chunk_id": "c1", "text": "Supporting sentence."}])
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(result["generation_validation_status"], "invalid_json")
        self.assertEqual(result["generation_raw_output"], "{")


if __name__ == "__main__":
    unittest.main()
