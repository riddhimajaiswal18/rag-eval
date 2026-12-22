#!/usr/bin/env python3
"""Keep the RAG pipeline process alive so model weights can be reused across queries."""
from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_REQUEST_BYTES = 1_000_000
SECRET_ENV_VARS = ("QDRANT_API_KEY", "OPENAI_API_KEY", "NVIDIA_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
ALLOWED_FIELDS = {
    "query", "top_k", "text_top_k", "visual_top_k", "fused_top_k",
    "dense_candidate_limit", "bm25_candidate_limit", "decompose_query", "decomposition_model",
    "decomposition_provider", "mode", "text_mode",
    "generate", "answer_model", "answer_provider", "stream",
}


class QueryHandler(BaseHTTPRequestHandler):
    server_version = "RagAndEval/1.0"

    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_error(404, "Use GET /health or POST /query")
            return
        payload = json.dumps({"status": "ok"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        if self.path != "/query":
            self.send_error(404, "Use POST /query")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValueError(f"Request body must be between 1 and {MAX_REQUEST_BYTES} bytes")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or set(body) - ALLOWED_FIELDS:
                raise ValueError("Request must be a JSON object containing only supported query fields")
            if not isinstance(body.get("query"), str) or not body["query"].strip():
                raise ValueError("query must be a non-empty string")
            print("Processing RAG query; the first query may load model weights.", flush=True)
            streaming = bool(body.pop("stream", False))
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                def send_event(name: str, value: Any) -> None:
                    encoded = json.dumps(value, ensure_ascii=False)
                    self.wfile.write(f"event: {name}\ndata: {encoded}\n\n".encode("utf-8"))
                    self.wfile.flush()
                try:
                    result = run_rag(**body, on_answer_token=lambda token: send_event("token", token))
                    send_event("result", result)
                except Exception as exc:
                    message = _redact_secrets(str(exc))
                    print(f"RAG query failed (stream): {type(exc).__name__}: {message}", flush=True)
                    send_event("error", message)
                return
            result = run_rag(**body)
            payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            message = _redact_secrets(str(exc))
            print(f"Rejected RAG query (400): {message}", flush=True)
            self._write_error(400, message)
        except Exception as exc:
            message = _redact_secrets(str(exc))
            print(f"RAG query failed (500): {type(exc).__name__}: {message}", flush=True)
            self._write_error(500, message)

    def _write_error(self, code: int, message: str) -> None:
        payload = json.dumps({"error": message}, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}", flush=True)


def _redact_secrets(message: str) -> str:
    for name in SECRET_ENV_VARS:
        value = os.getenv(name)
        if value:
            message = message.replace(value, "[REDACTED]")
            stripped_value = value.strip()
            if stripped_value:
                message = message.replace(stripped_value, "[REDACTED]")
    return message


def main() -> None:
    global run_rag
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1",
                        help="Loopback address only; default: 127.0.0.1.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    required_settings = ("QDRANT_URL", "QDRANT_API_KEY")
    missing = [name for name in required_settings if not os.getenv(name, "").strip()]
    if missing:
        parser.error(
            f"Missing Qdrant environment settings: {', '.join(missing)}. "
            "Set them in this PowerShell window before starting the server; .env files are not loaded."
        )
    for name in required_settings:
        os.environ[name] = os.environ[name].strip()

    print("Loading the RAG request pipeline; model weights load when the first query arrives.", flush=True)
    from retrieval.multimodal_rag import run_rag
    print("RAG request pipeline loaded.", flush=True)
    print(f"Starting persistent RAG server at http://{args.host}:{args.port}...", flush=True)
    server = HTTPServer((args.host, args.port), QueryHandler)
    print(f"Persistent RAG server ready at http://{args.host}:{args.port}/", flush=True)
    print(f"Health check: http://{args.host}:{args.port}/health", flush=True)
    print("Keep this process running; stop it with Ctrl+C.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping persistent RAG server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
