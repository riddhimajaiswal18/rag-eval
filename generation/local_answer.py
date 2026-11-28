"""Local multimodal answer generation over retrieved chunks and image crops."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"


class LocalAnswerer:
    def __init__(self, model_name: str | None = None, max_new_tokens: int = 384):
        load_dotenv(ROOT / ".env")
        self.model_name = model_name or os.getenv("GENERATION_MODEL", DEFAULT_MODEL)
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.processor = None

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("Local multimodal answer generation requires CUDA in this configuration.")
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            min_pixels=224 * 224,
            max_pixels=1024 * 1024,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
        ).eval()

    def answer(
        self,
        query: str,
        evidence: list[dict[str, Any]],
        max_visual_images: int = 3,
    ) -> dict[str, Any]:
        import torch
        from PIL import Image

        model_load_started = time.perf_counter()
        self._load()
        model_load_ms = round((time.perf_counter() - model_load_started) * 1000, 3)
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": (
                "Answer the question using only the supplied evidence. If evidence is insufficient, say so. "
                "Cite claims with the evidence labels, for example [Evidence 1]. Do not invent page or paper details.\n\n"
                f"Question: {query}"
            ),
        }]
        sources = []
        image_count = 0
        for index, item in enumerate(evidence, start=1):
            document_id = item.get("document_id", "unknown")
            if item.get("region_id"):
                citation = f"{document_id}, page {item.get('page_number', '?')}, {item.get('region_type', 'visual')}"
                crop_path = (ROOT / item.get("crop_uri", "")).resolve()
                if image_count < max_visual_images and crop_path.is_file():
                    caption = " ".join(filter(None, [
                        item.get("caption", ""),
                        str(item.get("extracted_text", ""))[:2000],
                    ]))
                    content.append({"type": "text", "text": f"\n[Evidence {index}: {citation}] {caption}"})
                    content.append({"type": "image", "image": Image.open(crop_path).convert("RGB")})
                    image_count += 1
                else:
                    text_fallback = " ".join(filter(None, [
                        item.get("caption", ""),
                        str(item.get("extracted_text", ""))[:2000],
                    ]))
                    content.append({"type": "text", "text": f"\n[Evidence {index}: {citation}; image omitted due to image limit] {text_fallback}"})
            else:
                citation = f"{document_id}, section {item.get('section_title', 'unknown')}"
                content.append({"type": "text", "text": f"\n[Evidence {index}: {citation}]\n{item.get('text', '')}"})
            sources.append({"evidence_index": index, "source": citation,
                            "region_id": item.get("region_id"), "chunk_id": item.get("chunk_id")})

        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) if hasattr(value, "to") else value
                  for key, value in inputs.items()}
        input_tokens = int(inputs["input_ids"].numel())
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        elapsed = time.perf_counter() - started
        generated = output[:, inputs["input_ids"].shape[1]:]
        answer = self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return {
            "answer": answer,
            "citations": sources,
            "generation_model": self.model_name,
            "generation_model_load_ms": model_load_ms,
            "generation_ms": round(elapsed * 1000, 3),
            "generation_input_token_ids": input_tokens,
            "generation_output_tokens": int(generated.numel()),
            "generation_image_count": image_count,
            "generation_peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
        }
