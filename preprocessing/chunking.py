#!/usr/bin/env python3
"""
chunking.py - RagAndEval preprocessing: PDF -> GROBID TEI -> baseline flat-section
chunks (<=1900 tokens, 100-token overlap) or selectable tag-aware recursive GROBID
chunks (<=633 tokens, 75-token intra-div <s> overlap, breadcrumb headings, annex recovery).

INPUT:    download_corpus/rag_corpus/pdfs/   (metadata: .../extracted_text/)
          or .../extracted_text/*.json with --source extracted-text (baseline mode)
OUTPUT:   preprocessing/data/grobid_tei/, preprocessing/data/chunks/ (baseline)
          or preprocessing/data/chunks_grobid_633_recursive/ (--strategy recursive_grobid)
GROBID:   http://localhost:8070

    uv run python preprocessing/chunking.py --ids 2005.11401 2310.11511 --overwrite
    uv run python preprocessing/chunking.py --strategy recursive_grobid
    uv run python preprocessing/chunking.py --source extracted-text --output-dir preprocessing/data/chunks_fulltext
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import requests
from transformers import AutoTokenizer

try:  # Support both package imports and ``python preprocessing/chunking.py``.
    from .config import (
        CHUNK_SIZE_TOKENS,
        EXPERIMENT_CHUNK_SIZE_TOKENS,
        EXPERIMENT_OVERLAP_TOKENS,
        MAX_SEQ_LENGTH,
        MIN_CHUNK_TOKENS,
        OVERLAP_TOKENS,
    )
except ImportError:
    from config import (
        CHUNK_SIZE_TOKENS,
        EXPERIMENT_CHUNK_SIZE_TOKENS,
        EXPERIMENT_OVERLAP_TOKENS,
        MAX_SEQ_LENGTH,
        MIN_CHUNK_TOKENS,
        OVERLAP_TOKENS,
    )

# ---------------------------------------------------------------- config/paths
ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "download_corpus" / "rag_corpus"
PDF_DIR = CORPUS_DIR / "pdfs"
METADATA_DIR = CORPUS_DIR / "extracted_text"
DATA_DIR = ROOT / "preprocessing" / "data"
TEI_DIR = DATA_DIR / "grobid_tei"
CHUNKS_DIR = DATA_DIR / "chunks"
RECURSIVE_GROBID_CHUNKS_DIR = DATA_DIR / "chunks_grobid_633_recursive"
TEI_DIR.mkdir(parents=True, exist_ok=True)
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_GROBID_URL = "http://localhost:8070"
TOKENIZER_MODELS = {
    "yuan-0.8B-fp16": "IEITYuan/Yuan-embedding-2.0-en",
    "e5-mistral-7B-4bit": "intfloat/e5-mistral-7b-instruct",
    "qwen3-8B-4bit": "Qwen/Qwen3-Embedding-8B",
}
HIERARCHY_ENABLED = False  # V1 baseline: flat sections only
REFERENCE_HEADINGS = {"references", "bibliography", "works cited", "literature cited"}
SKIP_SECTION_HEADINGS = REFERENCE_HEADINGS | {
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
}
NS = {"tei": "http://www.tei-c.org/ns/1.0"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- helpers
def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def slugify(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", normalize_space(text).lower())).strip("-")[:80] or "section"


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def clean_inline_text(el: ET.Element) -> str:
    return normalize_space("".join(el.itertext()))


def element_children(el: ET.Element, name: str) -> List[ET.Element]:
    """Return descendants with a matching local tag name."""
    return [child for child in el.iter() if local_name(child.tag) == name]


def caption_text(el: ET.Element) -> str:
    """Build a readable caption from a TEI label and heading."""
    parts = []
    for name in ("label", "head"):
        child = next((c for c in el if local_name(c.tag) == name), None)
        value = clean_inline_text(child) if child is not None else ""
        if value:
            parts.append(value)
    return ": ".join(parts)


def table_parts(table: ET.Element, outer_caption: str = "", context: str = "") -> Dict:
    """Extract table context and rows for context-preserving chunking."""
    caption = caption_text(table)
    caption = ": ".join(part for part in (outer_caption, caption) if part)

    rows = element_children(table, "row")
    if not rows:
        content = clean_inline_text(table)
        return {"type": "table", "caption": caption, "context": context,
                "headers": [], "rows": [content] if content else []}

    table_rows = []
    for row in rows:
        cells = [cell for cell in row if local_name(cell.tag) == "cell"]
        values = [clean_inline_text(cell) for cell in cells]
        if any(values):
            is_header = (
                row.attrib.get("role", "").lower() in {"label", "head", "header"}
                or bool(cells) and all(
                    cell.attrib.get("role", "").lower() in {"label", "head", "header"}
                    for cell in cells
                )
            )
            table_rows.append((values, is_header))
    if not table_rows:
        return {"type": "table", "caption": caption, "headers": [], "rows": []}

    # GROBID commonly marks headers with role="label". When it does not,
    # use the first row as the header so values retain their column context.
    header_index = next((i for i, (_, is_header) in enumerate(table_rows) if is_header), None)
    header_index = 0 if header_index is None else header_index
    headers = table_rows[header_index][0]
    data_rows = [row for i, (row, _) in enumerate(table_rows) if i != header_index]
    return {"type": "table", "caption": caption, "context": context,
            "headers": headers, "rows": data_rows}


def figure_text(figure: ET.Element) -> str:
    """Keep a figure's caption and explanatory description searchable."""
    parts = []
    caption = caption_text(figure)
    if caption:
        parts.append("Figure: " + caption)
    descriptions = [clean_inline_text(child) for child in figure
                    if local_name(child.tag) in {"figDesc", "p"}]
    parts.extend("Description: " + value for value in descriptions if value)
    return "\n".join(parts)


def serialize_table(table: Dict) -> str:
    lines = [table["caption"]] if table.get("caption") else []
    if table.get("context"):
        lines.append("Description: " + table["context"])
    if table.get("headers"):
        lines.append("Headers: " + " | ".join(table["headers"]))
    lines.extend("Row: " + " | ".join(row) for row in table.get("rows", []))
    return "\n".join(lines)


# ---------------------------------------------------------------- PDF/metadata
def _find_one(directory: Path, document_id: str, ext: str, exact: List[Path]) -> Optional[Path]:
    for p in exact:
        if p.exists():
            return p
    matches = list(directory.glob(f"*{document_id}*.{ext}"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1 and ext == "pdf":
        raise RuntimeError(f"Multiple PDFs matched {document_id}: {[p.name for p in matches]}")
    return None


def find_pdf(document_id: str) -> Path:
    path = _find_one(PDF_DIR, document_id, "pdf",
                     [PDF_DIR / f"{document_id}.pdf", PDF_DIR / f"{document_id.replace('.', '_')}.pdf"])
    if path is None:
        raise FileNotFoundError(f"Could not find PDF for {document_id} in:\n{PDF_DIR}")
    return path


def load_metadata(document_id: str, pdf_path: Path) -> Dict:
    path = _find_one(METADATA_DIR, document_id, "json", [METADATA_DIR / f"{document_id}.json"])
    if path is None:
        logger.warning("No metadata JSON found for %s", document_id)
        return {"document_id": document_id, "arxiv_id": document_id, "title": "",
                "category": "", "source_file": pdf_path.name}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "document_id": data.get("document_id", document_id),
        "arxiv_id": data.get("arxiv_id", document_id),
        "title": data.get("title", ""),
        "category": data.get("category", ""),
        "timestamp": data.get("timestamp"),
        "source_file": pdf_path.name,
    }


def load_extracted_text(document_id: str) -> Dict:
    """Load downloader-produced text and metadata for direct chunking."""
    path = METADATA_DIR / f"{document_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"No extracted-text JSON found for {document_id}:\n{path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    stored_id = data.get("document_id", data.get("arxiv_id"))
    if stored_id != document_id:
        raise ValueError(
            f"Extracted-text JSON {path} identifies {stored_id!r}, expected {document_id!r}"
        )

    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Extracted-text JSON has no usable text:\n{path}")

    text = re.sub(r"(?m)^[ \t]*--- Page \d+ ---[ \t]*$", "", text).strip()
    if not text:
        raise ValueError(f"Extracted-text JSON contains no text after removing page markers:\n{path}")

    return {
        "document_id": document_id,
        "title": data.get("title", ""),
        "category": data.get("category", ""),
        "text": text,
    }


# ---------------------------------------------------------------------- GROBID
def check_grobid(grobid_url: str) -> None:
    try:
        requests.get(grobid_url.rstrip("/") + "/api/isalive", timeout=10).raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"GROBID is not reachable at {grobid_url}.\n"
                           f"Start GROBID before running chunking.py.") from exc
    logger.info("GROBID is alive.")


def process_pdf_with_grobid(pdf_path: Path, grobid_url: str, timeout: int = 300, retries: int = 3) -> bytes:
    url = grobid_url.rstrip("/") + "/api/processFulltextDocument"
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            with pdf_path.open("rb") as f:
                resp = requests.post(url, files={"input": (pdf_path.name, f, "application/pdf")},
                                     data={"segmentSentences": "1"}, timeout=timeout)
            if resp.status_code != 200:
                raise RuntimeError(f"GROBID returned HTTP {resp.status_code}: {resp.text[:500]}")
            if b"<TEI" not in resp.content and b":TEI" not in resp.content:
                raise RuntimeError("GROBID returned HTTP 200 but the response does not appear to be TEI XML.")
            return resp.content
        except (OSError, requests.RequestException, RuntimeError) as exc:
            last_error = exc
            logger.warning("GROBID attempt %d/%d failed for %s: %s", attempt, retries, pdf_path.name, exc)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"GROBID failed after {retries} attempts for {pdf_path.name}: {last_error}")


def generate_tei(document_id: str, pdf_path: Path, grobid_url: str, overwrite: bool) -> Path:
    """Generate TEI XML (cached unless overwrite)."""
    tei_path = TEI_DIR / f"{document_id}.tei.xml"
    if tei_path.exists() and not overwrite:
        logger.info("Using cached TEI: %s", tei_path.name)
        return tei_path
    logger.info("Running GROBID on %s...", pdf_path.name)
    tei_path.write_bytes(process_pdf_with_grobid(pdf_path, grobid_url))
    logger.info("Saved TEI: %s", tei_path)
    return tei_path


# ------------------------------------------------------------------ TEI parsing
def extract_title(root: ET.Element) -> str:
    title = root.find(".//tei:teiHeader//tei:titleStmt/tei:title", NS)
    return clean_inline_text(title) if title is not None else ""


def extract_abstract(root: ET.Element) -> str:
    abstract = root.find(".//tei:text/tei:front/tei:abstract", NS)
    if abstract is None:
        abstract = root.find(".//tei:abstract", NS)
    if abstract is None:
        return ""
    paras = [t for t in (clean_inline_text(p) for p in abstract.findall(".//tei:p", NS)) if t]
    return "\n\n".join(paras) if paras else clean_inline_text(abstract)


def direct_body_blocks(div: ET.Element) -> List[Dict]:
    """Read section blocks in document order, including nested div content."""
    blocks: List[Dict] = []

    def visit(parent: ET.Element, include_head: bool = False) -> None:
        for child in parent:
            name = local_name(child.tag)
            if name == "div":
                visit(child, include_head=True)
            elif name == "head" and include_head:
                value = clean_inline_text(child)
                if value:
                    blocks.append({"type": "text", "text": value})
            elif name == "figure":
                cap = caption_text(child)
                desc = " ".join(clean_inline_text(c) for c in child
                                if local_name(c.tag) == "figDesc")
                tables = [c for c in child if local_name(c.tag) == "table"]
                if tables:
                    blocks.extend(table_parts(table, cap, desc) for table in tables)
                else:
                    value = figure_text(child)
                    if value:
                        blocks.append({"type": "text", "text": value, "figure": True})
            elif name == "table":
                blocks.append(table_parts(child))
            elif name in {"p", "formula", "note", "item"}:
                value = clean_inline_text(child)
                if value:
                    blocks.append({"type": "text", "text": value})
            elif name in {"list", "listBibl"}:
                for item in child:
                    if local_name(item.tag) in {"item", "p"}:
                        value = clean_inline_text(item)
                        if value:
                            blocks.append({"type": "text", "text": value})

    visit(div)
    return blocks


def extract_flat_sections(root: ET.Element) -> List[Dict]:
    """Flat list of top-level sections (abstract + body divs), references dropped."""
    sections: List[Dict] = []

    abstract = extract_abstract(root)
    if abstract:
        sections.append({"section_title": "Abstract", "section_index": len(sections),
                         "text": abstract, "blocks": [{"type": "text", "text": abstract}]})

    body = root.find(".//tei:text/tei:body", NS)
    if body is None:
        raise RuntimeError("GROBID TEI contains no <body> element.")

    for div in body.findall("tei:div", NS):
        head = div.find("tei:head", NS)
        title = clean_inline_text(head) if head is not None else ""
        if title.lower() in REFERENCE_HEADINGS:
            logger.info("Skipping References section.")
            continue
        blocks = direct_body_blocks(div)
        text = "\n\n".join(
            serialize_table(block) if block["type"] == "table" else block["text"]
            for block in blocks
        ).strip()
        if text:
            sections.append({"section_title": title or "Body", "section_index": len(sections),
                             "text": text, "blocks": blocks})

    if not sections:  # fallback: loose paragraphs directly under <body>
        paras = [t for t in (clean_inline_text(p) for p in body.findall("tei:p", NS)) if t]
        if paras:
            text = "\n\n".join(paras)
            sections.append({"section_title": "Body", "section_index": len(sections),
                             "text": text, "blocks": [{"type": "text", "text": text}]})

    if not sections:
        raise RuntimeError("No usable sections could be extracted from TEI.")
    return sections


# -------------------------------------------------------------------- chunking
def split_sentences(text: str) -> List[str]:
    text = normalize_space(text)
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if p.strip()] if text else []


class TokenBudget:
    """Count with each retrieval model tokenizer and enforce the largest count."""

    def __init__(self, tokenizers: Dict[str, object]):
        self.tokenizers = tokenizers

    @lru_cache(maxsize=100_000)
    def _count_cached(self, text: str) -> int:
        return max(len(tokenizer.encode(text, add_special_tokens=True))
                   for tokenizer in self.tokenizers.values())

    def count(self, text: str) -> int:
        return self._count_cached(text)


def load_tokenizers() -> Dict[str, object]:
    return {
        label: AutoTokenizer.from_pretrained(model_name)
        for label, model_name in TOKENIZER_MODELS.items()
    }


def split_large_sentence(sentence: str, budget: TokenBudget, chunk_size: int) -> List[str]:
    """Split oversized text at whitespace while respecting every model tokenizer."""
    remaining = sentence.strip()
    pieces: List[str] = []
    while remaining:
        if budget.count(remaining) <= chunk_size:
            pieces.append(remaining)
            break
        low, high, best = 1, len(remaining), 0
        while low <= high:
            middle = (low + high) // 2
            if budget.count(remaining[:middle].strip()) <= chunk_size:
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        if best == 0:
            raise ValueError("A single character exceeds the configured chunk token limit.")
        boundary = remaining.rfind(" ", 0, best + 1)
        if boundary > 0:
            best = boundary
        piece = remaining[:best].strip()
        if not piece:
            piece = remaining[:best].strip()
        pieces.append(piece)
        remaining = remaining[best:].strip()
    return pieces


def _overlap_suffix(text: str, budget: TokenBudget, overlap_size: int) -> str:
    sentences = split_sentences(text)
    selected: List[str] = []
    for sentence in reversed(sentences):
        candidate = " ".join([sentence, *selected])
        if budget.count(candidate) > overlap_size:
            break
        selected.insert(0, sentence)
    if selected:
        return " ".join(selected)
    # Preserve a short tail even when the last sentence exceeds the overlap budget.
    low, high, best = 1, len(text), 0
    while low <= high:
        middle = (low + high) // 2
        suffix = text[-middle:].strip()
        if budget.count(suffix) <= overlap_size:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    if best:
        suffix = text[-best:].strip()
        boundary = suffix.find(" ")
        return suffix[boundary + 1:] if boundary >= 0 else suffix
    return ""


def chunk_section(section: Dict, budget: TokenBudget, chunk_size: int = CHUNK_SIZE_TOKENS,
                  overlap_size: int = OVERLAP_TOKENS) -> List[Dict]:
    """Pack section text while reserving room for overlap on later chunks."""
    if chunk_size > MAX_SEQ_LENGTH:
        raise ValueError(
            f"chunk_size ({chunk_size}) must not exceed the embedding input limit "
            f"MAX_SEQ_LENGTH ({MAX_SEQ_LENGTH})."
        )
    if chunk_size <= 0 or overlap_size < 0 or overlap_size >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap_size must be smaller than chunk_size.")
    content_limit = chunk_size - overlap_size
    atoms: List[str] = []
    blocks = section.get("blocks") or [{"type": "text", "text": section.get("text", "")}]
    block_index = 0
    while block_index < len(blocks):
        block = blocks[block_index]
        if block.get("type") == "table":
            serialized = serialize_table(block)
            if budget.count(serialized) <= content_limit:
                atoms.append(serialized)
            else:
                context = [block["caption"]] if block.get("caption") else []
                if block.get("context"):
                    context.append("Description: " + block["context"])
                if block.get("headers"):
                    context.append("Headers: " + " | ".join(block["headers"]))
                context_text = "\n".join(context)
                rows = block.get("rows", [])
                if not rows:
                    atoms.extend(split_large_sentence(context_text, budget, content_limit))
                for row in rows:
                    row_text = "Row: " + " | ".join(row)
                    value = "\n".join(part for part in (context_text, row_text) if part)
                    atoms.extend(split_large_sentence(value, budget, content_limit))
        elif block.get("figure"):
            value = block.get("text", "")
            next_block = blocks[block_index + 1] if block_index + 1 < len(blocks) else None
            if next_block and next_block.get("type") != "table" and not next_block.get("figure"):
                value = "\n\n".join(part for part in (value, next_block.get("text", "")) if part)
                block_index += 1
            atoms.extend(split_large_sentence(value, budget, content_limit))
        else:
            for sentence in split_sentences(block.get("text", "")):
                atoms.extend(split_large_sentence(sentence, budget, content_limit))
        block_index += 1

    base: List[str] = []
    current: List[str] = []
    current_limit = chunk_size
    for atom in atoms:
        candidate = " ".join(current + [atom]).strip()
        if current and budget.count(candidate) > current_limit:
            base.append(" ".join(current).strip())
            current = [atom]
            current_limit = content_limit
        else:
            current.append(atom)
    if current:
        base.append(" ".join(current).strip())

    chunks: List[Dict] = []
    for index, text in enumerate(base):
        overlap = _overlap_suffix(base[index - 1], budget, overlap_size) if index else ""
        overlap_limit = overlap_size
        while overlap and budget.count(overlap + " " + text) > chunk_size and overlap_limit > 0:
            overlap_limit -= 1
            overlap = _overlap_suffix(base[index - 1], budget, overlap_limit)
        if overlap:
            text = overlap + " " + text
        count = budget.count(text)
        if count > chunk_size:
            raise ValueError(f"Chunk contains {count} tokens; configured maximum is {chunk_size}.")
        chunks.append({"text": text, "token_count": count,
                       "overlap_prev_tokens": budget.count(overlap) if overlap else 0})
    return chunks


def build_chunk_document(
    structured: Dict,
    budget: TokenBudget,
    strategy: str = "baseline",
    chunk_size: Optional[int] = None,
    overlap_size: Optional[int] = None,
    min_chunk_tokens: int = MIN_CHUNK_TOKENS,
) -> Dict:
    doc_id = structured["document_id"]
    if strategy == "recursive_grobid":
        eff_chunk_size = EXPERIMENT_CHUNK_SIZE_TOKENS if chunk_size is None else chunk_size
        eff_overlap = EXPERIMENT_OVERLAP_TOKENS if overlap_size is None else overlap_size
    elif strategy == "baseline":
        eff_chunk_size = CHUNK_SIZE_TOKENS if chunk_size is None else chunk_size
        eff_overlap = OVERLAP_TOKENS if overlap_size is None else overlap_size
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")

    sections = structured["sections"]
    if strategy == "recursive_grobid" and min_chunk_tokens > 0:
        sections = merge_small_subsections(sections, budget, min_chunk_tokens, eff_chunk_size)

    all_chunks: List[Dict] = []

    for sec_idx, section in enumerate(sections):
        section_index = sec_idx if strategy == "recursive_grobid" else section["section_index"]
        title = section["section_title"] or "Body"
        slug = slugify(title)

        section_chunks = (
            chunk_tagged_section(
                section,
                budget,
                chunk_size=eff_chunk_size,
                overlap_size=eff_overlap,
                min_chunk_tokens=min_chunk_tokens,
            )
            if strategy == "recursive_grobid"
            else chunk_section(section, budget, chunk_size=eff_chunk_size, overlap_size=eff_overlap)
        )
        for i, chunk in enumerate(section_chunks):
            record = {
                "chunk_id": f"{doc_id}::s{section_index:03d}::{slug}::c{i:03d}",
                "section_title": title,
                "section_index": section_index,
                "chunk_index": i,
                "text": chunk["text"],
                "token_count": chunk["token_count"],
                "overlap_prev_tokens": chunk["overlap_prev_tokens"],
            }
            if strategy == "recursive_grobid":
                record["section_breadcrumb"] = section.get("breadcrumb", title)
                record["is_annex"] = bool(section.get("is_annex", False))
            all_chunks.append(record)

    config_meta: Dict = {
        "strategy": strategy,
        "chunk_size_tokens": eff_chunk_size,
        "overlap_tokens": eff_overlap,
        "new_content_limit_tokens": eff_chunk_size - eff_overlap,
        "tokenizer": "maximum count across benchmark model tokenizers",
        "tokenizers": TOKENIZER_MODELS,
        "max_sequence_length": MAX_SEQ_LENGTH,
        "overlap_unit": "grobid_s_tag_within_div" if strategy == "recursive_grobid" else "sentence",
    }
    if strategy == "recursive_grobid":
        config_meta["min_chunk_tokens"] = min_chunk_tokens
        config_meta["cross_section_overlap"] = False
        config_meta["includes_back_annex"] = True
        config_meta["breadcrumb_prefix"] = True

    return {
        "document_id": doc_id,
        "num_sections": len(sections),
        "num_chunks": len(all_chunks),
        "chunking_config": config_meta,
        "chunks": all_chunks,
    }


# -------------------------------------------- tag-aware recursive GROBID mode
def _extract_paragraph_sentences(p_el: ET.Element) -> List[str]:
    """Extract GROBID native <s> tags when present; fall back to regex sentences."""
    s_nodes = [child for child in p_el if local_name(child.tag) == "s"]
    if not s_nodes:
        full = clean_inline_text(p_el)
        return split_sentences(full) or ([full] if full else [])

    sentences: List[str] = []
    if p_el.text and normalize_space(p_el.text):
        sentences.append(normalize_space(p_el.text))
    for s_node in s_nodes:
        s_txt = clean_inline_text(s_node)
        if s_txt:
            sentences.append(s_txt)
        if s_node.tail and normalize_space(s_node.tail):
            if sentences:
                sentences[-1] = normalize_space(f"{sentences[-1]} {s_node.tail}")
            else:
                sentences.append(normalize_space(s_node.tail))
    return sentences


def extract_tagged_blocks(div: ET.Element) -> List[Dict]:
    """Preserve GROBID tag hierarchy (<p>/<s>, <formula>, <figure>, <table>) inside a div."""
    blocks: List[Dict] = []

    def visit(parent: ET.Element, include_head: bool = False) -> None:
        for child in parent:
            name = local_name(child.tag)
            if name == "listBibl":
                continue
            if name == "div":
                head = child.find("tei:head", NS)
                head_title = clean_inline_text(head) if head is not None else ""
                if head_title.lower() in SKIP_SECTION_HEADINGS:
                    continue
                visit(child, include_head=True)
            elif name == "head" and include_head:
                n_attr = (child.attrib.get("n") or "").strip().rstrip(".")
                val = clean_inline_text(child)
                label = f"{n_attr} {val}".strip() if (n_attr and val and not val.startswith(n_attr)) else (val or n_attr)
                if label:
                    blocks.append({"type": "subheading", "text": label, "sentences": [label]})
            elif name == "p":
                sents = _extract_paragraph_sentences(child)
                if sents:
                    blocks.append({"type": "paragraph", "text": " ".join(sents), "sentences": sents})
            elif name == "formula":
                val = clean_inline_text(child)
                if val:
                    blocks.append({"type": "formula", "text": val, "sentences": [val]})
            elif name == "figure":
                cap = caption_text(child)
                desc = " ".join(clean_inline_text(c) for c in child if local_name(c.tag) == "figDesc")
                tables = [c for c in child if local_name(c.tag) == "table"]
                if tables:
                    for tbl in tables:
                        tp = table_parts(tbl, cap, desc)
                        if tp.get("rows") or tp.get("caption"):
                            blocks.append(tp)
                else:
                    val = figure_text(child)
                    if val:
                        blocks.append({"type": "figure", "text": val, "sentences": [val]})
            elif name == "table":
                tp = table_parts(child)
                if tp.get("rows") or tp.get("caption"):
                    blocks.append(tp)
            elif name in {"note", "item"}:
                sents = _extract_paragraph_sentences(child)
                if sents:
                    blocks.append({"type": "paragraph", "text": " ".join(sents), "sentences": sents})
            elif name == "list":
                for item in child:
                    if local_name(item.tag) in {"item", "p"}:
                        sents = _extract_paragraph_sentences(item)
                        if sents:
                            blocks.append({"type": "paragraph", "text": " ".join(sents), "sentences": sents})

    visit(div)
    return blocks


def _parse_section_heading(head: Optional[ET.Element], in_annex: bool = False) -> Tuple[Optional[str], Optional[int], str, Optional[str]]:
    """Return (sec_num, depth, display_title, major_key) from a TEI <head>."""
    raw_n = (head.attrib.get("n") or "").strip().rstrip(".") if head is not None else ""
    raw_title = clean_inline_text(head) if head is not None else ""

    sec_num: Optional[str] = None
    if raw_n and re.match(r"^(?:\d+|[A-Z])(?:\.\d+)*$", raw_n):
        sec_num = raw_n
    else:
        num_match = re.match(r"^(\d+(?:\.\d+)*)(?:[.:])?\s+\S", raw_title)
        if num_match:
            sec_num = num_match.group(1)
        else:
            alpha_match = re.match(r"^(?:Appendix\s+)?([A-Z](?:\.\d+)*)(?:[.:]\s+|\s+[A-Z])", raw_title)
            if alpha_match and (in_annex or "." in alpha_match.group(1) or raw_title.startswith(("Appendix ", f"{alpha_match.group(1)}."))):
                sec_num = alpha_match.group(1)

    if raw_n and raw_title and not raw_title.startswith(raw_n):
        display = f"{raw_n} {raw_title}".strip()
    else:
        display = raw_title or raw_n

    depth = len(sec_num.split(".")) if sec_num else None
    prefix = "annex" if in_annex else "body"
    major_key = f"{prefix}:{sec_num.split('.')[0]}" if sec_num else ("annex:root" if in_annex else None)
    return sec_num, depth, display, major_key


def extract_recursive_grobid_sections(root: ET.Element) -> List[Dict]:
    """Extract tag-structured sections from <abstract>, <body>, and <back><div type='annex'>,
    attaching empty parent heading <div>s as breadcrumbs instead of micro-chunks."""
    sections: List[Dict] = []

    abstract_el = root.find(".//tei:text/tei:front/tei:abstract", NS)
    if abstract_el is None:
        abstract_el = root.find(".//tei:abstract", NS)
    if abstract_el is not None:
        abs_blocks: List[Dict] = []
        p_els = abstract_el.findall(".//tei:p", NS)
        if p_els:
            for p_el in p_els:
                sents = _extract_paragraph_sentences(p_el)
                if sents:
                    abs_blocks.append({"type": "paragraph", "text": " ".join(sents), "sentences": sents})
        else:
            sents = _extract_paragraph_sentences(abstract_el)
            if sents:
                abs_blocks.append({"type": "paragraph", "text": " ".join(sents), "sentences": sents})
        if abs_blocks:
            sections.append({
                "section_title": "Abstract",
                "breadcrumb": "Abstract",
                "section_index": len(sections),
                "major_key": "abstract",
                "is_annex": False,
                "blocks": abs_blocks,
            })

    body = root.find(".//tei:text/tei:body", NS)
    if body is None:
        raise RuntimeError("GROBID TEI contains no <body> element.")

    def collect_divs(div_elements: List[ET.Element], in_annex: bool = False) -> None:
        # Stack entries: (depth, display_title, major_key)
        stack: List[Tuple[Optional[int], str, Optional[str]]] = []
        for div in div_elements:
            div_type = (div.attrib.get("type") or "").lower()
            if div_type and div_type != "annex":
                continue
            head = div.find("tei:head", NS)
            raw_title = clean_inline_text(head) if head is not None else ""
            if raw_title.lower().strip("0123456789. :") in SKIP_SECTION_HEADINGS or raw_title.lower() in SKIP_SECTION_HEADINGS:
                logger.info("Skipping non-content section: %s", raw_title)
                continue

            # If this is an outer <div type="annex"> wrapper holding child <div>s, recurse into its children.
            child_divs = [c for c in div if local_name(c.tag) == "div"]
            direct_non_div = [c for c in div if local_name(c.tag) not in {"head", "div", "listBibl"}]
            if in_annex and child_divs and not direct_non_div:
                collect_divs(child_divs, in_annex=True)
                continue

            sec_num, depth, display, major_key = _parse_section_heading(head, in_annex=in_annex)

            if depth is not None:
                while stack and (stack[-1][0] is None or stack[-1][0] >= depth):
                    stack.pop()
                if depth > 1 and stack and stack[-1][2] and major_key and stack[-1][2] != major_key:
                    stack.clear()
                label = display or (f"Appendix {sec_num}" if in_annex else sec_num or "Section")
                stack.append((depth, label, major_key))
            else:
                while stack and stack[-1][0] is None:
                    stack.pop()
                inherited_major = stack[-1][2] if stack else ("annex:root" if in_annex else None)
                if display:
                    stack.append((None, display, inherited_major))
                major_key = inherited_major

            blocks = extract_tagged_blocks(div)
            if not blocks:
                # Empty parent heading <div>: leave on stack as breadcrumb for following subsection(s).
                continue

            crumbs = [item[1] for item in stack if item[1]]
            if in_annex and (not crumbs or not crumbs[0].lower().startswith(("appendix", "annex"))):
                crumbs = ["Appendix", *crumbs]
            if not crumbs:
                crumbs = ["Appendix" if in_annex else "Body"]

            breadcrumb = " > ".join(crumbs)
            leaf_title = crumbs[-1] if len(crumbs) == 1 else breadcrumb
            sections.append({
                "section_title": leaf_title,
                "breadcrumb": breadcrumb,
                "section_index": len(sections),
                "major_key": major_key,
                "is_annex": in_annex,
                "blocks": blocks,
            })

    collect_divs(body.findall("tei:div", NS), in_annex=False)

    # Recover <back><div type="annex"> appendices while excluding references/acknowledgements.
    back = root.find(".//tei:text/tei:back", NS)
    if back is not None:
        annex_divs = [
            d for d in back.findall("tei:div", NS)
            if (d.attrib.get("type") or "").lower() == "annex"
        ]
        if annex_divs:
            collect_divs(annex_divs, in_annex=True)

    if not sections:
        paras = [_extract_paragraph_sentences(p) for p in body.findall("tei:p", NS)]
        abs_blocks = [{"type": "paragraph", "text": " ".join(s), "sentences": s} for s in paras if s]
        if abs_blocks:
            sections.append({
                "section_title": "Body",
                "breadcrumb": "Body",
                "section_index": 0,
                "major_key": "body:root",
                "is_annex": False,
                "blocks": abs_blocks,
            })

    if not sections:
        raise RuntimeError("No usable sections could be extracted from TEI.")
    return sections


def _estimate_section_tokens(section: Dict, budget: TokenBudget) -> int:
    prefix = f"Section: {section.get('breadcrumb') or section.get('section_title') or 'Body'}\n"
    parts = [
        serialize_table(b) if b.get("type") == "table" else b.get("text", "")
        for b in section.get("blocks", [])
    ]
    return budget.count(prefix + "\n\n".join(p for p in parts if p))


def _common_breadcrumb_title(left: str, right: str) -> str:
    left_parts = [p.strip() for p in left.split(">") if p.strip()]
    right_parts = [p.strip() for p in right.split(">") if p.strip()]
    shared: List[str] = []
    for a, b in zip(left_parts, right_parts):
        if a == b:
            shared.append(a)
        else:
            break
    if shared:
        return " > ".join(shared)
    return f"{left} / {right}"


def merge_small_subsections(
    sections: List[Dict],
    budget: TokenBudget,
    min_chunk_tokens: int = MIN_CHUNK_TOKENS,
    max_chunk_tokens: int = EXPERIMENT_CHUNK_SIZE_TOKENS,
) -> List[Dict]:
    """Merge micro-subsections (< min_chunk_tokens) only within the same major section (e.g., n='2.*')."""
    if len(sections) <= 1 or min_chunk_tokens <= 0:
        return sections

    merged: List[Dict] = []
    idx = 0
    while idx < len(sections):
        curr = dict(sections[idx])
        curr["blocks"] = list(curr.get("blocks", []))
        curr_major = curr.get("major_key")
        curr_tokens = _estimate_section_tokens(curr, budget)

        # Forward-merge a short subsection into the next subsection when they share the same major section.
        if (
            curr_major
            and curr_major != "abstract"
            and curr_tokens < min_chunk_tokens
            and idx + 1 < len(sections)
            and sections[idx + 1].get("major_key") == curr_major
        ):
            nxt = dict(sections[idx + 1])
            curr_crumb = curr.get("breadcrumb") or curr["section_title"]
            nxt_crumb = nxt.get("breadcrumb") or nxt["section_title"]
            combined_blocks = [
                {"type": "subheading", "text": curr_crumb, "sentences": [curr_crumb]},
                *curr["blocks"],
                {"type": "subheading", "text": nxt_crumb, "sentences": [nxt_crumb]},
                *list(nxt.get("blocks", [])),
            ]
            shared_crumb = _common_breadcrumb_title(curr_crumb, nxt_crumb)
            nxt["breadcrumb"] = shared_crumb
            nxt["section_title"] = shared_crumb
            nxt["blocks"] = combined_blocks
            sections = [*sections[:idx], nxt, *sections[idx + 2:]]
            continue

        # Backward-merge a trailing micro-subsection into the preceding subsection of the same major section
        # if the combined chunk fits within max_chunk_tokens.
        if (
            curr_major
            and curr_major != "abstract"
            and curr_tokens < min_chunk_tokens
            and merged
            and merged[-1].get("major_key") == curr_major
        ):
            prev = dict(merged[-1])
            prev_crumb = prev.get("breadcrumb") or prev["section_title"]
            curr_crumb = curr.get("breadcrumb") or curr["section_title"]
            candidate_section = {
                **prev,
                "breadcrumb": _common_breadcrumb_title(prev_crumb, curr_crumb),
                "section_title": _common_breadcrumb_title(prev_crumb, curr_crumb),
                "blocks": [
                    *list(prev.get("blocks", [])),
                    {"type": "subheading", "text": curr_crumb, "sentences": [curr_crumb]},
                    *curr["blocks"],
                ],
            }
            if _estimate_section_tokens(candidate_section, budget) <= max_chunk_tokens:
                merged[-1] = candidate_section
                idx += 1
                continue

        merged.append(curr)
        idx += 1

    for new_i, sec in enumerate(merged):
        sec["section_index"] = new_i
    return merged


def _recursive_split_text(
    text: str,
    budget: TokenBudget,
    limit: int,
    prefix: str = "",
    separators: Tuple[str, ...] = ("\n\n", "\n", "; ", ", ", " "),
) -> List[str]:
    """Recursively split an oversized sentence/formula along syntactic separators down to whitespace."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if budget.count(prefix + cleaned) <= limit:
        return [cleaned]

    for sep_idx, sep in enumerate(separators):
        if sep != " " and sep in cleaned:
            raw_parts = [p.strip() for p in cleaned.split(sep) if p.strip()]
            if len(raw_parts) > 1:
                joiner = sep if sep.startswith("\n") else f"{sep.rstrip()} "
                packed: List[str] = []
                current = ""
                for part in raw_parts:
                    cand = f"{current}{joiner}{part}".strip() if current else part
                    if current and budget.count(prefix + cand) > limit:
                        packed.extend(_recursive_split_text(current, budget, limit, prefix, separators[sep_idx + 1:]))
                        current = part
                    else:
                        current = cand
                if current:
                    packed.extend(_recursive_split_text(current, budget, limit, prefix, separators[sep_idx + 1:]))
                return packed

    # Leaf fallback: binary search on character length aligned to whitespace while respecting prefix.
    remaining = cleaned
    pieces: List[str] = []
    while remaining:
        if budget.count(prefix + remaining) <= limit:
            pieces.append(remaining)
            break
        low, high, best = 1, len(remaining), 0
        while low <= high:
            mid = (low + high) // 2
            if budget.count(prefix + remaining[:mid].strip()) <= limit:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        if best == 0:
            raise ValueError("Breadcrumb prefix + single character exceeds configured chunk token budget.")
        boundary = remaining.rfind(" ", 0, best + 1)
        if boundary > 0:
            best = boundary
        piece = remaining[:best].strip()
        pieces.append(piece)
        remaining = remaining[best:].strip()
    return pieces


def _split_table_units(table: Dict, budget: TokenBudget, limit: int, prefix: str) -> List[Tuple[str, List[str]]]:
    """Pack as many table <row>s per unit as fit under one repeated caption+header block."""
    serialized = serialize_table(table)
    if budget.count(prefix + serialized) <= limit:
        return [(serialized, [serialized])]

    ctx_lines = [table["caption"]] if table.get("caption") else []
    if table.get("context"):
        ctx_lines.append("Description: " + table["context"])
    if table.get("headers"):
        ctx_lines.append("Headers: " + " | ".join(table["headers"]))
    context_text = "\n".join(ctx_lines)

    rows = table.get("rows", [])
    if not rows:
        pieces = _recursive_split_text(context_text, budget, limit, prefix)
        return [(p, [p]) for p in pieces]

    units: List[Tuple[str, List[str]]] = []
    current_rows: List[str] = []
    for row in rows:
        row_line = "Row: " + " | ".join(row) if isinstance(row, list) else f"Row: {row}"
        candidate_lines = [p for p in (context_text, *current_rows, row_line) if p]
        candidate_text = "\n".join(candidate_lines)
        if current_rows and budget.count(prefix + candidate_text) > limit:
            flushed = "\n".join(p for p in (context_text, *current_rows) if p)
            units.append((flushed, [flushed]))
            current_rows = [row_line]
            single_cand = "\n".join(p for p in (context_text, row_line) if p)
            if budget.count(prefix + single_cand) > limit:
                for p in _recursive_split_text(single_cand, budget, limit, prefix):
                    units.append((p, [p]))
                current_rows = []
        else:
            single_cand = "\n".join(p for p in (context_text, row_line) if p)
            if not current_rows and budget.count(prefix + single_cand) > limit:
                for p in _recursive_split_text(single_cand, budget, limit, prefix):
                    units.append((p, [p]))
            else:
                current_rows.append(row_line)

    if current_rows:
        flushed = "\n".join(p for p in (context_text, *current_rows) if p)
        units.append((flushed, [flushed]))
    return units


def _decompose_tagged_block(
    block: Dict,
    budget: TokenBudget,
    limit: int,
    prefix: str,
) -> List[Tuple[str, List[str], str]]:
    """Decompose a single GROBID block into (text, sentence_units, join_sep) tuples."""
    btype = block.get("type", "paragraph")
    if btype == "table":
        return [(txt, sents, "\n\n") for txt, sents in _split_table_units(block, budget, limit, prefix)]

    full_text = (block.get("text") or "").strip()
    if not full_text:
        return []
    sents = [s.strip() for s in (block.get("sentences") or [full_text]) if s.strip()]

    # Level 1: whole block (<p>, <formula>, <figure>, subheading) fits intact.
    if budget.count(prefix + full_text) <= limit:
        return [(full_text, sents, "\n\n")]

    # Level 2: split oversized <p> along GROBID's native <s> sentence tags.
    units: List[Tuple[str, List[str], str]] = []
    for sent in sents:
        if budget.count(prefix + sent) <= limit:
            units.append((sent, [sent], " "))
        else:
            # Level 3: recursive clause -> whitespace fallback for a single oversized <s>/<formula>.
            for piece in _recursive_split_text(sent, budget, limit, prefix):
                units.append((piece, [piece], " "))
    return units


def _select_s_tag_overlap(
    prev_sentences: List[str],
    budget: TokenBudget,
    overlap_budget: int,
    prefix: str,
    next_body: str,
    chunk_size: int,
) -> str:
    """Select trailing whole GROBID <s> sentences (<= overlap_budget) that fit with prefix + next_body."""
    if overlap_budget <= 0 or not prev_sentences:
        return ""

    selected: List[str] = []
    for sent in reversed(prev_sentences):
        cand_overlap = " ".join([sent, *selected]).strip()
        if budget.count(cand_overlap) > overlap_budget:
            break
        if budget.count(f"{prefix}{cand_overlap}\n{next_body}") > chunk_size:
            break
        selected.insert(0, sent)

    if selected:
        return " ".join(selected)

    # Fallback when the final <s> sentence alone exceeds overlap_budget: take clause/word tail that fits.
    tail_source = prev_sentences[-1]
    low, high, best = 1, len(tail_source), 0
    while low <= high:
        mid = (low + high) // 2
        suffix = tail_source[-mid:].strip()
        if budget.count(suffix) <= overlap_budget and budget.count(f"{prefix}{suffix}\n{next_body}") <= chunk_size:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    if best:
        suffix = tail_source[-best:].strip()
        space_pos = suffix.find(" ")
        trimmed = suffix[space_pos + 1:].strip() if space_pos >= 0 else suffix
        while trimmed and budget.count(trimmed) > overlap_budget:
            next_space = trimmed.find(" ")
            if next_space < 0:
                trimmed = ""
                break
            trimmed = trimmed[next_space + 1:].strip()
        if trimmed and budget.count(f"{prefix}{trimmed}\n{next_body}") <= chunk_size:
            return trimmed
    return ""


def chunk_tagged_section(
    section: Dict,
    budget: TokenBudget,
    chunk_size: int = EXPERIMENT_CHUNK_SIZE_TOKENS,
    overlap_size: int = EXPERIMENT_OVERLAP_TOKENS,
    min_chunk_tokens: int = MIN_CHUNK_TOKENS,
) -> List[Dict]:
    """Recursively chunk a GROBID-tagged section with breadcrumb prefix and intra-div-only <s> overlap."""
    if chunk_size > MAX_SEQ_LENGTH:
        raise ValueError(
            f"chunk_size ({chunk_size}) must not exceed MAX_SEQ_LENGTH ({MAX_SEQ_LENGTH})."
        )
    if chunk_size <= 0 or overlap_size < 0 or overlap_size >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap_size must be smaller than chunk_size.")

    breadcrumb = section.get("breadcrumb") or section.get("section_title") or "Body"
    prefix = f"Section: {breadcrumb}\n"
    if budget.count(prefix) >= chunk_size - overlap_size:
        breadcrumb = breadcrumb[-120:]
        prefix = f"Section: {breadcrumb}\n"

    content_limit = chunk_size - overlap_size
    blocks = section.get("blocks") or []

    # Pair a standalone figure caption with the following short text block when combined fits content_limit.
    normalized_blocks: List[Dict] = []
    b_idx = 0
    while b_idx < len(blocks):
        blk = blocks[b_idx]
        if (
            blk.get("type") == "figure"
            and b_idx + 1 < len(blocks)
            and blocks[b_idx + 1].get("type") == "paragraph"
        ):
            nxt = blocks[b_idx + 1]
            combined_txt = f"{blk['text']}\n\n{nxt['text']}".strip()
            if budget.count(prefix + combined_txt) <= content_limit:
                normalized_blocks.append({
                    "type": "paragraph",
                    "text": combined_txt,
                    "sentences": [*blk.get("sentences", [blk["text"]]), *nxt.get("sentences", [nxt["text"]])],
                })
                b_idx += 2
                continue
        normalized_blocks.append(blk)
        b_idx += 1

    base_chunks: List[Tuple[str, List[str]]] = []
    cur_text = ""
    cur_sents: List[str] = []
    cur_limit = chunk_size  # First chunk in a div has 0 cross-section overlap, so full chunk_size is available.

    def flush_current() -> None:
        nonlocal cur_text, cur_sents, cur_limit
        if cur_text:
            base_chunks.append((cur_text, cur_sents))
            cur_text = ""
            cur_sents = []
            cur_limit = content_limit

    for blk in normalized_blocks:
        # Check if the whole block can append directly to the open chunk.
        whole_txt = serialize_table(blk) if blk.get("type") == "table" else (blk.get("text") or "").strip()
        if not whole_txt:
            continue
        whole_sents = [whole_txt] if blk.get("type") == "table" else [
            s.strip() for s in (blk.get("sentences") or [whole_txt]) if s.strip()
        ]
        cand_whole = f"{cur_text}\n\n{whole_txt}".strip() if cur_text else whole_txt
        if budget.count(prefix + cand_whole) <= cur_limit:
            cur_text = cand_whole
            cur_sents.extend(whole_sents)
            continue

        # If current chunk is still very small (< min_chunk_tokens) and blk is a multi-sentence paragraph,
        # pack native <s> sentences into the remaining space before flushing to avoid a micro-chunk stub.
        if (
            cur_text
            and min_chunk_tokens > 0
            and budget.count(prefix + cur_text) < min_chunk_tokens
            and blk.get("type") == "paragraph"
            and len(whole_sents) > 1
        ):
            for unit_txt, unit_sents, sep in _decompose_tagged_block(blk, budget, content_limit, prefix):
                joiner = "\n\n" if not cur_text else sep
                cand = f"{cur_text}{joiner}{unit_txt}".strip() if cur_text else unit_txt
                if cur_text and budget.count(prefix + cand) > cur_limit:
                    flush_current()
                    cur_text = unit_txt
                    cur_sents = list(unit_sents)
                else:
                    cur_text = cand
                    cur_sents.extend(unit_sents)
            continue

        # Otherwise preserve tag boundary: close current chunk at the tag boundary and decompose blk for the new chunk.
        flush_current()
        if budget.count(prefix + whole_txt) <= cur_limit:
            cur_text = whole_txt
            cur_sents = list(whole_sents)
        else:
            for unit_txt, unit_sents, sep in _decompose_tagged_block(blk, budget, cur_limit, prefix):
                cand = f"{cur_text}{sep}{unit_txt}".strip() if cur_text else unit_txt
                if cur_text and budget.count(prefix + cand) > cur_limit:
                    flush_current()
                    # Re-check unit against content_limit in case cur_limit shrank from chunk_size to content_limit.
                    if budget.count(prefix + unit_txt) <= cur_limit:
                        cur_text = unit_txt
                        cur_sents = list(unit_sents)
                    else:
                        for sub in _recursive_split_text(unit_txt, budget, cur_limit, prefix):
                            if cur_text and budget.count(prefix + f"{cur_text} {sub}") > cur_limit:
                                flush_current()
                            cur_text = f"{cur_text} {sub}".strip() if cur_text else sub
                            cur_sents.append(sub)
                else:
                    cur_text = cand
                    cur_sents.extend(unit_sents)

    flush_current()

    chunks: List[Dict] = []
    for idx, (body_text, _body_sents) in enumerate(base_chunks):
        # Overlap ONLY within the same <div>; c000 gets 0 overlap from prior unrelated sections.
        overlap = (
            _select_s_tag_overlap(
                base_chunks[idx - 1][1],
                budget,
                overlap_size,
                prefix,
                body_text,
                chunk_size,
            )
            if idx > 0
            else ""
        )
        without_overlap_text = f"{prefix}{body_text}"
        full_text = f"{prefix}{overlap}\n{body_text}" if overlap else without_overlap_text
        total_tokens = budget.count(full_text)
        if total_tokens > chunk_size:
            raise ValueError(f"Chunk contains {total_tokens} tokens; configured maximum is {chunk_size}.")
        overlap_tokens = max(0, total_tokens - budget.count(without_overlap_text)) if overlap else 0
        chunks.append({
            "text": full_text,
            "token_count": total_tokens,
            "overlap_prev_tokens": overlap_tokens,
        })
    return chunks


# ------------------------------------------------------------------- pipeline
def process_paper(
    document_id: str,
    budget: TokenBudget,
    grobid_url: str,
    overwrite: bool,
    source: str = "grobid",
    output_dir: Path = CHUNKS_DIR,
    strategy: str = "baseline",
    chunk_size: Optional[int] = None,
    overlap_size: Optional[int] = None,
    min_chunk_tokens: int = MIN_CHUNK_TOKENS,
) -> Dict:
    if strategy == "recursive_grobid" and source != "grobid":
        raise ValueError("recursive_grobid strategy requires --source grobid so GROBID TEI XML tags are available.")

    if source == "extracted-text":
        metadata = load_extracted_text(document_id)
        structured = {
            "document_id": metadata["document_id"],
            "sections": [{
                "section_title": "Full text",
                "section_index": 0,
                "text": metadata["text"],
                "blocks": [{"type": "text", "text": metadata["text"]}],
            }],
        }
    else:
        tei_path = TEI_DIR / f"{document_id}.tei.xml"
        if tei_path.exists() and not overwrite:
            logger.info("Using cached TEI: %s", tei_path.name)
            pdf_name = f"{document_id}.pdf"
            meta_path = METADATA_DIR / f"{document_id}.json"
            if meta_path.exists():
                raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                doc_ident = raw_meta.get("document_id", document_id)
            else:
                doc_ident = document_id
        else:
            pdf_path = find_pdf(document_id)
            logger.info("PDF: %s", pdf_path.name)
            pdf_name = pdf_path.name
            metadata = load_metadata(document_id, pdf_path)
            doc_ident = metadata.get("document_id", document_id)
            tei_path = generate_tei(document_id, pdf_path, grobid_url, overwrite)

        try:
            root = ET.fromstring(tei_path.read_bytes())
        except ET.ParseError as exc:
            raise RuntimeError(f"Invalid TEI XML:\n{tei_path}") from exc

        sections = (
            extract_recursive_grobid_sections(root)
            if strategy == "recursive_grobid"
            else extract_flat_sections(root)
        )
        structured = {
            "document_id": doc_ident,
            "sections": sections,
        }
    result = build_chunk_document(
        structured,
        budget,
        strategy=strategy,
        chunk_size=chunk_size,
        overlap_size=overlap_size,
        min_chunk_tokens=min_chunk_tokens,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{document_id}_chunks.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("✓ %s: %d sections → %d chunks", document_id, result["num_sections"], result["num_chunks"])
    return result


def available_ids() -> List[str]:
    if PDF_DIR.exists():
        pdf_ids = [p.stem for p in sorted(PDF_DIR.glob("*.pdf"))]
        if pdf_ids:
            return pdf_ids
    return [p.name[:-len(".tei.xml")] for p in sorted(TEI_DIR.glob("*.tei.xml"))]


def available_extracted_text_ids() -> List[str]:
    return [p.stem for p in sorted(METADATA_DIR.glob("*.json"))]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Chunk RAG corpus papers from GROBID or extracted text")
    ap.add_argument("--ids", nargs="+", help="Specific document IDs to process.")
    ap.add_argument("--grobid-url", default=DEFAULT_GROBID_URL, help=f"GROBID URL (default: {DEFAULT_GROBID_URL})")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-run GROBID and overwrite existing TEI and chunk files.")
    ap.add_argument("--source", choices=("grobid", "extracted-text"), default="grobid",
                    help="Read source text from GROBID/PDF (default) or downloader extracted-text JSON.")
    ap.add_argument("--strategy", choices=("baseline", "recursive_grobid"), default="baseline",
                    help="Chunking strategy: 'baseline' (1900/100 flat sections) or 'recursive_grobid' (633/75 tag-aware recursive).")
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="Optional token budget override (defaults to canonical config for the chosen strategy).")
    ap.add_argument("--overlap", type=int, default=None,
                    help="Optional token overlap override (defaults to canonical config for the chosen strategy).")
    ap.add_argument("--min-chunk-tokens", type=int, default=MIN_CHUNK_TOKENS,
                    help=f"Minimum token threshold for merging micro-subsections within the same major section in recursive_grobid mode (default: {MIN_CHUNK_TOKENS}).")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="Chunk output directory (defaults to preprocessing/data/chunks for baseline, preprocessing/data/chunks_grobid_633_recursive for recursive_grobid).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.strategy == "recursive_grobid" and args.source != "grobid":
        raise ValueError("--strategy recursive_grobid requires --source grobid.")
    output_dir = args.output_dir or (
        RECURSIVE_GROBID_CHUNKS_DIR if args.strategy == "recursive_grobid" else CHUNKS_DIR
    )
    eff_chunk_size = (
        args.chunk_size
        if args.chunk_size is not None
        else (EXPERIMENT_CHUNK_SIZE_TOKENS if args.strategy == "recursive_grobid" else CHUNK_SIZE_TOKENS)
    )
    eff_overlap = (
        args.overlap
        if args.overlap is not None
        else (EXPERIMENT_OVERLAP_TOKENS if args.strategy == "recursive_grobid" else OVERLAP_TOKENS)
    )

    if args.source == "grobid" and not PDF_DIR.exists() and not any(TEI_DIR.glob("*.tei.xml")):
        raise FileNotFoundError(f"Neither PDF directory nor cached TEI exists:\n{PDF_DIR}\n{TEI_DIR}")
    if args.source == "extracted-text" and not METADATA_DIR.exists():
        raise FileNotFoundError(f"Extracted-text directory does not exist:\n{METADATA_DIR}")
    document_ids = args.ids or (
        available_extracted_text_ids() if args.source == "extracted-text" else available_ids()
    )
    if not document_ids:
        source_dir = METADATA_DIR if args.source == "extracted-text" else PDF_DIR
        raise RuntimeError(f"No input files found in:\n{source_dir}")

    budget = TokenBudget(load_tokenizers())
    bar = "=" * 70
    for line in (bar, "RAG CHUNKING", bar,
                 f"Strategy: {args.strategy}",
                 f"Source: {args.source}",
                 f"Input directory: {METADATA_DIR if args.source == 'extracted-text' else PDF_DIR}",
                 f"TEI directory: {TEI_DIR}",
                 f"Output directory: {output_dir}", f"Papers: {len(document_ids)}",
                 f"Chunk size: at most {eff_chunk_size} tokens under all benchmark tokenizers",
                 f"Overlap: up to {eff_overlap} tokens ({'intra-div <s> only' if args.strategy == 'recursive_grobid' else 'reserved while packing content'})",
                 f"New content limit: {eff_chunk_size - eff_overlap} tokens",
                 f"Min subsection merge threshold: {args.min_chunk_tokens if args.strategy == 'recursive_grobid' else 'disabled (baseline)'}",
                 f"Embedding input limit: {MAX_SEQ_LENGTH}",
                 "Embeddings: not generated here", ""):
        logger.info(line)

    needs_grobid = args.source == "grobid" and (
        args.overwrite or any(not (TEI_DIR / f"{doc_id}.tei.xml").exists()
                              for doc_id in document_ids)
    )
    if needs_grobid:
        check_grobid(args.grobid_url)

    ok = total_sections = total_chunks = 0
    failures: List[tuple] = []
    for doc_id in document_ids:
        try:
            r = process_paper(
                doc_id,
                budget,
                args.grobid_url,
                args.overwrite,
                args.source,
                output_dir,
                strategy=args.strategy,
                chunk_size=eff_chunk_size,
                overlap_size=eff_overlap,
                min_chunk_tokens=args.min_chunk_tokens,
            )
            ok += 1
            total_sections += r["num_sections"]
            total_chunks += r["num_chunks"]
        except Exception as exc:
            failures.append((doc_id, str(exc)))
            logger.exception("✗ Failed %s", doc_id)

    for line in ("", bar, "CHUNKING COMPLETE", bar, f"Successful: {ok}", f"Failed: {len(failures)}",
                 f"Total sections: {total_sections}", f"Total chunks: {total_chunks}",
                 f"TEI output: {TEI_DIR}", f"Chunk output: {output_dir}"):
        logger.info(line)

    if failures:
        logger.error("\nFailed papers:")
        for doc_id, err in failures:
            logger.error("  %s: %s", doc_id, err)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
