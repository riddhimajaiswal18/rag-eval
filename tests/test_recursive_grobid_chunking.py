from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from preprocessing import chunking, embeddings
from retrieval import qdrant_setup


class FakeWordTokenizer:
    """Deterministic whitespace tokenizer (+2 for BOS/EOS special tokens)."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        words = text.split()
        extra = 2 if add_special_tokens else 0
        return list(range(len(words) + extra))


SAMPLE_TEI = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text>
    <front>
      <abstract>
        <p><s>We study retrieval-augmented generation with structured XML tags.</s> <s>This abstract stays separate from body sections.</s></p>
      </abstract>
    </front>
    <body>
      <div>
        <head n="1">Introduction</head>
        <p><s>Large language models store parametric knowledge.</s> <s>Non-parametric indexes allow updates and provenance.</s></p>
      </div>
      <div>
        <head n="2.1">Models</head>
      </div>
      <div>
        <head>RAG-Sequence Model</head>
        <p>
          <s>First sentence of RAG-Sequence explains sequence-level marginalization across top-K retrieved documents.</s>
          <s>Second sentence gives additional probabilistic context for sequence generation over latent passages.</s>
          <s>Third sentence contrasts per-sequence conditioning with token-level variation across retrieved documents.</s>
        </p>
        <p>
          <s>Fourth sentence starts a second paragraph inside the same div so intra-div overlap can be tested cleanly.</s>
          <s>Fifth sentence concludes the RAG-Sequence subsection with decoding notes and beam search details.</s>
        </p>
      </div>
      <div>
        <head n="2.5">Decoding</head>
        <p><s>At test time decoding differs by model.</s></p>
      </div>
      <div>
        <head>RAG-Token</head>
        <p><s>RAG-Token uses a standard autoregressive beam decoder over marginalized token transition probabilities.</s> <s>This keeps decoding efficient across multiple candidate documents.</s></p>
      </div>
      <div>
        <head n="3">Results</head>
        <figure type="table">
          <head>Table 1: Benchmark results</head>
          <table>
            <row role="label"><cell>Model</cell><cell>EM</cell></row>
            <row><cell>BM25</cell><cell>26.5</cell></row>
            <row><cell>DPR</cell><cell>41.5</cell></row>
            <row><cell>RAG</cell><cell>44.5</cell></row>
          </table>
        </figure>
      </div>
      <div>
        <head>References</head>
        <p><s>Should be skipped in body references too.</s></p>
      </div>
    </body>
    <back>
      <div type="acknowledgement">
        <head>Acknowledgements</head>
        <p><s>We thank our colleagues for helpful discussions.</s></p>
      </div>
      <div type="references">
        <listBibl><bibl>Ignored bibliography entry.</bibl></listBibl>
      </div>
      <div type="annex">
        <div>
          <head>A. Retrieval Collapse Analysis</head>
          <p><s>In preliminary experiments we observed retrieval collapse on open-ended generation tasks.</s> <s>Freezing the document encoder prevented collapse while preserving accuracy.</s></p>
        </div>
      </div>
    </back>
  </text>
</TEI>
"""


class RecursiveGrobidChunkingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.budget = chunking.TokenBudget({"fake": FakeWordTokenizer()})
        self.root = ET.fromstring(SAMPLE_TEI)

    def test_empty_parent_head_becomes_breadcrumb_and_annex_is_recovered(self) -> None:
        sections = chunking.extract_recursive_grobid_sections(self.root)
        breadcrumbs = [s["breadcrumb"] for s in sections]

        # Empty <head n="2.1">Models</head> is not emitted as its own chunk,
        # and instead prefixes RAG-Sequence Model.
        self.assertNotIn("2.1 Models", breadcrumbs)
        self.assertIn("2.1 Models > RAG-Sequence Model", breadcrumbs)

        # <back><div type="annex"> is recovered while references & acknowledgements are excluded.
        self.assertTrue(any("Retrieval Collapse Analysis" in b for b in breadcrumbs))
        self.assertFalse(any("References" in b or "Acknowledgements" in b for b in breadcrumbs))

    def test_small_subsection_merges_only_within_same_major_section(self) -> None:
        sections = chunking.extract_recursive_grobid_sections(self.root)
        merged = chunking.merge_small_subsections(
            sections,
            self.budget,
            min_chunk_tokens=20,
            max_chunk_tokens=120,
        )
        # "2.5 Decoding" (9 words < 20 tokens) shares major_key "body:2" with "2.5 Decoding > RAG-Token"
        # and merges forward without touching "Abstract" or "1 Introduction" or "3 Results".
        self.assertEqual(merged[0]["breadcrumb"], "Abstract")
        self.assertEqual(merged[1]["breadcrumb"], "1 Introduction")
        decoding_sections = [s for s in merged if "2.5 Decoding" in s["breadcrumb"]]
        self.assertEqual(len(decoding_sections), 1)
        combined_text = " ".join(b.get("text", "") for b in decoding_sections[0]["blocks"])
        self.assertIn("At test time decoding differs by model.", combined_text)
        self.assertIn("RAG-Token uses a standard autoregressive beam decoder", combined_text)

    def test_intra_div_s_tag_overlap_and_zero_cross_section_overlap(self) -> None:
        sections = chunking.extract_recursive_grobid_sections(self.root)
        doc = chunking.build_chunk_document(
            {"document_id": "2005.11401", "sections": sections},
            self.budget,
            strategy="recursive_grobid",
            chunk_size=55,
            overlap_size=18,
            min_chunk_tokens=15,
        )
        chunks = doc["chunks"]
        self.assertGreater(len(chunks), 5)

        for item in chunks:
            self.assertLessEqual(item["token_count"], 55)
            self.assertTrue(item["text"].startswith("Section: "))
            if item["chunk_index"] == 0:
                # First chunk of every section must never bleed overlap from the previous section.
                self.assertEqual(item["overlap_prev_tokens"], 0)

        # Multi-chunk section ("2.1 Models > RAG-Sequence Model") uses <s> overlap on c001+.
        rag_seq_chunks = [c for c in chunks if "RAG-Sequence Model" in c["section_breadcrumb"]]
        self.assertGreaterEqual(len(rag_seq_chunks), 2)
        self.assertGreater(rag_seq_chunks[1]["overlap_prev_tokens"], 0)

    def test_output_schema_compatible_with_embeddings_and_qdrant_loaders(self) -> None:
        sections = chunking.extract_recursive_grobid_sections(self.root)
        doc = chunking.build_chunk_document(
            {"document_id": "2005.11401", "sections": sections},
            self.budget,
            strategy="recursive_grobid",
            chunk_size=80,
            overlap_size=15,
            min_chunk_tokens=15,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "2005.11401_chunks.json").write_text(
                json.dumps(doc, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            emb_chunks = embeddings.load_chunks(out_dir)
            qd_chunks = qdrant_setup.load_chunks(out_dir)
            self.assertEqual(len(emb_chunks), len(doc["chunks"]))
            self.assertEqual(len(qd_chunks), len(doc["chunks"]))


if __name__ == "__main__":
    unittest.main()
