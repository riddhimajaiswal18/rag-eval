from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import pymupdf
except ImportError:  # The focused visual tests need the declared PyMuPDF dependency.
    pymupdf = None

from preprocessing import visual_regions


@unittest.skipIf(pymupdf is None, "PyMuPDF is not installed in the active environment")
class VisualCropTests(unittest.TestCase):
    def test_crop_uses_local_cropbox_coordinates_with_offset_cropbox(self):
        document = pymupdf.open()
        page = document.new_page(width=600, height=800)
        page.set_cropbox(pymupdf.Rect(50, 50, 550, 750))

        pixmap = visual_regions._crop_pdf_region(
            page, [0.1, 0.1, 0.3, 0.3], dpi=72, margin_pt=0
        )

        self.assertEqual((pixmap.width, pixmap.height), (100, 140))
        document.close()

    def test_docling_fallback_runs_when_grobid_request_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_path = root / "paper.pdf"
            document = pymupdf.open()
            document.new_page(width=600, height=800)
            document.save(pdf_path)
            document.close()

            output_dir = root / "visual_regions"
            tei_dir = output_dir / "tei"
            region = {
                "document_id": "paper",
                "source_pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
                "page_number": 1,
                "region_type": "table",
                "bbox_norm": [0.1, 0.1, 0.5, 0.5],
                "bbox_source": "docling_page_normalized",
                "caption": "Table 1",
                "extracted_text": "a table",
                "detected_by": [{"name": "docling", "confidence": None}],
            }
            with (
                patch.object(visual_regions, "ROOT", root),
                patch.object(visual_regions, "OUTPUT_DIR", output_dir),
                patch.object(visual_regions, "TEI_DIR", tei_dir),
                patch.object(visual_regions.requests, "post", side_effect=OSError("GROBID down")),
                patch.object(visual_regions, "docling_regions", return_value=[region]),
            ):
                rows = visual_regions.extract_document(pdf_path, "paper", "http://grobid")

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["detected_by"][0]["name"], "docling")
            self.assertTrue((root / rows[0]["crop_uri"]).is_file())


if __name__ == "__main__":
    unittest.main()
