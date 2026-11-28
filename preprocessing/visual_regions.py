"""Detect and crop visual evidence regions from the arXiv PDFs.

GROBID is the primary structure detector. An optional Docling pass supplies an
independent layout fallback for figures, tables, and formulas. Crops and their
manifest are generated artifacts; source PDFs are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import requests

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "download_corpus" / "rag_corpus" / "pdfs"
OUTPUT_DIR = ROOT / "preprocessing" / "data" / "visual_regions"
TEI_DIR = OUTPUT_DIR / "tei"
MANIFEST_PATH = OUTPUT_DIR / "regions.jsonl"
NS = {"tei": "http://www.tei-c.org/ns/1.0"}
LOG = logging.getLogger(__name__)


def clean_text(element: ET.Element | None) -> str:
    return re.sub(r"\s+", " ", "".join(element.itertext()) if element is not None else "").strip()


def _page_sizes(root: ET.Element) -> dict[int, tuple[float, float]]:
    result: dict[int, tuple[float, float]] = {}
    for surface in root.findall(".//tei:facsimile/tei:surface", NS):
        try:
            page = int(surface.attrib["n"])
            width = float(surface.attrib["lrx"]) - float(surface.attrib.get("ulx", 0))
            height = float(surface.attrib["lry"]) - float(surface.attrib.get("uly", 0))
        except (KeyError, TypeError, ValueError):
            continue
        if page > 0 and width > 0 and height > 0:
            result[page] = (width, height)
    return result


def _coords(value: str | None) -> list[tuple[int, float, float, float, float]]:
    """Parse GROBID coords: page,x,y,width,height; multiple boxes use ';'."""
    parsed = []
    for part in (value or "").split(";"):
        try:
            page, x, y, width, height = (float(v) for v in part.split(","))
            if page >= 1 and width > 0 and height > 0:
                parsed.append((int(page), x, y, width, height))
        except (TypeError, ValueError):
            continue
    return parsed


def _caption(element: ET.Element) -> str:
    caption = next((child for child in element if child.tag.rsplit("}", 1)[-1] == "head"), None)
    label = next((child for child in element if child.tag.rsplit("}", 1)[-1] == "label"), None)
    values = [clean_text(item) for item in (label, caption) if clean_text(item)]
    return ": ".join(values)


def grobid_regions(tei_path: Path, document_id: str, pdf_sha256: str) -> list[dict[str, Any]]:
    root = ET.parse(tei_path).getroot()
    page_sizes = _page_sizes(root)
    regions: list[dict[str, Any]] = []

    for element in root.findall(".//tei:text/tei:body//tei:figure", NS):
        figure_type = element.attrib.get("type", "").lower()
        kind = "table" if figure_type == "table" or element.find("tei:table", NS) is not None else "figure"
        boxes = _coords(element.attrib.get("coords"))
        if not boxes:
            # Some GROBID versions place coordinates on a nested graphic/table.
            boxes = [box for child in element.iter() for box in _coords(child.attrib.get("coords"))]
        for page_no, x, y, width, height in boxes:
            page_width, page_height = page_sizes.get(page_no, (0.0, 0.0))
            if page_width <= 0 or page_height <= 0:
                continue
            caption = _caption(element)
            region_text = clean_text(element)
            regions.append({
                "document_id": document_id,
                "source_pdf_sha256": pdf_sha256,
                "page_number": page_no,
                "region_type": kind,
                "bbox_norm": [x / page_width, y / page_height,
                              (x + width) / page_width, (y + height) / page_height],
                "bbox_source": "grobid_pdf_points_top_left",
                "caption": caption,
                "extracted_text": region_text,
                "detected_by": [{"name": "grobid", "confidence": None}],
            })

    for element in root.findall(".//tei:text/tei:body//tei:formula", NS):
        for page_no, x, y, width, height in _coords(element.attrib.get("coords")):
            page_width, page_height = page_sizes.get(page_no, (0.0, 0.0))
            if page_width <= 0 or page_height <= 0:
                continue
            regions.append({
                "document_id": document_id,
                "source_pdf_sha256": pdf_sha256,
                "page_number": page_no,
                "region_type": "formula",
                "bbox_norm": [x / page_width, y / page_height,
                              (x + width) / page_width, (y + height) / page_height],
                "bbox_source": "grobid_pdf_points_top_left",
                "caption": clean_text(element.find("tei:label", NS)),
                "extracted_text": clean_text(element),
                "detected_by": [{"name": "grobid", "confidence": None}],
            })
    return regions


def docling_regions(pdf_path: Path, document_id: str, pdf_sha256: str) -> list[dict[str, Any]]:
    """Run the optional layout fallback and normalize its boxes per page."""
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise RuntimeError(
            "Docling fallback requested but unavailable. Install the visual-fallback extra."
        ) from exc

    document = DocumentConverter().convert(str(pdf_path)).document
    result: list[dict[str, Any]] = []
    for item, _level in document.iterate_items():
        label = str(getattr(item, "label", "")).lower().split(".")[-1]
        if label not in {"table", "picture", "formula"}:
            continue
        for prov in getattr(item, "prov", []) or []:
            page_no = int(prov.page_no)
            page = document.pages.get(page_no) or document.pages.get(str(page_no))
            if page is None:
                continue
            size = page.size
            bbox = prov.bbox.to_top_left_origin(page_height=size.height)
            width, height = float(size.width), float(size.height)
            if width <= 0 or height <= 0:
                continue
            kind = "table" if label == "table" else "formula" if label == "formula" else "figure"
            caption_obj = getattr(item, "caption", None)
            caption = str(caption_obj) if caption_obj is not None else ""
            text = str(getattr(item, "text", "") or "")
            result.append({
                "document_id": document_id,
                "source_pdf_sha256": pdf_sha256,
                "page_number": page_no,
                "region_type": kind,
                "bbox_norm": [float(bbox.l) / width, float(bbox.t) / height,
                              float(bbox.r) / width, float(bbox.b) / height],
                "bbox_source": "docling_page_normalized",
                "caption": caption,
                "extracted_text": text,
                "detected_by": [{"name": "docling", "confidence": None}],
            })
    return result


def _iou(a: list[float], b: list[float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def merge_detections(regions: list[dict[str, Any]], threshold: float = 0.55) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for candidate in regions:
        duplicate = next((known for known in merged
                          if known["page_number"] == candidate["page_number"]
                          and known["region_type"] == candidate["region_type"]
                          and _iou(known["bbox_norm"], candidate["bbox_norm"]) >= threshold), None)
        if duplicate is None:
            merged.append(candidate)
            continue
        duplicate["detected_by"].extend(candidate["detected_by"])
        if not duplicate.get("caption"):
            duplicate["caption"] = candidate.get("caption", "")
        if not duplicate.get("extracted_text"):
            duplicate["extracted_text"] = candidate.get("extracted_text", "")
        if candidate.get("_fallback_image") is not None:
            duplicate["_fallback_image"] = candidate["_fallback_image"]
    return merged


def _crop_pdf_region(page: Any, normalized: list[float], dpi: int, margin_pt: float):
    import pymupdf

    # GROBID/Docling boxes are top-left based and normalized to the visible
    # CropBox. PyMuPDF clip coordinates use the page's unrotated local space,
    # whose origin is the CropBox top-left (not the PDF-space CropBox offset).
    cropbox = page.cropbox
    x0 = normalized[0] * cropbox.width
    y0 = normalized[1] * cropbox.height
    x1 = normalized[2] * cropbox.width
    y1 = normalized[3] * cropbox.height
    rect = pymupdf.Rect(x0, y0, x1, y1) + (-margin_pt, -margin_pt, margin_pt, margin_pt)
    if page.rotation:
        rect = rect * page.rotation_matrix
    rect = rect & page.rect
    if rect.is_empty or rect.is_infinite:
        raise ValueError("Detector returned an empty/out-of-page box")
    return page.get_pixmap(clip=rect, dpi=dpi)


def _stable_region_id(region: dict[str, Any]) -> str:
    identity = json.dumps({
        "document_id": region["document_id"],
        "pdf_sha256": region["source_pdf_sha256"],
        "page": region["page_number"],
        "type": region["region_type"],
        "bbox": [round(v, 5) for v in region["bbox_norm"]],
    }, sort_keys=True, separators=(",", ":"))
    short = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"{region['document_id']}:{region['region_type']}:p{region['page_number']:04d}:{short}"


def extract_document(
    pdf_path: Path,
    document_id: str,
    grobid_url: str,
    dpi: int = 220,
    use_docling_fallback: bool = True,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    import pymupdf

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEI_DIR.mkdir(parents=True, exist_ok=True)
    pdf_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    tei_path = TEI_DIR / f"{document_id}.tei.xml"
    tei_hash_path = tei_path.with_suffix(".sha256")
    grobid_error: Exception | None = None
    try:
        cached_tei_is_current = (
            tei_path.is_file()
            and tei_hash_path.is_file()
            and tei_hash_path.read_text(encoding="ascii").strip() == pdf_hash
        )
        if not cached_tei_is_current or overwrite:
            fields = [("segmentSentences", "1"), ("teiCoordinates", "figure"),
                      ("teiCoordinates", "formula")]
            with pdf_path.open("rb") as pdf_file:
                response = requests.post(
                    grobid_url.rstrip("/") + "/api/processFulltextDocument",
                    files={"input": (pdf_path.name, pdf_file, "application/pdf")},
                    data=fields,
                    timeout=300,
                )
            response.raise_for_status()
            if b"<TEI" not in response.content and b":TEI" not in response.content:
                raise RuntimeError(f"GROBID did not return TEI for {pdf_path.name}")
            tei_path.write_bytes(response.content)
            tei_hash_path.write_text(pdf_hash + "\n", encoding="ascii")
        regions = grobid_regions(tei_path, document_id, pdf_hash)
    except Exception as exc:
        if not use_docling_fallback:
            raise
        grobid_error = exc
        LOG.warning("GROBID failed for %s; trying Docling fallback: %s", document_id, exc)
        regions = []

    if use_docling_fallback:
        try:
            fallback_regions = docling_regions(pdf_path, document_id, pdf_hash)
            regions.extend(fallback_regions)
        except RuntimeError:
            if grobid_error is not None:
                raise RuntimeError(
                    f"GROBID failed for {document_id} and Docling fallback is unavailable. "
                    "Start GROBID or install the visual-fallback extra."
                ) from grobid_error
            LOG.warning("Docling fallback unavailable; using GROBID detections only.")
        except Exception as exc:
            if grobid_error is not None:
                raise RuntimeError(
                    f"GROBID and Docling both failed for {document_id}; no visual detections available."
                ) from exc
            LOG.warning("Docling fallback failed for %s: %s", document_id, exc)
    regions = merge_detections(regions)

    pdf = pymupdf.open(pdf_path)
    saved: list[dict[str, Any]] = []
    for region in regions:
        page_no = region["page_number"]
        if page_no < 1 or page_no > pdf.page_count:
            continue
        region_id = _stable_region_id(region)
        crop_path = OUTPUT_DIR / document_id / (
            f"{region_id.rsplit(':', 1)[-1]}_dpi{dpi}_m8.png"
        )
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        if not crop_path.exists() or overwrite:
            crop = _crop_pdf_region(pdf[page_no - 1], region["bbox_norm"], dpi, 8.0)
            crop.save(crop_path)
        crop_hash = hashlib.sha256(crop_path.read_bytes()).hexdigest()
        clean = {key: value for key, value in region.items() if not key.startswith("_")}
        clean.update({
            "schema_version": 1,
            "region_id": region_id,
            "bbox_space": "normalized_top_left_0_1",
            "crop_uri": str(crop_path.relative_to(ROOT)),
            "crop_sha256": crop_hash,
            "crop_dpi": dpi,
            "margin_points": 8.0,
        })
        saved.append(clean)
    pdf.close()

    # One atomic manifest per paper; an interrupted run cannot leave a partial file.
    manifest = OUTPUT_DIR / f"{document_id}.jsonl"
    temp = manifest.with_suffix(".jsonl.tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in saved), encoding="utf-8")
    temp.replace(manifest)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="*", help="arXiv IDs; defaults to all local PDFs")
    parser.add_argument("--grobid-url", default="http://localhost:8070")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--no-docling-fallback", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    try:
        import pymupdf  # noqa: F401 - fail before processing/writing a partial manifest.
    except ImportError as exc:
        raise SystemExit(
            "PyMuPDF is missing from this environment. The previous `uv sync` did not finish; "
            "complete dependency sync, then rerun this command."
        ) from exc
    if args.ids:
        pdfs = [PDF_DIR / f"{item}.pdf" for item in args.ids]
    else:
        pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {PDF_DIR}")

    start = time.perf_counter()
    all_regions = []
    failures: list[str] = []
    for pdf_path in pdfs:
        if not pdf_path.is_file():
            LOG.warning("PDF not found, skipping: %s", pdf_path)
            failures.append(f"missing PDF: {pdf_path}")
            continue
        try:
            regions = extract_document(
                pdf_path,
                pdf_path.stem,
                args.grobid_url,
                args.dpi,
                not args.no_docling_fallback,
                args.overwrite,
            )
            all_regions.extend(regions)
            print(f"{pdf_path.stem}: extracted {len(regions)} visual regions")
        except Exception as exc:
            LOG.exception("Visual extraction failed for %s: %s", pdf_path.name, exc)
            failures.append(f"{pdf_path.name}: {exc}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_regions = []
    current_pdf_hashes = {
        path.stem: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in PDF_DIR.glob("*.pdf") if path.is_file()
    }
    for per_paper in sorted(OUTPUT_DIR.glob("*.jsonl")):
        if per_paper == MANIFEST_PATH:
            continue
        for line in per_paper.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                expected_hash = current_pdf_hashes.get(row.get("document_id"))
                crop_uri = row.get("crop_uri")
                crop_path = ROOT / crop_uri if crop_uri else None
                if (expected_hash is not None
                        and row.get("source_pdf_sha256") == expected_hash
                        and crop_path is not None and crop_path.is_file()):
                    all_regions.append(row)
    temp_manifest = MANIFEST_PATH.with_suffix(".jsonl.tmp")
    temp_manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_regions),
        encoding="utf-8",
    )
    temp_manifest.replace(MANIFEST_PATH)
    print(json.dumps({
        "papers": len(pdfs),
        "regions": len(all_regions),
        "failed_papers": len(failures),
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "manifest": str(MANIFEST_PATH.relative_to(ROOT)),
    }, indent=2))
    if failures:
        raise SystemExit(f"Visual extraction failed for {len(failures)} paper(s): " + "; ".join(failures))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
