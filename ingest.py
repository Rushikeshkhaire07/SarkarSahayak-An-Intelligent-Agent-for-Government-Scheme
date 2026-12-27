"""Phase 2 ingestion pipeline: PyMuPDF extraction + Tesseract OCR + table-aware chunking -> BGE-M3 (Ollama) -> NumPy index."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any
import unicodedata

import numpy as np
from PIL import Image
import pymupdf
import requests

try:
    import pytesseract
except ImportError:
    pytesseract = None


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_DIR / "data" / "raw"
DEFAULT_INDEX_DIR = PROJECT_DIR / "data" / "index"
DEFAULT_TESSDATA_DIR = PROJECT_DIR / "tessdata"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "bge-m3"
DEFAULT_OCR_LANG = "eng+hin+mar"
DEFAULT_OCR_DPI = 250
DEFAULT_MIN_OCR_CHARS = 50
DEFAULT_TESSERACT_CANDIDATES = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


def normalize_text(text: str) -> str:
    """Normalize Unicode, replace non-breaking spaces, and clean excessive whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    # Replace non-breaking spaces, zero-width spaces, and tabs.
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def configure_tesseract(tessdata_dir: Path = DEFAULT_TESSDATA_DIR, requested_lang: str = DEFAULT_OCR_LANG) -> tuple[bool, str, str | None]:
    """Locate Tesseract binary and choose available languages from tessdata_dir (or system default)."""
    if pytesseract is None:
        return False, "", "pytesseract is not installed (`pip install pytesseract`)."

    which = shutil.which("tesseract")
    if which:
        pytesseract.pytesseract.tesseract_cmd = which
    else:
        for candidate in DEFAULT_TESSERACT_CANDIDATES:
            if candidate.exists():
                pytesseract.pytesseract.tesseract_cmd = str(candidate)
                break
        else:
            return False, "", "Tesseract binary not found on PATH or in Program Files."

    tessdata_arg: str | None = None
    available_langs: set[str] = set()

    if tessdata_dir.exists():
        found = {p.stem for p in tessdata_dir.glob("*.traineddata")}
        if found:
            available_langs = found
            tessdata_arg = str(tessdata_dir)

    if not available_langs:
        try:
            available_langs = set(pytesseract.get_languages(config=""))
        except Exception:
            available_langs = {"eng"}

    wanted = [part.strip() for part in requested_lang.split("+") if part.strip()]
    usable = [lang for lang in wanted if lang in available_langs]
    if not usable:
        usable = ["eng"] if "eng" in available_langs else sorted(available_langs)[:1]
    if not usable:
        return False, "", "No Tesseract .traineddata language packs found."

    missing = [lang for lang in wanted if lang not in available_langs]
    if missing:
        print(
            f"Warning: OCR language pack(s) missing: {', '.join(missing)}. "
            f"Using: {'+'.join(usable)}"
        )

    return True, "+".join(usable), tessdata_arg


def run_page_ocr(
    page: pymupdf.Page,
    ocr_lang: str,
    tessdata_dir: str | None,
    dpi: int = DEFAULT_OCR_DPI,
) -> str:
    """Render a PDF page to grayscale image and extract text with Tesseract OCR."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    image = Image.frombytes("L", [pix.width, pix.height], pix.samples)
    config = "--psm 6"
    old_prefix = os.environ.get("TESSDATA_PREFIX")
    if tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = str(tessdata_dir)
    try:
        raw = pytesseract.image_to_string(image, lang=ocr_lang, config=config)
    finally:
        if tessdata_dir:
            if old_prefix is None:
                os.environ.pop("TESSDATA_PREFIX", None)
            else:
                os.environ["TESSDATA_PREFIX"] = old_prefix
    return normalize_text(raw)


def _rect_overlap_ratio(inner: pymupdf.Rect, outer: pymupdf.Rect) -> float:
    """Fraction of `inner` area that overlaps `outer`."""
    inter = inner & outer
    if inter.is_empty:
        return 0.0
    area = inner.get_area()
    if area <= 0:
        return 0.0
    return inter.get_area() / area


def _clean_cell(value: Any) -> str:
    """Clean a single table cell so Markdown table rows stay single-line."""
    if value is None:
        return ""
    text = normalize_text(str(value))
    text = text.replace("\n", " ").replace("|", "\\|")
    return re.sub(r"\s+", " ", text).strip()


def _table_to_markdown(rows: list[list[Any]]) -> str:
    """Convert extracted table rows into a compact, readable Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [_clean_cell(cell) for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if len(cleaned_rows) < 2:
        return ""

    num_cols = max(len(r) for r in cleaned_rows)
    if num_cols < 2:
        return ""

    # Pad shorter rows so every row has the same column count.
    padded = [r + [""] * (num_cols - len(r)) for r in cleaned_rows]
    header = padded[0]
    sep = ["---"] * num_cols
    body = padded[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _find_table_heading(text_blocks: list[tuple[pymupdf.Rect, str]], table_rect: pymupdf.Rect) -> str:
    """Grab a short heading/caption immediately above a table (within ~65 pt) for context."""
    best_dist = 65.0
    best_text = ""
    for rect, text in text_blocks:
        if rect.y1 <= table_rect.y0 + 6:
            dist = table_rect.y0 - rect.y1
            if 0 <= dist <= best_dist and len(text) <= 180:
                last_line = text.splitlines()[-1].strip()
                if last_line:
                    best_dist = dist
                    best_text = last_line
    return best_text


def _is_heading_line(line: str) -> bool:
    """Simple heuristic for section headings in English, Hindi, or Marathi documents."""
    s = line.strip()
    if not s or len(s) > 110:
        return False
    if s.endswith((".", "।", "?", "!")):
        return False
    if s.endswith(":"):
        return True
    if re.match(r"^(?:\d+(?:\.\d+)*[.)]\s+|[A-Z][A-Z0-9 &/\-]{3,}$)", s):
        return True
    words = s.split()
    return 1 <= len(words) <= 10 and s[0].isupper() and len(s) <= 75


_CORRUPTED_DEV_TOKENS = (
    # Broken Marathi CMap signatures (short-i 'ि' -> 'ह', reph 'र्' -> 'ण')
    "महहला",
    "हनणणय",
    "हवकास",
    "हवभाग",
    "हदनांक",
    "आहण",
    "अहधवास",
    "काडण",
    "अजण",
    "कमणचारी",
    "पयणवेहक",
    "सेहवका",
    "हवतरण",
    "हवदयाथी",
    "ललक",
    "वार्थषक",
    "लाभािी",
    "हमळ",
    "हिल",
    # Broken Hindi CMap signatures (short-i 'ि' -> 'व'/'म'/'क'/'ल', anusvara 'ं' -> '.')
    "ववत्तीय",
    "ववप्रेषण",
    "वपछली",
    "वववरण",
    "ववभाग",
    "ववकास",
    "ववशेष",
    "ववमा",
    "ममशन",
    "ममल",
    "ककमी",
    "ककया",
    "ककसी",
    "बैंकक",
    "लगिग",
    "िीतर",
    "मावेशन",
    "म.त्री",
    "गा.वों",
    "शाममल",
    "ननय",
    "केंकित",
)


def is_corrupted_devanagari(text: str) -> bool:
    """Detect broken ToUnicode CMap text layers common in older Marathi/Hindi govt PDFs."""
    # Check raw text BEFORE ZWJ stripping too, since broken Hindi PDFs spam U+200D.
    zwj_count = text.count("\u200d")
    dev_chars = re.findall(r"[\u0900-\u097F]", text)
    if len(dev_chars) < 40:
        return False

    bad_hits = sum(text.count(tok) for tok in _CORRUPTED_DEV_TOKENS)
    if bad_hits >= 2:
        return True

    if zwj_count >= 15 and bad_hits >= 1:
        return True

    # Normal Hindi/Marathi prose contains many 'ि' (U+093F) matras; broken CMaps drop nearly all of them.
    short_i_count = text.count("\u093f")
    if len(dev_chars) >= 150 and short_i_count == 0 and (
        text.count("ह") >= 5 or text.count("वव") >= 2 or text.count("मम") >= 2 or text.count("कक") >= 2
    ):
        return True
    if any(p in text for p in ("हह", "वव", "मम", "कक")) and short_i_count < max(2, len(dev_chars) // 80):
        return True
    return False


def extract_pdf_pages(
    pdf_path: Path,
    *,
    ocr_enabled: bool = True,
    ocr_ready: bool = False,
    ocr_lang: str = DEFAULT_OCR_LANG,
    tessdata_dir: str | None = None,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    min_ocr_chars: int = DEFAULT_MIN_OCR_CHARS,
    force_ocr: bool = False,
) -> list[dict[str, Any]]:
    """Extract prose blocks and intact Markdown tables from each page, falling back to OCR for scanned pages."""
    pages: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc):
            page_num = page_index + 1
            table_entries: list[dict[str, Any]] = []
            table_rects: list[pymupdf.Rect] = []
            prose_text = ""
            ocr_used = False

            if not force_ocr:
                # 1. Extract tables first so we can keep them intact and avoid duplicating them in prose.
                try:
                    found_tables = page.find_tables()
                    raw_tables = found_tables.tables if found_tables else []
                except Exception:
                    raw_tables = []

                all_text_blocks: list[tuple[pymupdf.Rect, str]] = []
                for block in page.get_text("blocks"):
                    # Block tuple: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text.
                    if len(block) >= 7 and block[6] == 0:
                        b_text = normalize_text(block[4])
                        if b_text:
                            all_text_blocks.append((pymupdf.Rect(block[:4]), b_text))

                for tbl in raw_tables:
                    try:
                        rows = tbl.extract()
                    except Exception:
                        continue
                    md = _table_to_markdown(rows)
                    if not md:
                        continue
                    t_rect = pymupdf.Rect(tbl.bbox)
                    heading = _find_table_heading(all_text_blocks, t_rect)
                    full_table_text = f"{heading}\n\n{md}" if heading else md
                    table_rects.append(t_rect)
                    table_entries.append(
                        {
                            "text": full_table_text,
                            "y0": float(t_rect.y0),
                            "rows": len([r for r in rows if any(_clean_cell(c) for c in r)]),
                        }
                    )

                # 2. Keep only prose blocks that don't sit inside an extracted table.
                prose_blocks: list[str] = []
                for rect, b_text in all_text_blocks:
                    inside_table = any(
                        _rect_overlap_ratio(rect, t_rect) >= 0.5 for t_rect in table_rects
                    )
                    if not inside_table:
                        prose_blocks.append(b_text)
                prose_text = normalize_text("\n\n".join(prose_blocks))

            total_extracted_chars = len(re.sub(r"\s+", "", prose_text)) + sum(
                len(re.sub(r"\s+", "", t["text"])) for t in table_entries
            )
            has_images = len(page.get_images()) > 0
            corrupted_dev = (not force_ocr) and (
                is_corrupted_devanagari(prose_text)
                or any(is_corrupted_devanagari(t["text"]) for t in table_entries)
            )
            # Raw block text before normalize_text may contain ZWJ spam; check raw page text too.
            if not force_ocr and not corrupted_dev:
                raw_page_text = page.get_text("text") or ""
                if is_corrupted_devanagari(raw_page_text):
                    corrupted_dev = True

            needs_ocr = (
                force_ocr
                or corrupted_dev
                or (total_extracted_chars < min_ocr_chars)
                or (has_images and not table_entries and len(re.sub(r"\s+", "", prose_text)) < 100)
            )

            if ocr_enabled and needs_ocr:
                if ocr_ready:
                    # Corrupted Devanagari CMaps benefit hugely from targeted lang at 300 DPI.
                    effective_lang = ocr_lang
                    effective_dpi = ocr_dpi
                    if corrupted_dev:
                        effective_dpi = max(ocr_dpi, 300)
                        fname_l = pdf_path.name.lower()
                        if "_hi" in fname_l or "hindi" in fname_l:
                            effective_lang = "hin+eng" if "eng" in ocr_lang else "hin"
                        elif "_mr" in fname_l or "marathi" in fname_l or "महाराष्ट्र" in prose_text:
                            effective_lang = "mar+eng" if "eng" in ocr_lang else "mar"
                    ocr_text = run_page_ocr(
                        page,
                        ocr_lang=effective_lang,
                        tessdata_dir=tessdata_dir,
                        dpi=effective_dpi,
                    )
                    if (
                        force_ocr
                        or corrupted_dev
                        or len(re.sub(r"\s+", "", ocr_text)) > len(re.sub(r"\s+", "", prose_text))
                    ):
                        prose_text = ocr_text
                        ocr_used = True
                        if force_ocr or corrupted_dev:
                            table_entries = []
                else:
                    print(
                        f"Warning: {pdf_path.name} p.{page_num} needs OCR "
                        f"({'corrupted Devanagari font' if corrupted_dev else 'looks scanned'}) "
                        "but OCR is unavailable."
                    )

            pages.append(
                {
                    "file": pdf_path.name,
                    "page": page_num,
                    "text": prose_text,
                    "tables": table_entries,
                    "ocr_used": ocr_used,
                }
            )
    return pages


def _find_break_pos(text: str, start: int, end: int) -> int:
    """Prefer breaking at paragraph, line, or sentence endings (including Devanagari danda)."""
    window = text[start:end]
    min_cut = int(len(window) * 0.45)
    for sep in ("\n\n", "। ", ". ", "? ", "! ", "; ", "\n", " "):
        idx = window.rfind(sep)
        if idx >= min_cut:
            return start + idx + len(sep)
    return end


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split an oversized paragraph at sentence boundaries with overlap."""
    chunks: list[str] = []
    start = 0
    total = len(text)
    while start < total:
        end = min(start + chunk_size, total)
        cut = _find_break_pos(text, start, end) if end < total else total
        piece = text[start:cut].strip()
        if piece:
            chunks.append(piece)
        if cut >= total:
            break
        next_start = max(cut - overlap, start + 1)
        space_pos = text.find(" ", next_start, cut)
        if space_pos != -1 and space_pos < cut - 1:
            next_start = space_pos + 1
        start = next_start
    return chunks


def chunk_page_text(
    text: str,
    chunk_size: int = 900,
    overlap: int = 150,
    min_chunk_chars: int = 120,
) -> list[str]:
    """Paragraph- and heading-aware chunking for prose text."""
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: list[str] = []
    i = 0
    while i < len(paragraphs):
        para = paragraphs[i]
        # Keep a standalone heading attached to the paragraph right after it.
        if _is_heading_line(para) and i + 1 < len(paragraphs):
            units.append(f"{para}\n{paragraphs[i + 1]}")
            i += 2
        else:
            units.append(para)
            i += 1

    chunks: list[str] = []
    current = ""

    for unit in units:
        if len(unit) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_long_text(unit, chunk_size, overlap))
            continue

        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            current = unit

    if current.strip():
        chunks.append(current.strip())

    # Merge tiny trailing fragment into the previous chunk if it stays reasonable.
    if len(chunks) >= 2 and len(chunks[-1]) < min_chunk_chars:
        if len(chunks[-2]) + len(chunks[-1]) + 2 <= int(chunk_size * 1.25):
            chunks[-2] = f"{chunks[-2]}\n\n{chunks[-1]}"
            chunks.pop()

    return chunks


def build_chunks(
    input_dir: Path,
    chunk_size: int = 900,
    overlap: int = 150,
    *,
    ocr_enabled: bool = True,
    ocr_lang: str = DEFAULT_OCR_LANG,
    tessdata_dir: Path = DEFAULT_TESSDATA_DIR,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    min_ocr_chars: int = DEFAULT_MIN_OCR_CHARS,
    force_ocr: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read all PDFs in input_dir and produce text + intact table chunks with metadata."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {input_dir}. Add government scheme PDFs there and re-run ingest.py."
        )

    ocr_ready = False
    active_ocr_lang = ""
    active_tessdata: str | None = None
    if ocr_enabled:
        ocr_ready, active_ocr_lang, err_or_dir = configure_tesseract(
            tessdata_dir=tessdata_dir,
            requested_lang=ocr_lang,
        )
        if ocr_ready:
            active_tessdata = err_or_dir
            print(f"OCR ready: lang={active_ocr_lang}, tessdata={active_tessdata or 'system default'}")
        else:
            print(f"OCR disabled ({err_or_dir})")

    all_chunks: list[dict[str, Any]] = []
    empty_pages: list[dict[str, Any]] = []
    ocr_pages: list[dict[str, Any]] = []
    total_pages = 0
    num_text_chunks = 0
    num_table_chunks = 0

    for pdf_path in pdf_files:
        pages = extract_pdf_pages(
            pdf_path,
            ocr_enabled=ocr_enabled,
            ocr_ready=ocr_ready,
            ocr_lang=active_ocr_lang or ocr_lang,
            tessdata_dir=active_tessdata,
            ocr_dpi=ocr_dpi,
            min_ocr_chars=min_ocr_chars,
            force_ocr=force_ocr,
        )
        total_pages += len(pages)
        for page_info in pages:
            page_chunks_added = 0
            if page_info["ocr_used"]:
                ocr_pages.append({"file": page_info["file"], "page": page_info["page"]})

            pieces = chunk_page_text(
                page_info["text"],
                chunk_size=chunk_size,
                overlap=overlap,
            )
            for idx, piece in enumerate(pieces, start=1):
                chunk_id = f"{page_info['file']}::p{page_info['page']}::t{idx}"
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "file": page_info["file"],
                        "page": page_info["page"],
                        "text": piece,
                        "chunk_type": "text",
                        "ocr_used": page_info["ocr_used"],
                    }
                )
                num_text_chunks += 1
                page_chunks_added += 1

            for t_idx, table in enumerate(page_info["tables"], start=1):
                chunk_id = f"{page_info['file']}::p{page_info['page']}::tbl{t_idx}"
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "file": page_info["file"],
                        "page": page_info["page"],
                        "text": table["text"],
                        "chunk_type": "table",
                        "ocr_used": False,
                    }
                )
                num_table_chunks += 1
                page_chunks_added += 1

            if page_chunks_added == 0:
                empty_pages.append({"file": page_info["file"], "page": page_info["page"]})

    stats = {
        "pdf_files": [p.name for p in pdf_files],
        "num_pdfs": len(pdf_files),
        "total_pages": total_pages,
        "ocr_pages": ocr_pages,
        "num_ocr_pages": len(ocr_pages),
        "ocr_lang": active_ocr_lang if ocr_ready else None,
        "empty_or_scanned_pages": empty_pages,
        "num_chunks": len(all_chunks),
        "num_text_chunks": num_text_chunks,
        "num_table_chunks": num_table_chunks,
    }
    return all_chunks, stats


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit length so cosine similarity equals dot product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


_HTTP_SESSION = requests.Session()


def embed_texts_ollama(
    texts: list[str],
    model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    batch_size: int = 16,
    timeout: int = 120,
    keep_alive: str = "30m",
) -> np.ndarray:
    """Generate normalized BGE-M3 embeddings via Ollama's /api/embed endpoint."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    url = f"{ollama_url.rstrip('/')}/api/embed"
    all_vecs: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            resp = _HTTP_SESSION.post(
                url,
                json={"model": model, "input": batch, "keep_alive": keep_alive},
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {ollama_url}. "
                "Make sure Ollama is running (`ollama serve`)."
            ) from exc

        if resp.status_code != 200:
            raise RuntimeError(
                f"Ollama /api/embed returned HTTP {resp.status_code}: {resp.text.strip()}. "
                f"Check that model '{model}' is installed (`ollama pull {model}`)."
            )

        data = resp.json()
        embeddings = data.get("embeddings")
        if not embeddings or len(embeddings) != len(batch):
            raise RuntimeError(
                f"Unexpected response from Ollama /api/embed for batch starting at {i}."
            )
        all_vecs.extend(embeddings)

    arr = np.asarray(all_vecs, dtype=np.float32)
    return l2_normalize(arr)


def save_index(
    index_dir: Path,
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    stats: dict[str, Any],
    embed_model: str,
    chunk_size: int,
    overlap: int,
) -> None:
    """Persist embeddings (NumPy .npz), chunks (JSON), and index metadata (JSON)."""
    index_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(index_dir / "embeddings.npz", embeddings=embeddings)

    with (index_dir / "chunks.json").open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_phase": 2,
        "embed_backend": "ollama",
        "embed_model": embed_model,
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "chunk_size": chunk_size,
        "overlap": overlap,
        **stats,
    }
    with (index_dir / "index_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDFs from data/raw (with OCR fallback and intact tables) into a NumPy + BGE-M3 index."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-ocr", action="store_true", help="Disable Tesseract OCR fallback.")
    parser.add_argument("--force-ocr", action="store_true", help="Run OCR on every page.")
    parser.add_argument("--ocr-lang", type=str, default=DEFAULT_OCR_LANG)
    parser.add_argument("--tessdata-dir", type=Path, default=DEFAULT_TESSDATA_DIR)
    parser.add_argument("--ocr-dpi", type=int, default=DEFAULT_OCR_DPI)
    parser.add_argument("--min-ocr-chars", type=int, default=DEFAULT_MIN_OCR_CHARS)
    parser.add_argument("--no-embed", action="store_true", help="Extract and chunk only (skip Ollama embedding).")
    args = parser.parse_args()

    print(f"Reading PDFs from: {args.input_dir}")
    chunks, stats = build_chunks(
        args.input_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        ocr_enabled=not args.no_ocr,
        ocr_lang=args.ocr_lang,
        tessdata_dir=args.tessdata_dir,
        ocr_dpi=args.ocr_dpi,
        min_ocr_chars=args.min_ocr_chars,
        force_ocr=args.force_ocr,
    )
    print(
        f"Found {stats['num_pdfs']} PDF(s), {stats['total_pages']} page(s), "
        f"{stats['num_chunks']} chunk(s) "
        f"(text={stats['num_text_chunks']}, table={stats['num_table_chunks']}, "
        f"ocr_pages={stats['num_ocr_pages']})."
    )
    if stats["ocr_pages"]:
        print(f"OCR used on page(s): {stats['ocr_pages']}")
    if stats["empty_or_scanned_pages"]:
        print(f"Warning: {len(stats['empty_or_scanned_pages'])} page(s) still empty: {stats['empty_or_scanned_pages']}")

    if not chunks:
        raise RuntimeError("No text or tables were extracted from any PDF.")

    if args.no_embed:
        args.index_dir.mkdir(parents=True, exist_ok=True)
        with (args.index_dir / "chunks.json").open("w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        with (args.index_dir / "index_meta.json").open("w", encoding="utf-8") as f:
            json.dump({**stats, "pipeline_phase": 2, "embed_model": None}, f, ensure_ascii=False, indent=2)
        print(f"Saved extracted chunks (no embeddings) to {args.index_dir}.")
        return

    print(f"Embedding {len(chunks)} chunk(s) using Ollama model '{args.embed_model}'...")
    embeddings = embed_texts_ollama(
        [c["text"] for c in chunks],
        model=args.embed_model,
        ollama_url=args.ollama_url,
        batch_size=args.batch_size,
    )

    save_index(
        index_dir=args.index_dir,
        chunks=chunks,
        embeddings=embeddings,
        stats=stats,
        embed_model=args.embed_model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    print(
        f"Saved index to {args.index_dir} "
        f"(shape={embeddings.shape}, dtype={embeddings.dtype})."
    )


if __name__ == "__main__":
    main()
