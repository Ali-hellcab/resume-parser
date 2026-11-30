#!/usr/bin/env python3
"""Extract raw text from a resume file and print it to stdout.

Usage: python extract_text.py <file>
Heavy models (EasyOCR, Whisper) are imported lazily, only when needed.
"""
import gc
import os
import sys
import tempfile
from io import BytesIO

MAX_FILE_MB = 15
MAX_TEXT_CHARS = 12000
MAX_IMAGE_SIDE = 1600
MAX_PDF_PAGES = 15
WHISPER_MODEL = "tiny"


def extract_pdf(data: bytes) -> str:
    import pdfplumber
    parts = []
    with pdfplumber.open(BytesIO(data)) as pdf:
        for page in pdf.pages[:MAX_PDF_PAGES]:
            parts.append(page.extract_text() or "")
            page.flush_cache()
    return "\n".join(parts)


def extract_docx(data: bytes) -> str:
    from docx import Document
    doc = Document(BytesIO(data))
    lines = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def extract_image(data: bytes) -> str:
    try:
        import easyocr
        import numpy as np
        from PIL import Image
    except ImportError:
        raise RuntimeError(
            "OCR dependencies missing. Run: pip install -r requirements-ocr.txt "
            "(or read the image visually if you can view images)."
        )
    img = Image.open(BytesIO(data)).convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    arr = np.array(img)
    del img
    reader = easyocr.Reader(["en"], gpu=False, quantize=True, verbose=False)
    try:
        lines = reader.readtext(arr, detail=0, paragraph=True)
    finally:
        del reader, arr
        gc.collect()
    return "\n".join(lines)


def extract_audio(data: bytes, suffix: str) -> str:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError("Audio dependencies missing. Run: pip install -r requirements-audio.txt")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        path = tmp.name
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=2)
    try:
        segments, _ = model.transcribe(path, beam_size=1, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments)
    finally:
        del model
        os.remove(path)
        gc.collect()
    return text


def extract_text(name: str, data: bytes) -> str:
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        return extract_pdf(data)
    if ext == "docx":
        return extract_docx(data)
    if ext in ("png", "jpg", "jpeg"):
        return extract_image(data)
    if ext in ("mp3", "wav"):
        return extract_audio(data, "." + ext)
    raise ValueError(f"Unsupported file type: .{ext}")


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: extract_text.py <file>", file=sys.stderr)
        return 2
    path = sys.argv[1]
    if not os.path.isfile(path):
        print(f"File not found: {path}", file=sys.stderr)
        return 1
    if os.path.getsize(path) > MAX_FILE_MB * 1024 * 1024:
        print(f"File too large (limit {MAX_FILE_MB} MB).", file=sys.stderr)
        return 1
    try:
        with open(path, "rb") as f:
            text = extract_text(os.path.basename(path), f.read())
    except Exception as e:
        print(f"Extraction failed: {e}", file=sys.stderr)
        return 1
    if not text.strip():
        print("No text could be extracted (scanned file? try the OCR extra).", file=sys.stderr)
        return 3
    print(text[:MAX_TEXT_CHARS])
    return 0


if __name__ == "__main__":
    sys.exit(main())
