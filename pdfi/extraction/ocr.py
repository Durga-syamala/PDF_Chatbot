"""OCR engine (Tesseract). One page, one worker, nothing kept in memory afterwards.

Pixel boxes are converted with pt = px * 72 / dpi. Pages render in displayed
(rotated) orientation, so OCR words share the space of native words.
"""
from __future__ import annotations
from dataclasses import dataclass, field

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import Output

from pdfi.config import Settings
from pdfi.models import Word, bbox_from_pixels

BLANK_DPI = 40
BLANK_RANGE = 25          # max-min gray level below this == blank page
OCR_TIMEOUT_S = 180


@dataclass
class OcrResult:
    words: list[Word] = field(default_factory=list)
    mean_conf: float = 0.0
    dpi: int = 0
    blank: bool = False


def configure_tesseract(s: Settings) -> None:
    pytesseract.pytesseract.tesseract_cmd = s.tesseract_cmd


def render_gray(page: "pymupdf.Page", dpi: int) -> Image.Image:
    """Render the page to a grayscale PIL image; the pixmap is freed immediately."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    try:
        return Image.frombytes("L", (pix.width, pix.height), pix.samples)
    finally:
        pix = None


def is_blank_page(page: "pymupdf.Page") -> bool:
    lo, hi = render_gray(page, BLANK_DPI).getextrema()
    return (hi - lo) < BLANK_RANGE


def words_from_tesseract(data: dict, page_no: int, dpi: int) -> list[Word]:
    words: list[Word] = []
    line_key = None
    line_idx = -1
    for i, raw in enumerate(data["text"]):
        text = (raw or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if not text or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        if key != line_key:
            line_key, line_idx = key, line_idx + 1
        x, y, w, h = (data[k][i] for k in ("left", "top", "width", "height"))
        words.append(Word(text=text, bbox=bbox_from_pixels(x, y, x + w, y + h, dpi), page=page_no,
                          block=data["block_num"][i], line=line_idx, word_no=len(words),
                          source="ocr", conf=conf))
    return words


def _ocr_at(page: "pymupdf.Page", page_no: int, dpi: int, s: Settings) -> OcrResult:
    img = render_gray(page, dpi)
    try:
        data = pytesseract.image_to_data(img, lang=s.ocr_lang, config="--psm 3",
                                         output_type=Output.DICT, timeout=OCR_TIMEOUT_S)
    finally:
        img.close()
    words = words_from_tesseract(data, page_no, dpi)
    mean = sum(w.conf for w in words) / len(words) if words else 0.0
    return OcrResult(words=words, mean_conf=mean, dpi=dpi)


def ocr_page(page: "pymupdf.Page", page_no: int, s: Settings) -> OcrResult:
    """OCR at s.ocr_dpi; retry at s.ocr_retry_dpi if confidence is low. Blank pages skipped."""
    configure_tesseract(s)
    if is_blank_page(page):
        return OcrResult(blank=True)
    res = _ocr_at(page, page_no, s.ocr_dpi, s)
    if res.mean_conf < s.ocr_low_conf and s.ocr_retry_dpi > s.ocr_dpi:
        retry = _ocr_at(page, page_no, s.ocr_retry_dpi, s)
        if retry.words and retry.mean_conf > res.mean_conf:
            res = retry
    return res
