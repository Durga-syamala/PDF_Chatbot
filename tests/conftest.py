import io
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdfi.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def sample_pdf(tmp_path):
    p = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((72, 100), "Alpha beta gamma.", fontsize=12)
    pg.insert_text((72, 130), "Second line here.", fontsize=12)
    doc.new_page()  # blank page 2
    pg3 = doc.new_page()
    pg3.insert_text((100, 200), "Third page text", fontsize=14)
    doc.save(p)
    doc.close()
    return p


def _font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def text_image(text: str, size=(1100, 300), font_px=90) -> Image.Image:
    img = Image.new("L", size, 255)
    ImageDraw.Draw(img).text((40, 80), text, fill=0, font=_font(font_px))
    return img


SCAN_RECT = (72, 100, 468, 208)     # points; image is 1100x300 px == 396x108 pt at 200 dpi


@pytest.fixture
def scanned_pdf(tmp_path):
    """One page that is only a picture of text (no text layer)."""
    p = tmp_path / "scan.pdf"
    buf = io.BytesIO()
    text_image("Invoice Total 1234").save(buf, format="PNG")
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_image(pymupdf.Rect(*SCAN_RECT), stream=buf.getvalue())
    doc.save(p)
    doc.close()
    return p


def ink_in(page, bbox, pad=1.0) -> bool:
    """True if the rendered page (72 dpi, 1px == 1pt) has dark pixels inside bbox."""
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY, alpha=False)
    img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    box = (int(bbox.x0 - pad), int(bbox.y0 - pad), int(bbox.x1 + pad) + 1, int(bbox.y1 + pad) + 1)
    return img.crop(box).getextrema()[0] < 110


TABLE_ROWS = [["Item", "Qty", "Price"], ["Apple", "3", "1.50"],
              ["Banana", "12", "0.75"], ["Cherry pie", "1", "9.99"]]


def png_bytes(w=100, h=100) -> bytes:
    img = Image.effect_noise((w, h), 80).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def add_table_page(doc, rotation=0, image_px=None):
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((72, 80), "Price list for fruit.", fontsize=12)
    x0, y0, cw, rh = 72, 100, 120, 24
    for r, row in enumerate(TABLE_ROWS):
        for c, txt in enumerate(row):
            rect = pymupdf.Rect(x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
            pg.draw_rect(rect, color=0, width=1)
            pg.insert_text((rect.x0 + 4, rect.y1 - 7), txt, fontsize=11)
    pg.insert_text((72, 260), "End of the list.", fontsize=12)
    if image_px:
        pg.insert_image(pymupdf.Rect(72, 300, 172, 400), stream=png_bytes(*image_px))
    pg.set_rotation(rotation)
    return pg


@pytest.fixture
def make_table_pdf(tmp_path):
    def _make(name="table.pdf", pages=1, rotation=0, image_px=None):
        p = tmp_path / name
        doc = pymupdf.open()
        for _ in range(pages):
            add_table_page(doc, rotation, image_px)
        doc.save(p)
        doc.close()
        return p
    return _make


@pytest.fixture
def wrapped_pdf(tmp_path):
    p = tmp_path / "wrapped.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    text = ("Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda. "
            "Second sentence is short. "
            "The third sentence goes on and on for quite a while so that it must wrap across several lines "
            "of the text box without ending early or stopping at all until now.")
    assert pg.insert_textbox(pymupdf.Rect(72, 72, 300, 300), text, fontsize=11) > 0
    doc.save(p); doc.close()
    return p
