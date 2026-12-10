import pymupdf
import pytest
from pdfi.extraction import page_native_words, ocr_page, is_blank_page
from tests.conftest import ink_in, SCAN_RECT


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_native_words_follow_rotation(tmp_path, rot):
    p = tmp_path / "r.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_text((72, 100), "Alpha beta gamma", fontsize=14)
    pg.set_rotation(rot)
    doc.save(p); doc.close()
    with pymupdf.open(p) as d:
        page = d[0]
        words = page_native_words(page, 1)
        assert [w.text for w in words] == ["Alpha", "beta", "gamma"]
        for w in words:
            b = w.bbox
            assert page.rect.x0 <= b.x0 < b.x1 <= page.rect.x1 + 0.01
            assert page.rect.y0 <= b.y0 < b.y1 <= page.rect.y1 + 0.01
            assert ink_in(page, b)                       # the box really sits on the text


def test_ocr_scanned_page(scanned_pdf, settings):
    with pymupdf.open(scanned_pdf) as d:
        page = d[0]
        assert page.get_text("words") == []              # truly image-only
        res = ocr_page(page, 1, settings)
        texts = [w.text for w in res.words]
        assert {"Invoice", "Total"} <= set(texts) and "1234" in texts
        x0, y0, x1, y1 = SCAN_RECT
        for w in res.words:
            assert w.source == "ocr" and 0 <= w.conf <= 100 and w.page == 1
            assert x0 - 5 <= w.bbox.x0 and w.bbox.x1 <= x1 + 5      # px->pt conversion lands in the picture
            assert y0 - 5 <= w.bbox.y0 and w.bbox.y1 <= y1 + 5
            assert ink_in(page, w.bbox)
        assert res.dpi == settings.ocr_dpi


def test_ocr_rotated_scan_in_displayed_space(scanned_pdf, settings, tmp_path):
    p = tmp_path / "rot.pdf"
    with pymupdf.open(scanned_pdf) as d:
        d[0].set_rotation(90)
        d.save(p)
    with pymupdf.open(p) as d:
        page = d[0]
        res = ocr_page(page, 1, settings)
        assert res.words
        for w in res.words:
            assert page.rect.x0 <= w.bbox.x0 and w.bbox.x1 <= page.rect.x1 + 0.01
            assert ink_in(page, w.bbox)


def test_blank_page_skipped(sample_pdf, settings):
    with pymupdf.open(sample_pdf) as d:
        assert is_blank_page(d[1]) and not is_blank_page(d[0])
        r = ocr_page(d[1], 2, settings)
        assert r.blank and r.words == []


def test_low_confidence_triggers_retry(scanned_pdf, settings, monkeypatch):
    from dataclasses import replace
    from pdfi.extraction import ocr as ocr_mod
    calls = []
    real = ocr_mod._ocr_at

    def spy(page, no, dpi, s):
        calls.append(dpi)
        return real(page, no, dpi, s)

    monkeypatch.setattr(ocr_mod, "_ocr_at", spy)
    s = replace(settings, ocr_low_conf=101)               # force "low confidence"
    with pymupdf.open(scanned_pdf) as d:
        ocr_page(d[0], 1, s)
    assert calls == [200, 300]
