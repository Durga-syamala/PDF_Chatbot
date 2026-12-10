import pytest
from pdfi.extraction import iter_native_words, WordWriter, load_words
from pdfi.utils import sha256_file, sha256_bytes


def test_pages_and_numbers(sample_pdf):
    res = dict(iter_native_words(sample_pdf))
    assert sorted(res) == [1, 2, 3]            # 1-based, blank page kept
    assert res[2] == []
    assert [w.text for w in res[1]] == ["Alpha", "beta", "gamma.", "Second", "line", "here."]
    assert all(w.page == 3 for w in res[3])


def test_word_fields_and_coords(sample_pdf):
    w = dict(iter_native_words(sample_pdf))[1][0]
    assert w.source == "native" and w.conf == 100.0 and w.word_no == 0
    # inserted at x=72, baseline y=100 -> top-left origin: box sits just above y=100
    assert w.bbox.x0 == pytest.approx(72, abs=1)
    assert 85 < w.bbox.y0 < w.bbox.y1 < 105
    assert w.bbox.x1 > w.bbox.x0


def test_reading_order_lines(sample_pdf):
    ws = dict(iter_native_words(sample_pdf))[1]
    assert ws[0].bbox.y0 < ws[3].bbox.y0       # line 1 above line 2


def test_store_roundtrip_global_index(sample_pdf, tmp_path):
    path = tmp_path / "words.jsonl"
    ranges = {}
    with WordWriter(path) as ww:
        for pno, words in iter_native_words(sample_pdf):
            ranges[pno] = ww.write(words)
    assert ranges[1] == (0, 6) and ranges[2] == (6, 6) and ranges[3] == (6, 9)
    loaded = load_words(path)
    assert len(loaded) == 9 and loaded[6].text == "Third" and loaded[6].page == 3


def test_sha(sample_pdf):
    assert sha256_file(sample_pdf) == sha256_bytes(sample_pdf.read_bytes())
