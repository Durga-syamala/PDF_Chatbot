import pytest
from pdfi.models import BBox, WordRange, px_to_pt, bbox_from_pixels


def test_px_to_pt_300dpi():
    assert px_to_pt(300, 300) == pytest.approx(72.0)


def test_bbox_from_pixels_and_union():
    b = bbox_from_pixels(0, 0, 150, 300, 150)
    assert b.as_tuple() == pytest.approx((0, 0, 72, 144))
    assert b.union(BBox(10, -5, 100, 20)).as_tuple() == pytest.approx((0, -5, 100, 144))


def test_word_range():
    r = WordRange(2, 5)
    assert len(r) == 3 and r.contains(WordRange(3, 4))
    assert not r.contains(WordRange(1, 4))
    with pytest.raises(ValueError):
        WordRange(5, 5)
