"""Embedded image counting (per page). Tiny images (bullets, rules) are ignored."""
from __future__ import annotations

MIN_SIDE_PX = 20


def count_page_images(page) -> int:
    """Distinct embedded images on one page, ignoring decorative slivers."""
    n = 0
    for img in page.get_images(full=True):
        width, height = img[2], img[3]
        if width >= MIN_SIDE_PX and height >= MIN_SIDE_PX:
            n += 1
    return n
