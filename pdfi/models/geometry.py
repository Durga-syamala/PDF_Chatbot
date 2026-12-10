"""Geometry in PDF points, top-left origin (y grows downward)."""
from __future__ import annotations
from dataclasses import dataclass

PT_PER_INCH = 72.0


@dataclass(frozen=True)
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def union(self, other: "BBox") -> "BBox":
        return BBox(min(self.x0, other.x0), min(self.y0, other.y0),
                    max(self.x1, other.x1), max(self.y1, other.y1))

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def px_to_pt(px: float, dpi: float) -> float:
    """Convert an OCR pixel coordinate to PDF points: pt = px * 72 / dpi."""
    return px * PT_PER_INCH / dpi


def bbox_from_pixels(x0: float, y0: float, x1: float, y1: float, dpi: float) -> BBox:
    return BBox(px_to_pt(x0, dpi), px_to_pt(y0, dpi), px_to_pt(x1, dpi), px_to_pt(y1, dpi))
