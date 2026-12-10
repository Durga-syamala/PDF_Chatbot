"""Pure data contracts: Word, BBox, Page, Table, Chunk, Citation. No I/O."""
from .geometry import BBox, px_to_pt, bbox_from_pixels
from .document import Word, Table, DocumentStats, DocumentMeta
from .chunk import WordRange, Chunk, Citation, PageHighlight
from .progress import ProgressEvent
