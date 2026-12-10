"""Exact highlights in a page preview (in-memory PNG). Never modifies or exports the PDF."""
from .render import PagePreview, render_page_preview, DEFAULT_DPI
from .steps import SourceStep, build_steps, first_step_of, neighbors
