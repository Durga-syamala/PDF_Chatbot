"""Validated evidence -> exact sentence / table-row citations with page labels and highlight rects."""
from .builder import (CitationSet, SourceLink, SUMMARY_PREFIX, build_citations, citations_for_result,
                      citation_to_dict, citation_from_dict, citation_set_from_dicts, verify_citation,
                      make_citation)
