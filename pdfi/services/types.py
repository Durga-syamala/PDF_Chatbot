"""Plain data the UI is allowed to see. The UI never imports models/qa/retrieval directly."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class HealthItem:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Health:
    ok: bool
    items: tuple[HealthItem, ...]

    @property
    def problems(self) -> tuple[HealthItem, ...]:
        return tuple(i for i in self.items if not i.ok)


@dataclass(frozen=True)
class DocumentInfo:
    sha256: str
    filename: str
    pages: int
    tables: int
    images: int
    complete: bool
    created: float
    last_opened: float
    format: str = "pdf"             # pdf | docx | html | markdown
    title: str = ""


@dataclass(frozen=True)
class SourceLink:
    """One 'Evidence found on' button: its label and the step it opens."""
    label: str
    step: int


@dataclass
class ChatMessage:
    role: str                      # "user" | "assistant"
    text: str
    kind: str = "answer"           # "answer" | "summary"
    refused: bool = False
    reason: str = ""
    summary: str = ""              # "Evidence found on: Page 12, Page 14 table row"
    links: tuple[SourceLink, ...] = ()
    citations: list[dict] = field(default_factory=list)   # serialised, for history
    _set: object = None            # CitationSet (opaque to the UI)

    @property
    def has_sources(self) -> bool:
        return bool(self.links)


@dataclass(frozen=True)
class AnswerPiece:
    text: str


@dataclass(frozen=True)
class AnswerReset:
    """A first attempt was dropped before a retry: the UI clears the text it has shown so far."""


@dataclass(frozen=True)
class AnswerDone:
    message: ChatMessage           # final message; if refused, replaces any text already shown


@dataclass(frozen=True)
class SourcePreview:
    png: bytes
    caption: str                   # "Page 14 table row · source 2 of 3"
    page: int
    index: int
    total: int
    prev_index: int | None
    next_index: int | None
    has_highlight: bool
    quote: str                     # the exact cited text, shown under the page


@dataclass(frozen=True)
class OpenedDocument:
    info: DocumentInfo
    messages: tuple[ChatMessage, ...]
    warnings: tuple[str, ...] = ()
    reused: bool = False
