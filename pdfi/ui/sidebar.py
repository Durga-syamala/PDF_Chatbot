"""Sidebar: environment status, upload with progress, previous PDFs."""
from __future__ import annotations
import time

import streamlit as st

from pdfi.services import DocumentService, Health

from .errors import friendly

HEALTH_TTL = 20.0


def get_health(svc: DocumentService, force: bool = False) -> Health:
    now = time.time()
    cached = st.session_state.get("health")
    if force or not cached or now - cached[0] > HEALTH_TTL:
        cached = (now, svc.health())
        st.session_state.health = cached
    return cached[1]


def _status(svc: DocumentService) -> Health:
    health = get_health(svc)
    if health.ok:
        st.success("Ready", icon=":material/check_circle:")
    else:
        st.error("Uploads are blocked until this is fixed.", icon=":material/error:")
        for p in health.problems:
            st.markdown(f"- **{p.name}**: {p.detail}")
        if st.button("Check again", icon=":material/refresh:", key="recheck"):
            get_health(svc, force=True)
            st.rerun()
    return health


def _activate(sha: str, notice: str | None = None) -> None:
    st.session_state.active = sha
    st.session_state.notice = notice
    st.session_state.pop("src_index", None)


def _upload(svc: DocumentService, health: Health) -> None:
    up = st.file_uploader("Upload a document", type=["pdf", "docx", "html", "htm", "md", "markdown"],
                          disabled=not health.ok,
                          help="PDF, DOCX, HTML or Markdown. One document is active at a time.")
    if up is None or up.file_id == st.session_state.get("handled_upload"):
        return
    st.session_state.handled_upload = up.file_id
    bar = st.progress(0.0, text="Extracting \u00b7 0%")
    with friendly():
        r = svc.ingest(up.name, up.getvalue(), lambda f, t: bar.progress(min(max(f, 0.0), 1.0), text=t))
        note = " ".join(r.warnings) or None
        if r.reused:
            note = (note + " " if note else "") + "This PDF was already processed, so it was opened instantly."
        _activate(r.info.sha256, note)
        st.rerun()
    bar.empty()


def _previous(svc: DocumentService) -> None:
    st.subheader("Previous PDFs")
    docs = svc.list_documents()
    if not docs:
        st.caption("Nothing yet. Upload a PDF to begin.")
        return
    for d in docs:
        active = d.sha256 == st.session_state.get("active")
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        label = d.filename if d.complete else f"{d.filename} (unfinished)"
        if c1.button(label, key=f"open_{d.sha256}", width="stretch", disabled=active,
                     type="primary" if active else "secondary", icon=":material/description:",
                     help=f"{d.pages} pages \u00b7 Open"):
            bar = st.progress(0.0, text="Extracting \u00b7 0%")
            with friendly():
                svc.open_document(d.sha256, lambda f, t: bar.progress(min(max(f, 0.0), 1.0), text=t))
                _activate(d.sha256)
                st.rerun()
            bar.empty()
        with c2.popover("", icon=":material/delete:", help=f"Delete {d.filename}"):
            st.write(f"Delete **{d.filename}** and its chat? This cannot be undone.")
            if st.button("Delete", key=f"del_{d.sha256}", type="primary"):
                with friendly():
                    svc.delete_document(d.sha256)
                    if active:
                        st.session_state.active = None
                    st.rerun()

def _provider_selector(svc: DocumentService) -> None:
    """Allow users to switch between Ollama and Groq."""
    current_provider = svc.s.llm_provider

    selected_provider = st.selectbox(
        "LLM Provider",
        options=["ollama", "groq"],
        index=["ollama", "groq"].index(current_provider),
        format_func=lambda value: value.capitalize(),
        key="llm_provider_selector",
        help="Choose which LLM generates answers and summaries.",
    )

    if selected_provider != current_provider:
        with friendly():
            svc.set_llm_provider(selected_provider)
            st.session_state.pop("health", None)
            st.rerun()

def render_sidebar(svc: DocumentService) -> Health:
    with st.sidebar:
        st.title("PDF Intelligence")

        _provider_selector(svc)

        health = _status(svc)

        st.divider()
        _upload(svc, health)

        st.divider()
        _previous(svc)

    return health
