"""Main column: stats chips, chat history, streaming answers, source buttons."""
from __future__ import annotations
import streamlit as st

from pdfi.services import AnswerDone, AnswerPiece, AnswerReset, ChatMessage, DocumentService

from .copy_button import copy_button
from .errors import friendly
from .source_dialog import show_source


def _chips(info) -> None:
    with st.container(horizontal=True):
        st.badge(f"{info.pages} Pages", icon=":material/description:", color="blue")
        st.badge(f"{info.tables} Tables", icon=":material/table:", color="green")
        st.badge(f"{info.images} Images", icon=":material/image:", color="orange")


def _assistant(svc: DocumentService, sha: str, msg: ChatMessage, i: int) -> None:
    st.markdown(msg.text)
    if msg.has_sources:
        st.caption("Evidence found on:")
        with st.container(horizontal=True):
            for k, link in enumerate(msg.links):
                if st.button(link.label, key=f"src_{sha}_{i}_{k}", icon=":material/find_in_page:",
                             help="Open the source page with the supporting text highlighted"):
                    st.session_state.src_index = link.step
                    show_source(svc, sha, msg)
    copy_button(msg.text, key=f"copy_{sha}_{i}")


def _history(svc: DocumentService, sha: str) -> None:
    for i, m in enumerate(svc.messages(sha)):
        with st.chat_message(m.role):
            if m.role == "user":
                st.markdown(m.text)
            else:
                _assistant(svc, sha, m, i)


def _stream(events, placeholder) -> None:
    placeholder.markdown("_Reading the document\u2026_")
    shown = ""
    for ev in events:
        if isinstance(ev, AnswerPiece):
            shown += ev.text
            placeholder.markdown(shown + "\u258c")
        elif isinstance(ev, AnswerReset):
            shown = ""                                 # first attempt dropped; a wider retry follows
            placeholder.markdown("_Looking again…_")
        elif isinstance(ev, AnswerDone):
            placeholder.markdown(ev.message.text)      # replaces anything shown if it became a refusal


def render_chat(svc: DocumentService, sha: str, info) -> None:
    top = st.container(horizontal=True, vertical_alignment="center")
    top.subheader(info.filename)
    _chips(info)
    if st.session_state.get("notice"):
        st.warning(st.session_state.notice, icon=":material/warning:")

    has_chat = bool(svc.messages(sha))
    c1, c2, _ = st.columns([2, 2, 6])
    summarize = c1.button("Summarize", icon=":material/summarize:", key="summarize",
                          help="A short summary built only from the document's own text")
    if c2.button("Clear chat", icon=":material/delete_sweep:", key="clear", disabled=not has_chat):
        svc.clear_chat(sha)
        st.rerun()

    if not has_chat and not summarize:
        st.info("Ask a question about this PDF. Every answer is checked against the document, "
                "and shows the pages it came from.", icon=":material/chat:")
    _history(svc, sha)

    question = st.chat_input("Ask a question about this PDF")
    if summarize:
        with st.chat_message("user"):
            st.markdown("Summarize this document.")
        with st.chat_message("assistant"):
            with friendly():
                _stream(svc.summarize(sha), st.empty())
                st.rerun()
    elif question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with friendly():
                _stream(svc.ask(sha, question), st.empty())
                st.rerun()
