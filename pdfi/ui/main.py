"""Streamlit entry: wires the sidebar and the chat to the document service."""
from __future__ import annotations
import streamlit as st

from pdfi.services import DocumentService

from .chat import render_chat
from .errors import friendly
from .sidebar import render_sidebar


@st.cache_resource
def get_service() -> DocumentService:
    return DocumentService()


def run() -> None:
    st.set_page_config(page_title="PDF Intelligence chatbot ", page_icon=":material/description:", layout="wide")
    svc = get_service()
    render_sidebar(svc)

    sha = st.session_state.get("active")
    info = next((d for d in svc.list_documents() if d.sha256 == sha), None) if sha else None
    if info is None:
        st.title("PDF chatbot")
        st.markdown("Ask questions about a PDF.")
        st.info("Upload a PDF in the sidebar, or open one from **Previous PDFs**.", icon=":material/upload_file:")
        return
    with friendly():
        svc.open_document(sha)          # no-op when already open
        render_chat(svc, sha, info)
