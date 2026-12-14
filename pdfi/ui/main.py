
"""Streamlit entry point with authenticated, user-scoped services."""
from __future__ import annotations

import streamlit as st

from pdfi.services import DocumentService, user_settings

from .auth import render_account, render_auth, render_logout
from .chat import render_chat
from .errors import friendly
from .sidebar import render_sidebar


@st.cache_resource(max_entries=8, ttl=6 * 3600)   # bounds memory: evicted users reload on demand
def get_service(user_id: str) -> DocumentService:
    """Create one isolated DocumentService per authenticated user."""
    return DocumentService(settings=user_settings(user_id))


def run() -> None:
    st.set_page_config(
        page_title="PDF Intelligence chatbot",
        page_icon=":material/description:",
        layout="wide",
    )

    # Authentication must happen before accessing document services.
    user = render_auth()

    if user is None:
        return

    render_logout(user)
    render_account(user)

    # Every user receives a separate storage directory and service.
    svc = get_service(user["id"])

    render_sidebar(svc)

    sha = st.session_state.get("active")

    info = (
        next(
            (d for d in svc.list_documents() if d.sha256 == sha),
            None,
        )
        if sha
        else None
    )

    if info is None:
        st.title("PDF chatbot")
        st.markdown("Ask questions about a PDF.")
        st.info(
            "Upload a PDF in the sidebar, or open one from Previous PDFs.",
            icon=":material/upload_file:",
        )
        return

    with friendly():
        svc.open_document(sha)
        render_chat(svc, sha, info)
