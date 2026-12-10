"""Large source preview: the cited page with only the exact supporting text highlighted."""
from __future__ import annotations
import streamlit as st

from pdfi.services import ChatMessage, DocumentService

from .errors import friendly


def _go(i: int) -> None:
    st.session_state.src_index = i


@st.dialog("Source", width="large")
def show_source(svc: DocumentService, sha: str, msg: ChatMessage) -> None:
    zoom = st.toggle("Zoom to highlighted text", value=True, key="src_zoom",
                     help="Off shows the whole page.")
    with friendly():
        pv = svc.source_preview(sha, msg, st.session_state.get("src_index", 0), zoom=zoom)
        left, mid, right = st.columns([1, 3, 1], vertical_alignment="center")
        left.button("Prev", icon=":material/chevron_left:", disabled=pv.prev_index is None,
                    on_click=_go, args=(pv.prev_index,), width="stretch", key="src_prev")
        mid.markdown(f"**{pv.caption}**", text_alignment="center")
        right.button("Next", icon=":material/chevron_right:", icon_position="right",
                     disabled=pv.next_index is None, on_click=_go, args=(pv.next_index,),
                     width="stretch", key="src_next")
        st.image(pv.png, width="stretch", caption=f"Page {pv.page}")
        st.caption(f"Highlighted text: \u201c{pv.quote}\u201d")
