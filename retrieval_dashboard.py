
"""Separate monitoring dashboard for the PDF chatbot."""
import json
from pathlib import Path

import streamlit as st

from pdfi.services import user_settings
from pdfi.ui.auth import render_auth, render_logout


st.set_page_config(
    page_title="PDF Chatbot Monitoring",
    page_icon="📊",
    layout="wide",
)

user = render_auth()
if user is None:
    st.stop()
render_logout(user)

st.title("PDF Chatbot - Monitoring Dashboard")
st.caption("Live overview of documents processed by the PDF chatbot")

settings = user_settings(user["id"])
DOCUMENTS_DIR = settings.documents_dir


def load_documents():
    documents = []

    if not DOCUMENTS_DIR.exists():
        return documents

    for folder in DOCUMENTS_DIR.iterdir():
        if not folder.is_dir():
            continue

        meta_path = folder / "meta.json"

        if not meta_path.exists():
            continue

        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        pdf_path = folder / "original.pdf"
        chunks_path = folder / "chunks.json"

        chunk_count = metadata.get("chunks")

        if chunks_path.exists():
            try:
                chunk_data = json.loads(
                    chunks_path.read_text(encoding="utf-8")
                )
                chunk_count = len(chunk_data.get("chunks", []))
            except (OSError, json.JSONDecodeError, AttributeError):
                pass

        documents.append({
            "Document ID": folder.name,
            "Filename": metadata.get("filename", "Unknown"),
            "Pages": metadata.get("pages", 0),
            "Words": metadata.get("words", 0),
            "Chunks": chunk_count or 0,
            "Tables": metadata.get("tables", 0),
            "Images": metadata.get("images", 0),
            "PDF Size (MB)": (
                round(pdf_path.stat().st_size / (1024 * 1024), 2)
                if pdf_path.exists() else 0
            ),
            "Status": (
                "Completed" if metadata.get("complete") else "Processing"
            ),
            "PDF Exists": pdf_path.exists(),
            "FAISS Exists": (folder / "faiss.index").exists(),
            "BM25 Exists": (folder / "bm25.json").exists(),
        })

    return sorted(documents, key=lambda item: item["Filename"].lower())


if st.button("Refresh Dashboard", type="primary"):
    st.rerun()

documents = load_documents()

if not documents:
    st.info("No processed documents found.")
    st.stop()

total_documents = len(documents)
completed = sum(d["Status"] == "Completed" for d in documents)
total_pages = sum(d["Pages"] for d in documents)
total_chunks = sum(d["Chunks"] for d in documents)
total_tables = sum(d["Tables"] for d in documents)

st.subheader("Overall Statistics")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Total Documents", total_documents)
c2.metric("Completed", completed)
c3.metric("Total Pages", total_pages)
c4.metric("Total Chunks", total_chunks)
c5.metric("Total Tables", total_tables)

st.divider()

st.subheader("Document Processing Details")

st.dataframe(
    documents,
    width="stretch",
    hide_index=True,
)

st.subheader("Index Health")

for document in documents:
    with st.expander(document["Filename"]):
        st.write(f"Processing status: {document['Status']}")
        st.write(f"PDF available: {'Yes' if document['PDF Exists'] else 'No'}")
        st.write(f"FAISS index: {'Available' if document['FAISS Exists'] else 'Missing'}")
        st.write(f"BM25 index: {'Available' if document['BM25 Exists'] else 'Missing'}")
        st.write(f"PDF size: {document['PDF Size (MB)']} MB")

st.caption(
    "Data source: Existing PDF chatbot document storage. "
    "Refresh to view newly uploaded documents."
)
