
"""Separate dashboard for evaluating uploaded documents."""
from pathlib import Path

import streamlit as st

from pdfi.services import DocumentService, user_settings
from pdfi.ui.auth import render_auth, render_logout
from pdfi.evaluation.report_manager import (
    list_reports,
    load_report,
    compare_reports,
)


st.set_page_config(
    page_title="PDF Evaluation Dashboard",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_service(user_id: str):
    return DocumentService(settings=user_settings(user_id))


def show_report(report):
    summary = report["summary"]

    st.subheader("Evaluation Metrics")
    cols = st.columns(4)

    for col, (key, value) in zip(
        cols,
        list(summary.items())[:4],
    ):
        col.metric(key.replace("_", " ").title(), value)

    st.subheader("Detailed Results")
    if report["results"]:
        st.dataframe(
            report["results"],
            width="stretch",
        )
    else:
        st.info("No detailed results available.")


def main():
    user = render_auth()
    if user is None:
        return
    render_logout(user)

    st.title("📊 PDF Evaluation Dashboard")
    st.caption("Evaluate documents and compare historical reports.")

    svc = get_service(user["id"])

    documents = [
        doc for doc in svc.list_documents()
        if doc.complete
    ]

    if not documents:
        st.info("No processed documents found. Upload a PDF in the chatbot first.")
        return

    selected = st.selectbox(
        "Select a document",
        documents,
        format_func=lambda doc: doc.filename,
    )

    st.write(f"**Pages:** {selected.pages}")
    st.write(f"**Tables:** {selected.tables}")
    st.write(f"**Images:** {selected.images}")

    if st.button("Run Evaluation", type="primary"):
        progress_bar = st.progress(0)

        def update_progress(completed, total):
            fraction = completed / total if total > 0 else 0.0
            progress_bar.progress(
                fraction,
                text=f"Evaluating {completed}/{total} cases",
            )

        try:
            with st.spinner("Running document evaluation..."):
                svc.open_document(selected.sha256)
                result = svc.evaluate_document(
                    selected.sha256,
                    progress=update_progress,
                )

            st.success(
                f"Evaluation completed: {result['cases']} cases."
            )
            st.session_state["latest_evaluation"] = (
                selected.sha256,
                result,
            )

        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

    st.divider()
    st.header("Evaluation Reports")

    report_dir = (
        Path(svc.s.data_dir)
        / "evaluation"
        / "reports"
        / selected.sha256
    )

    reports = list_reports(report_dir)

    if not reports:
        st.info("No evaluation reports available for this document yet.")
        return

    report_names = [path.name for path in reports]

    selected_report_name = st.selectbox(
        "Choose a report",
        report_names,
    )

    selected_report = load_report(
        report_dir / selected_report_name
    )

    show_report(selected_report)

    if len(reports) >= 2:
        st.divider()
        st.subheader("Compare Historical Reports")

        old_name = st.selectbox(
            "Older report",
            report_names,
            index=1,
            key="old_report",
        )

        new_name = st.selectbox(
            "Newer report",
            report_names,
            index=0,
            key="new_report",
        )

        if old_name != new_name:
            old_report = load_report(report_dir / old_name)
            new_report = load_report(report_dir / new_name)

            comparison = compare_reports(
                old_report,
                new_report,
            )

            st.write("Metric changes (new − old)")
            st.dataframe(
                comparison,
                width="stretch",
            )


if __name__ == "__main__":
    main()
