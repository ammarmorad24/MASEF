"""Export tags — CSV / JSON / Report download buttons."""

from __future__ import annotations

import csv
import io
import json
import logging

import streamlit as st

from app.results.store import ResultStore

log = logging.getLogger(__name__)


def _build_csv(store: ResultStore) -> str:
    """Build a flat CSV summary from all available result files."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["file", "key", "value"])
    for filename in store.available():
        data = store.load(filename)
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, (str, int, float, bool, type(None))):
                    writer.writerow([filename, key, value])
    return buf.getvalue()


def _build_json(store: ResultStore) -> str:
    """Bundle all loaded results into one JSON document."""
    bundle: dict = {}
    for filename in store.available():
        data = store.load(filename)
        if data is not None:
            stem = filename.replace(".json", "")
            bundle[stem] = data
    return json.dumps(bundle, indent=2, default=str)


def render_export_tags(store: ResultStore) -> None:
    """Render the three download tag buttons."""
    cols = st.columns(3)
    with cols[0]:
        csv_data = _build_csv(store)
        st.download_button(
            "CSV",
            data=csv_data,
            file_name="masef_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with cols[1]:
        json_data = _build_json(store)
        st.download_button(
            "JSON",
            data=json_data,
            file_name="masef_results.json",
            mime="application/json",
            use_container_width=True,
        )
    with cols[2]:
        pdf_key = "_masef_pdf_data"
        if pdf_key in st.session_state:
            st.download_button(
                "Download PDF",
                data=st.session_state[pdf_key],
                file_name="masef_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            if st.button("Report (PDF)", use_container_width=True):
                try:
                    from app.reports import build_pdf
                    with st.spinner("Building PDF report…"):
                        st.session_state[pdf_key] = build_pdf(store)
                    st.rerun()
                except Exception as exc:
                    log.warning("PDF generation failed: %s", exc)
                    st.error(f"PDF failed: {exc}")
