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
        pdf_key = "_masef_diagnostics_pdf_data"
        
        # Check if we need to auto-trigger download
        if st.session_state.get("_trigger_auto_download") and pdf_key in st.session_state:
            import base64
            b64 = base64.b64encode(st.session_state[pdf_key]).decode()
            href = f'<a id="masef_diag_download_link" href="data:application/pdf;base64,{b64}" download="masef_diagnostics_report.pdf"></a>'
            js = """
            <script>
            var link = document.getElementById('masef_diag_download_link');
            if (link) {
                link.click();
            }
            </script>
            """
            st.markdown(href + js, unsafe_allow_html=True)
            st.session_state["_trigger_auto_download"] = False

        if pdf_key in st.session_state:
            st.download_button(
                "Download Diagnostics Report",
                data=st.session_state[pdf_key],
                file_name="masef_diagnostics_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                type="primary",
            )
            if st.button("Generate New Report", use_container_width=True):
                st.session_state.pop(pdf_key, None)
                st.rerun()
        else:
            is_generating = st.session_state.get("generating_diagnostics", False)
            if st.button(
                "Generate Diagnostics Report",
                type="primary",
                disabled=is_generating,
                use_container_width=True,
            ):
                st.session_state["generating_diagnostics"] = True
                st.rerun()

            if st.session_state.get("generating_diagnostics"):
                try:
                    from app.reports import build_diagnostics_pdf
                    with st.spinner("Generating Diagnostics Report…"):
                        pdf_data = build_diagnostics_pdf(store)
                        st.session_state[pdf_key] = pdf_data
                        st.session_state["_trigger_auto_download"] = True
                    st.session_state["generating_diagnostics"] = False
                    st.toast("Diagnostics Report generated successfully!", icon="✅")
                    st.rerun()
                except Exception as exc:
                    log.warning("Diagnostics PDF generation failed: %s", exc)
                    st.error(f"Diagnostics PDF failed: {exc}")
                    st.session_state["generating_diagnostics"] = False
                    st.rerun()

