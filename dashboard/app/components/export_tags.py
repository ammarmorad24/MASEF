"""Export tags — CSV / JSON / Report download buttons."""

from __future__ import annotations

import csv
import io
import json

import streamlit as st

from app.results.store import ResultStore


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


def _build_report(store: ResultStore) -> str:
    """Generate a readable markdown report from results."""
    lines = ["# MASEF Evaluation Report", ""]

    manifest = store.manifest()
    if manifest:
        lines.append(f"**Example**: {manifest.get('example_name', '—')}")
        lines.append(f"**Layers**: {', '.join(manifest.get('layers', []))}")
        lines.append(f"**Generated**: {manifest.get('updated_at', '—')}")
        lines.append("")

    for filename in store.available():
        data = store.load(filename)
        stem = filename.replace(".json", "").replace("_", " ").title()
        lines.append(f"## {stem}")
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, (str, int, float, bool)):
                    lines.append(f"- **{key}**: {value}")
                elif isinstance(value, dict) and len(value) <= 8:
                    lines.append(f"- **{key}**: {json.dumps(value, default=str)}")
        lines.append("")

    return "\n".join(lines)


def render_export_tags(store: ResultStore) -> None:
    """Render the three download tag buttons."""
    cols = st.columns(3)
    with cols[0]:
        csv_data = _build_csv(store)
        st.download_button(
            "⤓ CSV",
            data=csv_data,
            file_name="masef_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with cols[1]:
        json_data = _build_json(store)
        st.download_button(
            "⤓ JSON",
            data=json_data,
            file_name="masef_results.json",
            mime="application/json",
            use_container_width=True,
        )
    with cols[2]:
        report_data = _build_report(store)
        st.download_button(
            "⤓ Report",
            data=report_data,
            file_name="masef_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
