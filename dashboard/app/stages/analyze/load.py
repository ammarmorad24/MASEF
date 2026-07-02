"""Load Evaluation stage: server-side picker and ZIP import.

Lists evaluation_output/ directories with manifest metadata and lets the
user select one to explore.  Batch directories (containing sub-runs) are
auto-detected and offered as a second-level selector.
"""

from __future__ import annotations

import json
import zipfile
import tempfile
import shutil
from pathlib import Path

import streamlit as st

from app.components.chrome import hero
from app.components.primitives import section_gap, section_header, render_empty
from app.components import icons
from app.state import AnalyzeStage, goto_analyze


_OUTPUT_ROOT = Path(__file__).resolve().parents[4] / "evaluation_output"


def _classify(path: Path) -> tuple[str, dict]:
    """Classify a directory as single run, batch, or invalid."""
    if (path / "manifest.json").is_file():
        try:
            meta = json.loads((path / "manifest.json").read_text("utf-8"))
        except (json.JSONDecodeError, OSError):
            meta = {}
        return "single", {"path": str(path), "meta": meta}

    subdirs = sorted(
        [d for d in path.iterdir() if d.is_dir() and (d / "manifest.json").is_file()],
        key=lambda d: d.name,
    )
    if subdirs:
        metas = []
        for d in subdirs:
            try:
                m = json.loads((d / "manifest.json").read_text("utf-8"))
            except (json.JSONDecodeError, OSError):
                m = {}
            metas.append({"path": str(d), "name": d.name, "meta": m})
        return "batch", {"count": len(subdirs), "runs": metas}

    return "invalid", {}


def _list_runs() -> list[dict]:
    """Scan evaluation_output/ for loadable runs."""
    if not _OUTPUT_ROOT.is_dir():
        return []
    runs = []
    for d in sorted(_OUTPUT_ROOT.iterdir()):
        if not d.is_dir():
            continue
        kind, info = _classify(d)
        if kind == "invalid":
            continue
        entry: dict = {"name": d.name, "dir_path": str(d), "kind": kind}
        if kind == "single":
            meta = info.get("meta", {})
            entry["example"] = meta.get("example_name", d.name)
            entry["updated"] = (meta.get("updated_at") or "")[:19]
            entry["layers"] = meta.get("layers", [])
            n_files = sum(1 for f in d.iterdir() if f.suffix == ".json")
            entry["files"] = n_files
        else:
            entry["example"] = d.name
            entry["updated"] = ""
            entry["layers"] = []
            entry["batch_count"] = info.get("count", 0)
        runs.append(entry)
    return runs


def _open_run(run_dir: str) -> None:
    st.session_state["analyze_run_dir"] = run_dir
    goto_analyze(AnalyzeStage.EXPLORE)
    st.rerun()


def render() -> None:
    hero("LOAD", "Load Evaluation", "Select a completed evaluation to explore.")

    section_gap(4)

    # ── Server-side picker ────────────────────────────────────────────
    section_header("Available evaluations")
    runs = _list_runs()

    if not runs:
        render_empty(
            "No evaluations found",
            f"No evaluation results in {_OUTPUT_ROOT.name}/. Run an evaluation first.",
            icon=icons.FOLDER,
        )
    else:
        for run in runs:
            is_batch = run["kind"] == "batch"
            layers_str = ", ".join(run.get("layers", [])) or "—"
            badge = f"Batch · {run.get('batch_count', 0)} runs" if is_batch else layers_str
            files_str = f" · {run.get('files', 0)} files" if not is_batch else ""

            col_info, col_action = st.columns([4, 1])
            with col_info:
                icon_html = icons.colored(icons.FOLDER if not is_batch else icons.LAYERS, "var(--accent-orange)" if not is_batch else "var(--accent-blue)")
                st.markdown(
                    f'<div class="masef-card" style="margin-bottom:var(--space-2);"><div style="display:flex;align-items:center;gap:var(--space-2);margin-bottom:var(--space-1);">{icon_html}<span class="masef-mono" style="color:var(--text-primary);">{run["example"]}</span><span class="masef-caption">{badge}{files_str}</span></div><div class="masef-caption">{run.get("updated", "") or ""}</div></div>',
                    unsafe_allow_html=True,
                )
            with col_action:
                if is_batch:
                    if st.button("Expand", key=f"expand_{run['name']}", use_container_width=True):
                        st.session_state["_analyze_batch_dir"] = run["dir_path"]
                        st.rerun()
                else:
                    if st.button("Open", key=f"open_{run['name']}", type="primary", use_container_width=True):
                        _open_run(run["dir_path"])

    # ── Batch sub-selector ────────────────────────────────────────────
    batch_dir = st.session_state.get("_analyze_batch_dir")
    if batch_dir:
        batch_path = Path(batch_dir)
        if batch_path.is_dir():
            section_gap(4)
            section_header(f"Runs in {batch_path.name}")

            subdirs = sorted(
                [d for d in batch_path.iterdir() if d.is_dir() and (d / "manifest.json").is_file()],
                key=lambda d: d.name,
            )
            for sd in subdirs:
                col_name, col_btn = st.columns([4, 1])
                with col_name:
                    st.markdown(
                        f"<span class='masef-mono' style='color:var(--text-primary);'>{sd.name}</span>",
                        unsafe_allow_html=True,
                    )
                with col_btn:
                    if st.button("Open", key=f"batch_{sd.name}", use_container_width=True):
                        st.session_state.pop("_analyze_batch_dir", None)
                        _open_run(str(sd))

    section_gap(6)

    # ── ZIP import ────────────────────────────────────────────────────
    with st.expander("Import from ZIP"):
        uploaded = st.file_uploader(
            "Upload a zipped evaluation bundle",
            type=["zip"],
            key="analyze_zip_upload",
        )
        if uploaded is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                zip_path = Path(tmpdir) / uploaded.name
                zip_path.write_bytes(uploaded.getvalue())

                try:
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(tmpdir)
                except zipfile.BadZipFile:
                    st.error("Invalid ZIP file.")
                    return

                extracted = Path(tmpdir)
                candidates = [
                    d for d in extracted.rglob("manifest.json")
                ]
                if not candidates:
                    st.error("No manifest.json found in the ZIP archive.")
                    return

                run_root = candidates[0].parent
                dest = _OUTPUT_ROOT / f"imported_{uploaded.name.replace('.zip', '')}"
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(run_root, dest)
                st.success(f"Imported to {dest.name}")
                _open_run(str(dest))
