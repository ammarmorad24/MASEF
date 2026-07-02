"""Appendix section — raw metrics, thresholds, configuration, and
evaluation metadata for report reproducibility.
"""

from __future__ import annotations

from datetime import datetime

from reportlab.platypus import Paragraph, Spacer

from app.reports.diagnostics._theme import (
    fmt,
    render_grid,
    render_df,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


def build_appendix(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
    total_metrics: int,
) -> None:
    """Build the appendix with raw data for reproducibility."""
    story.append(Paragraph("Appendix", styles["section"]))

    # ── A. Evaluation Metadata ─────────────────────────────────────────
    story.append(Paragraph("A. Evaluation Metadata", styles["subsection"]))
    manifest = store.manifest()
    if manifest:
        story.extend(render_grid([
            ("Example Name", manifest.get("example_name", "—")),
            ("Layers Evaluated", ", ".join(manifest.get("layers", [])) or "—"),
            ("Evaluation Timestamp", (manifest.get("updated_at") or "—")[:19]),
            ("Trace File", manifest.get("trace_file", "—")),
            ("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ], styles))
    else:
        story.extend(render_grid([
            ("Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ], styles))

    story.append(Spacer(1, 12))

    # ── B. Threshold Configuration ─────────────────────────────────────
    story.append(Paragraph("B. Threshold Configuration", styles["subsection"]))
    story.append(Paragraph(
        f"Thresholds loaded from: {thresholds.source}",
        styles["body"],
    ))
    thresh_dict = thresholds.as_dict()
    thresh_items = [(k.replace("_", " ").title(), str(v)) for k, v in thresh_dict.items() if k != "source"]
    story.extend(render_grid(thresh_items, styles))
    story.append(Spacer(1, 12))

    # ── C. Available Result Files ──────────────────────────────────────
    story.append(Paragraph("C. Available Result Files", styles["subsection"]))
    files = store.available()
    if files:
        from app.results.schemas import result_label
        rows = [{"file": f, "label": result_label(f)} for f in files]
        story.extend(render_df(rows, styles))
    else:
        story.append(Paragraph("No result files found.", styles["body"]))

    story.append(Spacer(1, 12))

    # ── D. Raw Metric Summary ──────────────────────────────────────────
    story.append(Paragraph("D. Raw Metric Summary", styles["subsection"]))
    story.extend(render_grid([
        ("Total Metrics Analysed", str(total_metrics)),
        ("Result Files Loaded", str(len(files) if files else 0)),
    ], styles))

    # Dump top-level keys from each result file
    if files:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Top-level keys per result file:", styles["body"]))
        rows = []
        for f in files[:20]:  # limit to avoid huge appendix
            keys = store.top_level_keys(f)
            rows.append({
                "file": f,
                "keys": ", ".join(keys[:8]) + ("..." if len(keys) > 8 else ""),
            })
        if rows:
            story.extend(render_df(rows, styles))

    story.append(Spacer(1, 12))

    # ── E. Configuration Details ───────────────────────────────────────
    story.append(Paragraph("E. Configuration Details", styles["subsection"]))
    try:
        from core.config import load_config
        cfg = load_config()
        story.extend(render_grid([
            ("Judge Provider", cfg.judge.provider),
            ("Judge Model", cfg.judge.model),
            ("NLI Model", cfg.nli.model),
            ("Embedder Model", cfg.embedder.model),
            ("Extraction Mode", cfg.artifact.extraction_mode),
            ("Similarity Threshold", str(cfg.thresholds.similarity)),
            ("Groundedness Threshold", str(cfg.thresholds.groundedness)),
        ], styles))
    except Exception:
        story.append(Paragraph(
            "MASEF configuration could not be loaded. Configuration details "
            "are only available when the report is generated within the "
            "MASEF runtime environment.",
            styles["body"],
        ))

    story.append(Spacer(1, 12))
