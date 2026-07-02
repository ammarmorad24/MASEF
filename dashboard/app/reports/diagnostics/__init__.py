"""Full-pipeline MASEF Diagnostics Report.

Entry point: ``build_diagnostics_pdf(store) -> bytes``
"""

from app.reports.diagnostics.pdf_builder import build_diagnostics_pdf

__all__ = ["build_diagnostics_pdf"]
