"""Human-readable summary printer for Artifact Layer results."""

from __future__ import annotations

from layers.artifact.models import ArtifactLayerResult, SessionArtifactView


def print_summary(result: ArtifactLayerResult) -> None:
    """Print a concise, readable summary of the Artifact Layer extraction."""

    sep = "=" * 70
    thin = "-" * 70

    print(sep)
    print("  ARTIFACT LAYER — Extraction Summary")
    print(sep)
    print(f"  Framework        : {result.framework_name}")
    print(f"  Export Time      : {result.export_time}")
    print(f"  Trace Format     : {result.trace_format}")
    print(f"  Total Sessions   : {result.total_sessions}")
    print(f"  Total Interactions: {result.total_interactions}  "
          f"(tool: {result.total_tool_interactions}, "
          f"agent: {result.total_agent_interactions})")
    print()

    # --- Per-session details ---
    for i, sess in enumerate(result.sessions, 1):
        _print_session(sess, i)


def _print_session(sess: SessionArtifactView, num: int) -> None:
    sep = "=" * 70
    thin = "-" * 70

    print(sep)
    print(f"  SESSION {num}   id={sess.session_id}")
    print(sep)
    print(f"  Trace ID     : {sess.trace_id}")
    print(f"  Input query  : {_shorten(sess.input_query, 100)}")
    print(f"  Final output : {_shorten(sess.final_output, 120)}")
    print(f"  Interactions : {sess.total_interactions}  "
          f"(tool: {sess.tool_interactions}, "
          f"agent: {sess.agent_interactions})")
    print()

    # Interactions
    print(f"  Interactions ({len(sess.interactions)}):")
    for interaction in sess.interactions:
        type_tag = "TOOL" if interaction.interaction_type == "tool_call" else "AGENT"
        inp_short = _shorten(interaction.input_text, 80)
        out_short = _shorten(interaction.output_text, 100)
        print(f"    step {interaction.step:3d}  [{type_tag:5s}]  {interaction.source}")
        print(f"             input : {inp_short}")
        print(f"             output: {out_short}")
    print()


def _shorten(text: str | None, max_len: int) -> str:
    if text is None:
        return "(none)"
    text = text.replace("\n", " ").strip()
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text
