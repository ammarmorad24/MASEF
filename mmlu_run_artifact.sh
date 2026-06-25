#!/bin/bash
#
# MASEF — Artifact layer evaluation over MMLU traces.
#
# Uses run_evaluation.py --layer artifact (everything-on by default):
#   parse → facts (LLM polish) → MAS + cognitive + trace metrics + format compliance
#   → writes artifact_per_agent_scoring.json + artifact_mas_scoring.json
#
# Usage:
#   bash mmlu_run_artifact.sh                  # all traces in TRACE_DIR
#   bash mmlu_run_artifact.sh 1 50             # traces 1..50 (inclusive)
#   bash mmlu_run_artifact.sh --no-llm-polish  # deterministic (no LLM polish)

set -euo pipefail

# ─── Environment Setup ────────────────────────────────────────────────────────
echo "================================================================="
echo "  MASEF Artifact Layer — MMLU Batch Evaluation"
echo "================================================================="

pip install -q -r requirements.txt 2>/dev/null || true

# NVIDIA API key for the polish LLM (NVIDIA NIM).
export NVIDIA_API_KEY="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"

# Persist HuggingFace cache to Drive when available (saves ~11GB re-download).
if [ -d "/content/drive/MyDrive" ]; then
    export HF_HOME="/content/drive/MyDrive/masef_cache/hf"
    mkdir -p "$HF_HOME"
    echo "  HF cache: $HF_HOME"
fi

export MASEF_POLISH_SLEEP="${MASEF_POLISH_SLEEP:-1}"

# ─── Configuration ────────────────────────────────────────────────────────────
TRACE_DIR="traces/datasets/annotated_mmlu_traces"
OUTPUT_DIR="evaluation_output/mmlu_batch_results"
mkdir -p "$OUTPUT_DIR"

# Parse arguments: positional range OR flags
START_NUM=""
END_NUM=""
EXTRA_FLAGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-llm-polish|--code-eval|--code-eval-benchmarks)
            EXTRA_FLAGS+=("$1"); shift ;;
        --code-eval-mode|--model|-m)
            EXTRA_FLAGS+=("$1" "$2"); shift 2 ;;
        *)
            if [[ -z "$START_NUM" ]]; then
                START_NUM="$1"
            elif [[ -z "$END_NUM" ]]; then
                END_NUM="$1"
            fi
            shift ;;
    esac
done

# ─── Resolve traces ──────────────────────────────────────────────────────────
TRACES=()
if [[ -n "$START_NUM" && -n "$END_NUM" ]]; then
    echo "  Range: traces $START_NUM..$END_NUM"
    for i in $(seq "$START_NUM" "$END_NUM"); do
        f="$TRACE_DIR/mmlu_trace_${i}.json"
        if [[ -f "$f" ]]; then
            TRACES+=("$f")
        else
            echo "  [WARN] Not found: $f"
        fi
    done
else
    echo "  Range: all traces in $TRACE_DIR"
    for f in "$TRACE_DIR"/*.json; do
        [[ -f "$f" ]] && TRACES+=("$f")
    done
fi

if [[ ${#TRACES[@]} -eq 0 ]]; then
    echo "[ERROR] No trace files found."
    exit 1
fi

echo "  Traces : ${#TRACES[@]}"
echo "  Output : $OUTPUT_DIR"
echo "  Flags  : ${EXTRA_FLAGS[*]:-<defaults>}"
echo "================================================================="

# ─── Run ──────────────────────────────────────────────────────────────────────
OK=0
FAILED=0
TOTAL=${#TRACES[@]}
START_TIME=$SECONDS

for i in "${!TRACES[@]}"; do
    TRACE="${TRACES[$i]}"
    RUN_ID="$(basename "$TRACE" .json)"
    IDX=$((i + 1))

    echo ""
    echo "═══════════════════════════════════════════════════════════════════"
    echo "  [$IDX/$TOTAL] $RUN_ID"
    echo "═══════════════════════════════════════════════════════════════════"

    if python run_evaluation.py \
        --layer artifact \
        -t "$TRACE" \
        -o "$OUTPUT_DIR" \
        --run-id "$RUN_ID" \
        "${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}"; then
        OK=$((OK + 1))
        echo "  [OK] $RUN_ID"
    else
        FAILED=$((FAILED + 1))
        echo "  [FAIL] $RUN_ID"
    fi
done

ELAPSED=$((SECONDS - START_TIME))
echo ""
echo "================================================================="
echo "  BATCH COMPLETE"
echo "  OK: $OK | Failed: $FAILED | Total: $TOTAL | Time: ${ELAPSED}s"
echo "  Results: $OUTPUT_DIR"
echo "================================================================="

[[ $FAILED -eq 0 ]] || exit 2
