#!/bin/bash

# Directory containing the MMLU traces
TRACE_DIR="traces/annotated_mmlu_traces"

# Base output directory for all results
BASE_OUTPUT_DIR="evaluation_output/mmlu_batch_results"

# Path to FastText model (update this if you have it downloaded on Colab, or remove the flag below)
FASTTEXT_MODEL="cc.en.300.bin"

# Create the base output directory if it doesn't exist
mkdir -p "$BASE_OUTPUT_DIR"

echo "Starting batch evaluation for MMLU traces in $TRACE_DIR..."

# Iterate over all JSON files in the trace directory
for trace_file in "$TRACE_DIR"/*.json; do
    # Check if files exist to avoid loop running literally on "*.json" if empty
    if [ -e "$trace_file" ]; then
        # Extract the filename without the path and extension
        filename=$(basename -- "$trace_file")
        run_id="${filename%.*}"
        
        echo "================================================================="
        echo "Processing: $filename"
        echo "Output Run ID: $run_id"
        echo "================================================================="

        # Run the full evaluation pipeline
        python run_evaluation.py \
            --layer all \
            --trace-file "$trace_file" \
            --output-dir "$BASE_OUTPUT_DIR" \
            --run-id "$run_id" \
            --mas-roscoe \
            --receval \
            --receval-no-infogain \
            --code-eval-mode full \
            --code-eval-benchmarks
            
            # Uncomment and add this line to the command above if you have the FastText model:
            # --fasttext-model "$FASTTEXT_MODEL"

        # Check if the command succeeded
        if [ $? -eq 0 ]; then
            echo "Successfully completed: $filename"
        else
            echo "ERROR: Failed processing $filename. Continuing to next..."
        fi
        echo ""
    fi
done

echo "Batch evaluation finished! All results are in $BASE_OUTPUT_DIR"
