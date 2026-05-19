#!/bin/bash

echo "================================================================="
echo "  Setting up Colab Environment"
echo "================================================================="

# Install MASEF dependencies
echo "Installing requirements..."
pip install -r requirements.txt
pip install fasttext-wheel psutil tiktoken

# Download FastText model for UPR metric if it doesn't exist
if [ ! -f "cc.en.300.bin" ]; then
    echo "Downloading FastText model (cc.en.300.bin)..."
    wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.bin.gz
    gzip -d cc.en.300.bin.gz
else
    echo "FastText model already exists."
fi

echo "================================================================="
echo "  Environment Ready"
echo "================================================================="

# Set NVIDIA API Key for Judge and Polish LLM
export NVIDIA_API_KEY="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"

# Directory containing the MMLU traces
TRACE_DIR="traces/annotated_mmlu_traces"

# Base output directory for all results
BASE_OUTPUT_DIR="evaluation_output/mmlu_batch_results"

# Path to FastText model
FASTTEXT_MODEL="cc.en.300.bin"

mkdir -p "$BASE_OUTPUT_DIR"

# Check if arguments are provided for a range
START_NUM=$1
END_NUM=$2

if [ -n "$START_NUM" ] && [ -n "$END_NUM" ]; then
    echo "Starting batch evaluation for traces $START_NUM through $END_NUM in $TRACE_DIR..."
    
    # Generate the file list based on the range provided
    FILE_LIST=""
    for i in $(seq $START_NUM $END_NUM); do
        # Support both 'mmlu_trace_X.json' and 'X.json' naming conventions
        if [ -f "$TRACE_DIR/mmlu_trace_$i.json" ]; then
            FILE_LIST="$FILE_LIST $TRACE_DIR/mmlu_trace_$i.json"
        elif [ -f "$TRACE_DIR/$i.json" ]; then
            FILE_LIST="$FILE_LIST $TRACE_DIR/$i.json"
        else
            echo "Warning: Trace $i not found in $TRACE_DIR (checked mmlu_trace_$i.json and $i.json)"
        fi
    done
else
    echo "No range provided. Starting batch evaluation for ALL MMLU traces in $TRACE_DIR..."
    FILE_LIST="$TRACE_DIR/*.json"
fi


# Iterate over the defined list of files
for trace_file in $FILE_LIST; do
    # Check if files exist to avoid loop running literally on "*.json" if empty
    if [ -e "$trace_file" ]; then
        # Extract the filename without the path and extension
        filename=$(basename -- "$trace_file")
        run_id="${filename%.*}"
        
        echo "================================================================="
        echo "Processing: $filename"
        echo "Output Run ID: $run_id"
        echo "================================================================="

        # Run the artifact evaluation pipeline (parsing -> polishing -> roscoe-receval)
        python run_evaluation.py \
            --layer artifact \
            --artifact-step all \
            --trace-file "$trace_file" \
            --output-dir "$BASE_OUTPUT_DIR" \
            --run-id "$run_id" \
            --judge-provider nvidia \
            --judge-model "stepfun-ai/step-3.5-flash" \
            --judge-api-key-env NVIDIA_API_KEY \
            --mas-roscoe \
            --receval \
            --receval-no-infogain \
            --fasttext-model "$FASTTEXT_MODEL"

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
