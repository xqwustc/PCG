#!/bin/bash

if [ -z "$1" ] || ! [[ "$1" =~ ^(likes|dislikes|sum|ideal)$ ]]; then
    echo "Usage: $0 <analysis_type>"
    echo "analysis_type must be one of: likes, dislikes, sum, ideal"
    exit 1
fi

ANALYSIS_TYPE=$1
echo "Stage 2: Analyzing Dialogues for '${ANALYSIS_TYPE}'..."

export PYTHONPATH=${PWD}:$PYTHONPATH
# Define GPU to use, can be overridden by script's --gpu argument if analyzer supports it directly
export CUDA_VISIBLE_DEVICES="0" 
BASE_DATA_PATH="base_data_path"
# BASE_MODEL_PATH="base_model_path" # If Qwen model path needs to be passed to dialogue_analyzer.py

# The data/dialogue_eredial_analyzer.py script saves outputs to the input file's directory.
# Ensure that directory is writable or modify the script to take an --output_dir.
# Example: output will be base_data_path/data/eredial/dialogue_<ANALYSIS_TYPE>_results.csv
echo "Running data/dialogue_eredial_analyzer.py for type: ${ANALYSIS_TYPE}..."
python "${PWD}/data/dialogue_eredial_analyzer.py" \
    --gpu "${CUDA_VISIBLE_DEVICES}" \
    --input "${BASE_DATA_PATH}/data/eredial/eredial.json" \
    --types "${ANALYSIS_TYPE}" \
    --seed 2025
    # --qwen_model_path "${BASE_MODEL_PATH}/qwen_model/" # If dialogue_analyzer takes model path as arg

echo "Dialogue analysis for '${ANALYSIS_TYPE}' complete."