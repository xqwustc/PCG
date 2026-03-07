#!/bin/bash

echo "Stage 1a: Extracting Movie IDs and Names..."
export PYTHONPATH=${PWD}:$PYTHONPATH

# IMPORTANT: Define the root path for your data.
# Replace "base_data_path" with the actual path or set as an environment variable.
BASE_DATA_PATH="base_data_path"

# Ensure output directories exist
mkdir -p "${BASE_DATA_PATH}/data/eredial/"

echo "Running data/extract_movie_ids.py..."
python "${PWD}/data/extract_movie_ids.py" \
    --input_file "${BASE_DATA_PATH}/data/eredial/train_data.jsonl" \
    --output_file "${BASE_DATA_PATH}/data/eredial/movie_ids.txt" \
    --output_names_file "${BASE_DATA_PATH}/data/eredial/movie_id_to_name.txt"

echo "Movie ID extraction complete."