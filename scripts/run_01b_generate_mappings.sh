#!/bin/bash

echo "Stage 1b: Generating Dialogue to Movie Mappings..."
export PYTHONPATH=${PWD}:$PYTHONPATH
BASE_DATA_PATH="base_data_path"

mkdir -p "${BASE_DATA_PATH}/data/eredial/"

echo "Running data/generate_movie_id_mapping_eredial.py..."
python "${PWD}/data/generate_movie_id_mapping_eredial.py" \
    --movie_mapping_file "${BASE_DATA_PATH}/data/eredial/eredial_movie_mapping.csv" \
    --dialogue_sum_file "${BASE_DATA_PATH}/data/eredial/dialogue_sum_results.csv" \
    --output_file "${BASE_DATA_PATH}/data/eredial/dialogue_id_results.csv"

echo "Dialogue to Movie mapping generation complete."