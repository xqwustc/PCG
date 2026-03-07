#!/bin/bash

echo "Stage 1c: Splitting Dataset..."
export PYTHONPATH=${PWD}:$PYTHONPATH
BASE_DATA_PATH="base_data_path"

mkdir -p "${BASE_DATA_PATH}/data/eredial/"

echo "Running data/preprocess_data.py..."
python "${PWD}/data/preprocess_data.py" \
    --input "${BASE_DATA_PATH}/data/eredial/eredial.json" \
    --output "${BASE_DATA_PATH}/data/eredial/eredial_devide.json" \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --test_ratio 0.1

echo "Dataset splitting complete."