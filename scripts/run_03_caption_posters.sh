#!/bin/bash

echo "Stage 3: Captioning Movie Posters..."
export PYTHONPATH=${PWD}:$PYTHONPATH
export CUDA_VISIBLE_DEVICES="0" 
BASE_DATA_PATH="base_data_path"
# BASE_MODEL_PATH="base_model_path" # If LLaVA model path is an argument

mkdir -p "${BASE_DATA_PATH}/data/eredial/"

echo "Running data/caption_movie_posters.py..."
python "${PWD}/data/caption_movie_posters.py" \
    --gpu "${CUDA_VISIBLE_DEVICES}" \
    --input_dir "${BASE_DATA_PATH}/posters/movie_posters_eredial/" \
    --output "${BASE_DATA_PATH}/data/eredial/movie_captions.csv"
    # --llava_model_path "${BASE_MODEL_PATH}/llava_model/" # If script takes model path

echo "Movie poster captioning complete."