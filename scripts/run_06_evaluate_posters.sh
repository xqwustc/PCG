#!/bin/bash

echo "Stage 6: Evaluating Generated Posters..."
export PYTHONPATH=${PWD}:$PYTHONPATH
export CUDA_VISIBLE_DEVICES="0" 
BASE_DATA_PATH="base_data_path"
# BASE_MODEL_PATH="base_model_path" # If evaluation script loads models like CLIP from specific paths

# Directory where pivic_generator.py saved its images
GENERATED_POSTERS_DIR="${BASE_DATA_PATH}/outputs/eredial/pivic_generated/" 
ORIGINAL_POSTERS_DIR="${BASE_DATA_PATH}/posters/movie_posters_eredial/"
EVAL_REPORTS_DIR="${BASE_DATA_PATH}/outputs/eredial/evaluation_reports/"
mkdir -p "${EVAL_REPORTS_DIR}"

echo "Running eval/eval_images_eredial.py..."
python "${PWD}/eval/eval_images_eredial.py" \
    --output_folder "${GENERATED_POSTERS_DIR}" \
    --original_images_folder "${ORIGINAL_POSTERS_DIR}" \
    --csv_file "${BASE_DATA_PATH}/data/eredial/dialogue_id_results.csv" \
    --captions_file "${BASE_DATA_PATH}/data/eredial/movie_captions.csv" \
    --results_file "${EVAL_REPORTS_DIR}/similarity_evaluation_results.csv" \
    --fid_score_file "${EVAL_REPORTS_DIR}/fid_score_evaluation.txt" \
    --use_gpu \
    --gpu_id "${CUDA_VISIBLE_DEVICES}" 

echo "Evaluation complete. Reports saved in ${EVAL_REPORTS_DIR}"