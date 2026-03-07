#!/bin/bash

echo "Stage 5: Generating Personalized Posters with PiViC Generator (Batch Mode)..."
export PYTHONPATH=${PWD}:$PYTHONPATH
export CUDA_VISIBLE_DEVICES="0" # Example, can be overridden by --gpu_id if script supports it
BASE_DATA_PATH="base_data_path"
# BASE_MODEL_PATH="base_model_path" # Model paths should be handled inside pivic_generator.py or via its args

PIVIC_OUTPUT_DIR="${BASE_DATA_PATH}/outputs/eredial/pivic_generated/"
mkdir -p "${PIVIC_OUTPUT_DIR}"

echo "Running baselines_ours/pivic_generator.py..."
python "${PWD}/baselines_ours/pivic_generator.py" \
    --gpu_id "${CUDA_VISIBLE_DEVICES}" \
    --eredial_divide "${BASE_DATA_PATH}/data/eredial/eredial_devide.json" \
    --dialogue_sum "${BASE_DATA_PATH}/data/eredial/dialogue_sum_results.csv" \
    --dialogue_ids "${BASE_DATA_PATH}/data/eredial/dialogue_id_results.csv" \
    --dialogue_likes "${BASE_DATA_PATH}/data/eredial/dialogue_likes_results.csv" \
    --dialogue_dislikes "${BASE_DATA_PATH}/data/eredial/dialogue_dislikes_results.csv" \
    --source_image_dir "${BASE_DATA_PATH}/posters/movie_posters_eredial/" \
    --output_dir "${PIVIC_OUTPUT_DIR}" \
    --seed 2025
    # Add any other specific arguments required by pivic_generator.py
    # For example, if it needs base model paths or LoRA paths explicitly:
    # --base_model_flux "${BASE_MODEL_PATH}/flux_x1_dev/" \
    # --movie_lora_path "${BASE_MODEL_PATH}/loras/movie_style_lora/" \
    # --control_lora_subject_path "${BASE_MODEL_PATH}/loras/control_subject/" \

echo "PiViC poster generation complete. Check ${PIVIC_OUTPUT_DIR}"