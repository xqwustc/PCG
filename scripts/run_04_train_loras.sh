#!/bin/bash

echo "Stage 4: Training/Adapting LoRAs..."
export PYTHONPATH=${PWD}:$PYTHONPATH
export CUDA_VISIBLE_DEVICES="0" # Example, adjust or make an argument
BASE_DATA_PATH="base_data_path"
BASE_MODEL_PATH="base_model_path"

# Define where the trained LoRA/model will be saved.
TRAINED_LORA_OUTPUT_DIR="${BASE_DATA_PATH}/outputs/eredial/flux_model_trained"
mkdir -p "${TRAINED_LORA_OUTPUT_DIR}"

echo "Running train/train.py..."
python "${PWD}/train/train.py" \
    --output_dir "${TRAINED_LORA_OUTPUT_DIR}" \
    --pretrained_model_name_or_path "${BASE_MODEL_PATH}/flux_x1_dev/" \
    --eredial_divide "${BASE_DATA_PATH}/data/eredial/eredial_devide.json" \
    --dialogue_sum "${BASE_DATA_PATH}/data/eredial/dialogue_sum_results.csv" \
    --dialogue_ids "${BASE_DATA_PATH}/data/eredial/dialogue_id_results.csv" \
    --dialogue_likes "${BASE_DATA_PATH}/data/eredial/dialogue_likes_results.csv" \
    --dialogue_dislikes "${BASE_DATA_PATH}/data/eredial/dialogue_dislikes_results.csv" \
    --source_image_dir "${BASE_DATA_PATH}/posters/movie_posters_eredial/" \
    --train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --num_train_epochs 50 \
    --checkpointing_steps 200 \
    --mixed_precision "bf16" \
    --report_to "tensorboard" \
    --seed 2025
    # --validation_prompt "A sample movie poster" # Optional

echo "LoRA training/adaptation complete. Model/LoRA saved to ${TRAINED_LORA_OUTPUT_DIR}"