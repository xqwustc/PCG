# 🎨 PCG

Implementation of "Personalized Visual Content Generation in Conversational Systems," published at `NeurIPS 2025` [[Paper](https://openreview.net/forum?id=6MUgQXkxIC)].


## 🎯 Core Innovation

PCG addresses two major challenges in existing conversational generation systems:
1. **Lack of personalization depth** - Traditional systems fail to capture nuanced user inclinations from conversation history
2. **Low fidelity in image synthesis** - Existing models struggle with high-quality, contextually-aware visual generation

## 📌 Framework Overview

![Framework Overview](framework.png)

The framework consists of three key stages:
1. **Inclination Analysis** - LLM-based analysis extracts user inclinations from conversations
2. **LoRA Condition** - Multi-stage LoRA fusion for personalized prompts and historical visual context
3. **Personalized Generation** - Combines text prompts, style preferences, and visual history for tailored outputs

## 🧱 Setup & Prerequisites

### 📦 Dependencies

```bash
pip install torch>=2.0 transformers>=4.45 diffusers>=0.30 accelerate>=0.33
pip install xgrammar safetensors pillow tqdm pandas openai
```

### 📁 Model Organization

According to `config.py`, model paths are resolved from explicit variables (`base_path`, `qwen_path`, `LLAVA_MODEL_PATH`, `movie_lora_repo`, `easy_path`).
A recommended on-disk layout is:

```
weights_root/
├── flux_x1_dev/                      # base_path / FLUX_MODEL_PATH
├── Qwen3-8B/                         # qwen_path
├── llava-1.5-7b/                     # LLAVA_MODEL_PATH
├── flux_x1_movie_ce_lora/
│   └── lora.safetensors              # movie_lora_repo
└── easycontrol_weights/
    └── models/
        ├── subject.safetensors       # control_models["subject"]
        ├── inpainting.safetensors    # control_models["inpainting"]
        ├── canny.safetensors
        ├── depth.safetensors
        ├── pose.safetensors
        ├── seg.safetensors
        └── hedsketch.safetensors
```

The **EasyControl** weights are available at [Hugging Face](https://huggingface.co/Xiaojiu-Z/EasyControl).  
The **flux_x1_movie_ce_lora** model can be downloaded from [Civitai](https://civitai.com/models/786013/flux-lora-movie-poster-modern).

For the **E-ReDial Dataset**, we provide PCG-trained models based on **EasyControl** weights with different steps, which can be downloaded from [Hugging Face](https://huggingface.co/STEVEN8868/PCG/).


### 📂 Data Organization

This project supports **two movie recommendation datasets**: **E-REDIAL** and **INSPIRED**.

It should be noted that due to movie copyright restrictions, we cannot directly provide the source image files of the movie posters here. Please refer to Crawl Posters with `spider` to download them manually. We appreciate your understanding.

```
base_data_path/
├── data/
│   ├── eredial/              # E-REDIAL Dataset
│   │   ├── train_data.jsonl
│   │   ├── eredial.json
│   │   ├── eredial_devide.json
│   │   ├── eredial_movie_mapping.csv
│   │   ├── dialogue_id_results.csv
│   │   ├── dialogue_sum_results.csv
│   │   ├── dialogue_likes_results.csv
│   │   ├── dialogue_dislikes_results.csv
│   │   ├── movie_captions.csv
│   │   └── movie_posters_eredial/    # MOVXXXXX.jpg, need crawling
│   │
│   └── inspired/             # INSPIRED Dataset
│       ├── train.tsv
│       ├── all_dialogs.json
│       ├── inspired_devide.json
│       ├── inspired_movie_mapping.csv
│       ├── dialogue_id_results.csv
│       ├── dialogue_sum_results.csv
│       ├── dialogue_likes_results.csv
│       ├── dialogue_dislikes_results.csv
│       ├── movie_captions.csv
│       └── movie_posters_inspired/   # MOVXXXXX.jpg, need crawling
│
└── outputs/
    ├── eredial/
    │   ├── pivic_generated/
    │   ├── evaluation_reports/
    │   └── flux_model_trained/
    └── inspired/
        ├── pivic_generated/
        ├── evaluation_reports/
```


## 🕷️ Crawl Posters with `spider`

Use mapping files to crawl posters from IMDb and save them as `MOVXXXXX.jpg`:

- `data/eredial/eredial_movie_mapping.csv`
- `data/inspired/inspired_movie_mapping.csv`

Both files already contain `movie_id` and `title`, so they can drive crawling directly.

### 1) Download posters directly from CSV (no conversion)

E-REDIAL output:

```bash
python spider/download_movie_posters.py \
  --mapping_csv data/eredial/eredial_movie_mapping.csv \
  --output_dir data/eredial/movie_posters_eredial \
  --workers 3 --sleep 0.5 --retry 2
```

INSPIRED output:

```bash
python spider/download_movie_posters.py \
  --mapping_csv data/inspired/inspired_movie_mapping.csv \
  --output_dir data/inspired/movie_posters_inspired \
  --workers 3 --sleep 0.5 --retry 2
```

Optional quick test (first 20 only):

```bash
python spider/download_movie_posters.py \
  --mapping_csv data/eredial/eredial_movie_mapping.csv \
  --output_dir data/eredial/movie_posters_eredial \
  --limit 20
```

### 2) Naming and mapping rule

- Download script calls `Spider.download_with_config(..., uuid=movie_id)`
- Saved path is `downpath + movie_id + ".jpg"`
- So each poster is saved as:
  - `data/eredial/movie_posters_eredial/MOV000001.jpg`
  - `data/inspired/movie_posters_inspired/MOV000001.jpg`

This keeps poster filenames fully aligned with `dialogue_id_results.csv` and downstream training/evaluation scripts.


## 🔁 Complete Workflow

## 📋 Guide

Run the pipeline by dataset (one complete command list per dataset), instead of splitting each stage into E-REDIAL/INSPIRED sub-blocks.

### E-REDIAL

> These shell scripts are currently E-REDIAL-oriented by default.

```bash
# 0) Set paths used inside scripts
export BASE_DATA_PATH="base_data_path"
export BASE_MODEL_PATH="base_model_path"

# 1) Data preparation
bash scripts/run_01a_extract_movie_ids.sh
bash scripts/run_01b_generate_mappings.sh
bash scripts/run_01c_split_dataset.sh

# 2) Inclications analysis
bash scripts/run_02_analyze_dialogues.sh likes
bash scripts/run_02_analyze_dialogues.sh dislikes
bash scripts/run_02_analyze_dialogues.sh sum

# 3) Poster captioning
bash scripts/run_03_caption_posters.sh

# 4) Supervised fine-tuning (SFT)
bash scripts/run_04_train_loras.sh

# 5) Personalized generation
# Uses inclination analysis outputs + predefined LoRA paths from config.py
bash scripts/run_05_generate_pivic_posters.sh

# 6) Evaluation
bash scripts/run_06_evaluate_posters.sh
```

**Expected key outputs (`E-REDIAL`)**:
- `data/eredial/dialogue_likes_results.csv`
- `data/eredial/dialogue_dislikes_results.csv`
- `data/eredial/dialogue_sum_results.csv`
- `outputs/eredial/flux_model_trained/`
- `outputs/eredial/pivic_generated/`
- `outputs/eredial/evaluation_reports/`

### INSPIRED

```bash
# 0) Set paths
export BASE_DATA_PATH="base_data_path"
export BASE_MODEL_PATH="base_model_path"
export CUDA_VISIBLE_DEVICES="0"

# 1) Data preparation (merge/split)
# Note: split_inspired_dataset.py merges aggregated_*.json into inspired.json and inspired_devide.json.
# If missing, use data/inspired/dialog_aggregator.py or equivalent to produce these files first.
python split_inspired_dataset.py

# 2) Inclications analysis
python data/dialogue_inspired_analyzer.py --gpu "$CUDA_VISIBLE_DEVICES" --input data/inspired/all_dialogs.json --types likes --seed 2025
python data/dialogue_inspired_analyzer.py --gpu "$CUDA_VISIBLE_DEVICES" --input data/inspired/all_dialogs.json --types dislikes --seed 2025
python data/dialogue_inspired_analyzer.py --gpu "$CUDA_VISIBLE_DEVICES" --input data/inspired/all_dialogs.json --types sum --seed 2025
# Optional faster likes/dislikes:
# python dialogue_inspired_analyzer_vllm.py --gpu "$CUDA_VISIBLE_DEVICES" --input data/inspired/all_dialogs.json --types likes

# 3) Build dialogue_id -> movie_ids mapping
python data/generate_movie_id_mapping_inspired.py

# 4) Poster captioning
python data/caption_movie_posters.py \
  --gpu "$CUDA_VISIBLE_DEVICES" \
  --input_dir "${BASE_DATA_PATH}/data/inspired/movie_posters_inspired/" \
  --output "${BASE_DATA_PATH}/data/inspired/movie_captions.csv"

# 5) Personalized generation
python baselines_ours/pivic_generator.py \
  --gpu_id "$CUDA_VISIBLE_DEVICES" \
  --eredial_divide "${BASE_DATA_PATH}/data/inspired/inspired_devide.json" \
  --dialogue_sum "${BASE_DATA_PATH}/data/inspired/dialogue_sum_results.csv" \
  --dialogue_ids "${BASE_DATA_PATH}/data/inspired/dialogue_id_results.csv" \
  --dialogue_likes "${BASE_DATA_PATH}/data/inspired/dialogue_likes_results.csv" \
  --dialogue_dislikes "${BASE_DATA_PATH}/data/inspired/dialogue_dislikes_results.csv" \
  --source_image_dir "${BASE_DATA_PATH}/data/inspired/movie_posters_inspired/" \
  --output_dir "${BASE_DATA_PATH}/outputs/inspired/pivic_generated/" \
  --seed 2025

# 6) Evaluation
python eval/eval_images_inspired.py \
  --output_folder "${BASE_DATA_PATH}/outputs/inspired/pivic_generated/" \
  --original_images_folder "${BASE_DATA_PATH}/data/inspired/movie_posters_inspired/" \
  --csv_file "${BASE_DATA_PATH}/data/inspired/dialogue_id_results.csv" \
  --captions_file "${BASE_DATA_PATH}/data/inspired/movie_captions.csv" \
  --results_file "${BASE_DATA_PATH}/outputs/inspired/evaluation_reports/similarity_evaluation_results.csv" \
  --fid_score_file "${BASE_DATA_PATH}/outputs/inspired/evaluation_reports/fid_score_evaluation.txt" \
  --use_gpu --gpu_id "$CUDA_VISIBLE_DEVICES"
```

**Expected key outputs (`INSPIRED`)**:
- `data/inspired/dialogue_likes_results.csv`
- `data/inspired/dialogue_dislikes_results.csv`
- `data/inspired/dialogue_sum_results.csv`
- `outputs/inspired/pivic_generated/`
- `outputs/inspired/evaluation_reports/`

### Shared Notes

- **Likes extraction** output format: `[['romantic', 0.8], ['dark', 0.6], ...]`
- **Dislikes extraction** output format: `['violence', 'horror', 'war']`
- **Summary extraction** output format: `["Inception (2010)", "The Matrix (1999)"]`
- **Poster IDs**: E-REDIAL usually `MOV_00123.jpg`, INSPIRED usually `tt0111161.jpg`
- **Evaluation metrics**: CLIP Score (up), LPIPS (down), MS-SSIM (up), DIS (down), FID (down)

---

## 🔬 Technical Deep Dive

### Inclications Analysis Details

**LLM Prompting Strategy:**
```python
prompt = """
Extract movie-related styles, colors, types and probabilities.
Output: [['descriptive_word', probability], ...]
Example: [['romantic', 0.8], ['visually-stunning', 0.9]]

Dialogue: {dialogue_text}
"""
# Result: [['romantic', 0.85], ['musical', 0.7]]
```

**Style Prompt Construction:**
```python
def construct_style_prompt(likes_data, threshold=0.0):
    sorted_likes = sorted(likes_data, key=lambda x: x[1], reverse=True)
    styles = []
    for style, weight in sorted_likes:
        if weight >= threshold:
            strength = 1.0 + weight * 1.0  # 1.0-2.0 range
            styles.append(f"({style}: {strength:.1f})")
    return ", ".join(styles[:6])
# Output: "(romantic: 1.85), (musical: 1.7), (colorful: 1.6)"
```

### Multi-LoRA Training

**Forward Pass:**
```python
# During training:
latent = vae.encode(target_image)
subject_latent = vae.encode(subject_image)
spatial_latent = vae.encode(spatial_images)

noisy_latent = (1 - sigma) * latent + sigma * noise
cond_latent = concat([subject_latent, spatial_latent], dim=-2)

model_pred = transformer(
    hidden_states=noisy_latent,
    cond_hidden_states=cond_latent,
    encoder_hidden_states=text_embeds,
    img_ids=position_ids
)

loss = mean((model_pred - (noise - latent))²)
```

---

## ⚙️ Configuration Guide

### Update `config.py`:
```python
base_path = "/path/to/flux_x1_dev"
FLUX_MODEL_PATH = "/path/to/flux_x1_dev"
LLAVA_MODEL_PATH = "/path/to/llava-1.5-7b"
qwen_path = "/path/to/Qwen3-8B"

easy_path = "/path/to/easycontrol_weights/models"
control_models = {
    "subject": f"{easy_path}/subject.safetensors",
    "inpainting": f"{easy_path}/inpainting.safetensors",
    "canny": f"{easy_path}/canny.safetensors",
    "depth": f"{easy_path}/depth.safetensors",
    "pose": f"{easy_path}/pose.safetensors",
    "seg": f"{easy_path}/seg.safetensors",
    "hedsketch": f"{easy_path}/hedsketch.safetensors",

    # E-ReDial config
    # ......
}

movie_lora_repo = "/path/to/flux_x1_movie_ce_lora/lora.safetensors"
```

Note: in `config.py`, if a variable is assigned multiple times, the **last assignment** is the one actually used at runtime.

### For E-REDIAL:
```bash
BASE_DATA_PATH="your/data/path"
BASE_MODEL_PATH="your/model/path"
DATASET="eredial"

EREDIAL_DIVIDE="${BASE_DATA_PATH}/data/eredial/eredial_devide.json"
DIALOGUE_LIKES="${BASE_DATA_PATH}/data/eredial/dialogue_likes_results.csv"
SOURCE_IMAGES="${BASE_DATA_PATH}/data/eredial/movie_posters_eredial/"
OUTPUT_DIR="${BASE_DATA_PATH}/outputs/eredial/"
```

### For INSPIRED:
```bash
DATASET="inspired"

INSPIRED_DIVIDE="${BASE_DATA_PATH}/data/inspired/inspired_devide.json"
DIALOGUE_LIKES="${BASE_DATA_PATH}/data/inspired/dialogue_likes_results.csv"
SOURCE_IMAGES="${BASE_DATA_PATH}/data/inspired/movie_posters_inspired/"
OUTPUT_DIR="${BASE_DATA_PATH}/outputs/inspired/"
```

---



## 🎓 Citation
```bibtex
@inproceedings{
  wang2025personalized,
  title={Personalized Visual Content Generation in Conversational Systems},
  author={Xianquan Wang and Zhaocheng Du and Huibo Xu and Shukang Yin and Yupeng Han and Jieming Zhu and Kai Zhang and Qi Liu},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025},
  url={https://openreview.net/forum?id=6MUgQXkxIC}
}
```

---
## 📚 Acknowledgements

Our work heavily relies on the open-source code and models from **EasyControl**, **Qwen**, and the **FLUX** series. We sincerely thank them for their outstanding contributions to the community!
