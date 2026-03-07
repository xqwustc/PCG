"""
Configuration settings for LLaVA model and image processing.
"""

# Default LLaVA model path
LLAVA_MODEL_PATH = "/data/share_weight/llava-1.5-7b"
# Default images directory
DEFAULT_IMAGES_DIR = "./images"

# Question to ask about movie posters
DEFAULT_QUESTION = "Describe this movie poster in detail. First tell what is the movie name, then tell what are the styles, theme and the main content of this movie?"

# Initialize model
base_path = "/data/share_weight/flux_x1_dev"  # Path to your base model
easy_path = "./easycontrol_weights/models"  # Path to your LoRA weights

# FLUX model paths
FLUX_MODEL_PATH = "/data/share_weight/flux_x1_dev"

# Default control config (used when args has no match)
CONTROL_DEFAULT_KEYS = ["subject", "inpainting"]
CONTROL_DEFAULT_WEIGHTS = [[1], [0.85]]

# Step-specific config: args.control_step="step_500" -> use (keys, weights)
CONTROL_CONFIG_BY_STEP = {
    "step_300": (["subject", "step_300"], [[1], [0.85]]),
    "step_500": (["subject", "step_500"], [[1], [0.9]]),
    "step_700": (["subject", "step_700"], [[1], [0.87]]),
    "step_1000": (["subject", "step_1000"], [[1], [0.87]]),
    "step_2000": (["subject", "step_2000"], [[1], [0.85]]),
    "step_noseq_1000": (["subject", "step_noseq_1000"], [[1], [0.87]]),
}
control_models = {
    # Base controls (easycontrol)
    "canny": f"{easy_path}/canny.safetensors",
    "depth": f"{easy_path}/depth.safetensors",
    "hedsketch": f"{easy_path}/hedsketch.safetensors",
    "pose": f"{easy_path}/pose.safetensors",
    "seg": f"{easy_path}/seg.safetensors",
    "inpainting": f"{easy_path}/inpainting.safetensors",
    "subject": f"{easy_path}/subject.safetensors",

    # below for E-ReDial
    # Spatial trained (step_xxx)
    "step_300": f"./lora_trained/step_300.safetensors",
    "step_500": f"./lora_trained/step_500.safetensors",
    "step_700": f"./lora_trained/step_700.safetensors",
    "step_1000": f"./lora_trained/step_1000.safetensors",
    "step_2000": f"./lora_trained/step_2000.safetensors",
    # Spatial no-sequence invariant trained
    "step_noseq_1000": f"./lora_trained/step_noseq_1000.safetensors",
}

movie_lora_repo = "/data/share_weight/flux_x1_movie_ce_lora/lora.safetensors"
qwen_path = "/data/share_weight/Qwen3-8B"

# OpenAI GPT config
OPENAI_API_KEY = 'key'
OPENAI_BASE_URL = 'https://fast.hermapi.com/v1'
OPENAI_MODEL_NAME = 'gpt-4o-mini'

OPENAI_API_KEY = 'YourKey'
OPENAI_BASE_URL = 'https://api.gpt.ge/v1/'
OPENAI_MODEL_NAME = 'gpt-4o'

# Image evaluation config
IMAGE_EVALUATION = {
    "DEFAULT_OUTPUT_FOLDER": "./data/eredial/outputs_flux",
    "DEFAULT_CSV_FILE": "./data/eredial/dialogue_id_results.csv",
    "DEFAULT_RESULTS_FILE": "./data/eredial/similarity_results.csv",
    "CLIP_MODEL": "ViT-B/32",
    "LPIPS_NET": "alex",
    "IMAGE_SIZE": 299,
    "CLIP_IMAGE_SIZE": 224,
    "MS_SSIM_SIZE": 256
}

