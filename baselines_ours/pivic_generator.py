import torch
import os
import sys
import json
import csv
import argparse
import re
from pathlib import Path
from PIL import Image
import ast

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import config
from config import base_path, movie_lora_repo, control_models, CONTROL_CONFIG_BY_STEP, CONTROL_DEFAULT_KEYS, CONTROL_DEFAULT_WEIGHTS
from src.pipeline import FluxPipeline
from src.transformer_flux import FluxTransformer2DModel
from src.lora_helper import set_multi_lora, unset_lora

def clear_cache(transformer):
    """Clear KV cache in Transformer"""
    for name, attn_processor in transformer.attn_processors.items():
        attn_processor.bank_kv.clear()

def resolve_control_config(control_step):
    """
    Resolve control keys and weights from args.control_step.
    If control_step matches config, return (keys, weights). Else warn and return default.
    """
    if control_step and control_step in CONTROL_CONFIG_BY_STEP:
        keys, weights = CONTROL_CONFIG_BY_STEP[control_step]
        # Verify all keys exist in control_models
        missing = [k for k in keys if k not in control_models]
        if missing:
            print(f"Warning: control_step='{control_step}' has missing keys {missing} in control_models. Using default subject,inpainting [1,0.85]")
            return CONTROL_DEFAULT_KEYS, CONTROL_DEFAULT_WEIGHTS
        return keys, weights
    if control_step:
        print(f"Warning: control_step='{control_step}' not found in config.CONTROL_CONFIG_BY_STEP. Using default subject,inpainting [1,0.85]")
    return CONTROL_DEFAULT_KEYS, CONTROL_DEFAULT_WEIGHTS


class FluxImageGenerator:
    """Wrapper for FluxPipeline model for image generation"""
    def __init__(self, use_gpu=True, gpu_id=0, control_keys=None, lora_weights=None):
        self.device = f"cuda:{gpu_id}" if use_gpu and torch.cuda.is_available() else "cpu"
        control_keys = control_keys or CONTROL_DEFAULT_KEYS
        lora_weights = lora_weights or CONTROL_DEFAULT_WEIGHTS
    
    # Load model
        print(f"Loading model on device: {self.device}")
        self.pipe = FluxPipeline.from_pretrained(base_path, torch_dtype=torch.bfloat16)
        self.transformer = FluxTransformer2DModel.from_pretrained(
        base_path,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
    )
        self.pipe.transformer = self.transformer
        self.pipe.to(self.device)
        print("Model loaded.")
    
    # Load control LoRAs (paths and weights from resolved config)
        paths = [control_models[k] for k in control_keys if k in control_models]
        if paths:
            print(f"Use loras of {control_keys}")
            set_multi_lora(self.pipe.transformer, paths, lora_weights=lora_weights, cond_size=512)
            print(f"Control LoRAs loaded: {control_keys}, weights={lora_weights}")
        else:
            print("Default Generation")
            paths = [control_models[k] for k in CONTROL_DEFAULT_KEYS if k in control_models]
            set_multi_lora(self.pipe.transformer, paths, lora_weights=CONTROL_DEFAULT_WEIGHTS, cond_size=512)
    
    # Load movie LoRA
        self.pipe.unload_lora_weights()  # Unload existing LoRA first
        self.pipe.load_lora_weights(movie_lora_repo)  # Load movie style LoRA
        print("Movie LoRA loaded.")
            
    def generate(
        self, 
        prompt, 
        output_path, 
        negative_prompt="", 
        num_inference_steps=15, 
        guidance_scale=3.5, 
        true_cfg_scale=1.4,
        subject_images=None, 
        spatial_images=None
    ):
        """Generate image"""
    # Set trigger word
        trigger_word = ""  # Was "modern movie poster in the style of MVPSTR.", now empty
        full_prompt = f"{trigger_word}. {prompt}"
        
        # Generate image
        image = self.pipe(
            full_prompt,
            negative_prompt=negative_prompt,
            height=1024,
            width=768,
            guidance_scale=guidance_scale,
            true_cfg_scale=true_cfg_scale,
            num_inference_steps=num_inference_steps,
            max_sequence_length=512,
                generator=torch.Generator(device=self.device).manual_seed(2025),
            subject_images=subject_images if subject_images else None,
            spatial_images=spatial_images if spatial_images else None,
            cond_size=512,
        ).images[0]
        
    # Save image
        image.save(output_path)
    
    # Clear cache
        clear_cache(self.pipe.transformer)
    
        return output_path

def load_test_ids(file_path):
    """Load test set IDs"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data["test"]

def remove_year(movie_name):
    """Remove year in parentheses from movie name"""
    return re.sub(r'\s*\(\d{4}\)\s*', '', movie_name)

def load_movie_data(file_path):
    """Load movie data"""
    movie_data = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if len(row) >= 2:
                dialogue_id = int(row[0])
                movie_list = row[1].split('|')
                if movie_list:
                    # Remove year from each movie name
                    clean_movie_list = [remove_year(movie) for movie in movie_list]
                    # Store full movie list, not just target
                    movie_data[dialogue_id] = clean_movie_list
    return movie_data

def load_movie_ids(file_path):
    """Load movie ID data"""
    movie_id_data = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if len(row) >= 2:
                dialogue_id = int(row[0])
                movie_ids = row[1].split('|')
                if movie_ids:
                    movie_id_data[dialogue_id] = movie_ids
    return movie_id_data

import csv
import ast
import re

def load_user_likes(file_path):
    """Load user likes data (with enhanced error tolerance)"""
    user_likes = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if len(row) < 2:
                continue

            dialogue_id = int(row[0])
            raw_data = row[1]
            
            try:
                # First try direct parse
                user_likes[dialogue_id] = ast.literal_eval(raw_data)
            except Exception:
                # Enhanced regex parse
                parsed = []
                pattern = r"""['"]([^'"]*)['"]\s*,\s*([+-]?\d+\.?\d*)"""
                matches = re.findall(pattern, raw_data)
                
                for label, score in matches:
                    try:
                        parsed.append([str(label), float(score)])
                    except ValueError:
                        continue
                
                if matches:
                    user_likes[dialogue_id] = parsed
                else:
                    # Final fallback: extract all valid key-value pairs
                    pairs = re.findall(r'\b(\w+)\s*[:=]\s*([+-]?\d+\.\d+|\d+)', raw_data)
                    user_likes[dialogue_id] = [[k, float(v)] for k, v in pairs if k and v]
                
                # del the element whose type is not list
            user_likes[dialogue_id] = [item for item in user_likes[dialogue_id] if isinstance(item, list)]

    return user_likes


def load_user_dislikes(file_path):
    """Load user dislikes data"""
    user_dislikes = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if len(row) >= 2:
                dialogue_id = int(row[0])
                try:
                    # Handle dislikes format: may be string list or JSON string
                    dislikes_str = row[1]
                    if dislikes_str == "['[]']":  # Empty list case
                        user_dislikes[dialogue_id] = []
                    else:
                        # Try parsing string list
                        dislikes_list = []
                        # Remove leading/trailing quotes and brackets
                        cleaned_str = dislikes_str.strip("[]'")
                        if cleaned_str:
                            # Split by comma and process each element
                            items = cleaned_str.split(',')
                            for item in items:
                                # Strip quotes
                                cleaned_item = item.strip().strip('"\'')
                                if cleaned_item:
                                    dislikes_list.append(cleaned_item)
                        user_dislikes[dialogue_id] = dislikes_list
                except Exception as e:
                    print(f"Error parsing dislikes for dialogue ID {dialogue_id}: {e}")
                    print(f"Raw data: {row[1]}")
                    user_dislikes[dialogue_id] = []
    return user_dislikes

def construct_style_prompt(likes_data, threshold=0.0):
    """Build style prompt from user likes"""
    # Sort by weight
    try:
        sorted_likes = sorted(likes_data, key=lambda x: x[1] if len(x) >= 2 else 0, reverse=True)
    except Exception as e:
        print(f"Error building style prompt: {e}")
        return ""
    
    # Collect styles above threshold
    styles = []
    for like_item in sorted_likes:
        if len(like_item) >= 2:
            style, weight = like_item
            # Only use likes above threshold
            if weight >= threshold:
                # Normalize weight to 1.0-2.0 range as style strength
                strength = 1.0+ (weight * 1.0)
                styles.append(f"({style}: {strength:.1f})")
    
    # Use at most top 6 styles by weight
    return ", ".join(styles[:6])

def construct_negative_prompt(dislikes):
    """Build negative prompt from user dislikes"""
    if not dislikes:
        return "Noisy, unclear elements and distortion."
    
    # Build negative prompt with disliked elements
    negative_elements = ", ".join(dislikes[:8])  # Use at most first 8 dislikes
    return f"Noisy, unclear elements and distortion. {negative_elements}."

def concat_images_horizontally(image_list):
    """Resize multiple images to 1024x768 and concatenate horizontally"""
    if not image_list:
        return None
    resized_images = [img.resize((1024, 768), Image.BICUBIC) for img in image_list]
    total_width = 1024 * len(resized_images)
    max_height = 768
    new_im = Image.new('RGB', (total_width, max_height))
    x_offset = 0
    for im in resized_images:
        new_im.paste(im, (x_offset, 0))
        x_offset += 1024
    return new_im

def generate_eredial_images(test_ids, movie_data, movie_id_data, user_likes, user_dislikes, source_image_dir, output_dir, use_gpu=True, gpu_id=0, control_step=None):
    """Generate movie images for test set using FluxPipeline. Model is loaded once and reused for all generations."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Resolve control config from args
    control_keys, lora_weights = resolve_control_config(control_step)
    
    # Load model once (single instance for all generations)
    print("Loading model (once)...")
    image_generator = FluxImageGenerator(use_gpu=use_gpu, gpu_id=gpu_id, control_keys=control_keys, lora_weights=lora_weights)
    print("Model loaded. Starting batch generation...")
    
    # Generate each image (reuse same model instance)
    for dialogue_id in test_ids:
        if dialogue_id in movie_id_data and dialogue_id in movie_data:
            movie_ids = movie_id_data[dialogue_id]
            movie_list = movie_data[dialogue_id]
            
            if not movie_ids or not movie_list:
                print(f"Dialogue ID {dialogue_id} has no associated movie ID or name")
                continue
            
            target_movie_id = movie_ids[-1]  # Use last movie ID as target
            target_movie = movie_list[-1]  # Last movie as target

            # Build style prompt
            style_prompt = ""
            if dialogue_id in user_likes:
                style_prompt = construct_style_prompt(user_likes[dialogue_id])
            
            # Build negative prompt
            negative_prompt = "Noisy, unclear elements and distortion."
            # negative_prompt = ""
            if dialogue_id in user_dislikes and user_dislikes[dialogue_id]:
                negative_prompt = construct_negative_prompt(user_dislikes[dialogue_id])
            
            # Build prompt based on movie list length and user likes
            if len(movie_list) > 1:
                # If multiple movies, add user-preferred movies
                preferences = ", ".join(movie_list[:-1])
                base_prompt = f"This is a movie poster titled *{target_movie}*"
            else:
                # If only one movie, skip preference
                #  TODO
                continue
                base_prompt = f"This is a movie poster titled *{target_movie}*"
            
            # Add style info
            if style_prompt:
                prompt = f"{base_prompt}, with styles of {style_prompt}"
            else:
                prompt = base_prompt
            
            # Build source image path (if needed)
            source_image_path = os.path.join(source_image_dir, f"{target_movie_id}.jpg")
            
            # Build history movie posters paths (excluding last target)
            spatial_image_paths = [os.path.join(source_image_dir, f"{mid}.jpg") for mid in movie_ids[:-1] if mid]
            spatial_images_list = []
            for img_path in spatial_image_paths:
                if os.path.exists(img_path):
                    try:
                        spatial_images_list.append(Image.open(img_path).convert("RGB"))
                    except Exception as e:
                        print(f"Failed to read history image: {img_path}, error: {e}")
            spatial_images = None
            if spatial_images_list:
                spatial_images = [concat_images_horizontally(spatial_images_list)]
                print(f"History movie posters concatenated as spatial_images input")
            
            # Build output image path
            output_path = os.path.join(output_dir, f"{target_movie_id}_{dialogue_id}.jpg")
            
            print(f"Generating image for dialogue ID {dialogue_id}, movie '{target_movie}'")
            print(f"Target movie ID: {target_movie_id}")
            print(f"Prompt: {prompt}")
            print(f"Negative prompt: {negative_prompt}")
            
            try:
                # If source image exists, use as subject_images
                subject_images = None
                if os.path.exists(source_image_path):
                    subject_images = [Image.open(source_image_path).convert("RGB")]
                    print(f"Using source image: {source_image_path}")
                
                # Reuse same loaded model for generation (no reload)
                image_generator.generate(
                    prompt=prompt,
                    output_path=output_path,
                    negative_prompt=negative_prompt,
                    subject_images=subject_images,
                    spatial_images=spatial_images
                )
                print(f"Image saved to: {os.path.abspath(output_path)}")
            except Exception as e:
                print(f"Error generating image for movie ID {target_movie_id}: {e}")
        else:
            print(f"Dialogue ID {dialogue_id} not found in movie ID or movie data")

def main():
    parser = argparse.ArgumentParser(description="Generate images for E-REDIAL test set using FluxPipeline")
    parser.add_argument("--eredial_divide", default="./data/eredial/eredial_devide.json", help="E-REDIAL split file path")
    parser.add_argument("--dialogue_sum", default="./data/eredial/dialogue_sum_results.csv", help="Dialogue summary file path")
    parser.add_argument("--dialogue_ids", default="./data/eredial/dialogue_id_results.csv", help="Dialogue ID to movie ID mapping file path")
    parser.add_argument("--dialogue_likes", default="./data/eredial/dialogue_likes_results.csv", help="User likes data file path")
    parser.add_argument("--dialogue_dislikes", default="./data/eredial/dialogue_dislikes_results.csv", help="User dislikes data file path")
    parser.add_argument("--source_image_dir", default="./data/eredial/movie_posters_eredial/", help="Original movie poster image directory")
    parser.add_argument("--output_dir", default="./data/eredial/outputs_pivic_only_MVP/", help="Output directory")
    parser.add_argument("--use_gpu", action="store_true", default=True, help="Use GPU")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID")
    parser.add_argument("--control_step", type=str, default=None,
                        help="Control step key (e.g. step_500, step_1000). Maps to config.CONTROL_CONFIG_BY_STEP. If no match, uses default subject,inpainting [1,0.85]")

    args = parser.parse_args()
    
    # Load data
    test_ids = load_test_ids(args.eredial_divide)
    movie_data = load_movie_data(args.dialogue_sum)
    movie_id_data = load_movie_ids(args.dialogue_ids)
    user_likes = load_user_likes(args.dialogue_likes)
    user_dislikes = load_user_dislikes(args.dialogue_dislikes)
    
    # Generate images
    generate_eredial_images(
        test_ids=test_ids,
        movie_data=movie_data,
        movie_id_data=movie_id_data,
        user_likes=user_likes,
        user_dislikes=user_dislikes,
        source_image_dir=args.source_image_dir,
        output_dir=args.output_dir,
        use_gpu=args.use_gpu,
        gpu_id=args.gpu_id,
        control_step=args.control_step
    )

if __name__ == "__main__":
    main() 