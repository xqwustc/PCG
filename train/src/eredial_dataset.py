# src/eredial_dataset.py
import os
import json
import csv
import re
import torch
import random
from PIL import Image
import numpy as np
import ast
from torch.utils.data import Dataset

class EREDIALDataset(Dataset):
    def __init__(self, 
                 eredial_divide,
                 dialogue_sum,
                 dialogue_ids,
                 dialogue_likes,
                 dialogue_dislikes,
                 source_image_dir,
                 tokenizers,
                 split="train",
                 cond_size=512,
                 repeats=1):
        """
        Create training dataset from E-REDIAL dataset
        """
        self.tokenizers = tokenizers
        self.cond_size = cond_size
        self.source_image_dir = source_image_dir
        
        # Load data split
        with open(eredial_divide, 'r', encoding='utf-8') as f:
            data_split = json.load(f)
        self.dialogue_ids = data_split[split]
        
        # Load movie data
        self.movie_data = self._load_movie_data(dialogue_sum)
        self.movie_id_data = self._load_movie_ids(dialogue_ids)
        self.user_likes = self._load_user_likes(dialogue_likes)
        self.user_dislikes = self._load_user_dislikes(dialogue_dislikes)
        
        # Build dataset entries
        self.data_entries = []
        for dialogue_id in self.dialogue_ids:
            if dialogue_id in self.movie_id_data and dialogue_id in self.movie_data:
                movie_ids = self.movie_id_data[dialogue_id]
                movie_list = self.movie_data[dialogue_id]
                
                if not movie_ids or not movie_list:
                    continue
                
                target_movie_id = movie_ids[-1]  # Use last movie ID as target
                target_movie = movie_list[-1]  # Last movie as target
                
                # Build style prompt
                style_prompt = ""
                if dialogue_id in self.user_likes:
                    style_prompt = self._construct_style_prompt(self.user_likes[dialogue_id])
                
                # Build prompt based on movie list length and user likes
                if len(movie_list) > 1:
                    # If multiple movies, add user-preferred movies
                    base_prompt = f"This is a movie poster titled *{target_movie}*"
                else:
                    # If only one movie, skip preference
                    base_prompt = f"This is a movie poster titled *{target_movie}*"
                
                # Add style info
                if style_prompt:
                    prompt = f"{base_prompt}, with styles of {style_prompt}"
                else:
                    prompt = base_prompt
                
                # Build source image path
                source_image_path = os.path.join(self.source_image_dir, f"{target_movie_id}.jpg")
                
                # Build history movie posters paths (excluding last target)
                spatial_image_paths = [os.path.join(self.source_image_dir, f"{mid}.jpg") for mid in movie_ids[:-1] if mid]
                
                if os.path.exists(source_image_path):
                    entry = {
                        "dialogue_id": dialogue_id,
                        "target_movie_id": target_movie_id,
                        "prompt": prompt,
                        "target_image_path": source_image_path,
                        "subject_image_path": source_image_path,
                        "spatial_image_paths": spatial_image_paths,
                    }
                    self.data_entries.append(entry)
        
        # Data repetition
        if repeats > 1:
            original_entries = self.data_entries.copy()
            for _ in range(repeats - 1):
                self.data_entries.extend(original_entries)
    
    def _remove_year(self, movie_name):
        """Remove year in parentheses from movie name"""
        return re.sub(r'\s*\(\d{4}\)\s*', '', movie_name)
    
    def _load_movie_data(self, file_path):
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
                        clean_movie_list = [self._remove_year(movie) for movie in movie_list]
                        movie_data[dialogue_id] = clean_movie_list
        return movie_data
    
    def _load_movie_ids(self, file_path):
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
    
    def _load_user_likes(self, file_path):
        """Load user likes data"""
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
                    
                # Remove non-list elements
                user_likes[dialogue_id] = [item for item in user_likes[dialogue_id] if isinstance(item, list)]
        return user_likes
    
    def _load_user_dislikes(self, file_path):
        """Load user dislikes data"""
        user_dislikes = {}
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header
            for row in reader:
                if len(row) >= 2:
                    dialogue_id = int(row[0])
                    try:
                        # Handle dislikes format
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
                    except Exception:
                        user_dislikes[dialogue_id] = []
        return user_dislikes
    
    def _construct_style_prompt(self, likes_data, threshold=0.0):
        """Build style prompt from user likes"""
        try:
            sorted_likes = sorted(likes_data, key=lambda x: x[1] if len(x) >= 2 else 0, reverse=True)
        except Exception:
            return ""
        
        # Collect styles above threshold
        styles = []
        for like_item in sorted_likes:
            if len(like_item) >= 2:
                style, weight = like_item
                # Only use likes above threshold
                if weight >= threshold:
                    # Normalize weight to 1.0-2.0 range
                    strength = 1.0 + (weight * 1.0)
                    styles.append(f"({style}: {strength:.1f})")
        
        # Use at most top 6 styles by weight
        return ", ".join(styles[:6])
    
    def _concat_images_horizontally(self, image_list):
        """Concatenate multiple images horizontally into one"""
        if not image_list:
            return None
        # Randomly shuffle image list
        random.shuffle(image_list)
        resized_images = [img.resize((1024, 768), Image.BICUBIC) for img in image_list]
        total_width = 1024 * len(resized_images)
        max_height = 768
        new_im = Image.new('RGB', (total_width, max_height))
        x_offset = 0
        for im in resized_images:
            new_im.paste(im, (x_offset, 0))
            x_offset += 1024
        return new_im
    
    def _tokenize(self, prompt):
        text_inputs = self.tokenizers[0](
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids_1 = text_inputs.input_ids
        
        text_inputs = self.tokenizers[1](
            prompt,
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids_2 = text_inputs.input_ids
        
        return text_input_ids_1, text_input_ids_2
    
    def __len__(self):
        return len(self.data_entries)
    
    def __getitem__(self, idx):
        entry = self.data_entries[idx]
        
        # Load target image
        target_image = Image.open(entry["target_image_path"]).convert("RGB")
        target_image = target_image.resize((768, 1024))  # Fixed size 768x1024
        
        # Load subject image
        subject_image = Image.open(entry["subject_image_path"]).convert("RGB")
        subject_image = subject_image.resize((self.cond_size, self.cond_size))
        
        # Load and concatenate spatial condition images
        spatial_images = []
        for path in entry["spatial_image_paths"]:
            if os.path.exists(path):
                try:
                    img = Image.open(path).convert("RGB")
                    spatial_images.append(img)
                except Exception:
                    continue
        
        spatial_image = None
        if spatial_images:
            spatial_image = self._concat_images_horizontally(spatial_images)
            if spatial_image:
                spatial_image = spatial_image.resize((self.cond_size, self.cond_size))
        
        # Tokenize prompt
        text_ids_1, text_ids_2 = self._tokenize(entry["prompt"])
        
        # Create sample
        sample = {
            "text_ids_1": text_ids_1[0],
            "text_ids_2": text_ids_2[0],
            "pixel_values": torch.tensor(np.array(target_image)).permute(2, 0, 1) / 127.5 - 1.0,
        }
        
        if subject_image:
            sample["subject_pixel_values"] = torch.tensor(np.array(subject_image)).permute(2, 0, 1) / 127.5 - 1.0
        
        if spatial_image:
            sample["cond_pixel_values"] = torch.tensor(np.array(spatial_image)).permute(2, 0, 1) / 127.5 - 1.0
        
        return sample