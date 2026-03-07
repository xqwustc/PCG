import os
import re
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import inception_v3
import numpy as np
from PIL import Image
import clip
from lpips import LPIPS
import matplotlib.pyplot as plt
from pytorch_msssim import ms_ssim
from scipy import linalg
from torchvision.datasets.folder import default_loader
import argparse

# Check CUDA availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load models
def load_models(use_gpu=True, gpu_id=0):
    if use_gpu and torch.cuda.is_available():
        device = torch.device(f'cuda:{gpu_id}')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Load CLIP model
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
    
    # Load LPIPS model
    lpips_model = LPIPS(net='alex').to(device)
    
    # Load Inception model for FID calculation
    inception_model = inception_v3(pretrained=True, transform_input=False).to(device)
    inception_model.eval()
    inception_model.fc = nn.Identity()  # Remove the last classification layer
    
    return clip_model, clip_preprocess, lpips_model, inception_model, device

# Preprocess image
def preprocess_image(image_path, clip_preprocess, device):
    # Load original image
    image = Image.open(image_path).convert('RGB')
    
    
    # General transformation (for Inception model)
    transform = transforms.Compose([
        transforms.Resize((768, 1024)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # CLIP transformation
    clip_image = clip_preprocess(image).unsqueeze(0).to(device)
    
    # Image after general transformation
    tensor_image = transform(image).unsqueeze(0).to(device)
    
    # Normalized image for LPIPS (-1, 1)
    lpips_image = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])(image).unsqueeze(0).to(device)
    
    return tensor_image, clip_image, lpips_image, image

# Calculate CLIP score (image-text)
def compute_clip_score(clip_model, image, text, device):
    with torch.no_grad():
        text = text[: 77]
        text_features = clip_model.encode_text(clip.tokenize(text).to(device))
        image_features = clip_model.encode_image(image)
        
        # Normalize features
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Calculate similarity
        similarity = (100.0 * image_features @ text_features.T).item()
    
    return similarity

# Calculate image-image CLIP score
def compute_image_clip_score(clip_model, image1, image2):
    with torch.no_grad():
        features1 = clip_model.encode_image(image1)
        features2 = clip_model.encode_image(image2)
        
        # Normalize features
        features1 = features1 / features1.norm(dim=-1, keepdim=True)
        features2 = features2 / features2.norm(dim=-1, keepdim=True)
        
        # Calculate similarity
        similarity = (100.0 * features1 @ features2.T).item()
    
    return similarity

# Calculate LPIPS score
def compute_lpips(lpips_model, image1, image2):
    with torch.no_grad():
        distance = lpips_model(image1, image2).item()
    return distance

# Calculate MS-SSIM score
def compute_ms_ssim(image1, image2, device):
    # Ensure images are the same size and in RGB format
    transform = transforms.Compose([
        # Maintain uniform 1024*768 resolution
        transforms.Resize((768, 1024)),
        transforms.ToTensor()
    ])
    
    if isinstance(image1, torch.Tensor):
        img1 = image1
    else:
        img1 = transform(image1).unsqueeze(0).to(device)
    
    if isinstance(image2, torch.Tensor):
        img2 = image2
    else:
        img2 = transform(image2).unsqueeze(0).to(device)
    
    with torch.no_grad():
        ms_ssim_val = ms_ssim(img1, img2, data_range=1.0, size_average=True).item()
    
    return ms_ssim_val

# Calculate DIS (Deep Image Structure) similarity
def compute_dis(inception_model, image1, image2):
    with torch.no_grad():
        features1 = inception_model(image1).flatten()
        features2 = inception_model(image2).flatten()
        
        # Normalize features
        features1 = features1 / features1.norm()
        features2 = features2 / features2.norm()
        
        # Use cosine similarity
        similarity = torch.nn.functional.cosine_similarity(features1, features2, dim=0).item()
    
    return similarity

# Calculate FID score
def calculate_fid(features1, features2):
    mu1 = np.mean(features1, axis=0)
    sigma1 = np.cov(features1, rowvar=False)
    
    mu2 = np.mean(features2, axis=0)
    sigma2 = np.cov(features2, rowvar=False)
    
    # Calculate the sum of squares between means
    diff = mu1 - mu2
    
    # Calculate the distance between covariance matrices
    # Add a small regularization term for numerical stability
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

# Calculate the harmonic mean of two scores
def compute_harmonic_mean(score1, score2):
    """Calculates the harmonic mean of two scores using the formula 1 / (1/s1 + 1/s2)"""
    # Avoid division by zero or very small scores
    if score1 == 0 or score2 == 0 or abs(score1) < 1e-9 or abs(score2) < 1e-9:
        return 0.0
    
    try:
        # Calculate harmonic mean according to the user's specific formula
        return 1.0 / (1.0 / score1 + 1.0 / score2)
    except Exception:
        return 0.0 # Return 0 if calculation fails

# Load captions data from CSV file
def load_captions(file_path):
    """Load movie ID to caption mapping from CSV file"""
    captions_data = {}
    try:
        df = pd.read_csv(file_path)
        for _, row in df.iterrows():
            # Make sure to properly handle movie_id and caption columns
            movie_id = str(row['movie_id']).strip()
            # The caption column might be named 'response' or 'caption'
            caption_column = 'response' if 'response' in row else 'caption'
            caption = str(row[caption_column]).strip()
            
            if movie_id and caption and caption != 'nan':
                captions_data[movie_id] = caption
        print(f"Loaded {len(captions_data)} captions from {file_path}")
    except Exception as e:
        print(f"Error loading captions file {file_path}: {e}")
    return captions_data

# Main function
def main():
    # Parse command line arguments
    # parser = argparse.ArgumentParser(description="Script to evaluate the quality of generated images")
    # parser.add_argument("--output_folder", default="./data/eredial/outputs_pivic_1", 
    #                   help="Path to folder containing generated images, with filenames in the format movieid_dialogid.jpg")
    # parser.add_argument("--original_images_folder", default="./data/eredial/movie_posters_eredial", 
    #                   help="Path to folder containing original movie poster images, with filenames in the format movieid.jpg")
    # parser.add_argument("--csv_file", default="./data/eredial/dialogue_id_results.csv", 
    #                   help="Mapping file for dialogue IDs and movie IDs")
    # parser.add_argument("--captions_file", default="./data/eredial/movie_captions.csv", 
    #                   help="CSV file containing movie captions with movie_id and response/caption columns")
    # parser.add_argument("--results_file", default="./data/eredial/similarity_results_redux.csv", 
    #                   help="Path for output CSV results file")
    # parser.add_argument("--fid_score_file", default="./data/eredial/fid_score_redux.txt", 
    #                   help="Path for FID score output file")
    # parser.add_argument("--use_gpu", action="store_true", default=True, 
    #                   help="Whether to use GPU")
    # parser.add_argument("--gpu_id", type=int, default=0, 
    #                   help="Specify GPU ID to use")
    
    parser = argparse.ArgumentParser(description="Script to evaluate the quality of generated images")
    parser.add_argument("--output_folder", default="./data/eredial/outputs_sd3_long", 
                      help="Path to folder containing generated images, with filenames in the format movieid_dialogid.jpg")
    parser.add_argument("--original_images_folder", default="./data/eredial/movie_posters_eredial", 
                      help="Path to folder containing original movie poster images, with filenames in the format movieid.jpg")
    parser.add_argument("--csv_file", default="./data/eredial/dialogue_id_results.csv", 
                      help="Mapping file for dialogue IDs and movie IDs")
    parser.add_argument("--captions_file", default="./data/eredial/movie_captions_supple.csv", 
                      help="CSV file containing movie captions with movie_id and response/caption columns")
    # parser.add_argument("--captions_file", default="./data/eredial/movie_captions.csv", 
    #                   help="CSV file containing movie captions with movie_id and response/caption columns")
    parser.add_argument("--results_file", default="./data/eredial/similarity_results_redux.csv", 
                      help="Path for output CSV results file")
    parser.add_argument("--fid_score_file", default="./data/eredial/fid_score_redux.txt", 
                      help="Path for FID score output file")
    parser.add_argument("--use_gpu", action="store_true", default=True, 
                      help="Whether to use GPU")
    parser.add_argument("--gpu_id", type=int, default=0, 
                      help="Specify GPU ID to use")
    
    args = parser.parse_args()
    
    # Read dialogue ID and movie ID mapping
    df = pd.read_csv(args.csv_file)
    movie_dialogue_map = {}
    for _, row in df.iterrows():
        dialogue_id = str(row['dialogue_id'])
        movie_ids = row['movie_ids'].split('|')
        if movie_ids:
            movie_dialogue_map[dialogue_id] = movie_ids
    
    # Load models
    clip_model, clip_preprocess, lpips_model, inception_model, device = load_models(
        use_gpu=args.use_gpu, gpu_id=args.gpu_id)
    
    # Load movie Caption data
    captions_data = load_captions(args.captions_file)
    if not captions_data:
        print(f"Warning: Could not load movie captions from {args.captions_file}. Using default prompts.")
        # If captions data is not loaded, the .get() calls below will use the default value.
        captions_data = {}  # Initialize as empty dict to avoid NoneType errors
        exit()
    
    # Get all image files in the output folder
    image_files = [f for f in os.listdir(args.output_folder) if f.endswith('.jpg')]
    
    # Results list
    results = []
    original_features = []
    generated_features = []
    
    # Process each generated image
    for img_file in image_files:
        print(f"Processing image: {img_file}")
        # Parse movie ID and dialogue ID
        match = re.match(r'(MOV\d+)_(\d+)\.jpg', img_file)
        if not match:
            continue
        
        movie_id, dialogue_id = match.groups()
        
        # Path to generated image
        generated_image_path = os.path.join(args.output_folder, img_file)
        
        # Path to original image
        original_image_path = os.path.join(args.original_images_folder, f"{movie_id}.jpg")
        
        if not os.path.exists(original_image_path):
            print(f"Warning: Original image does not exist {original_image_path}")
            continue
        
        # Load and preprocess generated and original images
        gen_tensor_image, gen_clip_image, gen_lpips_image, gen_pil_image = preprocess_image(
            generated_image_path, clip_preprocess, device)
        
        orig_tensor_image, orig_clip_image, orig_lpips_image, orig_pil_image = preprocess_image(
            original_image_path, clip_preprocess, device)
        
        # Extract features for FID calculation
        with torch.no_grad():
            gen_features = inception_model(gen_tensor_image).cpu().numpy()
            generated_features.append(gen_features.flatten())
            
            orig_features = inception_model(orig_tensor_image).cpu().numpy()
            original_features.append(orig_features.flatten())
        
        # Calculate target item similarity metrics
        # Get caption for the current movie ID, fallback to default if not found

        # if not get, then raise error
        current_movie_caption = captions_data.get(movie_id, None)
        if current_movie_caption is None:
            print(f"Warning: Caption not found for ORIGINAL movie ID: {movie_id}")
            current_movie_caption = "A movie poster."
        clip_score = compute_clip_score(clip_model, gen_clip_image, current_movie_caption, device)
        image_clip_score = compute_image_clip_score(clip_model, gen_clip_image, orig_clip_image)
        lpips_score = compute_lpips(lpips_model, gen_lpips_image, orig_lpips_image)
        ms_ssim_score = compute_ms_ssim(gen_pil_image, orig_pil_image, device)
        dis_score = compute_dis(inception_model, gen_tensor_image, orig_tensor_image)
        
        # Add target item results
        results.append({
            'generated_image': img_file,
            'movie_id': movie_id,
            'dialogue_id': dialogue_id,
            'compared_image': f"{movie_id}.jpg",
            'compared_movie_id': movie_id,
            'relation': 'target',
            'clip_score': clip_score,
            'image_clip_score': image_clip_score,
            'lpips': lpips_score,
            'ms_ssim': ms_ssim_score,
            'dis': dis_score
        })
        
        # Check if there are history movie IDs
        if dialogue_id in movie_dialogue_map:
            # Get history movie IDs (excluding the last one, which is the target movie)
            history_movie_ids = movie_dialogue_map[dialogue_id][:-1]
            
            # For each movie ID in the history
            for hist_movie_id in history_movie_ids:
                # Path to original history movie image
                hist_image_path = os.path.join(args.original_images_folder, f"{hist_movie_id}.jpg")
                
                if not os.path.exists(hist_image_path):
                    print(f"Warning: History image does not exist {hist_image_path} for {movie_dialogue_map[dialogue_id]} for dialogue {dialogue_id}")
                    continue
                
                # Load and preprocess history image
                hist_tensor_image, hist_clip_image, hist_lpips_image, hist_pil_image = preprocess_image(
                    hist_image_path, clip_preprocess, device)
                
                # Calculate similarity metrics with history item
                # Get caption for the history movie ID, fallback to default if not found
                history_movie_caption = captions_data.get(hist_movie_id, None)
                if history_movie_caption is None:
                    print(f"Warning: Caption not found for HISTORY movie ID: {hist_movie_id}")
                    history_movie_caption = "A movie poster."
                hist_clip_score = compute_clip_score(clip_model, gen_clip_image, history_movie_caption, device)
                hist_image_clip_score = compute_image_clip_score(clip_model, gen_clip_image, hist_clip_image)
                hist_lpips_score = compute_lpips(lpips_model, gen_lpips_image, hist_lpips_image)
                hist_ms_ssim_score = compute_ms_ssim(gen_pil_image, hist_pil_image, device)
                hist_dis_score = compute_dis(inception_model, gen_tensor_image, hist_tensor_image)
                
                # Add history item results
                results.append({
                    'generated_image': img_file,
                    'movie_id': movie_id,
                    'dialogue_id': dialogue_id,
                    'compared_image': f"{hist_movie_id}.jpg",
                    'compared_movie_id': hist_movie_id,
                    'relation': 'history',
                    'clip_score': hist_clip_score,
                    'image_clip_score': hist_image_clip_score,
                    'lpips': hist_lpips_score,
                    'ms_ssim': hist_ms_ssim_score,
                    'dis': hist_dis_score
                })
    
    # Calculate FID
    if len(original_features) > 0 and len(generated_features) > 0:
        original_features = np.vstack(original_features)
        generated_features = np.vstack(generated_features)
        fid_score = calculate_fid(original_features, generated_features)
        print(f"FID score: {fid_score}")
    else:
        print("Warning: Cannot calculate FID score, insufficient number of images")
        fid_score = None
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.results_file, index=False)
    print(f"Results saved to {args.results_file}")
    
    # Summary statistics
    target_metrics = results_df[results_df['relation'] == 'target'].describe()
    history_metrics = results_df[results_df['relation'] == 'history'].describe()
    print(f"results for output folder: {args.output_folder}")
    print("\nTarget image similarity metrics statistics:")
    print(target_metrics)
    
    print("\nHistory image similarity metrics statistics:")
    print(history_metrics)
    
    if fid_score is not None:
        with open(args.fid_score_file, 'w') as f:
            f.write(f"FID Score: {fid_score}\n")

if __name__ == "__main__":
    main() 