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

# Import DINOv2
import dinov2.eval.setup as setup
from dinov2.eval.utils import load_pretrained_model

# Path config
output_folder = './data/eredial/outputs_flux'
csv_file = './data/eredial/dialogue_id_results.csv'
captions_file = './data/eredial/movie_captions.csv'
results_file = './data/eredial/similarity_results.csv'

# Check CUDA availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load models
def load_models():
    # Load CLIP model
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
    
    # Load LPIPS model
    lpips_model = LPIPS(net='alex').to(device)
    
    # Load Inception model for FID computation
    inception_model = inception_v3(pretrained=True, transform_input=False).to(device)
    inception_model.eval()
    inception_model.fc = nn.Identity()  # Remove final classification layer
    
    # Load DINOv2 model
    print("Loading DINOv2 model...")
    class DinoArgs:
        def __init__(self):
            self.pretrained_weights = "dinov2_vitb14_pretrain"
            self.output_dir = "."
            self.opts = []
            self.eval_type = "feat_extract"
            self.num_workers = 10
            self.gpu = 0
            self.batch_size = 1  # Adjust batch_size as needed
            self.data_path = ""
            self.dataset_config = {}
            self.benchmark_eval = False

    args = DinoArgs()
    dino_model = load_pretrained_model(args, 'vitb14', device=device)
    dino_model.eval()
    print("DINOv2 model loaded.")
    
    return clip_model, clip_preprocess, lpips_model, inception_model, dino_model

# Preprocess image, return formats required by different models
def preprocess_image(image_path, clip_preprocess, device):
    image = Image.open(image_path).convert('RGB')
    
    # Inception transform (standard 299x299)
    inception_transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    inception_image_tensor = inception_transform(image).unsqueeze(0).to(device)
    
    # CLIP transform (using clip_preprocess)
    clip_image_tensor = clip_preprocess(image).unsqueeze(0).to(device)
    
    # LPIPS transform (-1, 1) normalization (224x224)
    lpips_image_tensor = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])(image).unsqueeze(0).to(device)
    
    # DINOv2 transform (standard 224x224)
    dino_transform = transforms.Compose([
        transforms.Resize((224, 224)),  # DINOv2 common input size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet normalization
    ])
    dino_image_tensor = dino_transform(image).unsqueeze(0).to(device)
    
    return inception_image_tensor, clip_image_tensor, lpips_image_tensor, image, dino_image_tensor

# Load movie caption data
def load_captions(file_path):
    """Load movie ID to caption mapping from CSV file"""
    captions_data = {}
    try:
        df = pd.read_csv(file_path)
        for _, row in df.iterrows():
            movie_id = str(row['movie_id']).strip()
            caption = str(row['caption']).strip()
            if movie_id and caption:
                captions_data[movie_id] = caption
    except Exception as e:
        print(f"Error loading captions file {file_path}: {e}")
    return captions_data

# Compute CLIP score (image-text)
def compute_clip_score(clip_model, image, text):
    with torch.no_grad():
        text_features = clip_model.encode_text(clip.tokenize(text).to(device))
        image_features = clip_model.encode_image(image)
        
        # Normalize features
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Compute similarity
        similarity = (100.0 * image_features @ text_features.T).item()
    
    return similarity

# Compute image-image CLIP score
def compute_image_clip_score(clip_model, image1, image2):
    with torch.no_grad():
        features1 = clip_model.encode_image(image1)
        features2 = clip_model.encode_image(image2)
        
        # Normalize features
        features1 = features1 / features1.norm(dim=-1, keepdim=True)
        features2 = features2 / features2.norm(dim=-1, keepdim=True)
        
        # Compute similarity
        similarity = (100.0 * features1 @ features2.T).item()
    
    return similarity

# Compute LPIPS score
def compute_lpips(lpips_model, image1, image2):
    with torch.no_grad():
        distance = lpips_model(image1, image2).item()
    return distance

# Compute MS-SSIM score
def compute_ms_ssim(image1, image2):
    # Ensure images have same size and are RGB
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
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

# Compute DIS (Deep Image Structure) similarity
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

# Compute FID score
def calculate_fid(features1, features2):
    mu1 = np.mean(features1, axis=0)
    sigma1 = np.cov(features1, rowvar=False)
    
    mu2 = np.mean(features2, axis=0)
    sigma2 = np.cov(features2, rowvar=False)
    
    # Compute squared sum of mean differences
    diff = mu1 - mu2
    
    # Compute distance between covariance matrices
    # Add small regularization for numerical stability
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

# Compute harmonic mean of two scores
def compute_harmonic_mean(score1, score2):
    """Compute harmonic mean of two scores: 1 / (1/s1 + 1/s2)"""
    # Avoid division by zero
    if score1 == 0 or score2 == 0:
        return 0.0
    # Avoid numerical issues with very small scores
    if abs(score1) < 1e-9 or abs(score2) < 1e-9:
         return 0.0
    
    try:
        # Compute harmonic mean per user formula
        # Note: standard harmonic mean is 2 / (1/s1 + 1/s2)
        # Here we implement 1 / (1/s1 + 1/s2) as requested
        return 1.0 / (1.0 / score1 + 1.0 / score2)
    except Exception:
        return 0.0  # Return 0 on computation failure

# Compute DINO score
def compute_dino_score(dino_model, image_tensor1, image_tensor2):
    """Compute similarity between two images using DINOv2 model"""
    with torch.no_grad():
        # Ensure input is DINOv2 preprocessed tensor
        # Use global descriptor (CLS token)
        # get_intermediate_layers returns (layer_output,) * num_layers
        # layer_output is [batch_size, sequence_length, hidden_dim]
        # Take first batch, first token (CLS), all hidden_dim
        features1 = dino_model.get_intermediate_layers(image_tensor1)[0][:, 0, :].flatten()
        features2 = dino_model.get_intermediate_layers(image_tensor2)[0][:, 0, :].flatten()
        
        # Normalize features
        features1 = features1 / features1.norm()
        features2 = features2 / features2.norm()
        
        # Use cosine similarity
        similarity = torch.nn.functional.cosine_similarity(features1, features2, dim=0).item()
    
    return similarity

# Main function
def main():
    # Read dialogue ID to movie ID mapping
    df = pd.read_csv(csv_file)
    movie_dialogue_map = {}
    for _, row in df.iterrows():
        dialogue_id = str(row['dialogue_id'])
        movie_ids = row['movie_ids'].split('|')
        movie_dialogue_map[dialogue_id] = movie_ids
    
    # Load movie caption data
    captions_data = load_captions(captions_file)
    if not captions_data:
        print("Error: Failed to load movie captions data, cannot compute image-text CLIP score.")
        # If no caption data, may exit or skip image-text CLIP computation
        # return  # To exit
        # Or set clip_score to None or skip related logic
    
    # Load models
    clip_model, clip_preprocess, lpips_model, inception_model, dino_model = load_models()
    
    # Get all images in output folder
    image_files = [f for f in os.listdir(output_folder) if f.endswith('.jpg')]
    
    # Results list
    results = []
    all_features = []
    
    # Process each image
    for img_file in image_files:
        print(f"Processing image: {img_file}")
        # Parse movie ID and dialogue ID
        match = re.match(r'(MOV\d+)_(\d+)\.jpg', img_file)
        if not match:
            continue
        
        movie_id, dialogue_id = match.groups()
        
        # Check if history movie IDs exist
        if dialogue_id not in movie_dialogue_map:
            print(f"Warning: Dialogue ID {dialogue_id} not found in CSV")
            continue
        
        # Get history movie IDs
        history_movie_ids = movie_dialogue_map[dialogue_id]
        
        # Current image path
        current_image_path = os.path.join(output_folder, img_file)
        
        # Load and preprocess current image for different model tensors
        current_inception_image_tensor, current_clip_image_tensor, current_lpips_image_tensor, current_pil_image, current_dino_image_tensor = preprocess_image(current_image_path, clip_preprocess, device)
        
        # Extract features for FID (using Inception preprocessed image)
        with torch.no_grad():
            features = inception_model(current_inception_image_tensor).cpu().numpy()
            all_features.append(features.flatten())
        
        # For each movie ID in history
        for hist_movie_id in history_movie_ids:
            # Find images with same movie ID
            hist_image_files = [f for f in image_files if f.startswith(f"{hist_movie_id}_")]
            
            for hist_img_file in hist_image_files:
                if hist_img_file == img_file:  # Skip self
                    continue
                
                hist_image_path = os.path.join(output_folder, hist_img_file)
                
                # Load and preprocess history image for different model tensors
                hist_inception_image_tensor, hist_clip_image_tensor, hist_lpips_image_tensor, hist_pil_image, hist_dino_image_tensor = preprocess_image(
                    hist_image_path, clip_preprocess, device)
                
                # Compute similarity metrics
                # CLIP image-text score using history movie caption
                hist_caption = captions_data.get(hist_movie_id, f"A movie scene with ID {hist_movie_id}")  # Default if caption not found
                # Note: CLIP image input uses clip_preprocess result
                clip_score = compute_clip_score(clip_model, current_clip_image_tensor, hist_caption)
                # CLIP image-image score
                image_clip_score = compute_image_clip_score(clip_model, current_clip_image_tensor, hist_clip_image_tensor)
                # LPIPS
                lpips_score = compute_lpips(lpips_model, current_lpips_image_tensor, hist_lpips_image_tensor)
                # MS-SSIM (PIL image)
                ms_ssim_score = compute_ms_ssim(current_pil_image, hist_pil_image)
                # DIS (Inception preprocessed image)
                dis_score = compute_dis(inception_model, current_inception_image_tensor, hist_inception_image_tensor)
                # DINO score (DINO preprocessed image)
                dino_score = compute_dino_score(dino_model, current_dino_image_tensor, hist_dino_image_tensor)
                
                # Compute harmonic mean of CLIP image-text and image-image scores
                harmonic_mean_clip = compute_harmonic_mean(clip_score, image_clip_score)
                
                # Append result
                results.append({
                    'current_image': img_file,
                    'current_movie_id': movie_id,
                    'current_dialogue_id': dialogue_id,
                    'history_image': hist_img_file,
                    'history_movie_id': hist_movie_id,
                    'relation': 'history',
                    'clip_score': clip_score,
                    'image_clip_score': image_clip_score,
                    'lpips': lpips_score,
                    'ms_ssim': ms_ssim_score,
                    'dis': dis_score,
                    'dino_score': dino_score,
                    'harmonic_mean_clip': harmonic_mean_clip
                })
        
        # Compute similarity with other images of same movie ID
        same_movie_files = [f for f in image_files if f.startswith(f"{movie_id}_") and f != img_file]
        
        for same_movie_file in same_movie_files:
            same_movie_path = os.path.join(output_folder, same_movie_file)
            
            # Load and preprocess same movie ID image for different model tensors
            same_inception_image_tensor, same_clip_image_tensor, same_lpips_image_tensor, same_pil_image, same_dino_image_tensor = preprocess_image(
                same_movie_path, clip_preprocess, device)
            
            # Compute similarity metrics
            # CLIP image-text score using current movie caption
            current_caption = captions_data.get(movie_id, f"A movie scene with ID {movie_id}")  # Default if caption not found
            # Note: CLIP image input uses clip_preprocess result
            clip_score = compute_clip_score(clip_model, current_clip_image_tensor, current_caption)
            # CLIP image-image score
            image_clip_score = compute_image_clip_score(clip_model, current_clip_image_tensor, same_clip_image_tensor)
            # LPIPS
            lpips_score = compute_lpips(lpips_model, current_lpips_image_tensor, same_lpips_image_tensor)
            # DIS (Inception preprocessed image)
            dis_score = compute_dis(inception_model, current_inception_image_tensor, same_inception_image_tensor)
            # DINO score (DINO preprocessed image)
            dino_score = compute_dino_score(dino_model, current_dino_image_tensor, same_dino_image_tensor)
            
            # Compute harmonic mean of CLIP image-text and image-image scores
            harmonic_mean_clip = compute_harmonic_mean(clip_score, image_clip_score)
            
            # Append result
            results.append({
                'current_image': img_file,
                'current_movie_id': movie_id,
                'current_dialogue_id': dialogue_id,
                'history_image': same_movie_file,
                'history_movie_id': movie_id,
                'relation': 'same_movie',
                'clip_score': clip_score,
                'image_clip_score': image_clip_score,
                'lpips': lpips_score,
                'dis': dis_score,
                'dino_score': dino_score,
                'harmonic_mean_clip': harmonic_mean_clip
            })
    
    # Compute FID
    if len(all_features) > 1:
        all_features = np.vstack(all_features)
        half = len(all_features) // 2
        fid_score = calculate_fid(all_features[:half], all_features[half:])
        print(f"Overall FID score: {fid_score}")
    else:
        print("Warning: Cannot compute FID score, insufficient images")
        fid_score = None
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(results_file, index=False)
    print(f"Results saved to {results_file}")
    
    # Summary statistics
    history_metrics = results_df[results_df['relation'] == 'history'].describe()
    same_movie_metrics = results_df[results_df['relation'] == 'same_movie'].describe()
    
    print("\nHistory image similarity metrics:")
    print(history_metrics)
    
    print("\nSame movie image similarity metrics:")
    print(same_movie_metrics)
    
    if fid_score is not None:
        with open('./data/eredial/fid_score.txt', 'w') as f:
            f.write(f"FID Score: {fid_score}\n")

if __name__ == "__main__":
    main()