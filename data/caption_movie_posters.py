#!/usr/bin/env python3
"""
Movie Poster Analysis with LLaVA

This script processes a folder of movie poster images and uses LLaVA model
to analyze and describe each poster.

Usage:
    python analyze_movie_posters.py --input_dir /path/to/posters --output results.csv
"""

import os
import argparse
import csv
import glob
from pathlib import Path
from typing import List, Dict, Any

import config
from transformers import pipeline
from tqdm import tqdm

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Analyze movie posters using LLaVA")
    parser.add_argument(
        "--input_dir", 
        type=str, 
        default=config.DEFAULT_IMAGES_DIR,
        help="Directory containing movie poster images"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default=config.LLAVA_MODEL_PATH,
        help="LLaVA model path or identifier"
    )
    parser.add_argument(
        "--question", 
        type=str, 
        default=config.DEFAULT_QUESTION,
        help="Question to ask about each poster"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="poster_analysis_results.csv",
        help="Output CSV filename"
    )
    parser.add_argument(
        "--gpu", 
        type=int, 
        default=0,
        help="GPU device ID to use (default: 0)"
    )
    return parser.parse_args()

def get_image_files(directory: str) -> List[str]:
    """Get all image files from the specified directory.
    
    Args:
        directory: Path to directory containing images
        
    Returns:
        List of image file paths
    """
    # Common image file extensions
    extensions = ["jpg", "jpeg", "png", "webp"]
    
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(directory, f"*.{ext}")))
        image_files.extend(glob.glob(os.path.join(directory, f"*.{ext.upper()}")))

    # only keep MOV000555
    image_files = [file for file in image_files if "MOV000555" in file]
    
    return image_files

def analyze_image(pipe, image_path: str, question: str) -> str:
    """Analyze a single image using LLaVA model.
    
    Args:
        pipe: LLaVA pipeline
        image_path: Path to the image file
        question: Question to ask about the image
        
    Returns:
        Generated text response
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": image_path},
                {"type": "text", "text": question},
            ],
        },
    ]
    
    result = pipe(text=messages, max_new_tokens=200)
    # Strip leading/trailing whitespace and newlines from generated text
    generated_text = result[0]["generated_text"][1]['content'].strip().replace('\n', ' ')
    return generated_text

def get_movie_id_from_filename(filename: str) -> str:
    """Extract movie ID from filename without extension.
    
    Args:
        filename: The filename with extension
        
    Returns:
        Movie ID without extension
    """
    # Remove file extension
    return os.path.splitext(filename)[0]

def main():
    """Main function to process all images in a directory."""
    args = parse_args()
    
    # Set CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = f"cuda:0"
    
    # Check if input directory exists
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist.")
        return
    
    # Load LLaVA model
    print(f"Loading LLaVA model: {args.model} on device: {device}")
    try:
        pipe = pipeline("image-text-to-text", model=args.model, device=device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Get all image files
    image_files = get_image_files(args.input_dir)
    if not image_files:
        print(f"No image files found in '{args.input_dir}'")
        return
    
    print(f"Found {len(image_files)} image files to process")
    
    # Create CSV file and write header
    fieldnames = ["movie_id", "response"]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    
    # Check if file exists and if we need to append
    file_exists = os.path.isfile(args.output)
    
    with open(args.output, 'a' if file_exists else 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        # Write header only if creating a new file
        if not file_exists:
            writer.writeheader()
    
    # Process each image and save results immediately
    processed_count = 0
    error_count = 0
    
    for image_path in tqdm(image_files, desc="Analyzing posters"):
        try:
            response = analyze_image(pipe, image_path, args.question)
            movie_id = get_movie_id_from_filename(os.path.basename(image_path))
            
            # Write result immediately to CSV
            with open(args.output, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writerow({
                    "movie_id": movie_id,
                    "response": response
                })
            
            processed_count += 1
            # Print progress every 10 images
            if processed_count % 10 == 0:
                print(f"Progress: {processed_count}/{len(image_files)} images processed")
                
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            error_count += 1
    
    print(f"Analysis complete. Processed {processed_count} images with {error_count} errors.")
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main() 