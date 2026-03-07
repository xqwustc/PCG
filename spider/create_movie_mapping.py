#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Description: Create movie name to ID mapping

import json
import os
import argparse
import logging
import re
import pandas as pd
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("movie_mapping.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_movies_from_json(json_file):
    """Load movie list from JSON file"""
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Get all movie names and their values from movie_collection
        movies = data.get('movie_collection', {})
        return movies
    except Exception as e:
        logger.error(f"Error loading movie list file: {str(e)}")
        return {}

def create_movie_mapping(movies):
    """Create mapping between movie names and IDs"""
    movie_mapping = {}
    
    # Use regex to extract year
    year_pattern = re.compile(r'\((\d{4})\)')
    
    for i, (title, value) in enumerate(movies.items()):
        if not title.strip():
            continue
            
        # Extract year
        year_match = year_pattern.search(title)
        year = year_match.group(1) if year_match else "Unknown year"
        
        # Extract pure movie name (without year)
        movie_name = title.split('(')[0].strip() if '(' in title else title.strip()
        
        # Generate unique ID: prefix + 6-digit number
        movie_id = f"MOV{i+1:06d}"
        
        # Add information to mapping
        movie_mapping[movie_id] = {
            "title": title,
            "name": movie_name,
            "year": year,
            "imdb_value": value,
            "original_index": i+1
        }
    
    return movie_mapping

def save_mapping_to_pandas(mapping, output_file):
    """Save mapping to pandas DataFrame and CSV file"""
    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        # Convert mapping to pandas DataFrame
        rows = []
        for movie_id, info in mapping["id_to_movie"].items():
            row = {
                "movie_id": movie_id,
                "title": info["title"],
                "name": info["name"],
                "year": info["year"],
                "imdb_value": info["imdb_value"],
                "original_index": info["original_index"]
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Save as CSV
        csv_file = output_file.replace('.json', '.csv')
        df.to_csv(csv_file, index=False)
        logger.info(f"Movie mapping saved to CSV: {csv_file}")
        
        # Also save as pickle for easy pandas loading
        pickle_file = output_file.replace('.json', '.pkl')
        df.to_pickle(pickle_file)
        logger.info(f"Movie mapping saved to pickle: {pickle_file}")
        
        # Still save JSON for compatibility
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)
        logger.info(f"Movie mapping saved to JSON: {output_file}")
        
        return True
    except Exception as e:
        logger.error(f"Error saving mapping file: {str(e)}")
        return False

def create_inverse_mapping(mapping):
    """Create reverse mapping from movie title to ID"""
    inverse_mapping = {}
    
    for movie_id, info in mapping.items():
        title = info["title"]
        inverse_mapping[title] = movie_id
    
    return inverse_mapping

def main():
    parser = argparse.ArgumentParser(description='Create mapping between movie names and IDs')
    parser.add_argument('--json', default="data/inspired/all_movies.json", 
                        help='Path to movie JSON file')
    parser.add_argument('--output', default="movie_mapping.json", 
                        help='Output mapping file path')
    args = parser.parse_args()
    
    # Ensure JSON file exists
    json_file = args.json
    if not os.path.exists(json_file):
        # Try to find relative path
        base_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(base_dir, "..", json_file)
        if os.path.exists(alt_path):
            json_file = alt_path
        else:
            logger.error(f"Cannot find movie list file: {json_file}")
            return
    
    # Load movie list
    movies = load_movies_from_json(json_file)
    if not movies:
        logger.error("No valid movie data found")
        return
    
    # Create movie mapping
    movie_mapping = create_movie_mapping(movies)
    logger.info(f"Created ID mapping for {len(movie_mapping)} movies")
    
    # Create reverse mapping
    inverse_mapping = create_inverse_mapping(movie_mapping)
    
    # Save mapping to output file
    mapping_data = {
        "id_to_movie": movie_mapping,
        "movie_to_id": inverse_mapping,
        "total_movies": len(movie_mapping)
    }
    
    save_mapping_to_pandas(mapping_data, args.output)
    
    # Output some examples
    sample_size = min(5, len(movie_mapping))
    sample_ids = list(movie_mapping.keys())[:sample_size]
    
    logger.info(f"Mapping examples (first {sample_size}):")
    for movie_id in sample_ids:
        movie_info = movie_mapping[movie_id]
        logger.info(f"  {movie_id}: {movie_info['title']} - {movie_info['year']}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("User interrupted, exiting program")
    except Exception as e:
        logger.exception(f"Program error: {str(e)}") 