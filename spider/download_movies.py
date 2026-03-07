#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Description: Read movie list from all_movies.json and download images

import json
import time
import os
import sys
import argparse
import logging
from pathlib import Path
from Spider import Spider
from setting import Imdb

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("movie_download.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_movies(json_file):
    """Load movie list from JSON file"""
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Get all movie names from movie_collection
        movies = list(data.get('movie_collection', {}).keys())
        # Filter out empty movie names
        movies = [movie for movie in movies if movie and movie.strip()]
        return movies
    except Exception as e:
        logger.error(f"Error loading movie list file: {str(e)}")
        return []

def get_downloaded_movies(download_dir):
    """Get list of downloaded movies"""
    if not os.path.exists(download_dir):
        return []
    
    files = os.listdir(download_dir)
    # Extract filenames without extension
    downloaded = [os.path.splitext(f)[0] for f in files if f.endswith('.jpg')]
    return downloaded

def normalize_filename(movie_name):
    """Convert movie name to valid filename"""
    # Extract movie name (remove year)
    if '(' in movie_name:
        name = movie_name.split('(')[0].strip()
    else:
        name = movie_name.strip()
    
    # Replace special characters
    name = ''.join(c if c.isalnum() or c.isspace() else '_' for c in name).strip()
    # Ensure filename is not empty
    if not name:
        name = "unnamed_movie"
    return name

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Download IMDB movie posters')
    parser.add_argument('--json', default="data/inspired/all_movies.json", 
                        help='Movie JSON file path')
    parser.add_argument('--output', default="movie_posters", 
                        help='Poster save directory')
    parser.add_argument('--sleep', type=float, default=2.0, 
                        help='Request interval (seconds)')
    parser.add_argument('--retry', type=int, default=3, 
                        help='Retry count on download failure')
    parser.add_argument('--resume', action='store_true', 
                        help='Resume from checkpoint, skip already downloaded movies')
    parser.add_argument('--limit', type=int, default=0, 
                        help='Limit download count, 0 for all')
    args = parser.parse_args()
    
    # Ensure JSON file exists
    json_file = args.json
    if not os.path.exists(json_file):
        # Try relative path
        base_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(base_dir, "..", json_file)
        if os.path.exists(alt_path):
            json_file = alt_path
        else:
            logger.error(f"Movie list file not found: {json_file}")
            return
    
    # Create download directory
    download_dir = args.output
    os.makedirs(download_dir, exist_ok=True)
    
    # Load movie list
    movies = load_movies(json_file)
    if not movies:
        logger.error("No valid movie data found")
        return
    
    logger.info(f"Loaded {len(movies)} movies")
    
    # Get downloaded movies
    downloaded = []
    if args.resume:
        downloaded = get_downloaded_movies(download_dir)
        logger.info(f"Already downloaded {len(downloaded)} movies, resuming from checkpoint")
    
    # Configure downloader
    imdb = Imdb()
    imdb.downpath = os.path.join(download_dir, "")  # Ensure directory ends with /
    spider = Spider(baseurl=imdb.baseurl)
    
    # Compute movies to download
    to_download = []
    for movie in movies:
        filename = normalize_filename(movie)
        if not args.resume or filename not in downloaded:
            to_download.append((movie, filename))
    
    # Limit download count
    if args.limit > 0 and args.limit < len(to_download):
        to_download = to_download[:args.limit]
    
    # Download image for each movie
    success_count = 0
    for i, (movie, filename) in enumerate(to_download):
        retry_count = 0
        while retry_count <= args.retry:
            try:
                logger.info(f"Processing [{i+1}/{len(to_download)}]: {movie}")
                
                # Build search URL
                search_url = "https://www.imdb.com/find/?q={search_key}&s=tt"
                imdb.search_url = search_url.replace("{search_key}", movie)
                
                # Download image
                spider.download_with_config(imdb, uuid=filename)
                
                # Download success
                success_count += 1
                break
                
            except Exception as e:
                retry_count += 1
                if retry_count <= args.retry:
                    logger.warning(f"Failed to process movie {movie} (attempt {retry_count}/{args.retry}): {str(e)}")
                    time.sleep(args.sleep)  # Wait after failure
                else:
                    logger.error(f"Failed to process movie {movie}, max retries reached: {str(e)}")
        
        # Request interval
        time.sleep(args.sleep)
    
    logger.info(f"Completed all movie image downloads: {len(to_download)} total, {success_count} successful")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("User interrupted, exiting")
    except Exception as e:
        logger.exception(f"Program error: {str(e)}")
        sys.exit(1) 