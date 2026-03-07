#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Description: Download images using movie ID mapping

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

def load_movie_mapping(mapping_file):
    """Load movie ID mapping from mapping file"""
    try:
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)
        
        return mapping_data
    except Exception as e:
        logger.error(f"Error loading movie mapping file: {str(e)}")
        return None

def get_downloaded_movie_ids(download_dir):
    """Get list of downloaded movie IDs"""
    if not os.path.exists(download_dir):
        return []
    
    files = os.listdir(download_dir)
    # Extract filenames without extension (these should be movie IDs)
    downloaded = [os.path.splitext(f)[0] for f in files if f.endswith('.jpg')]
    return downloaded

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Download IMDB movie posters using movie ID mapping')
    parser.add_argument('--mapping', default="movie_mapping.json", 
                        help='Movie ID mapping file path')
    parser.add_argument('--output', default="movie_posters_with_id", 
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
    
    # Ensure mapping file exists
    mapping_file = args.mapping
    if not os.path.exists(mapping_file):
        # Try relative path
        base_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(base_dir, mapping_file)
        if os.path.exists(alt_path):
            mapping_file = alt_path
        else:
            logger.error(f"Movie mapping file not found: {mapping_file}")
            return
    
    # Create download directory
    download_dir = args.output
    os.makedirs(download_dir, exist_ok=True)
    
    # Load movie ID mapping
    mapping_data = load_movie_mapping(mapping_file)
    if not mapping_data:
        logger.error("No valid movie mapping data found")
        return
    
    movie_mapping = mapping_data.get("id_to_movie", {})
    logger.info(f"Loaded ID mapping for {len(movie_mapping)} movies")
    
    # Get downloaded movie IDs
    downloaded_ids = []
    if args.resume:
        downloaded_ids = get_downloaded_movie_ids(download_dir)
        logger.info(f"Already downloaded {len(downloaded_ids)} movies, resuming from checkpoint")
    
    # Configure downloader
    imdb = Imdb()
    imdb.downpath = os.path.join(download_dir, "")  # Ensure directory ends with /
    spider = Spider(baseurl=imdb.baseurl)
    
    # Compute movies to download
    to_download = []
    for movie_id, movie_info in movie_mapping.items():
        if not args.resume or movie_id not in downloaded_ids:
            movie_title = movie_info["title"]
            to_download.append((movie_id, movie_title, movie_info))
    
    # Limit download count
    if args.limit > 0 and args.limit < len(to_download):
        to_download = to_download[:args.limit]
    
    # Download image for each movie
    success_count = 0
    for i, (movie_id, movie_title, movie_info) in enumerate(to_download):
        retry_count = 0
        while retry_count <= args.retry:
            try:
                logger.info(f"Processing [{i+1}/{len(to_download)}]: {movie_id} - {movie_title}")
                
                # Build search URL
                search_url = "https://www.imdb.com/find/?q={search_key}&s=tt"
                imdb.search_url = search_url.replace("{search_key}", movie_title)
                
                # Use movie ID as filename
                # Download image
                spider.download_with_config(imdb, uuid=movie_id)
                
                # Create info file with movie details
                info_file = os.path.join(download_dir, f"{movie_id}.json")
                with open(info_file, 'w', encoding='utf-8') as f:
                    json.dump(movie_info, f, indent=2, ensure_ascii=False)
                
                # Download success
                success_count += 1
                break
                
            except Exception as e:
                retry_count += 1
                if retry_count <= args.retry:
                    logger.warning(f"Failed to process movie {movie_id} (attempt {retry_count}/{args.retry}): {str(e)}")
                    time.sleep(args.sleep)  # Wait after failure
                else:
                    logger.error(f"Failed to process movie {movie_id}, max retries reached: {str(e)}")
        
        # Request interval
        time.sleep(args.sleep)
    
    logger.info(f"Completed all movie image downloads: {len(to_download)} total, {success_count} successful")
    
    # Create index file
    index_file = os.path.join(download_dir, "index.json")
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump({
            "downloaded_movies": success_count,
            "total_movies": len(movie_mapping),
            "movie_mapping": mapping_data
        }, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Created index file: {index_file}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("User interrupted, exiting")
    except Exception as e:
        logger.exception(f"Program error: {str(e)}")
        sys.exit(1) 