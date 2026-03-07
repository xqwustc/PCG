#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import csv
import re
import os

def remove_chars(movie_name):
    """Remove all spaces, punctuation, and URL-encoded characters from movie title
    
    Args:
        movie_name: Movie title
        
    Returns:
        Movie name with all spaces, punctuation, and URL-encoded characters removed
    """
    # First replace URL-encoded characters
    decoded = movie_name.replace('%3F', '').replace('%3f', '')
    # Then remove all spaces and punctuation
    return re.sub(r'[\s\W_]+', '', decoded)

def load_movie_mapping(mapping_file):
    """Load movie mapping from movie_id to title
    
    Args:
        mapping_file: Path to movie mapping CSV file
        
    Returns:
        Dictionary with title as key and movie_id as value
    """
    title_to_id = {}
    with open(mapping_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if len(row) >= 2:
                movie_id = row[0]
                title = remove_chars(row[1])
                title_to_id[title.lower()] = movie_id
    return title_to_id

def extract_movie_ids(dialogue_sum_file, title_to_id):
    """Extract movie IDs for all dialogues
    
    Args:
        dialogue_sum_file: Path to dialogue summary CSV file
        title_to_id: Dictionary mapping from title to movie_id
        
    Returns:
        Dictionary with dialogue_id as key and list of movie_ids as value
    """
    dialogue_movie_ids = {}
    total_dialogues = 0
    matched_dialogues = 0
    
    with open(dialogue_sum_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        
        for row in reader:
            if len(row) >= 2:
                total_dialogues += 1
                dialogue_id = int(row[0])
                movie_titles = row[1].split('|')
                movie_ids = []
                
                for title in movie_titles:
                    clean_title = remove_chars(title).lower()
                    
                    # Try to find exact match
                    if clean_title in title_to_id:
                        movie_ids.append(title_to_id[clean_title])
                    else:
                        # If no exact match, try to find partial match
                        found = False
                        for mapping_title, movie_id in title_to_id.items():
                            if clean_title in mapping_title or mapping_title in clean_title:
                                movie_ids.append(movie_id)
                                found = True
                                break
                        
                        if not found:
                            print(f"Warning: Could not find match for movie: '{title}' (cleaned: '{clean_title}')")
                            # Add placeholder for movies we can't match
                            movie_ids.append("MOV_UNKNOWN")
                
                if movie_ids:
                    matched_dialogues += 1
                    dialogue_movie_ids[dialogue_id] = movie_ids
    
    print(f"Total dialogues processed: {total_dialogues}")
    print(f"Dialogues with matched movies: {matched_dialogues}")
    return dialogue_movie_ids

def save_results(output_file, dialogue_movie_ids):
    """Save results to CSV file
    
    Args:
        output_file: Path to output CSV file
        dialogue_movie_ids: Dictionary with dialogue_id as key and list of movie_ids as value
    """
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dialogue_id', 'movie_ids'])
        
        for dialogue_id in sorted(dialogue_movie_ids.keys()):
            movie_ids = dialogue_movie_ids[dialogue_id]
            writer.writerow([dialogue_id, '|'.join(movie_ids)])

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate dialogue to movie ID mappings for E-REDIAL')
    parser.add_argument('--movie_mapping_file', type=str, 
                        default='data/eredial/eredial_movie_mapping.csv',
                        help='Path to movie mapping CSV file (movie_id <-> movie_name)')
    parser.add_argument('--dialogue_sum_file', type=str,
                        default='data/eredial/dialogue_sum_results.csv',
                        help='Path to dialogue summary CSV file (dialogue_id -> movie_names)')
    parser.add_argument('--output_file', type=str,
                        default='data/eredial/dialogue_id_results.csv',
                        help='Path to output CSV file (dialogue_id -> movie_ids)')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # Load movie mapping
    print("Loading movie mapping...")
    title_to_id = load_movie_mapping(args.movie_mapping_file)
    print(f"Loaded {len(title_to_id)} movie mappings")
    
    # Extract movie IDs for all dialogues
    print("Extracting movie IDs for all dialogues...")
    dialogue_movie_ids = extract_movie_ids(args.dialogue_sum_file, title_to_id)
    
    # Save results
    print("Saving results...")
    save_results(args.output_file, dialogue_movie_ids)
    
    print(f"Done! Results saved to {args.output_file}")
    print(f"Processed {len(dialogue_movie_ids)} dialogues with {sum(len(ids) for ids in dialogue_movie_ids.values())} movies")

if __name__ == "__main__":
    main() 