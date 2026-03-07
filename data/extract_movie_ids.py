#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import os

def extract_movie_ids(input_file, output_file, output_names_file=None):
    """
    Extract all movie IDs from the movieMentions field in a JSONL file.
    
    Args:
        input_file: Path to the input JSONL file.
        output_file: Path to the output file containing extracted movie IDs.
        output_names_file: Optional path to the output file containing
            movie ID to movie name mappings.
    """
    movie_ids = set()  # Use a set to avoid duplicate IDs.
    id_to_name = {}    # Mapping from movie ID to movie name.
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if 'movieMentions' in data and isinstance(data['movieMentions'], dict):
                    # Read all movie IDs and names from movieMentions.
                    for movie_id, movie_name in data['movieMentions'].items():
                        movie_ids.add(movie_id)
                        id_to_name[movie_id] = movie_name
            except json.JSONDecodeError:
                print(f"Failed to parse JSON line: {line[:50]}...")
            except Exception as e:
                print(f"Error while processing line: {str(e)}")
    
    # Write movie IDs to output file.
    with open(output_file, 'w', encoding='utf-8') as f:
        for movie_id in sorted(movie_ids):
            f.write(f"{movie_id}\n")
    
    # If output_names_file is provided, write ID-name mappings.
    if output_names_file:
        with open(output_names_file, 'w', encoding='utf-8') as f:
            for movie_id in sorted(id_to_name.keys()):
                f.write(f"{movie_id}\t{id_to_name[movie_id]}\n")
    
    print(f"Extracted {len(movie_ids)} unique movie IDs and saved to {output_file}")
    
    # Show a few examples.
    print("\nMovie ID and title examples (first 10):")
    for i, movie_id in enumerate(sorted(id_to_name.keys())):
        if i >= 10:
            break
        print(f"{movie_id}: {id_to_name[movie_id]}")
    
    return movie_ids, id_to_name

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract movie IDs from JSONL dialogue data')
    parser.add_argument('--input_file', type=str, required=True,
                        help='Path to input JSONL file')
    parser.add_argument('--output_file', type=str, required=True,
                        help='Path to output file for movie IDs')
    parser.add_argument('--output_names_file', type=str, default=None,
                        help='Path to output file for movie ID to name mapping')
    
    args = parser.parse_args()
    
    # Ensure output directories exist.
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    if args.output_names_file:
        os.makedirs(os.path.dirname(args.output_names_file), exist_ok=True)
    
    # Extract movie IDs and titles.
    movie_ids, id_to_name = extract_movie_ids(args.input_file, args.output_file, args.output_names_file) 