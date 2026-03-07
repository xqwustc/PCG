import pandas as pd
import json
import argparse
import os

def aggregate_dialogs(input_file, output_file):
    """
    Aggregate dialogs together, grouped by dialog_id
    
    Parameters:
        input_file: Path to the TSV file
        output_file: Path to the output file
        
    Returns:
        dict: Dictionary of movies from this file
    """
    print(f"Reading file: {input_file}")
    # Read TSV file
    df = pd.read_csv(input_file, sep='\t')
    
    # Group by dialog_id
    grouped_df = df.groupby('dialog_id')
    
    # Build result list
    result = []
    
    # Dictionary to store all movie names across all dialogs
    all_movies = {}
    
    for dialog_id, group in grouped_df:
        # Sort by turn_id and utt_id
        group = group.sort_values(['turn_id', 'utt_id'])
        
        # Extract dialog-related information
        dialog_data = {
            'dialog_id': dialog_id,
            'utterances': []
        }
        
        # Get movie_id and case information from the last utterance of this dialog
        last_row = group.iloc[-1]
        dialog_data['movie_id'] = last_row.get('movie_id', '')
        dialog_data['case'] = last_row.get('case', '')
        
        # Merge all dictionary fields into one
        movie_dict = {}
        genre_dict = {}
        actor_dict = {}
        director_dict = {}
        others_dict = {}
        
        # Extract information for each utterance
        for _, row in group.iterrows():
            utterance = {
                'utt_id': row['utt_id'],
                'speaker': row['speaker'],
                'turn_id': row['turn_id'],
                'text': row['text'],
                'text_with_placeholder': row.get('text_with_placeholder', '')
            }
            
            # Add non-empty columns
            for col in ['movies', 'genres', 'people_names', 'expert_label', 'second_label', 'fine_label', 'coarse_label']:
                if col in row and pd.notna(row[col]) and row[col]:
                    utterance[col] = row[col]
            
            # Process dictionary fields
            for field, target_dict in [
                ('movie_dict', movie_dict),
                ('genre_dict', genre_dict),
                ('actor_dict', actor_dict),
                ('director_dict', director_dict),
                ('others_dict', others_dict)
            ]:
                if field in row and pd.notna(row[field]) and row[field]:
                    try:
                        # Try to parse dictionary string
                        if isinstance(row[field], str):
                            if row[field] == "{'Murder Mystery (2019)': 0, 'Office Space (1999): 1}":
                                # A special case for the Office Space (1999) movie
                                row[field] = "{'Murder Mystery (2019)': 0, 'Office Space (1999)': 1}"
                            parsed_dict = eval(row[field])
                            target_dict.update(parsed_dict)
                    except:
                        print(f"Unable to parse dictionary {field} in row {row['utt_id']}")
            
            dialog_data['utterances'].append(utterance)
        
        # Add the merged dictionaries to the dialog data
        dialog_data['movie_dict'] = movie_dict
        dialog_data['genre_dict'] = genre_dict
        dialog_data['actor_dict'] = actor_dict
        dialog_data['director_dict'] = director_dict
        dialog_data['others_dict'] = others_dict
        
        # Collect all movie names from this dialog
        all_movies.update(movie_dict)
        
        result.append(dialog_data)
    
    # Add aggregated movie information to the output
    movie_aggregation = {
        'total_movies': len(all_movies),
        'movie_collection': all_movies
    }
    
    output_data = {
        'dialogs': result,
        'movie_aggregation': movie_aggregation
    }
    
    # Write to output file
    print(f"Writing to file: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"Processing completed, aggregated {len(result)} dialogs with {len(all_movies)} unique movies")
    
    # Return the movie dictionary for merging with other files
    return all_movies

def process_all_files(input_dir, output_file):
    """
    Process train.tsv, valid.tsv, and test.tsv, and merge all dialogs into a single JSON file
    
    Parameters:
        input_dir: Directory containing the TSV files
        output_file: Path for the unified output JSON file containing all dialogs and movies
    """
    # Files to process
    file_paths = [
        {"input": os.path.join(input_dir, "train.tsv"), "split": "train"},
        {"input": os.path.join(input_dir, "valid.tsv"), "split": "valid"},
        {"input": os.path.join(input_dir, "test.tsv"), "split": "test"}
    ]
    
    # Lists and dictionaries to store all data
    all_dialogs = []
    all_movies = {}
    file_stats = []
    
    # Dictionary to store dialog IDs for each split
    split_dialog_ids = {
        'train': [],
        'val': [],
        'test': []
    }
    
    # Process each file and collect all dialogs
    for file_info in file_paths:
        input_file = file_info["input"]
        split_name = file_info["split"]
        
        if os.path.exists(input_file):
            print(f"\nProcessing {split_name} file: {os.path.basename(input_file)}")
            
            # Read TSV file
            df = pd.read_csv(input_file, sep='\t')
            
            # Group by dialog_id
            grouped_df = df.groupby('dialog_id')
            
            dialog_count = 0
            split_movies = {}
            
            for dialog_id, group in grouped_df:
                # Sort by turn_id and utt_id
                group = group.sort_values(['turn_id', 'utt_id'])
                
                # Extract dialog-related information
                dialog_data = {
                    'dialog_id': dialog_id,
                    'split': split_name,  # Add split information
                    'utterances': []
                }
                
                # Get movie_id and case information from the last utterance of this dialog
                last_row = group.iloc[-1]
                dialog_data['movie_id'] = last_row.get('movie_id', '')
                dialog_data['case'] = last_row.get('case', '')
                
                # Merge all dictionary fields into one
                movie_dict = {}
                genre_dict = {}
                actor_dict = {}
                director_dict = {}
                others_dict = {}
                
                # Extract information for each utterance
                for _, row in group.iterrows():
                    utterance = {
                        'utt_id': row['utt_id'],
                        'speaker': row['speaker'],
                        'turn_id': row['turn_id'],
                        'text': row['text'],
                        'text_with_placeholder': row.get('text_with_placeholder', '')
                    }
                    
                    # Add non-empty columns
                    for col in ['movies', 'genres', 'people_names', 'expert_label', 'second_label', 'fine_label', 'coarse_label']:
                        if col in row and pd.notna(row[col]) and row[col]:
                            utterance[col] = row[col]
                    
                    # Process dictionary fields
                    for field, target_dict in [
                        ('movie_dict', movie_dict),
                        ('genre_dict', genre_dict),
                        ('actor_dict', actor_dict),
                        ('director_dict', director_dict),
                        ('others_dict', others_dict)
                    ]:
                        if field in row and pd.notna(row[field]) and row[field]:
                            try:
                                # Try to parse dictionary string
                                if isinstance(row[field], str):
                                    if row[field] == "{'Murder Mystery (2019)': 0, 'Office Space (1999): 1}":
                                        # A special case for the Office Space (1999) movie
                                        row[field] = "{'Murder Mystery (2019)': 0, 'Office Space (1999)': 1}"
                                    parsed_dict = eval(row[field])
                                    target_dict.update(parsed_dict)
                            except:
                                print(f"Unable to parse dictionary {field} in row {row['utt_id']}")
                    
                    dialog_data['utterances'].append(utterance)
                
                # Add the merged dictionaries to the dialog data
                dialog_data['movie_dict'] = movie_dict
                dialog_data['genre_dict'] = genre_dict
                dialog_data['actor_dict'] = actor_dict
                dialog_data['director_dict'] = director_dict
                dialog_data['others_dict'] = others_dict
                
                # Collect all movie names from this dialog
                split_movies.update(movie_dict)
                all_movies.update(movie_dict)
                
                all_dialogs.append(dialog_data)
                dialog_count += 1
            
            print(f"Processed {dialog_count} dialogs with {len(split_movies)} unique movies from {split_name}")
            
            # Store statistics
            file_stats.append({
                "split": split_name,
                "file": os.path.basename(input_file),
                "dialogs": dialog_count,
                "movies": len(split_movies)
            })
        else:
            print(f"Warning: File {input_file} not found, skipping.")
    
    # Create the unified output data
    unified_data = {
        'statistics': {
            'total_dialogs': len(all_dialogs),
            'total_movies': len(all_movies),
            'splits': file_stats
        },
        'dialogs': all_dialogs,
        'movie_collection': all_movies
    }
    
    # Write unified data to output file
    print(f"\nWriting all data to unified file: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(unified_data, f, ensure_ascii=False, indent=2)
    
    # Generate dialog indices for each split based on their position in all_dialogs
    # Index starts from 1 (not 0)
    for idx, dialog in enumerate(all_dialogs):
        split_name = dialog['split']
        split_key = 'val' if split_name == 'valid' else split_name
        split_dialog_ids[split_key].append(idx + 1)
    
    # Generate and write the split information file
    devide_file = os.path.join(input_dir, 'inspired_devide.json')
    devide_data = {
        'split_info': {
            'total_count': len(all_dialogs),
            'train_count': len(split_dialog_ids['train']),
            'val_count': len(split_dialog_ids['val']),
            'test_count': len(split_dialog_ids['test'])
        },
        'train': split_dialog_ids['train'],
        'val': split_dialog_ids['val'],
        'test': split_dialog_ids['test']
    }
    
    print(f"\nWriting split information to: {devide_file}")
    with open(devide_file, 'w', encoding='utf-8') as f:
        json.dump(devide_data, f, ensure_ascii=False, indent=4)
    
    print(f"\nAll processing completed!")
    print(f"Total dialogs: {len(all_dialogs)}")
    print(f"Total unique movies: {len(all_movies)}")
    
    # Print statistics for each split
    print("\nSplit statistics:")
    for stat in file_stats:
        print(f"  {stat['split']}: {stat['dialogs']} dialogs, {stat['movies']} unique movies")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Aggregate dialogs grouped by dialog_id')
    parser.add_argument('--input_dir', type=str, default='./', 
                        help='Directory containing train.tsv, valid.tsv, and test.tsv files')
    parser.add_argument('--output', type=str, default='all_dialogs.json', 
                        help='Path for the unified output JSON file containing all dialogs and movies')
    parser.add_argument('--single_file', type=str, default=None,
                        help='Process a single file (legacy mode)')
    parser.add_argument('--single_output', type=str, default=None,
                        help='Output path for single file processing (legacy mode)')
    
    args = parser.parse_args()
    
    if args.single_file:
        # Process a single file (legacy mode)
        if not args.single_output:
            args.single_output = args.single_file.replace('.tsv', '_aggregated.json')
        aggregate_dialogs(args.single_file, args.single_output)
    else:
        # Process all three files and merge into one unified JSON
        process_all_files(args.input_dir, args.output) 