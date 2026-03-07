import json
import re
import random
import argparse
from collections import defaultdict

def extract_movies_and_conversations(file_path):
    """
    Extract all movie names and conversations from eredial.json (JSON array, each element is a dialogue)
    """
    all_movies = set()
    conversations = {}

    with open(file_path, 'r', encoding='utf-8') as f:
        data_list = json.load(f)  # Read as list directly
        for data in data_list:
            # Skip data without conversationId
            if 'conversationId' not in data:
                continue
            conversation_id = data['conversationId']
            conversations[conversation_id] = data
            # Extract movies from messages
            if 'messages' in data:
                for message in data['messages']:
                    # Extract from movies field
                    if 'movies' in message and message['movies']:
                        for movie in message['movies']:
                            movie_name = movie.replace('[', '').replace(']', '')
                            if movie_name:
                                all_movies.add(movie_name)
                    # Extract movie names from text (format [movie name])
                    if 'text' in message:
                        text = message['text']
                        movie_matches = re.findall(r'\[(.*?)\]', text)
                        for movie_name in movie_matches:
                            if movie_name:
                                all_movies.add(movie_name)
    print(f"Extracted {len(conversations)} conversations")
    print(f"Extracted {len(all_movies)} movies")
    return all_movies, conversations

def split_dataset(conversations, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    Randomly split dialogue data into train, val, and test sets by ratio
    
    Args:
        conversations: Dialogue data dict
        train_ratio: Train set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        
    Returns:
        dict: Dict containing train, val, and test sets
    """
    # Ensure ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-10
    
    # Get all dialogue IDs and shuffle
    conversation_ids = list(conversations.keys())
    random.shuffle(conversation_ids)
    
    # Compute set sizes
    total_size = len(conversation_ids)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    
    # Split dataset
    train_ids = conversation_ids[:train_size]
    val_ids = conversation_ids[train_size:train_size + val_size]
    test_ids = conversation_ids[train_size + val_size:]
    
    # Create sets
    train_set = {id: conversations[id] for id in train_ids}
    val_set = {id: conversations[id] for id in val_ids}
    test_set = {id: conversations[id] for id in test_ids}
    
    print(f"Train set: {len(train_set)} conversations")
    print(f"Val set: {len(val_set)} conversations")
    print(f"Test set: {len(test_set)} conversations")
    
    return {
        'train': train_set,
        'val': val_set,
        'test': test_set
    }

def extract_movies_from_split(split_data):
    """
    Extract movies from each split of the dataset
    
    Args:
        split_data: Split dataset
        
    Returns:
        dict: Movie sets for each split
    """
    movies = {
        'train': set(),
        'val': set(),
        'test': set()
    }
    
    # Extract movies from each split
    for split_name, split_convs in split_data.items():
        for conv_id, conv_data in split_convs.items():
            if 'messages' in conv_data:
                for message in conv_data['messages']:
                    # Extract from movies field
                    if 'movies' in message and message['movies']:
                        for movie in message['movies']:
                            # Clean movie name
                            movie_name = movie.replace('[', '').replace(']', '')
                            if movie_name:
                                movies[split_name].add(movie_name)
                    
                    # Extract from text
                    if 'text' in message:
                        text = message['text']
                        movie_matches = re.findall(r'\[(.*?)\]', text)
                        for movie_name in movie_matches:
                            if movie_name:
                                movies[split_name].add(movie_name)
    
    # Compute union of all movies
    all_movies = movies['train'] | movies['val'] | movies['test']
    
    print(f"Train movies: {len(movies['train'])}")
    print(f"Val movies: {len(movies['val'])}")
    print(f"Test movies: {len(movies['test'])}")
    print(f"All movies: {len(all_movies)}")
    
    return {
        'train': list(movies['train']),
        'val': list(movies['val']),
        'test': list(movies['test']),
        'all': list(all_movies)
    }

def save_results(split_data, movies_data, output_file):
    """
    Save processing results to file
    
    Args:
        split_data: Split dataset
        movies_data: Extracted movie data
        output_file: Output file path
    """
    # Save dialogue IDs as list
    output_data = {
        'train': {
            'ids': list(split_data['train'].keys()),
            'count': len(split_data['train'])
        },
        'val': {
            'ids': list(split_data['val'].keys()),
            'count': len(split_data['val'])
        },
        'test': {
            'ids': list(split_data['test'].keys()),
            'count': len(split_data['test'])
        },
        'movies': movies_data
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"Results saved to: {output_file}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Process eredial.json, extract movies and split dataset')
    parser.add_argument('--input', type=str, required=True, help='Input file path')
    parser.add_argument('--output', type=str, required=True, help='Output file path')
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Train set ratio')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation set ratio')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='Test set ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    
    # Extract movies and conversations
    all_movies, conversations = extract_movies_and_conversations(args.input)
    
    # Split dataset
    split_data = split_dataset(
        conversations, 
        train_ratio=args.train_ratio, 
        val_ratio=args.val_ratio, 
        test_ratio=args.test_ratio
    )
    
    # Extract movies from split dataset
    movies_data = extract_movies_from_split(split_data)
    
    # Save results
    save_results(split_data, movies_data, args.output)

if __name__ == "__main__":
    main()