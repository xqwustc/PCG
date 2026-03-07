import json
from typing import Dict, List, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from config import qwen_path
import argparse
import os
import torch.nn.functional as F
import random
import numpy as np
import xgrammar as xgr
from ask_gpt import ask_gpt  # Import ask_gpt module
import time

# Predefined candidate word sets
CANDIDATE_WORDS = {
    "styles": [
        "casual", "formal", "vintage", "modern", "classic", "elegant", 
        "sporty", "romantic", "minimalist", "bohemian", "punk", "gothic"
    ],
    "colors": [
        "red", "blue", "green", "yellow", "black", "white", "purple",
        "pink", "brown", "gray", "orange", "silver", "gold"
    ],
    "types": [
        "action", "comedy", "drama", "horror", "romance", "thriller",
        "sci-fi", "fantasy", "documentary", "animation", "adventure"
    ]
}

def set_seed(seed: int = 2025):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args():
    parser = argparse.ArgumentParser(description='Dialogue Analyzer')
    parser.add_argument('--gpu', type=str, default='0', help='Specify GPU IDs to use, e.g., "0" or "0,1"')
    parser.add_argument('--input', type=str, default='data/inspired/all_dialogs.json', help='Path to the dialogue data file')
    parser.add_argument('--seed', type=int, default=2025, help='Random seed for reproducibility')
    parser.add_argument('--types', type=str, default='likes', help='Type of analysis to perform: "likes" (movie features user likes), "dislikes" (movie features user dislikes), "sum" (movies mentioned in dialogue) or "ideal" (movie types and styles user might like)')
    return parser.parse_args()

class QwenDialogueAnalyzer:
    def __init__(self, model_name=None):
        model_name = model_name or qwen_path
        print(f"Model name: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        
        # Get candidate token ids
        self.candidate_token_ids = self.get_candidate_token_ids()
        print(f"Loaded {len(self.candidate_token_ids)} candidate tokens")
        
    def get_candidate_token_ids(self) -> List[List[int]]:
        """Get token ids for all candidate words"""
        all_words = []
        for category in CANDIDATE_WORDS.values():
            all_words.extend(category)
            
        # Get token ids for each word
        token_ids = []
        for word in all_words:
            ids = self.tokenizer.encode(word, add_special_tokens=False)
            token_ids.extend(ids)
            
        # Wrap each token in a list
        return [[tid] for tid in set(token_ids)]
    
    def get_top_tokens(self, logits, top_k=10):
        """Get top-k tokens and their probabilities"""
        # Only keep logits for candidate tokens
        mask = torch.zeros_like(logits)
        mask[0, self.candidate_token_ids] = 1
        logits = logits * mask - 1e9 * (1 - mask)
        
        probs = F.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, min(top_k, len(self.candidate_token_ids)))
        
        tokens = []
        for idx, prob in zip(top_indices[0], top_probs[0]):
            token = self.tokenizer.decode([idx])
            tokens.append((token, prob.item()))
        
        return tokens
        
    def analyze_preferences(self, dialogue_text: str, task_type: str, use_ebnf = False) -> list:
        """Use xgrammar to control output format, return [adjective, probability] pairs"""
        # dialogue_text is already built, add header
        dialogue_text = "Here is a dialogue between a user and an assistant:\n\n" + dialogue_text

        # movie_adjs = [
        #     "action", "entertaining", "engaging", "compelling", "thought-provoking", "suspenseful",
        #     "emotional", "funny", "intense", "creative", "original", "excellent", "good",
        #     "average", "poor", "outstanding", "impressive", "disappointing", "mediocre"
        # ]

        if use_ebnf:
        # Build EBNF grammar
            ebnf_grammar_str = r'''
            root ::= "[" (pair ("," pair)*)? "]"
            pair ::= "[" adj "," prob "]"
            adj ::= string
            prob ::= float
            string ::= "\"" char* "\""
            char ::= [^"\\\n] | "\\\""  # Use raw string for escape simplification
            float ::= digit+ ("." digit+)?
            digit ::= [0-9]
            '''

            tokenizer_info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=self.model.config.vocab_size)
            compiler = xgr.GrammarCompiler(tokenizer_info)
            compiled_grammar = compiler.compile_grammar(ebnf_grammar_str)

            # Build prompt
            prompt = (
            "You are an expert. Please extract the user's movie-related common styles, colors, types words and their probabilities from the following dialogue. "
            "Output format: a list, each element is [descriptive word, probability], probability is a float between 0 and 1. "
            "Note that the descriptive word should be the movie names. "
            "For example, if a user liked the movie Forrest Gump, the output should be like this: [['encourage', 0.8], ['comedy', 0.3]].\n"
            f"\nDialogue content:\n{dialogue_text}\n"
            )

            text = self.tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False  # Setting enable_thinking=False disables thinking mode
            )

            inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
            xgr_logits_processor = xgr.contrib.hf.LogitsProcessor(compiled_grammar)
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                logits_processor=[xgr_logits_processor],
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                min_p=0.0,
            )
            output_ids = generated_ids[0][inputs.input_ids.shape[1]:]
            output_text = self.tokenizer.decode(output_ids, skip_special_tokens=True)

            import ast
            try:
                pairs = ast.literal_eval(output_text)
                pairs = [pair for pair in pairs if pair[1] > 0]
            except Exception:
                pairs = []
            return pairs
    
        else:
            # Use plain prompt-based generation to get user preferences
            if task_type == "likes":
                messages = [
                    {
                        "role": "user",
                        "content": (
                            "You are an expert. Please extract the user's movie-related common styles, colors, types words and their probabilities from the following dialogue. "
                            "Output format: a list, each element is [descriptive word, probability], probability is a float between 0 and 1. Note that the descriptive word should NOT be the movie names. "
                            "For example, a user liked movie Forrest Gump, the output should be like this: [['encourage', 0.8], ['comedy', 0.3]]\n"
                            f"\nDialogue content:\n{dialogue_text}"
                        )
                    }
                ]
            elif task_type == "dislikes":
                messages = [
                    {
                        "role": "user",
                        "content": (
                            "You are an expert. Please extract the user's disliked movie-related common styles, colors, types words and their probabilities from the following dialogue. "
                            "Output format: Some words that the user dislikes, each word is a string. If the user doesn't dislike any movie, please return an empty list."
                            "For example, a user disliked movie Saving Private Ryan, the output should be like this: war, horror.\n"
                            f"\nDialogue content:\n{dialogue_text}"
                        )
                    }
                ]
            elif task_type == "sum":
                # summarize the dialogue with likes movies and target movie
                messages = [
                    {
                        "role": "user",
                        "content": (
                            "You are an expert in extracting movie preferences from dialogue. "
                            "Please identify the user liked movies and the final target movie from the following dialogue. "
                            "Output format should be a JSON object as follows:\n"
                            "    {\n"
                            "        \"user_liked\": [\"Inception\", \"The Matrix\"],\n"
                            "        \"target\": \"Tenet\"\n"
                            "    }\n"
                        )
                    }
                ]

            else:
                raise ValueError(f"Invalid preference type: {task_type}")

            
            time_now = time.time()
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False  # Setting enable_thinking=False disables thinking mode
            )
            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                min_p=0.0
            )
            text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            print(f"Time taken: {time.time() - time_now} seconds")
            # Return a list of lines or the raw string
            return [line.strip() for line in text.split('\n') if line.strip()]

    def analyze_dialogue(self, dialogue_text: str, types: str = "likes") -> Tuple[List[str], List[str]]:
        """Analyze user preferences in a dialogue using Qwen model
        
        Args:
            dialogue_text: Dialogue text string
            
        Returns:
            Tuple[List[str], List[str]]: (list of likes, list of dislikes)
        """
        if types == "likes":
            print("\nAnalyzing likes...")
            likes = self.analyze_preferences(dialogue_text, "likes")
            # Extract the complete list from the last string
            if likes and isinstance(likes, list) and len(likes) > 0:
                try:
                    import re
                    import ast
                    last_str = likes[-1]
                except Exception as e:
                    print(f"Error extracting complete list: {e}")
            return last_str
        elif types == "dislikes":
            print("\nAnalyzing dislikes...")
            dislikes = self.analyze_preferences(dialogue_text, "dislikes")
            # For dislikes, we don't need to parse complex list structures
            if dislikes and isinstance(dislikes, list) and len(dislikes) > 0:
                try:
                    # Get the last item, which is a string rather than a complex list
                    last_str = dislikes[-1]
                    # Clean the string, removing potential leading/trailing whitespace
                    cleaned_str = last_str.strip()
                    
                    # If the string contains comma-separated items (e.g. "war, horror, violence"), split into a list
                    if ',' in cleaned_str:
                        items = [item.strip() for item in cleaned_str.split(',')]
                        dislikes = items
                    else:
                        # If there's only one item, create a single-element list
                        dislikes = [cleaned_str] if cleaned_str else []
                except Exception as e:
                    print(f"Error processing dislikes: {e}")
            return dislikes
        else:
            raise ValueError(f"Invalid types: {types}")

def convert_speaker(speaker):
    """
    Convert speaker name: RECOMMENDER -> Assistant, SEEKER -> User
    
    Parameters:
        speaker: Original speaker name
        
    Returns:
        Converted speaker name
    """
    if speaker == 'RECOMMENDER':
        return 'Assistant'
    elif speaker == 'SEEKER':
        return 'User'
    else:
        return speaker


def build_dialogue_text(dialog):
    """
    Build dialogue text following iterate_dialogs.py style
    
    Parameters:
        dialog: INSPIRED format dialogue with utterances and dicts
        
    Returns:
        Built dialogue text string
    """
    dialogue_text = ""
    movie_dict = dialog.get('movie_dict', {})
    genre_dict = dialog.get('genre_dict', {})

    movie_traverse_dict = {}
    genre_traverse_dict = {}
    for movie_name, movie_index in movie_dict.items():
        movie_traverse_dict[f"MOVIE_TITLE_{movie_index}"] = movie_name
    for genre_name, genre_index in genre_dict.items():
        genre_traverse_dict[f"[MOVIE_GENRE_{genre_index}]"] = genre_name

    # Sort movie list by index order
    candidate_movies = [movie for movie, idx in sorted(movie_dict.items(), key=lambda x: x[1])]

    for utt in dialog.get('utterances', []):
        speaker = convert_speaker(utt.get('speaker', 'unknown'))
        text = utt.get('text', '')
        # text_with_placeholder = utt.get('text_with_placeholder', '')

        # # replace the placeholder with the movie name or genre name with the dict
        # for movie_name, movie_index in movie_traverse_dict.items():
        #     text_with_placeholder = text_with_placeholder.replace(movie_name, movie_index)
        # for genre_name, genre_index in genre_traverse_dict.items():
        #     text_with_placeholder = text_with_placeholder.replace(genre_name, genre_index)

        dialogue_text += f"{speaker}: {text}\n"
    
    return dialogue_text, candidate_movies


def analyze_dialogue_file(file_path: str, types: str = "likes"):
    """Analyze dialogue file and print results"""
    import json  # Import json inside function for availability
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Extract dialogue list from INSPIRED format
    dialogues = data.get('dialogs', [])
    
    # Get input file directory
    import os
    input_dir = os.path.dirname(file_path)
    
    if types in ["likes", "dislikes"]:
        analyzer = QwenDialogueAnalyzer()
    
    # Prepare CSV file
    import csv
    output_file = os.path.join(input_dir, f"dialogue_{types}_results.csv")
    
    # Set CSV header
    if types == "sum":
        csv_header = ["dialogue_id", "user_liked_movies"]
    elif types == "ideal":
        csv_header = ["dialogue_id", "ideal_movie_preferences"]
    else:
        csv_header = ["dialogue_id", types]
    
    # Create CSV file and write header
    try:
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(csv_header)
        print(f"Created CSV file: {output_file}")
    except Exception as e:
        print(f"Error creating CSV file: {e}")
        return
    
    # Process each dialogue
    error_dialogues = []
    for i, dialogue in enumerate(dialogues):
        print(f"\nAnalyzing dialogue {i+1}...")
        try:
            # Build dialogue text following iterate_dialogs.py style
            dialogue_text, candidate_movies = build_dialogue_text(dialogue)
            
            if types == "likes":
                likes = analyzer.analyze_dialogue(dialogue_text)
                print("\nResults:")
                print(f"Likes: {likes}")
                # Write to CSV in real-time
                with open(output_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([i+1, str(likes)])
            elif types == "dislikes":
                dislikes = analyzer.analyze_dialogue(dialogue_text, types)
                print("\nResults:")
                print(f"Dislikes: {dislikes}")
                # Write to CSV in real-time
                with open(output_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([i+1, str(dislikes)])
            elif types == "ideal":
                print("\nAnalyzing ideal movie types and styles...")
                
                # Build prompt (dialogue_text already contains the formatted dialogue)
                prompt = (
                    "You are a movie recommendation expert. Based on the following dialogue, analyze what movie types and styles the user might like."
                    "You should provide the following in a single list:\n"
                    "1. Movie types the user might like (e.g., action, comedy, sci-fi, horror, romance, etc.)\n"
                    "2. Movie styles the user might prefer (e.g., visually stunning, emotional, light-hearted, thought-provoking, etc.)\n\n"
                    "Please output in the following JSON format:\n"
                    "{\n"
                    "  \"ideal\": [\"action\", \"sci-fi\", \"visually stunning\", \"emotional\", \"fast-paced\"]\n"
                    "}\n\n"
                    f"Dialogue content:\n{dialogue_text}"
                )

                
                print(prompt)
                
                # Call GPT for analysis
                result = ask_gpt(prompt)
                print("\nGPT Analysis Result:")
                print(result)
                
                # Parse JSON result
                try:
                    import json
                    result_json = json.loads(result)
                    movie_types = result_json.get("ideal", [])
                    
                    # Convert to string for CSV storage
                    ideal_str = "|".join(movie_types) if isinstance(movie_types, list) else str(movie_types)
                    
                    # Write to CSV in real-time
                    with open(output_file, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([i+1, ideal_str])
                    
                except Exception as e:
                    print(f"Error parsing GPT result: {e}")
                    # Write error to CSV when parsing fails
                    with open(output_file, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([i+1, f"ERROR_PARSING: {result}"])
            elif types == "sum":
                print("\nAnalyzing dialogue with GPT...")
                
                # dialogue_text already built by build_dialogue_text()
                # Build prompt
                prompt = (
                    "You are an expert in extracting movie preferences from dialogue. "
                    "Please identify the movies that the user has shown a liking for in the following dialogue. "
                    "The movies should be listed in the order in which they appear in the conversation. "
                    "Please ensure that only the movies the user explicitly liked are included, and ignore any other movies mentioned in the conversation. "
                    "The movie year should also be included for each movie. "
                    "Output format should be a list as follows:\n"
                    "[\"Inception (1982)\", \"The Matrix (1999)\"]\n\n"
                    f"Dialogue content:\n{dialogue_text}"
                )

                prompt = ( # eredial
                    "You are an expert in extracting movie preferences from dialogue. "
                    "Please identify two categories of movies from the following dialogue:\n"
                    "One is that movies explicitly liked by the user (e.g., 'I like...', 'My favorite is...').\n"
                    "And movies recommended by the assistant that the user responded positively to, such as saying 'good to hear', 'good suggestion', or expressing similar interest.\n"
                    "Please list the movies in the order in the conversation, including the movie year if mentioned. "
                    "Output format should be strictly a single list like follows:\n"
                    "[\"Inception (1982)\", \"The Matrix (1999)\"]\n\n"
                    f"Dialogue content:\n{dialogue_text}"
                )

                include_hint = " The output movie length is ideally greater than 2" if len(candidate_movies) > 2 else ""

                prompt = (
                    "You are an expert in extracting movie preferences from dialogue. "
                    "Please identify two categories of movies from the following dialogue:\n"
                    "One is that movies explicitly liked by the user (e.g., 'I like...', 'My favorite is...').\n"
                    "And movies recommended by the assistant that the user may potentially like and at least not dislike.\n"
                    f"Please list the movies in the conversation, including the movie year if mentioned.{include_hint}"
                    f"Output format should be strictly a single list like follows:[\"Inception (1982)\", \"The Matrix (1999)\"]\n\n"
                    f"Dialogue content:\n{dialogue_text}\n"
                    "And the list should be only from these candidate movies character-by-character, "
                    "and with the same order as them: "
                    f"{candidate_movies}"
                )

                if len(candidate_movies) <= 2:
                    print(prompt)
                
                # Call GPT for analysis
                result = ask_gpt(prompt)
                print("\nGPT Analysis Result:")
                print(result)
                
                # Parse JSON result
                try:
                    import json
                    import ast
                    # Try direct list parsing
                    try:
                        # First try json.loads
                        user_liked = json.loads(result)
                    except json.JSONDecodeError:
                        # If failed, try ast.literal_eval
                        user_liked = ast.literal_eval(result)
                    
                    # Ensure result is a list
                    if not isinstance(user_liked, list):
                        user_liked = [str(user_liked)]
                    
                    # Convert movie list to string for CSV storage
                    user_liked_str = "|".join(user_liked) if user_liked else ""
                    
                    # Write to CSV with user liked movies column
                    with open(output_file, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([i+1, user_liked_str])
                    
                except Exception as e:
                    print(f"Error parsing GPT result: {e}")
                    # On parse failure, write raw result to CSV
                    with open(output_file, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([i+1, f"ERROR_PARSING: {result}"])
        except Exception as e:
            error_msg = f"Error processing dialogue {i+1}: {str(e)}"
            print(error_msg)
            error_dialogues.append(i+1)
            # On error, still write to CSV with error message
            try:
                with open(output_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    if types == "sum" or types == "ideal":
                        writer.writerow([i+1, f"ERROR: {str(e)}"])
                    else:
                        writer.writerow([i+1, f"ERROR: {str(e)}"])
            except Exception as write_err:
                print(f"Error writing to CSV: {write_err}")
    
    # Print all error dialogue IDs
    if error_dialogues:
        print("\n========== Error Dialogue IDs ==========")
        print(f"Total {len(error_dialogues)} dialogues with errors:")
        print(f"Error dialogue IDs: {error_dialogues}")
        # Write error information to log file
        error_log_file = os.path.join(input_dir, "error_dialogues.log")
        with open(error_log_file, "w", encoding="utf-8") as f:
            f.write(f"Total dialogues: {len(dialogues)}\n")
            f.write(f"Dialogues with errors: {len(error_dialogues)}\n")
            f.write(f"Error dialogue IDs: {error_dialogues}\n")
    
    print(f"\nAnalysis complete, results saved to: {output_file}")

if __name__ == "__main__":
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    print(f"Set random seed to: {args.seed}")
    
    # Set visible GPUs
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"Using GPU: {args.gpu}")
    
    # Analyze dialogues
    analyze_dialogue_file(args.input, args.types) 