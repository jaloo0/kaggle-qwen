#!/usr/bin/env python3
"""
Qwen 4 Model Downloader

Downloads Qwen 4 model from Hugging Face.
Tries uncensored version first, falls back to standard model.
"""

import os
import sys
import argparse
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm
import torch


def download_model_with_progress(repo_id, filename, dest_dir):
    """Download a specific file from Hugging Face with progress bar."""
    os.makedirs(dest_dir, exist_ok=True)
    filepath = os.path.join(dest_dir, filename)
    
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=dest_dir,
            revision="main",
        )
        print(f"Downloaded {filename} to {dest_dir}")
        return filepath
    except Exception as e:
        print(f"Failed to download {filename}: {e}")
        return None


def check_model_exists(repo_id):
    """Check if a model exists on Hugging Face."""
    api = HfApi()
    try:
        models = list(api.list_models(repo_id, limit=1))
        return len(list(models)) > 0
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Download Qwen 4 model")
    parser.add_argument(
        "--uncensored", 
        action="store_true", 
        default=False,
        help="Try to download uncensored version first"
    )
    parser.add_argument(
        "--model-dir", 
        default="models/qwen4",
        help="Directory to save the model"
    )
    parser.add_argument(
        "--filename", 
        default="config.json",
        help="Specific file to download (default: config.json)"
    )
    args = parser.parse_args()
    
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)
    
    # Try uncensored model first if requested
    if args.uncensored:
        print("=" * 60)
        print("Attempting to download UNCENSORED Qwen 4 model")
        print("=" * 60)
        uncensored_repo = "Qwen/Qwen-4-Uncensored"
        
        if check_model_exists(uncensored_repo):
            print(f"Uncensored model found: {uncensored_repo}")
            print(f"Downloading {args.filename}...")
            result = download_model_with_progress(uncensored_repo, args.filename, model_dir)
            if result:
                print(f"\n✓ Uncensored model downloaded successfully to {model_dir}")
                return 0
        else:
            print(f"Uncensored model '{uncensored_repo}' not available on Hugging Falling back to standard model...")
    
    # Download standard model
    print("=" * 60)
    print("Downloading STANDARD Qwen 4 model")
    print("=" * 60)
    standard_repo = "Qwen/Qwen-4"
    
    print(f"Model repository: {standard_repo}")
    print(f"Save directory: {model_dir}")
    
    result = download_model_with_progress(standard_repo, args.filename, model_dir)
    
    if result:
        print(f"\n✓ Standard model downloaded successfully to {model_dir}")
        print("\nYou can now use the model with:")
        print(f"  from transformers import AutoModelForCausalLM, AutoTokenizer")
        print(f"  tokenizer = AutoTokenizer.from_pretrained('{model_dir}')")
        print(f"  model = AutoModelForCausalLM.from_pretrained('{model_dir}', device_map='auto')")
        return 0
    else:
        print("\n✗ Failed to download model")
        return 1


if __name__ == "__main__":
    sys.exit(main())