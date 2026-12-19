#!/usr/bin/env python3
"""
Qwen 4 Model Downloader

Downloads Qwen 4 model from Hugging Face.
Tries uncensored version first, falls back to standard model.
Handles Hugging Face authentication properly.
"""

import os
import sys
import argparse
import json
from huggingface_hub import HfApi, hf_hub_download, login, list_models
from huggingface_hub.utils import HFHubError
from tqdm import tqdm
import torch


def setup_kaggle_credentials(username, api_key):
    """Configure Kaggle API credentials."""
    kaggle_dir = os.path.expanduser("~/.kaggle")
    os.makedirs(kaggle_dir, exist_ok=True)
    kaggle_json = os.path.join(kaggle_dir, "kaggle.json")
    
    config = {"username": username, "key": api_key}
    with open(kaggle_json, "w") as f:
        json.dump(config, f)
    os.chmod(kaggle_json, 0o600)
    print(f"Kaggle credentials saved to {kaggle_json}")


def setup_huggingface_token(token=None):
    """Login to Hugging Face with provided token."""
    if token:
        try:
            login(token=token, add_to_git_credential=False)
            print("✓ Hugging Face authentication successful!")
            return True
        except Exception as e:
            print(f"⚠ Hugging Face login failed: {e}")
            return False
    else:
        # Try to read from environment or default
        env_token = os.environ.get("HF_TOKEN")
        if env_token:
            try:
                login(token=env_token, add_to_git_credential=False)
                print("✓ Hugging Face authentication from environment token!")
                return True
            except Exception:
                pass
        return False


def download_model_with_progress(repo_id, filename, dest_dir, hf_token=None):
    """Download a specific file from Hugging Face with progress bar."""
    os.makedirs(dest_dir, exist_ok=True)
    
    # Setup Hugging Face authentication
    hf_configured = setup_huggingface_token(hf_token)
    
    if not hf_configured:
        print("=" * 60)
        print("Hugging Face Authentication Required")
        print("=" * 60)
        print("You need a Hugging Face token to download models.")
        print("1. Get a token from: https://huggingface.co/settings/tokens")
        print("2. Provide it via --hf-token parameter or set HF_TOKEN env variable")
        print("3. Or accept that some models may require login")
        print("=" * 60)
    
    filepath = os.path.join(dest_dir, filename)
    
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=dest_dir,
            revision="main",
            resume_download=True,
        )
        print(f"Downloaded {filename} to {dest_dir}")
        return filepath
    except HFHubError as e:
        print(f"❌ Hugging Face download error: {e}")
        print("\nCommon solutions:")
        print("1. Login to Hugging Face: huggingface_hub.login()")
        print("2. Set HF_TOKEN environment variable")
        print("3. Check if the model repo ID is correct")
        print("4. Ensure you have access to the model (some are gated)")
        return None
    except Exception as e:
        print(f"❌ Unexpected error downloading {filename}: {e}")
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
    parser.add_argument(
        "--hf-token", 
        default=None,
        help="Hugging Face authentication token (or set HF_TOKEN env var)"
    )
    args = parser.parse_args()
    
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)
    
    # If credentials not already set up, prompt for them
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    credentials_configured = os.path.exists(kaggle_json)
    
    if not credentials_configured:
        print("Kaggle credentials not found. Please configure them first.")
        username = input("Enter Kaggle username: ")
        api_key = input("Enter Kaggle API key: ")
        setup_kaggle_credentials(username, api_key)
    
    # Try uncensored model first if requested
    if args.uncensored:
        print("=" * 60)
        print("Attempting to download UNCENSORED Qwen 4 model")
        print("=" * 60)
        uncensored_repo = "Qwen/Qwen-4-Uncensored"
        
        if check_model_exists(uncensored_repo):
            print(f"Uncensored model found: {uncensored_repo}")
            print(f"Downloading {args.filename}...")
            result = download_model_with_progress(uncensored_repo, args.filename, model_dir, args.hf_token)
            if result:
                print(f"\n✓ Uncensored model downloaded successfully to {model_dir}")
                return 0
        else:
            print(f"Uncensored model '{uncensored_repo}' not available on Hugging Face")
            print("Falling back to standard model...")
    
    # Download standard model
    print("=" * 60)
    print("Downloading STANDARD Qwen 4 model")
    print("=" * 60)
    standard_repo = "Qwen/Qwen-4"
    
    print(f"Model repository: {standard_repo}")
    print(f"Save directory: {model_dir}")
    
    result = download_model_with_progress(standard_repo, args.filename, model_dir, args.hf_token)
    
    if result:
        print(f"\n✓ Standard model downloaded successfully to {model_dir}")
        print("\nYou can now use the model with:")
        print(f"  from transformers import AutoModelForCausalLM, AutoTokenizer")
        print(f"  tokenizer = AutoTokenizer.from_pretrained('{model_dir}')")
        print(f"  model = AutoModelForCausalLM.from_pretrained('{model_dir}', device_map='auto')")
        return 0
    else:
        print("\n✗ Failed to download model")
        print("\nTroubleshooting:")
        print("1. Check Hugging Face authentication (get token at https://huggingface.co/settings/tokens)")
        print("2. Verify the model ID is correct")
        print("3. Ensure you have access to the model")
        return 1


if __name__ == "__main__":
    sys.exit(main())