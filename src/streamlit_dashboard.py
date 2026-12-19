#!/usr/bin/env python3
"""
Streamlit Dashboard for Qwen 4 Model Management

Provides an interface to:
- Configure Kaggle API credentials from Streamlit Secrets
- Download Qwen 4 model (uncensored or standard) with Hugging Face auth support
- Generate text with the model
- Manage downloaded models
"""

import streamlit as st
import torch
import os
import subprocess
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer


# Page configuration
st.set_page_config(
    page_title="Qwen 4 Dashboard",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Qwen 4 Model Dashboard")
st.markdown("Manage and interact with your Qwen 4 model on Kaggle GPU")

# --- Kaggle API Credentials Section ---
st.sidebar.header("🔑 Kaggle API Credentials")
st.sidebar.markdown(
    "Store your Kaggle API credentials in Streamlit Secrets (`.streamlit/secrets.toml`):\n"
    "```\n"
    "KAGGLE_USERNAME = \"your_username\"\n"
    "KAGGLE_KEY = \"your_api_key\"\n"
    "```"
)

# Try to read from secrets, fall back to manual input
if "KAGGLE_USERNAME" in st.secrets and "KAGGLE_KEY" in st.secrets:
    kaggle_username = st.secrets["KAGGLE_USERNAME"]
    kaggle_key = st.secrets["KAGGLE_KEY"]
    st.success("✓ Kaggle credentials loaded from Streamlit Secrets!")
else:
    kaggle_username = st.sidebar.text_input(
        "Kaggle Username",
        placeholder="your_kaggle_username",
        help="Your Kaggle username for API authentication"
    )
    kaggle_key = st.sidebar.text_input(
        "Kaggle API Key",
        type="password",
        placeholder="your_kaggle_api_key",
        help="Your Kaggle API key from https://kaggle.com/settings"
    )

# Configure Kaggle CLI if we have credentials
if kaggle_username and kaggle_key:
    kaggle_dir = os.path.expanduser("~/.kaggle")
    os.makedirs(kaggle_dir, exist_ok=True)
    kaggle_json = os.path.join(kaggle_dir, "kaggle.json")
    
    # Write credentials to kaggle.json
    config = {"username": kaggle_username, "key": kaggle_key}
    with open(kaggle_json, "w") as f:
        import json
        json.dump(config, f)
    os.chmod(kaggle_json, 0o600)
    st.sidebar.info("Kaggle credentials configured locally.")

# --- Hugging Face Token Section ---
st.sidebar.header("🤗 Hugging Face Token")
st.sidebar.markdown(
    "Some models require Hugging Face authentication. Get a free token at:\n"
    "[https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)"
)
hf_token = st.sidebar.text_input(
    "Hugging Face Token",
    type="password",
    placeholder="hf_...",
    help="Optional: Hugging Face token for accessing gated/models",
    key="hf_token_input"
)

# --- Model Download Section ---
st.sidebar.header("📥 Model Download")
download_uncensored = st.sidebar.checkbox(
    "Try uncensored model first",
    value=False,
    help="Will attempt to download uncensored version, fall back to standard if not available or on auth error"
)

model_dir = st.sidebar.text_input(
    "Model Save Directory",
    value=os.path.join(".", "models", "qwen4_standard"),
    help="Directory where the model will be saved"
)

# Ensure model directory exists
os.makedirs(model_dir, exist_ok=True)

# Download model button
if st.sidebar.button("🚀 Download Qwen 4 Model", type="primary"):
    if not kaggle_username or not kaggle_key:
        st.sidebar.error("⚠️ Please provide Kaggle credentials first!")
    else:
        st.sidebar.info("Starting model download...")
        
        # Run the model download script
        with st.spinner("Downloading Qwen 4 model..."):
            try:
                # First configure kaggle api
                result = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "kaggle", "--quiet"],
                    capture_output=True,
                    text=True
                )
                
                # Download model using the model_download script
                download_cmd = [
                    sys.executable,
                    "src/model_download.py",
                    "--uncensored" if download_uncensored else "",
                    "--model-dir",
                    model_dir,
                    "--hf-token",
                    hf_token if hf_token else ""
                ]
                # Filter out empty strings
                download_cmd = [c for c in download_cmd if c]
                
                result = subprocess.run(download_cmd, capture_output=True, text=True)
                
                if result.returncode == 0:
                    st.sidebar.success("✓ Model download completed!")
                    st.sidebar.text(result.stdout[-300:] if len(result.stdout) > 300 else result.stdout)
                    
                    # Verify model files
                    files = os.listdir(model_dir)
                    st.sidebar.info(f"Downloaded {len(files)} files to {model_dir}")
                    
                    if len(files) > 0:
                        st.success("Model files are now available in the dashboard!")
                else:
                    st.sidebar.error(f"❌ Download failed!")
                    # Show detailed error output
                    error_output = result.stderr[-800:] if result.stderr else result.stdout
                    st.sidebar.code(error_output)
                    
                    # Provide helpful troubleshooting advice
                    st.sidebar.markdown("### 🔧 Troubleshooting Tips:")
                    st.sidebar.markdown("""
                    - **Kaggle credentials**: Ensure your Kaggle username/key are correct
                    - **Hugging Face token**: Get a free token at https://huggingface.co/settings/tokens
                    - **Model access**: Some models require Hugging Face authentication
                    - **Network issues**: Check your internet connection on Kaggle GPU
                    """)
                    
            except Exception as e:
                st.sidebar.error(f"❌ Error during download: {e}")
                import traceback
                st.sidebar.code(traceback.format_exc())

# --- Model Status ---
st.header("Model Status")

if os.path.exists(model_dir):
    st.success(f"Model directory found: {model_dir}")
    
    files = os.listdir(model_dir)
    st.write(f"Files in model directory: {len(files)}")
    if files:
        st.write("Sample files:", ", ".join(files[:5]))
    
    # Load model and tokenizer
    if st.button("Load Model and Tokenizer"):
        if not kaggle_username or not kaggle_key:
            st.error("⚠️ Kaggle credentials not configured!")
        else:
            with st.spinner("Loading model and tokenizer..."):
                try:
                    tokenizer = AutoTokenizer.from_pretrained(model_dir)
                    model = AutoModelForCausalLM.from_pretrained(
                        model_dir,
                        torch_dtype="auto",
                        device_map="auto"
                    )
                    st.session_state["tokenizer"] = tokenizer
                    st.session_state["model"] = model
                    st.success("✓ Model and tokenizer loaded successfully!")
                except Exception as e:
                    st.error(f"Failed to load model: {e}")
else:
    st.info(f"Model directory not found: {model_dir}")
    st.write("Click 'Download Qwen 4 Model' above to download the model first.")
    st.code("""
# To download manually with Hugging Face token:
python src/model_download.py --uncensored --model-dir ./models/qwen4_standard --hf-token hf_yourtoken
    """)

# Text generation section
st.header("💬 Text Generation")

if "tokenizer" in st.session_state and "model" in st.session_state:
    st.success("Model is ready for text generation!")
    
    # Input box for prompt
    prompt = st.text_area(
        "Enter your prompt:",
        height=150,
        placeholder="Type your prompt here..."
    )
    
    # Generation parameters
    col1, col2 = st.columns(2)
    with col1:
        max_new_tokens = st.slider("Max new tokens", 1, 512, 100)
    with col2:
        temperature = st.slider("Temperature", 0.1, 2.0, 0.7, 0.1)
    
    if st.button("Generate") and prompt:
        with st.spinner("Generating text..."):
            try:
                # Tokenize input
                inputs = st.session_state["tokenizer"](
                    prompt,
                    return_tensors="pt"
                ).to(st.session_state["model"].device)
                
                # Generate text
                with torch.no_grad():
                    outputs = st.session_state["model"](
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                
                # Decode generated text
                generated_text = st.session_state["tokenizer"].decode(
                    outputs[0], 
                    skip_special_tokens=True
                )
                
                st.subheader("Generated Text:")
                st.write(generated_text)
                
            except Exception as e:
                st.error(f"Generation failed: {e}")
else:
    st.info("Load the model first using the button above to enable text generation.")
    
# Footer
st.sidebar.markdown("---")
st.sidebar.markdown(
    "Built with Streamlit | Qwen 4 | Kaggle GPU"
)