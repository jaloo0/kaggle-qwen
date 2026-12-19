#!/usr/bin/env python3
"""
Streamlit Dashboard for Qwen 4 Model Management

Provides an interface to:
- View model information
- Generate text with the model
- Manage downloaded models
"""

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

# Page configuration
st.set_page_config(
    page_title="Qwen 4 Dashboard",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Qwen 4 Model Dashboard")
st.markdown("Manage and interact with your Qwen 4 model on Kaggle GPU")

# Sidebar
st.sidebar.title("Settings")
model_dir = st.sidebar.text_input(
    "Model Directory",
    value=os.path.join(".", "models", "qwen4_standard"),
    help="Path to the downloaded Qwen 4 model directory"
)

# Main content area
st.header("Model Status")

# Check if model directory exists
if os.path.exists(model_dir):
    st.success(f"Model directory found: {model_dir}")
    
    # List files in model directory
    files = os.listdir(model_dir)
    st.write(f"Files in model directory: {len(files)}")
    if files:
        st.write("Sample files:", ", ".join(files[:5]))
    
    # Load model and tokenizer
    if st.button("Load Model and Tokenizer"):
        with st.spinner("Loading model..."):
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
    st.write("Please download the model first using the model downloader.")
    st.code("""
python src/model_download.py --uncensored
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