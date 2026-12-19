# kaggle-qwen

This repository contains setup files, notebooks, and a Streamlit dashboard for running Qwen 4 on Kaggle GPU and managing it reliably.

## Structure

- `notebooks/` - Jupyter notebooks for Kaggle setup and model management
- `src/` - Source code including model downloader and dashboard
- `requirements.txt` - Python dependencies
- `.streamlit/` - Streamlit configuration

## Quick Start

1. Install dependencies: `pip install -r requirements.txt`
2. Set up Kaggle API credentials
3. Run the Streamlit dashboard: `streamlit run src/streamlit_dashboard.py`
4. Use the notebooks to download and manage the Qwen 4 model