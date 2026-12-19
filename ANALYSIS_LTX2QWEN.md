# LTX-2.5 Import Method Analysis & Qwen 4 Adaptation

## Overview
Analyzed the Kaggle notebook `kaggle-drama-setup-main` to understand how LTX-2.5 22B Distilled model is imported, and adapted the pattern for Qwen 4 uncensored model import.

## LTX-2.5 Import Pattern (from ltx_base.ipynb)

### Key Model Loading Code:
```python
with torch.no_grad():
    wan_model, pipe = family_handler.load_model(
        model_filename=TRANSFORMER_FILE,
        model_type="ltx2_25_22B_distilled",
        base_model_type=BASE_MODEL_TYPE,
        dtype=torch.float16,
        VAE_dtype=torch.float16,
        text_encoder_filename=GEMMA_FILE,
    )
```

### Key Characteristics of LTX-2.5 Import:

1. **Uses `family_handler.load_model()`** - A custom loading function from the LTX framework
2. **Parameters used**:
   - `model_filename`: Path to the transformer model file
   - `model_type`: "ltx2_25_22B_distilled" 
   - `base_model_type`: "ltx2_25_22B"
   - `dtype`: torch.float16 (mixed precision)
   - `VAE_dtype`: torch.float16
   - `text_encoder_filename`: Path to Gemma-4 text encoder

3. **Uses `offload` (MMGP)** - Memory Management with GPU offloading:
   ```python
   offload.profile(
       pipe,
       profile_no=4,
       pinnedMemory=False,
       perc_reserved_mem_max=0.25,
       asyncTransfers=True,
       quantizeTransformer=False,
       convertWeightsFloatTo=torch.float16,
       budgets={
           "transformer": TRANSFORMER_BUDGET_MB,
           "video_encoder": 3000, 
           "vae": 3000,
           "*": 1000
       },
   )
   ```
   - Allows transformer to fit in VRAM by streaming blocks from host RAM
   - Critical for T4 GPUs with limited memory (15 GB)

4. **Gemma-4 text encoder separate**:
   - Text encoder moved to GPU 1 while transformer on GPU 0
   - Uses `text_encoder.to(TE_DEV)` for separate device management

5. **INT8 Quantization**:
   - Model loaded with INT8 ConvRot weights
   - `INT8_LABEL` displayed after loading
   - Saves significant VRAM

6. **One-time load**:
   - Model stays in memory after initial load
   - `wan_model.generate(**kwargs)` for generation

## Adapting for Qwen 4 Uncensored

### Qwen 4 uses standard Hugging Face Transformers, not the LTX family_handler pattern.

#### Qwen 4 Import Method (Standard Hugging Face):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load model and tokenizer
model_dir = "./models/qwen4_uncensored"  # or standard: "Qwen/Qwen-4"

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype="auto",
    device_map="auto"  # Automatically uses available GPU VRAM
)

# Generation
inputs = tokenizer("Your prompt here", return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
    )
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

### Key Differences: LTX-2.5 vs Qwen 4

| Aspect | LTX-2.5 | Qwen 4 |
|--------|---------|--------|
| **Library** | Custom `family_handler`, `offload` (MMGP) | Standard `transformers` library |
| **Loading function** | `family_handler.load_model()` | `AutoModelForCausalLM.from_pretrained()` |
| **Device management** | Manual GPU 0/GPU 1 splitting | `device_map="auto"` automatic |
| **Quantization** | INT8 ConvRot built-in | `torch_dtype="auto"` or `torch.float16`/`torch.int8` |
| **Memory optimization** | Aggressive MMGP offloading | `device_map="auto"`, `torch_dtype` control |
| **Generation** | `wan_model.generate(**kwargs)` | `model.generate(**inputs)` |

### Qwen 4 Uncensored Import - Complete Pattern:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_qwen4_uncensored(model_dir="./models/qwen4_uncensored"):
    """Load Qwen 4 uncensored model optimized for Kaggle GPU."""
    
    # Auto-detect best dtype based on available VRAM
    import torch
    free_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if free_gb < 16:
        dtype = torch.float16  # Use FP16 for 12-16 GB VRAM
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    
    # Load model with automatic device mapping
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        device_map="auto",
        # Low memory settings for Kaggle GPU
        low_cpu_mem_usage=True,
    )
    
    # Optimize for generation
    model.config.use_cache = False  # Set to True for inference if needed
    
    return model, tokenizer

# Usage
model, tokenizer = load_qwen4_uncensored()
prompt = "Once upon a time..."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
    )

generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated)
```

### Streamlit Dashboard Integration:

Updated `src/streamlit_dashboard.py` now includes:
- ✅ Hugging Face token input for gated models
- ✅ Improved error handling for 401 auth errors
- ✅ Troubleshooting tips display
- ✅ Token optional (model may work without it for public repos)

### Recommendations for Kaggle GPU T4:

1. **Use FP16** (`torch_dtype=torch.float16`): Best compatibility, ~8-10 GB VRAM for 7B model
2. **Use `device_map="auto"`**: Automatic device placement
3. **`low_cpu_mem_usage=True`**: Reduces memory peak during loading
4. **`torch.no_grad()`**: Disable gradients for inference (saves memory)
5. **`use_cache=False`**: Saves memory during generation (recommended)

### Uncensored Model Download Strategy:

The updated `src/model_download.py` now handles:

1. **First try uncensored repo**: `Qwen/Qwen-4-Uncensored`
2. **Fallback to standard**: `Qwen/Qwen-4` if uncensored not available
3. **Hugging Face auth support**: `--hf-token` parameter or `HF_TOKEN` env variable
4. **Clear error messages**: With troubleshooting guidance for 401 errors

## Conclusion

The LTX-2.5 notebook uses a custom `family_handler.load_model()` with `offload` (MMGP) for memory-intensive video+audio modeling on limited GPUs. For Qwen 4 (text model), the standard Hugging Face `transformers` library approach is more appropriate and simpler.

The adapted pattern for Qwen 4 uncensored:
1. Download model (with HF auth if needed)
2. Load with `AutoModelForCausalLM.from_pretrained()` + `device_map="auto"`
3. Generate using `model.generate()`

The Streamlit dashboard and model downloader have been updated to handle Hugging Face authentication properly, resolving the 401 errors encountered earlier.