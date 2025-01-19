# Direct Preference Optimization (DPO) in RWKV-LM-RLHF

## Overview

Direct Preference Optimization (DPO) is an advanced training method that optimizes language models based on human preferences. Unlike traditional reinforcement learning approaches, DPO directly learns from paired examples of preferred and non-preferred responses.

### Technical Details

DPO works by:
- Optimizing a model to maximize the likelihood of preferred responses while minimizing the likelihood of non-preferred ones
- Using implicit reward modeling through preference pairs
- Implementing a more stable training process compared to traditional RLHF methods
- Avoiding the need for separate reward model training

### Simplified Explanation

Think of DPO like teaching a student by showing them two different answers to the same question - one good and one not so good. Instead of giving specific grades, we just show which answer is better. The student learns to give answers more like the good ones and less like the not-so-good ones.

## System Requirements

### Hardware Requirements

- **Recommended GPU**: 24GB VRAM (RTX3090, RTX4090, AMD MI100)
  - DPO requires approximately 2x the compute power and VRAM compared to standard SFT
  - *Note: 16GB GPUs might work, but this is untested*

### Software Requirements

- **Operating System**: Ubuntu 22.04 or 24.04
  - Recommendation: Disable Wayland for training stability

## Implementation Guide

### 1. Model Preparation

RWKV-LM-RLHF supports:
- RWKV v6 (Finch)
- RWKV v7 (Goose)

*Note: Currently no cross-compatibility between versions*

## How to try

#### Reference Model
For this guide, we use RWKV v6 1.6B model:
[Download Link](https://huggingface.co/BlinkDL/rwkv-6-world/blob/main/RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth)

### 2. Dataset Preparation

#### Format Requirements
The dataset should be structured as a CSV file containing three columns:
- Prompt
- Chosen (preferred response)
- Reject (non-preferred response)

#### Example CSV Format
```csv
prompt,chosen,reject
who are you?,i'm RWKV whats up?,'i'm an AI Assistant. how can i help you?
```

#### Dataset Examples

#### Sample Datasets
RWKV-LM-RLHF provides two types of sample datasets:

1. **Complete Dataset** (with reject responses)  
   Contains Prompt, Chosen, and Reject responses  
   [View Sample](https://github.com/OpenMOSE/RWKV-LM-RLHF/blob/main/main/example/DPO/output_csv/rlhf_example_dataset_withreject.csv)

2. **Base Dataset** (without reject responses)  
   Contains only Prompt and Chosen responses  
   [View Sample](https://github.com/OpenMOSE/RWKV-LM-RLHF/blob/main/main/example/DPO/input_csv/rlhf_example_dataset.csv)

### Generating Reject Responses

The repository includes a utility to automatically generate reject responses using the base model. This is useful when you only have preferred responses available.

#### Command Structure
```bash
python rlhf_generate_reject_csv.py --load_model 'myfolder/models/RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth' \
 --input_csv 'example/DPO/input_csv/rlhf_example_dataset.csv' \
 --output_csv 'example/DPO/output_csv/rlhf_example_dataset_withreject.csv' \
 --strategy 'cuda fp16' 
```

#### Parameters Explanation

- `--load_model`: Path to the model used for generating reject responses
- `--input_csv`: Path to input CSV file
  - Must contain columns: prompt, chosen, reject (reject can be empty)
- `--output_csv`: Path where the generated dataset will be saved
- `--strategy`: Model inference strategy
  - Default: 'cuda fp16'
  - For larger models (e.g., 14B): Use 'cuda fp16i8' to fit within VRAM constraints

*Note: Ensure your input CSV maintains the required column structure (prompt, chosen, reject) even if the reject column is empty.*
