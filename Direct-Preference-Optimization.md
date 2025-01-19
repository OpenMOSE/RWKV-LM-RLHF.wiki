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

### 3. Training Process

The DPO training process involves:
1. Offline collection of logits from the base model for:
   - Prompts
   - Chosen responses
   - Rejected responses
2. Using these logits to perform DPO training
