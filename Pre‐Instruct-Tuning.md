# Pre-Instruct Tuning for RWKV-LM-RLHF

## Overview
Pre-Instruct Tuning is a crucial step in training RWKV-LM-RLHF models to understand and follow instructions effectively. This process helps the model develop basic instruction-following capabilities before more advanced training stages.

### Simple Explanation
Think of Pre-Instruct Tuning as teaching a student the basic rules of conversation. Just like how students learn to raise their hand before speaking in class, the AI model learns the basic patterns of how to respond to questions and follow instructions.

## Training Environment Requirements

### Hardware Requirements
- Recommended: 24GB VRAM GPU
  - Compatible GPUs: RTX3090, RTX4090, AMD MI100
  - Possible compatibility with 16GB GPUs (unverified)

### Operating System
- Confirmed working on Ubuntu 22.04 and 24.04
- Recommendation: Disable Wayland for training stability

## Model Preparation

### Supported Models
- RWKV v6 (Finch)
- RWKV v7 (Goose)
- Note: Currently no cross-compatibility between versions

### Base Model
Using RWKV v6 1.6B model as reference:
- Download link: [RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth](https://huggingface.co/BlinkDL/rwkv-world/blob/main/RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth)

## Dataset Preparation

### Format Requirements
- Structure: Pairs of Instruct and Output
- File format: JSONL
- Example format:
```jsonl
{"text":"User: Gooday! how are you?\n\n\x17Assistant: Gooday! I'm RWKV Assistant how can i help you?\n\n\x17"}
```

### Important Considerations
- End tokens:
  - Basic end token: '\n\n'
  - Recommended end token: '\n\n\x17'
  - Rationale: Prevents confusion with common markdown double line breaks

### Dataset Size
- Recommended: 100k+ instruction-response pairs
- Benefits: Helps prevent overfitting