# Instruct Tuning in RWKV-LM-RLHF

## Overview of Instruct Tuning
Instruct Tuning is a fine-tuning method that teaches language models to follow specific instructions and generate appropriate responses. Unlike Pre-Instruct Tuning, which focuses on general language understanding and generation, Instruct Tuning specifically targets the model's ability to understand and respond to user instructions in a precise and contextually appropriate manner.

### Simple Explanation
Think of Instruct Tuning like teaching a student to follow specific instructions. Just as a student learns to understand and respond to different types of questions, the AI model learns to understand user requests and provide relevant answers. This training helps the model become more helpful and accurate in its responses.

## Training Environment Requirements

### GPU Requirements
- Recommended: 24GB VRAM GPU
  - Compatible GPUs: RTX3090, RTX4090, AMD MI100
  - May work with 16GB GPUs (unverified)

### Operating System
- Confirmed working on Ubuntu 22.04 and 24.04
- Recommendation: Disable Wayland for stable training

## Model Preparation

RWKV-LM-RLHF supports two versions:
- RWKV v6 (Finch)
- RWKV v7 (Goose)

Note: Currently no cross-compatibility between versions

### Base Model
This guide uses RWKV v6 1.6B model as reference:
[RWKV v6 1.6B Model Link](https://huggingface.co/BlinkDL/rwkv-6-world/blob/main/RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth)

## Dataset Preparation

### Dataset Structure
- Format: Instruction-Output pairs in JSONL format
- Minimum recommended dataset size: 1,000+ pairs to prevent overfitting

### JSONL Format Example
```jsonl
{'text':'User: Gooday! how are you?\n\n\x17Assistant: Gooday! I'm RWKV Assistant how can i help you?\n\n\x17'}
```


### Important Considerations
- End tokens:
  - Basic end token: '\n\n'
  - Recommended end token: '\n\n\x17'
  - Rationale: Prevents confusion with common markdown double line breaks

### Dataset Size
- Recommended: 100k+ instruction-response pairs
- Benefits: Helps prevent overfitting

# Dataset Tokenization and Training

## Dataset Tokenization Process

### Converting JSONL to H5py
Convert folders containing JSONL datasets using the following command:
```bash
python sft_generate_h5.py --input_folder 'example/SFT/output_jsonl' \
 --output_parquet 'example/SFT/output_h5/sftdataset.h5' \
 --load_model 'myfolder/models/RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth'
```

### Parameters
- `--input_folder`: Directory containing JSONL files
- `--output_parquet`: Output path for tokenized dataset (single file)
- `--load_model`: Model path (currently required)

Note: H5py is used as the dataset container due to its excellent random access performance and low RAM usage.

## Training Process

### Basic Training Command
```bash
python train.py --load_model "myfolder/models/RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth" \
 --wandb "RWKV-LM-RLHF 1B6 SFT Instruct" --proj_dir "myfolder/Outputs/1b6-instruct" \
 --infctx 0 \
 --vocab_size 65536 --ctx_len 4096 \
 --epoch_steps 200 --epoch_count 200 --epoch_begin 0 --epoch_save 1 \
 --micro_bsz 1 --n_layer 24 --n_embd 2048 \
 --lr_init 2e-5 --lr_final 1e-6 \
 --warmup_steps 100 --beta1 0.9 --beta2 0.999 --adam_eps 1e-8 \
 --accelerator gpu --devices 1 --precision 'bf16' \
 --grad_cp 1 --my_testing "x060" \
 --strategy deepspeed_stage_2_offload \
 --layer_profile 'layerprofile/24_TEST.csv' \
 --quant 1 \
 --quant_mode 'nf4'\
 --gpu_arch 'cuda' \
 --limited_lora 0 \
 --sft 1 \
 --smoothing 0.005 \
 --random_mode 1 \
 --optim '' \
 --train_data_file 'example/SFT/output_h5/sftdataset.h5' \
 --infctx_dataset_multiplier 1 \
 --accumulate_grad_batches 16
```

### Key Training Parameters
- `--load_model`: Source model path
- `--ctx_len`: Training context length
- `--layer_profile`: Layer configuration file [Check LayerProfile](https://github.com/OpenMOSE/RWKV-LM-RLHF/wiki/Layer-Profile)
- `--smoothing`: Logits averaging coefficient (recommended range: 0.001-0.05)
  - Higher values improve transfer performance but may mix languages
- `--random_mode`: Enables random dataset selection
- `--train_data_file`: Dataset path
- `--infctx_dataset_multiplier`: if Instruct-tuning set 1
