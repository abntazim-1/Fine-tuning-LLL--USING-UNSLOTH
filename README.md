# Fine Tuning LLM using Unsloth

This project demonstrates fine-tuning a Llama-3.2-3B-Instruct model using Unsloth, a fast and efficient framework for training large language models. The script fine-tunes the model on the ServiceNow-AI/R1-Distill-SFT dataset to create a reflective assistant capable of iterative reasoning.

## Overview

The script performs the following operations:
1. Loads a pre-trained Llama-3.2-3B-Instruct model with 4-bit quantization
2. Applies LoRA (Low-Rank Adaptation) for efficient fine-tuning
3. Formats and processes the R1-Distill-SFT dataset
4. Trains the model using Supervised Fine-Tuning (SFT)
5. Tests the fine-tuned model with inference
6. Saves the model in multiple formats (PyTorch and GGUF)
7. Creates an Ollama model for easy deployment

## Features

- **4-bit Quantization**: Reduces memory usage with `load_in_4bit=True`
- **LoRA Fine-tuning**: Efficient parameter-efficient fine-tuning with:
  - Rank (r): 16
  - LoRA alpha: 16
  - Target modules: All attention and MLP projection layers
- **Gradient Checkpointing**: Uses Unsloth's optimized gradient checkpointing
- **Optimized Training**: Uses 8-bit AdamW optimizer and automatic mixed precision (fp16/bf16)

## Requirements

Install the required dependencies:

```bash
pip install -q unsloth
```

The script also requires:
- PyTorch
- Transformers
- TRL (Transformer Reinforcement Learning)
- Datasets
- CUDA-compatible GPU (for training and inference)

## Dataset

The script uses the **ServiceNow-AI/R1-Distill-SFT** dataset (version "v0", train split), which contains:
- `problem`: The problem statement
- `reannotated_assistant_content`: The reasoning/thought process
- `solution`: The final solution

## Training Configuration

### Model Configuration
- **Base Model**: `unsloth/Llama-3.2-3B-Instruct`
- **Max Sequence Length**: 2048 tokens
- **Quantization**: 4-bit

### LoRA Configuration
- **Rank (r)**: 16
- **LoRA Alpha**: 16
- **LoRA Dropout**: 0
- **Target Modules**: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`

### Training Arguments
- **Batch Size**: 2 per device
- **Gradient Accumulation Steps**: 4
- **Max Steps**: 60
- **Learning Rate**: 2e-4
- **Warmup Steps**: 5
- **Optimizer**: adamw_8bit
- **Weight Decay**: 0.01
- **LR Scheduler**: linear
- **Output Directory**: `outputs`

## Usage

### Running the Script

```bash
python fine_tuning_using_unsloth.py
```

**Note**: The script contains shell commands (lines 10 and 134) that use `!` syntax, which is specific to Jupyter notebooks. If running as a Python script, you'll need to:
- Replace `!pip install -q unsloth` with `subprocess.run(["pip", "install", "-q", "unsloth"])`
- Replace `!ollama create unsloth_model -f ./tazim-001-3B-GGUF/Modelfile` with the appropriate subprocess call

### Prompt Format

The model is trained with a specific prompt format:

```
You are a reflective assistant engaging in thorough, iterative reasoning, mimicking human stream-of-consciousness thinking. Your approach emphasizes exploration, self-doubt, and continuous refinement before coming up with an answer.
<problem>
{problem}
</problem>

{thought}

{solution}
```

## Output Files

After training, the script generates:

1. **`tazim-001-3B/`**: PyTorch model and tokenizer (standard format)
2. **`tazim-001-3B-GGUF/`**: GGUF format model for efficient inference
3. **`outputs/`**: Training checkpoints and logs

## Inference Example

The script includes an inference example that:
1. Sets up the chat template (Llama-3.1 format)
2. Formats a user message
3. Generates a response with:
   - Max new tokens: 1024
   - Temperature: 1.5
   - Min P: 0.1

Example prompt: "How many 'r's are present in 'strawberry'?"

## Ollama Integration

The script creates an Ollama model from the GGUF format:

```bash
ollama create unsloth_model -f ./tazim-001-3B-GGUF/Modelfile
```

This allows you to use the fine-tuned model with Ollama for easy deployment and inference.

## Notes

- The script is optimized for GPU usage (CUDA)
- Training is configured for 60 steps as a demonstration; adjust `max_steps` for longer training
- The model uses gradient checkpointing for memory efficiency
- Random seeds are set (3047 for model initialization, 3407 for training) for reproducibility

## Original Source

This script was originally created in Google Colab:
https://colab.research.google.com/drive/1dYNghJVhVzEng0oZ5qfwm1hZJTiyb7Ps

