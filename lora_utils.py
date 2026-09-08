"""
LoRA weight save / load utility functions.

Usage:
  1. Training: use PeriodicLoRACheckpoint callback in configs/task/gfnft_cosyvoice.yaml
  2. Inference: use load_lora_model() to load LoRA weights
"""

import os
import torch
from peft import PeftModel, LoraConfig
from hyperpyyaml import load_hyperpyyaml


def save_lora_only(model, save_path):
    """Save only LoRA adapter weights (~100MB).

    Args:
        model: PeftModel instance
        save_path: output directory path
    """
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    total_size = sum(os.path.getsize(os.path.join(save_path, f)) for f in os.listdir(save_path)) / 1024 / 1024
    print(f"LoRA weights saved to: {save_path}")
    print(f"  Size: ~{total_size:.2f} MB")


def load_lora_model(base_model, lora_checkpoint_path, merge_weights=True):
    """Load LoRA weights into a base model.

    Args:
        base_model: the base CosyVoice LLM model
        lora_checkpoint_path: path to LoRA checkpoint directory
            (e.g. epoch_005_periodic_lora)
        merge_weights: if True, merge LoRA weights into the base model
            so inference speed matches baseline

    Returns:
        Model with LoRA weights loaded (and optionally merged).

    Example:
        model_dir = "pretrained_models/CosyVoice2-0.5B"
        with open(f'{model_dir}/cosyvoice.yaml', 'r') as f:
            configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': os.path.join(model_dir, 'CosyVoice-BlankEN')})
        state_dict = torch.load(f'{model_dir}/llm.pt', map_location='cuda')
        base_model = configs["llm"]
        base_model.load_state_dict(state_dict, strict=False)

        lora_model = load_lora_model(base_model, "checkpoints/periodic/epoch_005_periodic_lora")
    """
    adapter_config_path = os.path.join(lora_checkpoint_path, "adapter_config.json")
    if not os.path.exists(adapter_config_path):
        raise FileNotFoundError(f"adapter_config.json not found in {lora_checkpoint_path}")

    model = PeftModel.from_pretrained(base_model, lora_checkpoint_path)
    print(f"LoRA weights loaded from: {lora_checkpoint_path}")

    if merge_weights:
        model = model.merge_and_unload()
        print(f"LoRA weights merged into base model (inference speed = baseline)")

    return model


def convert_full_checkpoint_to_lora(full_checkpoint_path, output_lora_path, lora_config=None):
    """Convert a full checkpoint to a LoRA-only checkpoint.

    Args:
        full_checkpoint_path: path to a full .ckpt checkpoint file
        output_lora_path: output directory for the LoRA-only checkpoint
        lora_config: LoRA config (if None, inferred from checkpoint keys)

    Use case: convert old large checkpoints to small LoRA-only checkpoints.
    """
    checkpoint = torch.load(full_checkpoint_path, map_location='cpu')

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # Keep only LoRA-related weights (keys containing "lora_")
    lora_state_dict = {
        k: v for k, v in state_dict.items()
        if 'lora_' in k.lower() or 'lora' in k.lower()
    }

    if len(lora_state_dict) == 0:
        print("Warning: No LoRA weights found in checkpoint")
        return

    os.makedirs(output_lora_path, exist_ok=True)
    torch.save(lora_state_dict, os.path.join(output_lora_path, "lora_weights.pt"))

    print(f"Converted full checkpoint to LoRA-only:")
    print(f"  Input size: {os.path.getsize(full_checkpoint_path) / 1024 / 1024:.2f} MB")
    print(f"  Output size: {os.path.getsize(os.path.join(output_lora_path, 'lora_weights.pt')) / 1024 / 1024:.2f} MB")
    print(f"  Saved to: {output_lora_path}")


def print_checkpoint_info(checkpoint_path):
    """Print checkpoint information (size, keys, etc.)."""
    if os.path.isdir(checkpoint_path):
        # LoRA checkpoint directory
        print(f"LoRA Checkpoint Directory: {checkpoint_path}")
        total_size = 0
        for f in os.listdir(checkpoint_path):
            fpath = os.path.join(checkpoint_path, f)
            size = os.path.getsize(fpath) / 1024 / 1024
            total_size += size
            print(f"  - {f}: {size:.2f} MB")
        print(f"  Total: {total_size:.2f} MB")
    else:
        # Full checkpoint file
        print(f"Full Checkpoint File: {checkpoint_path}")
        print(f"  Size: {os.path.getsize(checkpoint_path) / 1024 / 1024:.2f} MB")

        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            lora_keys = [k for k in state_dict.keys() if 'lora_' in k.lower()]
            print(f"  Total params: {len(state_dict)}")
            print(f"  LoRA params: {len(lora_keys)}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python lora_utils.py info <checkpoint_path>       # show checkpoint info")
        print("  python lora_utils.py convert <input_ckpt> <output_dir>  # convert to LoRA-only")
        sys.exit(1)

    command = sys.argv[1]

    if command == "info":
        print_checkpoint_info(sys.argv[2])
    elif command == "convert":
        convert_full_checkpoint_to_lora(sys.argv[2], sys.argv[3])
    else:
        print(f"Unknown command: {command}")
