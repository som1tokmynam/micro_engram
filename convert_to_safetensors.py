import torch
from safetensors.torch import save_file
import os
import argparse
import re
import shutil
import math
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(
    description="Convert FSDP DCP shards or a .pth file to a .safetensors file."
)
parser.add_argument('input_path', type=str,
    help='Path to a DCP checkpoint directory (FSDP shards) or a consolidated .pth file.')
parser.add_argument('output_file', type=str,
    help='Path to the output .safetensors file.')
args = parser.parse_args()

input_path = Path(args.input_path)
output_file = args.output_file

# 0. If input is a DCP directory, consolidate shards into a single .pth first
if input_path.is_dir():
    print(f"Detected DCP checkpoint directory: {input_path}")
    print("Consolidating FSDP shards via dcp_to_torch (this may take a while)...")

    tmp_pth = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
    tmp_pth.close()
    tmp_pth_path = tmp_pth.name

    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
    dcp_to_torch_save(str(input_path), tmp_pth_path)

    print(f"Consolidation complete. Temporary file: {tmp_pth_path}")
    pth_to_load = tmp_pth_path
    cleanup_tmp = True
else:
    print(f"Detected .pth file: {input_path}")
    pth_to_load = str(input_path)
    cleanup_tmp = False

print(f"Loading consolidated checkpoint from {pth_to_load}...")
full_checkpoint = torch.load(pth_to_load, map_location="cpu", weights_only=False)

if cleanup_tmp:
    os.remove(pth_to_load)
    print("Temporary consolidated file removed.")

# 1. Extract the actual weights dictionary
# DCP usually nests everything under a "model" key
if "model" in full_checkpoint:
    print("Found 'model' key, extracting nested weights...")
    state_dict = full_checkpoint["model"]
elif "state_dict" in full_checkpoint:
    print("Found 'state_dict' key, extracting nested weights...")
    state_dict = full_checkpoint["state_dict"]
else:
    state_dict = full_checkpoint

# 2. Filter for LoRA weights and clean keys
# We only want tensors, and we only want LoRA parameters for the adapter file
final_dict = {}
for k, v in state_dict.items():
    if isinstance(v, torch.Tensor):
        # Only save LoRA weights to the adapter file
        if "lora_" in k:
            final_dict[k] = v
    else:
        print(f"Skipping non-tensor key: {k}")

if not final_dict:
    print("Error: No LoRA tensors found! Double check your checkpoint keys.")
    print(f"Available keys were: {list(state_dict.keys())[:10]}...")
else:
    # 3. Save to safetensors
    save_file(final_dict, output_file)
    print(f"Successfully saved {len(final_dict)} tensors to {output_file}")