#!/usr/bin/env python3
"""
Proper PT to ComfyUI converter - uses diffusers official script
"""
import sys
import torch
import subprocess
from pathlib import Path

try:
    from diffusers import StableDiffusionPipeline
except ImportError:
    StableDiffusionPipeline = None

# ========================================================================
# DEFAULT CONFIG (used when executed as a standalone script)
# ========================================================================
PT_PATH = r"E:/sd15/sd15_flowmatch_david_weighted_2_e34.pt"
OUTPUT_PATH = r"I:\AIImageGen\AUTOMATIC1111\stable-diffusion-webui\models\Stable-diffusion\sd1\sd15_flowmatch_david_weighted_2_e34_COMFYUI.safetensors"
BASE_MODEL = "runwayml/stable-diffusion-v1-5"
USE_FP16 = True
# ========================================================================


def convert_unet_diffusers_to_compvis(diffusers_state):
    """
    Convert diffusers UNet state dict to CompVis/LDM format
    Based on actual key structure analysis
    """
    compvis = {}

    for key, value in diffusers_state.items():
        new_key = None

        # conv_in → input_blocks.0.0
        if key.startswith('conv_in.'):
            param = key.split('conv_in.')[1]
            new_key = f"input_blocks.0.0.{param}"

        # conv_out + conv_norm_out
        elif key.startswith('conv_norm_out.'):
            new_key = key.replace('conv_norm_out.', 'out.0.')
        elif key.startswith('conv_out.'):
            new_key = key.replace('conv_out.', 'out.2.')

        # time_embedding
        elif key.startswith('time_embedding.linear_'):
            idx = key.split('linear_')[1].split('.')[0]
            param = key.split('.')[-1]
            new_key = f"time_embed.{int(idx) * 2 - 2}.{param}"

        # down_blocks → input_blocks
        elif key.startswith('down_blocks.'):
            parts = key.split('.')
            block_idx = int(parts[1])

            if 'resnets' in key:
                resnet_idx = int(parts[3])
                input_block_num = 1 + block_idx * 3 + resnet_idx
                remainder = '.'.join(parts[4:])

                if remainder.startswith('norm1.'):
                    new_key = f"input_blocks.{input_block_num}.0.in_layers.0.{remainder.split('norm1.')[1]}"
                elif remainder.startswith('conv1.'):
                    new_key = f"input_blocks.{input_block_num}.0.in_layers.2.{remainder.split('conv1.')[1]}"
                elif remainder.startswith('time_emb_proj.'):
                    new_key = f"input_blocks.{input_block_num}.0.emb_layers.1.{remainder.split('time_emb_proj.')[1]}"
                elif remainder.startswith('norm2.'):
                    new_key = f"input_blocks.{input_block_num}.0.out_layers.0.{remainder.split('norm2.')[1]}"
                elif remainder.startswith('conv2.'):
                    new_key = f"input_blocks.{input_block_num}.0.out_layers.3.{remainder.split('conv2.')[1]}"
                elif remainder.startswith('conv_shortcut.'):
                    new_key = f"input_blocks.{input_block_num}.0.skip_connection.{remainder.split('conv_shortcut.')[1]}"

            elif 'attentions' in key:
                attn_idx = int(parts[3])
                input_block_num = 1 + block_idx * 3 + attn_idx
                remainder = '.'.join(parts[4:])
                new_key = f"input_blocks.{input_block_num}.1.{remainder}"

            elif 'downsamplers.0.conv.' in key:
                input_block_num = 3 + block_idx * 3
                param = key.split('downsamplers.0.conv.')[1]
                new_key = f"input_blocks.{input_block_num}.0.op.{param}"

        # mid_block → middle_block
        elif key.startswith('mid_block.'):
            parts = key.split('.')

            if 'resnets.0' in key:
                remainder = '.'.join(parts[3:])
                if remainder.startswith('norm1.'):
                    new_key = f"middle_block.0.in_layers.0.{remainder.split('norm1.')[1]}"
                elif remainder.startswith('conv1.'):
                    new_key = f"middle_block.0.in_layers.2.{remainder.split('conv1.')[1]}"
                elif remainder.startswith('time_emb_proj.'):
                    new_key = f"middle_block.0.emb_layers.1.{remainder.split('time_emb_proj.')[1]}"
                elif remainder.startswith('norm2.'):
                    new_key = f"middle_block.0.out_layers.0.{remainder.split('norm2.')[1]}"
                elif remainder.startswith('conv2.'):
                    new_key = f"middle_block.0.out_layers.3.{remainder.split('conv2.')[1]}"

            elif 'resnets.1' in key:
                remainder = '.'.join(parts[3:])
                if remainder.startswith('norm1.'):
                    new_key = f"middle_block.2.in_layers.0.{remainder.split('norm1.')[1]}"
                elif remainder.startswith('conv1.'):
                    new_key = f"middle_block.2.in_layers.2.{remainder.split('conv1.')[1]}"
                elif remainder.startswith('time_emb_proj.'):
                    new_key = f"middle_block.2.emb_layers.1.{remainder.split('time_emb_proj.')[1]}"
                elif remainder.startswith('norm2.'):
                    new_key = f"middle_block.2.out_layers.0.{remainder.split('norm2.')[1]}"
                elif remainder.startswith('conv2.'):
                    new_key = f"middle_block.2.out_layers.3.{remainder.split('conv2.')[1]}"

            elif 'attentions.0' in key:
                remainder = '.'.join(parts[3:])
                new_key = f"middle_block.1.{remainder}"

        # up_blocks → output_blocks
        elif key.startswith('up_blocks.'):
            parts = key.split('.')
            block_idx = int(parts[1])

            if 'resnets' in key:
                resnet_idx = int(parts[3])
                output_block_num = block_idx * 3 + resnet_idx
                remainder = '.'.join(parts[4:])

                if remainder.startswith('norm1.'):
                    new_key = f"output_blocks.{output_block_num}.0.in_layers.0.{remainder.split('norm1.')[1]}"
                elif remainder.startswith('conv1.'):
                    new_key = f"output_blocks.{output_block_num}.0.in_layers.2.{remainder.split('conv1.')[1]}"
                elif remainder.startswith('time_emb_proj.'):
                    new_key = f"output_blocks.{output_block_num}.0.emb_layers.1.{remainder.split('time_emb_proj.')[1]}"
                elif remainder.startswith('norm2.'):
                    new_key = f"output_blocks.{output_block_num}.0.out_layers.0.{remainder.split('norm2.')[1]}"
                elif remainder.startswith('conv2.'):
                    new_key = f"output_blocks.{output_block_num}.0.out_layers.3.{remainder.split('conv2.')[1]}"
                elif remainder.startswith('conv_shortcut.'):
                    new_key = f"output_blocks.{output_block_num}.0.skip_connection.{remainder.split('conv_shortcut.')[1]}"

            elif 'attentions' in key:
                attn_idx = int(parts[3])
                output_block_num = block_idx * 3 + attn_idx
                remainder = '.'.join(parts[4:])
                new_key = f"output_blocks.{output_block_num}.1.{remainder}"

            elif 'upsamplers.0.conv.' in key:
                output_block_num = block_idx * 3 + 2
                param = key.split('upsamplers.0.conv.')[1]
                # Upsamplers have different positions
                if block_idx == 0:
                    new_key = f"output_blocks.{output_block_num}.1.conv.{param}"
                elif block_idx == 1:
                    new_key = f"output_blocks.{output_block_num}.2.conv.{param}"
                elif block_idx == 2:
                    new_key = f"output_blocks.{output_block_num}.2.conv.{param}"

        if new_key:
            compvis[new_key] = value
        else:
            print(f"  Warning: Unmapped key: {key}")

    return compvis


def convert_checkpoint(
    pt_path: str = PT_PATH,
    output_path: str = OUTPUT_PATH,
    base_model: str = BASE_MODEL,
    use_fp16: bool = USE_FP16,
) -> bool:
    """Convert a student .pt checkpoint to a ComfyUI-compatible SD1.5 safetensors checkpoint."""
    if StableDiffusionPipeline is None:
        raise ImportError("diffusers is required for convert_checkpoint")

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file

    dtype = torch.float16 if use_fp16 else torch.float32

    ckpt = torch.load(pt_path, map_location='cpu', weights_only=True)
    student_state = ckpt['student']

    cleaned = {}
    for k, v in student_state.items():
        k = k.replace('module.', '').replace('_orig_mod.', '').replace('unet.', '')
        cleaned[k] = v

    if use_fp16:
        cleaned = {k: v.half() if v.dtype == torch.float32 else v for k, v in cleaned.items()}

    pipe = StableDiffusionPipeline.from_pretrained(
        base_model,
        torch_dtype=dtype,
        safety_checker=None
    )
    pipe.unet.load_state_dict(cleaned, strict=False)

    sd15_path = hf_hub_download(
        "runwayml/stable-diffusion-v1-5",
        "v1-5-pruned-emaonly.safetensors",
        repo_type="model"
    )
    original_sd = load_file(sd15_path)

    trained_unet_state = pipe.unet.state_dict()
    compvis_unet = convert_unet_diffusers_to_compvis(trained_unet_state)

    new_checkpoint = {}
    for key, value in original_sd.items():
        if not key.startswith('model.diffusion_model.'):
            new_checkpoint[key] = value
    for key, value in compvis_unet.items():
        new_checkpoint[f"model.diffusion_model.{key}"] = value

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(new_checkpoint, str(out))

    original_unet_keys = {k for k in original_sd.keys() if k.startswith('model.diffusion_model.')}
    converted_unet_keys = {k for k in new_checkpoint.keys() if k.startswith('model.diffusion_model.')}
    missing_keys = original_unet_keys - converted_unet_keys
    extra_keys = converted_unet_keys - original_unet_keys

    if missing_keys or extra_keys:
        if out.exists():
            out.unlink()
        return False

    return True


if __name__ == "__main__":
    ok = convert_checkpoint()
    if not ok:
        sys.exit(1)