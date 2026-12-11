#!/usr/bin/env python3
"""
Diagnostic: Compare your checkpoint keys vs what ComfyUI expects
"""

import torch
from pathlib import Path
from collections import defaultdict

# ========================================================================
# CONFIG
# ========================================================================
PT_PATH = "E:/sd15/sd15_flowmatch_david_weighted_e13.pt"  # Your checkpoint
OUTPUT_CHECKPOINT = "E:/sd15/sd15_flowmatch_david_weighted_e13_FIXED.safetensors"  # The file you tried to load in ComfyUI
# ========================================================================

def run_diagnostic(
    pt_path: str = PT_PATH,
    output_checkpoint: str = OUTPUT_CHECKPOINT,
) -> None:
    """Compare a training checkpoint against a converted SafeTensors file and reference SD1.5 keys."""
    print("=" * 80)
    print("DIAGNOSTIC: Checkpoint Key Analysis")
    print("=" * 80)

    # 1. Check your training checkpoint
    print("\n[1] YOUR TRAINING CHECKPOINT")
    print(f"Loading: {pt_path}")

    try:
        ckpt = torch.load(pt_path, map_location='cpu', weights_only=True)
        print(f"  Top-level keys: {list(ckpt.keys())}")

        student = ckpt['student']
        print(f"  Student has {len(student)} keys")
        print(f"\n  First 10 student keys:")
        for i, k in enumerate(list(student.keys())[:10]):
            print(f"    {i + 1}. {k}")

    except Exception as e:
        print(f"  Error: {e}")

    # 2. Check the output checkpoint you created
    print("\n" + "=" * 80)
    print("[2] YOUR CONVERTED CHECKPOINT")

    output_checkpoint_data = None
    if Path(output_checkpoint).exists():
        print(f"Loading: {output_checkpoint}")
        try:
            from safetensors.torch import load_file

            output = load_file(output_checkpoint)
            output_checkpoint_data = output
            print(f"  Has {len(output)} keys")
            print(f"\n  First 10 keys:")
            for i, k in enumerate(list(output.keys())[:10]):
                print(f"    {i + 1}. {k}")

            has_unet = any(k.startswith('model.diffusion_model.') for k in output.keys())
            has_vae = any(k.startswith('first_stage_model.') for k in output.keys())
            has_clip = any(k.startswith('cond_stage_model.') for k in output.keys())

            print(f"\n  Structure check:")
            print(f"    Has UNet keys (model.diffusion_model.*): {has_unet}")
            print(f"    Has VAE keys (first_stage_model.*): {has_vae}")
            print(f"    Has CLIP keys (cond_stage_model.*): {has_clip}")

            if not (has_unet and has_vae and has_clip):
                print(f"\n  ⚠ WARNING: Missing expected key prefixes!")

        except Exception as e:
            print(f"  Error: {e}")
    else:
        print(f"  File not found: {output_checkpoint}")

    # 3. Check what a real SD1.5 checkpoint looks like
    print("\n" + "=" * 80)
    print("[3] REFERENCE: Real SD1.5 Checkpoint Structure")
    print("Downloading a real SD1.5 checkpoint to compare...")

    try:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        print("  Downloading v1-5-pruned-emaonly.safetensors...")
        ckpt_path = hf_hub_download(
            "runwayml/stable-diffusion-v1-5",
            "v1-5-pruned-emaonly.safetensors",
            repo_type="model"
        )

        real_sd = load_file(ckpt_path)
        print(f"  Real SD1.5 has {len(real_sd)} keys")
        for i, k in enumerate(list(real_sd.keys())[:10]):
            print(f"    {i + 1}. {k}")

        unet_keys = [k for k in real_sd.keys() if 'model.diffusion_model' in k]
        vae_keys = [k for k in real_sd.keys() if 'first_stage_model' in k]
        clip_keys = [k for k in real_sd.keys() if 'cond_stage_model' in k]

        print(f"\n  Key distribution:")
        print(f"    UNet keys: {len(unet_keys)}")
        print(f"    VAE keys: {len(vae_keys)}")
        print(f"    CLIP keys: {len(clip_keys)}")
        print(f"    Other keys: {len(real_sd) - len(unet_keys) - len(vae_keys) - len(clip_keys)}")

        if output_checkpoint_data is not None:
            print("\n" + "=" * 80)
            print("[4] DETAILED KEY COMPARISON")
            print("=" * 80)

            real_keys = set(real_sd.keys())
            your_keys = set(output_checkpoint_data.keys())
            missing_in_yours = real_keys - your_keys
            extra_in_yours = your_keys - real_keys

            print(f"\n📊 Summary:")
            print(f"  Real SD1.5 total keys: {len(real_keys)}")
            print(f"  Your checkpoint total keys: {len(your_keys)}")
            print(f"  Keys in BOTH: {len(real_keys & your_keys)}")
            print(f"  Missing from yours: {len(missing_in_yours)}")
            print(f"  Extra in yours: {len(extra_in_yours)}")

            if missing_in_yours:
                missing_by_prefix = defaultdict(list)
                for k in missing_in_yours:
                    prefix = k.split('.')[0] + '.' + k.split('.')[1] if '.' in k else k
                    missing_by_prefix[prefix].append(k)
                for prefix, keys in sorted(missing_by_prefix.items()):
                    print(f"\n  Missing prefix '{prefix}': {len(keys)} keys")

            if extra_in_yours:
                extra_by_prefix = defaultdict(list)
                for k in extra_in_yours:
                    prefix = k.split('.')[0] + '.' + k.split('.')[1] if '.' in k else k
                    extra_by_prefix[prefix].append(k)
                for prefix, keys in sorted(extra_by_prefix.items()):
                    print(f"\n  Extra prefix '{prefix}': {len(keys)} keys")
        else:
            print("\n⚠️  Skipping comparison - your converted checkpoint was not loaded")

    except Exception as e:
        print(f"  Error: {e}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    run_diagnostic()