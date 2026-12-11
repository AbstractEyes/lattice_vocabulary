"""
Experiment 4: Prime Rotary Caterpillar Pentachoron QKV on Qwen 3.5 0.8B
=======================================================================

Tests the Prime Rotary form (Log-Prime RoPE + Dynamic Cantor Gate + Gaussian
Neighborhoods + O(S * D_plane) Full Unit-Sphere Chordal Differential 2*sin(theta/2)
+ Unit-Shell Pentachoron Preservation) on frozen `Qwen/Qwen3.5-0.8B`
(hidden_size=1024, 24 layers, 3:1 Gated DeltaNet + Full Attention with 10M MRoPE).

Compares 3 QKV architectures on both Short (S~15) and Long (S~165) suites:
  1. StandardRoPEBaseline          - Standard geometric RoPE control
  2. PrimeRoPE_DynGate+Gauss       - Log-Prime RoPE + dynamic Cantor gate + Gaussian K
  3. PrimeCaterpillar_FullChordal  - Full Prime Rotary Caterpillar Pentachoron QKV
"""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from geovocab2.proofs.prime_caterpillar_qkv import (
    PrimeCantorSpace,
    PrimeCaterpillarConfig,
    PrimeCaterpillarTransformer,
    StandardRoPEBaseline,
    mean_pool,
    token_directional_diversity,
)
from geovocab2.proofs.prime_caterpillar_v2_benchmark import (
    DISTRACTOR_SENTENCES,
    RELATIONAL_PAIRS,
)


def make_optimizer(backbone: nn.Module, extra_modules: List[nn.Module], base_lr: float = 2e-3):
    """Give dynamic Cantor gate projections no_decay + 3x LR for responsive adaptation."""
    fast_params = []
    regular_params = []
    for name, p in backbone.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("cantor_gate", "ctx_gate_proj")):
            fast_params.append(p)
        else:
            regular_params.append(p)
    for mod in extra_modules:
        for p in mod.parameters():
            if p.requires_grad:
                regular_params.append(p)
    return torch.optim.AdamW([
        {"params": regular_params, "lr": base_lr, "weight_decay": 1e-2},
        {"params": fast_params, "lr": base_lr * 3.0, "weight_decay": 0.0},
    ])


def load_qwen35_text_encoder(model_id: str = "Qwen/Qwen3.5-0.8B"):
    """Load frozen Qwen 3.5 0.8B text backbone (float32 on AVX2 CPU for native SIMD speed)."""
    from transformers import AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    full_model = AutoModel.from_pretrained(model_id, dtype=load_dtype)
    text_model = getattr(full_model, "language_model", full_model)
    text_model.eval()
    for p in text_model.parameters():
        p.requires_grad_(False)
    # Drop vision tower if present so CPU RAM stays lean
    if hasattr(full_model, "visual"):
        del full_model.visual
    if full_model is not text_model:
        del full_model
    gc.collect()

    in_dim = int(text_model.config.hidden_size)
    rope_params = getattr(text_model.config, "rope_parameters", {})
    print(
        f"  Loaded {model_id} text backbone ({load_dtype}) in {time.perf_counter() - t0:.2f}s | "
        f"hidden_size={in_dim} | layers={text_model.config.num_hidden_layers} | "
        f"rope_theta={rope_params.get('rope_theta', 'n/a')} | "
        f"partial_rotary={rope_params.get('partial_rotary_factor', 'n/a')}",
        flush=True,
    )
    return tokenizer, text_model, in_dim


def encode_batched(
    tokenizer,
    text_model,
    texts: List[str],
    max_length: int,
    batch_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode texts in small batches to keep CPU memory bounded; returns float32 [N, S, D]."""
    tok = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids = tok["input_ids"]
    attn_mask = tok["attention_mask"]

    outs = []
    with torch.no_grad():
        for i in range(0, input_ids.shape[0], batch_size):
            out = text_model(
                input_ids=input_ids[i : i + batch_size],
                attention_mask=attn_mask[i : i + batch_size],
                use_cache=False,
            )
            outs.append(out.last_hidden_state.float().cpu())
    return torch.cat(outs, dim=0), attn_mask.cpu()


def directional_separation(delta: torch.Tensor, labels: torch.Tensor) -> float:
    delta_n = F.normalize(delta, dim=-1)
    sim = delta_n @ delta_n.T
    same = (labels[:, None] == labels[None, :]).float()
    eye = torch.eye(len(labels), device=delta.device)
    pos_cos = (sim * (same - eye)).sum() / (same - eye).sum().clamp_min(1.0)
    neg_cos = (sim * (1.0 - same)).sum() / (1.0 - same).sum().clamp_min(1.0)
    return float((pos_cos - neg_cos).item())


def format_gates_and_vols(layer_metrics: List[Dict[str, torch.Tensor]], reg_max: float) -> Tuple[str, str, float]:
    vols = [float(m["volume"].item()) for m in layer_metrics if "volume" in m]
    vol_str = " -> ".join(f"{100 * v / reg_max:.0f}%" for v in vols) if vols and any(v > 0 for v in vols) else "n/a"
    gate_parts, gate_vals = [], []
    for m in layer_metrics:
        if "cantor_gates" in m:
            g = m["cantor_gates"].cpu().tolist()
            gate_parts.append("[" + ",".join(f"{v:.2f}" for v in g) + "]")
            gate_vals.extend(g)
    gate_str = " | ".join(gate_parts) if gate_parts else "n/a"
    mean_g = float(np.mean(gate_vals)) if gate_vals else float("nan")
    return vol_str, gate_str, mean_g


def run_short_suite(
    space: PrimeCantorSpace,
    h_src: torch.Tensor,
    m_src: torch.Tensor,
    h_dst: torch.Tensor,
    m_dst: torch.Tensor,
    rel_labels: torch.Tensor,
    in_dim: int,
) -> Dict[str, Dict]:
    print("\n" + "=" * 80)
    print(f"[1] SHORT-SEQUENCE SUITE (S={h_src.shape[1]}, frozen Qwen/Qwen3.5-0.8B)")
    print("=" * 80)

    train_idx = [i for i in range(len(rel_labels)) if (i % 8) < 6]
    val_idx = [i for i in range(len(rel_labels)) if (i % 8) >= 6]

    raw_val_delta = mean_pool(h_dst[val_idx], m_dst[val_idx]) - mean_pool(h_src[val_idx], m_src[val_idx])
    raw_sep = directional_separation(raw_val_delta, rel_labels[val_idx])
    raw_div = token_directional_diversity(h_src, m_src)
    print(f"  Raw Qwen3.5-0.8B (val): dir_sep={raw_sep:+.3f} | token_div={raw_div:.4f}")

    cfg = PrimeCaterpillarConfig(
        in_dim=in_dim,
        d_model=128,
        num_heads=4,
        num_segments=4,
        simplex_dim=16,
        plane_multiplier=2,
        sigma_max=0.18,
        target_volume=0.06,
    )

    models = {
        "1_StdRoPE_Baseline": StandardRoPEBaseline(cfg),
        "2_PrimeRoPE_DynGate+Gauss": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=False,
            dynamic_cantor_gate=True, transport_mode="full_chordal",
        ),
        "3_PrimeCaterpillar_FullChordal": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            dynamic_cantor_gate=True, transport_mode="full_chordal",
        ),
    }

    reg_max = math.sqrt(5.0) / 96.0 * (2.5 ** 2)
    results: Dict[str, Dict] = {}

    # Scale perturbation relative to Qwen hidden-state RMS so sigma_rel=0.45 is comparable to ModernBERT
    h_rms = float(h_src.pow(2).mean().sqrt().item())
    train_noise = 0.08 * h_rms
    eval_noise = 0.45 * h_rms
    print(f"  Qwen3.5 hidden RMS={h_rms:.3f} (train noise std={train_noise:.3f}, eval noisy std={eval_noise:.3f})")

    for name, backbone in models.items():
        torch.manual_seed(123)
        rel_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model * 2),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 4),
        )
        tok_recon = nn.Linear(cfg.d_model, in_dim)
        opt = make_optimizer(backbone, [rel_head, tok_recon], base_lr=2e-3)
        all_params = list(backbone.parameters()) + list(rel_head.parameters()) + list(tok_recon.parameters())
        n_params = sum(p.numel() for p in backbone.parameters())

        t0 = time.perf_counter()
        backbone.train()
        rel_head.train()
        tok_recon.train()
        grad_ok = True
        for _ in range(55):
            opt.zero_grad()
            s_clean, d_clean = h_src[train_idx], h_dst[train_idx]
            s_in = s_clean + train_noise * torch.randn_like(s_clean)
            d_in = d_clean + train_noise * torch.randn_like(d_clean)
            ms, md, y = m_src[train_idx], m_dst[train_idx], rel_labels[train_idx]

            os_out = backbone(s_in, ms)
            od_out = backbone(d_in, md)

            ps = mean_pool(os_out["hidden"], ms)
            pd = mean_pool(od_out["hidden"], md)
            delta = pd - ps
            delta_n = F.normalize(delta, dim=-1)

            cls_loss = F.cross_entropy(rel_head(torch.cat([delta, ps * pd], dim=-1)), y)
            sim = delta_n @ delta_n.T
            same = (y[:, None] == y[None, :]).float()
            eye = torch.eye(len(train_idx))
            pos_loss = ((1.0 - sim) * (same - eye)).sum() / (same - eye).sum().clamp_min(1.0)
            neg_loss = (F.relu(sim - 0.1) * (1.0 - same)).sum() / (1.0 - same).sum().clamp_min(1.0)

            rec_s = F.normalize(tok_recon(os_out["hidden"]), dim=-1)
            tgt_s = F.normalize(s_clean, dim=-1)
            tok_loss = ((1.0 - (rec_s * tgt_s).sum(dim=-1)) * ms.float()).sum() / ms.float().sum().clamp_min(1.0)

            vol_reg = 0.5 * (os_out["volume_loss"] + od_out["volume_loss"])
            loss = cls_loss + 0.5 * (pos_loss + neg_loss) + 0.5 * tok_loss + 0.5 * vol_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in all_params):
                grad_ok = False
            opt.step()

        train_sec = time.perf_counter() - t0
        backbone.eval()
        rel_head.eval()
        tok_recon.eval()

        def evaluate(noise_std: float):
            with torch.no_grad():
                torch.manual_seed(999)
                s_clean, d_clean = h_src[val_idx], h_dst[val_idx]
                s_in = s_clean + noise_std * torch.randn_like(s_clean)
                d_in = d_clean + noise_std * torch.randn_like(d_clean)
                ms, md, y = m_src[val_idx], m_dst[val_idx], rel_labels[val_idx]

                os_out = backbone(s_in, ms)
                od_out = backbone(d_in, md)
                ps = mean_pool(os_out["hidden"], ms)
                pd = mean_pool(od_out["hidden"], md)
                delta = pd - ps

                acc = (rel_head(torch.cat([delta, ps * pd], dim=-1)).argmax(dim=-1) == y).float().mean().item()
                sep = directional_separation(delta, y)
                div = token_directional_diversity(os_out["hidden"], ms)

                rec_s = F.normalize(tok_recon(os_out["hidden"]), dim=-1)
                tgt_s = F.normalize(s_clean, dim=-1)
                fid = ((rec_s * tgt_s).sum(dim=-1) * ms.float()).sum().item() / ms.float().sum().item()
                return acc, sep, div, fid, os_out.get("layer_metrics", [])

        c_acc, c_sep, c_div, c_fid, lm = evaluate(0.0)
        n_acc, n_sep, _, n_fid, _ = evaluate(eval_noise)
        vol_str, gate_str, mean_g = format_gates_and_vols(lm, reg_max)

        print(
            f"\n  {name} ({n_params:,} params, {train_sec:.2f}s, grads_ok={grad_ok}):\n"
            f"    Val Clean : acc={c_acc*100:5.1f}% | dir_sep={c_sep:+.3f} | tok_fid={c_fid:.3f} | div={c_div:.3f}\n"
            f"    Val Noisy : acc={n_acc*100:5.1f}% | dir_sep={n_sep:+.3f} | tok_fid={n_fid:.3f} (rel_sigma=0.45)\n"
            f"    Pentachoron V4 (% reg): {vol_str}\n"
            f"    Cantor gates (seg 0..3): {gate_str}"
        )
        results[name] = {
            "clean_acc": c_acc, "clean_sep": c_sep, "noisy_acc": n_acc, "noisy_sep": n_sep,
            "tok_fid": c_fid, "noisy_fid": n_fid, "div": c_div, "mean_gate": mean_g,
        }

    return results


def run_long_suite(
    space: PrimeCantorSpace,
    h_doc: torch.Tensor,
    m_doc: torch.Tensor,
    y_all: torch.Tensor,
    in_dim: int,
) -> Dict[str, Dict]:
    print("\n" + "=" * 80)
    print(f"[2] LONG-CONTEXT DISTANT-ANCHOR SUITE (S={h_doc.shape[1]}, frozen Qwen/Qwen3.5-0.8B)")
    print("=" * 80)

    train_idx = [i for i in range(len(y_all)) if (i % 8) < 6]
    val_idx = [i for i in range(len(y_all)) if (i % 8) >= 6]
    S = h_doc.shape[1]
    half = S // 2

    def split_delta(hidden: torch.Tensor, mask: torch.Tensor):
        early = mean_pool(hidden[:, :half], mask[:, :half])
        late = mean_pool(hidden[:, half:], mask[:, half:])
        return late - early, early * late

    raw_delta, _ = split_delta(h_doc[val_idx], m_doc[val_idx])
    raw_sep = directional_separation(raw_delta, y_all[val_idx])
    raw_div = token_directional_diversity(h_doc[val_idx], m_doc[val_idx])
    h_rms = float(h_doc.pow(2).mean().sqrt().item())
    train_noise = 0.08 * h_rms
    eval_noise = 0.45 * h_rms
    print(f"  Raw Qwen3.5-0.8B Long (val): dir_sep={raw_sep:+.3f} | token_div={raw_div:.4f} | RMS={h_rms:.3f}")

    cfg = PrimeCaterpillarConfig(
        in_dim=in_dim,
        d_model=128,
        num_heads=4,
        num_segments=4,
        simplex_dim=16,
        plane_multiplier=2,
        sigma_max=0.18,
        target_volume=0.06,
    )

    models = {
        "1_StdRoPE_Long": StandardRoPEBaseline(cfg),
        "2_PrimeRoPE_DynGate+Gauss_Long": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=False,
            dynamic_cantor_gate=True, transport_mode="full_chordal",
        ),
        "3_PrimeCaterpillar_FullChordal_Long": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            dynamic_cantor_gate=True, transport_mode="full_chordal",
        ),
    }

    reg_max = math.sqrt(5.0) / 96.0 * (2.5 ** 2)
    results: Dict[str, Dict] = {}

    for name, backbone in models.items():
        torch.manual_seed(321)
        head = nn.Sequential(
            nn.LayerNorm(cfg.d_model * 2),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 4),
        )
        tok_recon = nn.Linear(cfg.d_model, in_dim)
        opt = make_optimizer(backbone, [head, tok_recon], base_lr=2e-3)
        all_params = list(backbone.parameters()) + list(head.parameters()) + list(tok_recon.parameters())

        t0 = time.perf_counter()
        backbone.train()
        head.train()
        tok_recon.train()
        for _ in range(40):
            opt.zero_grad()
            x_clean = h_doc[train_idx]
            x_in = x_clean + train_noise * torch.randn_like(x_clean)
            m, y = m_doc[train_idx], y_all[train_idx]

            out = backbone(x_in, m)
            delta, prod = split_delta(out["hidden"], m)
            delta_n = F.normalize(delta, dim=-1)

            cls_loss = F.cross_entropy(head(torch.cat([delta, prod], dim=-1)), y)
            sim = delta_n @ delta_n.T
            same = (y[:, None] == y[None, :]).float()
            eye = torch.eye(len(train_idx))
            pos_loss = ((1.0 - sim) * (same - eye)).sum() / (same - eye).sum().clamp_min(1.0)
            neg_loss = (F.relu(sim - 0.1) * (1.0 - same)).sum() / (1.0 - same).sum().clamp_min(1.0)

            rec = F.normalize(tok_recon(out["hidden"]), dim=-1)
            tgt = F.normalize(x_clean, dim=-1)
            tok_loss = ((1.0 - (rec * tgt).sum(dim=-1)) * m.float()).sum() / m.float().sum().clamp_min(1.0)

            loss = cls_loss + 0.5 * (pos_loss + neg_loss) + 0.5 * tok_loss + 0.5 * out["volume_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()

        tr_sec = time.perf_counter() - t0
        backbone.eval()
        head.eval()
        tok_recon.eval()

        def eval_long(noise_std: float):
            with torch.no_grad():
                # Compute 4 training class prototypes in normalized delta space
                tr_out = backbone(h_doc[train_idx], m_doc[train_idx])
                tr_delta, _ = split_delta(tr_out["hidden"], m_doc[train_idx])
                tr_dn = F.normalize(tr_delta, dim=-1)
                tr_y = y_all[train_idx]
                protos = torch.stack([
                    F.normalize(tr_dn[tr_y == c].mean(dim=0), dim=-1) for c in range(4)
                ], dim=0)  # [4, D]

                torch.manual_seed(999)
                x_clean = h_doc[val_idx]
                x_in = x_clean + noise_std * torch.randn_like(x_clean)
                m, y = m_doc[val_idx], y_all[val_idx]

                out = backbone(x_in, m)
                delta, prod = split_delta(out["hidden"], m)
                dn = F.normalize(delta, dim=-1)
                mlp_acc = (head(torch.cat([delta, prod], dim=-1)).argmax(dim=-1) == y).float().mean().item()
                proto_acc = ((dn @ protos.T).argmax(dim=-1) == y).float().mean().item()
                sep = directional_separation(delta, y)
                div = token_directional_diversity(out["hidden"], m)

                rec = F.normalize(tok_recon(out["hidden"]), dim=-1)
                tgt = F.normalize(x_clean, dim=-1)
                fid = ((rec * tgt).sum(dim=-1) * m.float()).sum().item() / m.float().sum().item()
                return mlp_acc, proto_acc, sep, fid, div, out.get("layer_metrics", [])

        c_acc, c_pacc, c_sep, c_fid, c_div, lm = eval_long(0.0)
        n_acc, n_pacc, n_sep, n_fid, _, _ = eval_long(eval_noise)
        vol_str, gate_str, mean_g = format_gates_and_vols(lm, reg_max)

        print(
            f"\n  {name} ({tr_sec:.2f}s):\n"
            f"    Val Clean : mlp_acc={c_acc*100:5.1f}% | proto_acc={c_pacc*100:5.1f}% | "
            f"dir_sep={c_sep:+.3f} | tok_fid={c_fid:.3f} | div={c_div:.3f}\n"
            f"    Val Noisy : mlp_acc={n_acc*100:5.1f}% | proto_acc={n_pacc*100:5.1f}% | "
            f"dir_sep={n_sep:+.3f} | tok_fid={n_fid:.3f} (rel_sigma=0.45)\n"
            f"    Pentachoron V4 (% reg): {vol_str}\n"
            f"    Cantor gates (seg 0..3): {gate_str}",
            flush=True,
        )
        results[name] = {
            "train_sec": tr_sec,
            "clean_acc": c_acc, "clean_proto_acc": c_pacc, "clean_sep": c_sep,
            "noisy_acc": n_acc, "noisy_proto_acc": n_pacc, "noisy_sep": n_sep,
            "tok_fid": c_fid, "noisy_fid": n_fid, "div": c_div, "mean_gate": mean_g,
        }

    return results


def main(
    model_id: str = "Qwen/Qwen3.5-0.8B",
    max_prime: int = 100_000_000,
    cache_path: str = "",
):
    from pathlib import Path

    torch.manual_seed(42)
    np.random.seed(42)

    print(f"Building Prime-Cantor space up to N = {max_prime:,}...", flush=True)
    space = PrimeCantorSpace(max_value=max_prime, staircase_levels=20)
    print(f"  pi({max_prime:,}) = {space.num_primes:,} primes ({space.sieve_seconds:.2f}s)", flush=True)

    cache_file = Path(cache_path) if cache_path else None
    if cache_file is not None and cache_file.exists():
        print(f"\nLoading cached Qwen 3.5 encoded tensors from {cache_file}...", flush=True)
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        h_src, m_src = blob["h_src"], blob["m_src"]
        h_dst, m_dst = blob["h_dst"], blob["m_dst"]
        rel_labels = blob["rel_labels"]
        h_doc, m_doc, y_doc = blob["h_doc"], blob["m_doc"], blob["y_doc"]
        in_dim = int(h_src.shape[-1])
    else:
        print(f"\nLoading pretrained backbone: {model_id}...", flush=True)
        tokenizer, text_model, in_dim = load_qwen35_text_encoder(model_id)

        # Encode short pairs
        t0 = time.perf_counter()
        h_src, m_src = encode_batched(tokenizer, text_model, [p[0] for p in RELATIONAL_PAIRS], max_length=32)
        h_dst, m_dst = encode_batched(tokenizer, text_model, [p[1] for p in RELATIONAL_PAIRS], max_length=32)
        rel_labels = torch.tensor([p[2] for p in RELATIONAL_PAIRS], dtype=torch.long)
        print(f"  Encoded 32 short pairs (src={tuple(h_src.shape)}, dst={tuple(h_dst.shape)}) in {time.perf_counter() - t0:.2f}s", flush=True)

        # Encode long distant-anchor documents
        docs, labels = [], []
        rng = np.random.default_rng(77)
        for i, (src_s, dst_s, rel_y) in enumerate(RELATIONAL_PAIRS):
            lead = DISTRACTOR_SENTENCES[i % len(DISTRACTOR_SENTENCES)]
            mid_indices = rng.choice(len(DISTRACTOR_SENTENCES), size=6, replace=False)
            mid = " ".join(DISTRACTOR_SENTENCES[int(j)] for j in mid_indices)
            tail = DISTRACTOR_SENTENCES[(i + 5) % len(DISTRACTOR_SENTENCES)]
            docs.append(f"{lead} {src_s} {mid} {dst_s} {tail}")
            labels.append(rel_y)

        t0 = time.perf_counter()
        h_doc, m_doc = encode_batched(tokenizer, text_model, docs, max_length=224, batch_size=4)
        y_doc = torch.tensor(labels, dtype=torch.long)
        print(f"  Encoded 32 long documents (shape={tuple(h_doc.shape)}) in {time.perf_counter() - t0:.2f}s", flush=True)

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "h_src": h_src, "m_src": m_src, "h_dst": h_dst, "m_dst": m_dst,
                "rel_labels": rel_labels, "h_doc": h_doc, "m_doc": m_doc, "y_doc": y_doc,
            }, cache_file)
            print(f"  Saved encoded tensor cache to {cache_file}", flush=True)

        del text_model
        gc.collect()

    s_res = run_short_suite(space, h_src, m_src, h_dst, m_dst, rel_labels, in_dim)
    l_res = run_long_suite(space, h_doc, m_doc, y_doc, in_dim)

    print("\n" + "=" * 80)
    print("QWEN 3.5 0.8B DYNAMIC CANTOR GATE SHIFT:")
    print(
        f"  PrimeRoPE+Gauss : short g={s_res['2_PrimeRoPE_DynGate+Gauss']['mean_gate']:.4f} | "
        f"long g={l_res['2_PrimeRoPE_DynGate+Gauss_Long']['mean_gate']:.4f}"
    )
    print(
        f"  FullChordal Cat : short g={s_res['3_PrimeCaterpillar_FullChordal']['mean_gate']:.4f} | "
        f"long g={l_res['3_PrimeCaterpillar_FullChordal_Long']['mean_gate']:.4f}"
    )
    print("=" * 80, flush=True)


if __name__ == "__main__":
    import os
    main(cache_path=os.environ.get("QWEN35_CACHE", ""))
