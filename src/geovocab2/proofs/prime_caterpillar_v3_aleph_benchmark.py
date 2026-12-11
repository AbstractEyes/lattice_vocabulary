"""
Experiment 3: Full Unit-Sphere Chordal Differential + Aleph Address Signaling
=============================================================================

Compares four QKV designs on frozen `answerdotai/ModernBERT-base` across both
short relational pairs (S=15) and long-context distant-anchor documents (S~165):

  1. StandardRoPEBaseline      - Standard geometric RoPE control
  2. v2_Tangent                - Unit-sphere tangent projection (amp sin(theta)) + static gate
  3. v3_FullChordal+DynGate    - Full unit-sphere chordal differential (amp 2*sin(theta/2),
                                 zero blind spot at theta=pi) + context-conditioned Cantor gate
  4. v3_AlephSignaled          - Full chordal + closed-form signed Aleph Address
                                 (AbstractPhil/alephlm-0: u_k = cos(x, a_k)/tau,
                                 w_k = sinh(u_k) / sum_j cosh(u_j) in (-1, 1)) signaling:
                                   * w_0: signed tangent rotation dispatch
                                   * w_1: signed antipodal chordal opposition dispatch
                                   * w_2: signed pentachoron frame dispatch
                                   * w_3, w_4: per-token signed Cantor-vs-linear RoPE warp

Also runs alephlm-0's causal diagnostics:
  - Bit-exact null-path assertion at init: max|out(ON) - out(OFF)| == 0.0 (fp32)
  - Anchor angular drift from init (radians)
  - Signed inhibitory polarity fraction (P(w_k < 0)) & mean |w_k|
  - Post-training causal toggle gauge: ON vs OFF (Delta = ON - OFF)
"""

from __future__ import annotations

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
    """Give Aleph anchors/gates and Cantor phase gates no_decay + 3x LR so routing wakes cleanly."""
    fast_params = []
    regular_params = []
    for name, p in backbone.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("aleph", "cantor_gate", "ctx_gate_proj")):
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


def verify_bit_exact_null_path(model: PrimeCaterpillarTransformer, in_dim: int) -> float:
    """Assert alephlm-0 invariant: at init, dispatch ON == dispatch OFF bit-exactly in fp32."""
    model.eval()
    torch.manual_seed(7)
    x = torch.randn(2, 16, in_dim)
    m = torch.ones(2, 16, dtype=torch.long)
    with torch.no_grad():
        model.set_aleph_dispatch(True)
        out_on = model(x, m)["hidden"]
        model.set_aleph_dispatch(False)
        out_off = model(x, m)["hidden"]
        model.set_aleph_dispatch(True)
    max_diff = (out_on - out_off).abs().max().item()
    assert max_diff == 0.0, f"Bit-exact null path violated at init: max_diff={max_diff}"
    return max_diff


def format_metrics_summary(layer_metrics: List[Dict[str, torch.Tensor]], reg_max: float) -> Tuple[str, str, str]:
    vols = [float(m["volume"].item()) for m in layer_metrics if "volume" in m]
    vol_str = " -> ".join(f"{100 * v / reg_max:.0f}%" for v in vols) if vols and any(v > 0 for v in vols) else "n/a"

    gate_parts = []
    for m in layer_metrics:
        if "cantor_gates" in m:
            g = m["cantor_gates"].cpu().tolist()
            gate_parts.append("[" + ",".join(f"{v:.2f}" for v in g) + "]")
    gate_str = " | ".join(gate_parts) if gate_parts else "n/a"

    if layer_metrics and "aleph_drift_rad" in layer_metrics[0]:
        drifts = [float(m["aleph_drift_rad"].item()) for m in layer_metrics]
        abs_w = float(np.mean([float(m["aleph_abs_w"].item()) for m in layer_metrics]))
        neg_f = float(np.mean([float(m["aleph_neg_frac"].item()) for m in layer_metrics]))
        aleph_str = (
            f"drift={np.mean(drifts):.3f} rad ({' / '.join(f'{d:.2f}' for d in drifts)}) | "
            f"mean|w|={abs_w:.3f} | inhib(w<0)={neg_f*100:.1f}%"
        )
    else:
        aleph_str = "n/a"
    return vol_str, gate_str, aleph_str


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
    print("[1] SHORT-SEQUENCE SUITE (S=15, ModernBERT-base): Tangent vs Full Chordal vs Aleph")
    print("=" * 80)

    train_idx = [i for i in range(len(rel_labels)) if (i % 8) < 6]
    val_idx = [i for i in range(len(rel_labels)) if (i % 8) >= 6]

    cfg = PrimeCaterpillarConfig(
        in_dim=in_dim, d_model=128, num_heads=4, num_segments=4,
        simplex_dim=16, plane_multiplier=2, sigma_max=0.18, target_volume=0.06,
    )

    aleph_model = PrimeCaterpillarTransformer(
        cfg, space, use_gaussian=True, use_planar_pentachoron=True,
        learnable_cantor_gate=True, transport_mode="full_chordal",
        use_aleph_signaling=True, aleph_tau=0.25,
    )
    null_diff = verify_bit_exact_null_path(aleph_model, in_dim)
    print(f"  Aleph bit-exact null-path assertion at init: max|ON - OFF| = {null_diff:.1e} (PASSED)")

    models = {
        "1_StdRoPE_Baseline": StandardRoPEBaseline(cfg),
        "2_v2_Tangent_Static": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            learnable_cantor_gate=True, transport_mode="tangent_chordal",
        ),
        "3_v3_FullChordal+DynGate": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            dynamic_cantor_gate=True, transport_mode="full_chordal",
        ),
        "4_v3_AlephSignaled": aleph_model,
    }

    reg_max = math.sqrt(5.0) / 96.0 * (2.5 ** 2)
    results: Dict[str, Dict] = {}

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
            s_in = s_clean + 0.08 * torch.randn_like(s_clean)
            d_in = d_clean + 0.08 * torch.randn_like(d_clean)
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
                delta_n = F.normalize(delta, dim=-1)

                acc = (rel_head(torch.cat([delta, ps * pd], dim=-1)).argmax(dim=-1) == y).float().mean().item()
                sim = delta_n @ delta_n.T
                same = (y[:, None] == y[None, :]).float()
                eye = torch.eye(len(val_idx))
                pos_cos = (sim * (same - eye)).sum() / (same - eye).sum().clamp_min(1.0)
                neg_cos = (sim * (1.0 - same)).sum() / (1.0 - same).sum().clamp_min(1.0)
                sep = (pos_cos - neg_cos).item()
                div = token_directional_diversity(os_out["hidden"], ms)

                rec_s = F.normalize(tok_recon(os_out["hidden"]), dim=-1)
                tgt_s = F.normalize(s_clean, dim=-1)
                fid = ((rec_s * tgt_s).sum(dim=-1) * ms.float()).sum().item() / ms.float().sum().item()
                return acc, sep, div, fid, os_out.get("layer_metrics", [])

        c_acc, c_sep, c_div, c_fid, lm = evaluate(0.0)
        n_acc, n_sep, _, n_fid, _ = evaluate(0.45)
        vol_str, gate_str, aleph_str = format_metrics_summary(lm, reg_max)

        print(
            f"\n  {name} ({n_params:,} params, {train_sec:.2f}s, grads_ok={grad_ok}):\n"
            f"    Val Clean : acc={c_acc*100:5.1f}% | dir_sep={c_sep:+.3f} | tok_fid={c_fid:.3f} | div={c_div:.3f}\n"
            f"    Val Noisy : acc={n_acc*100:5.1f}% | dir_sep={n_sep:+.3f} | tok_fid={n_fid:.3f} (sigma=0.45)\n"
            f"    Pentachoron V4 (% reg): {vol_str}\n"
            f"    Cantor gates (seg 0..3): {gate_str}"
        )

        toggle_info = {}
        if getattr(backbone, "use_aleph_signaling", False):
            print(f"    Aleph telemetry        : {aleph_str}")
            backbone.set_aleph_dispatch(False)
            off_acc, off_sep, off_div, off_fid, _ = evaluate(0.0)
            off_n_acc, off_n_sep, _, off_n_fid, _ = evaluate(0.45)
            backbone.set_aleph_dispatch(True)
            print(
                f"    Aleph Toggle OFF (causal): Clean acc={off_acc*100:5.1f}% (d={c_acc-off_acc:+.1%}) | "
                f"dir_sep={off_sep:+.3f} (d={c_sep-off_sep:+.3f}) | tok_fid={off_fid:.3f} (d={c_fid-off_fid:+.3f})\n"
                f"                               Noisy acc={off_n_acc*100:5.1f}% (d={n_acc-off_n_acc:+.1%}) | "
                f"dir_sep={off_n_sep:+.3f} (d={n_sep-off_n_sep:+.3f})"
            )
            toggle_info = {
                "off_clean_acc": off_acc,
                "off_clean_sep": off_sep,
                "off_clean_fid": off_fid,
                "off_noisy_sep": off_n_sep,
            }

        mean_g = float(np.mean([m["cantor_gates"].mean().item() for m in lm if "cantor_gates" in m])) if lm else float("nan")
        results[name] = {
            "clean_acc": c_acc, "clean_sep": c_sep, "noisy_acc": n_acc, "noisy_sep": n_sep,
            "tok_fid": c_fid, "noisy_fid": n_fid, "div": c_div, "mean_gate": mean_g,
            "toggle": toggle_info,
        }

    return results


def run_long_suite(
    space: PrimeCantorSpace,
    tokenizer,
    encoder,
    in_dim: int,
) -> Dict[str, Dict]:
    print("\n" + "=" * 80)
    print("[2] LONG-CONTEXT DISTANT-ANCHOR SUITE (S ~ 165 tokens): Chordal vs Aleph")
    print("=" * 80)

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
    tok = tokenizer(docs, padding=True, truncation=True, max_length=224, return_tensors="pt")
    with torch.no_grad():
        h_doc = encoder(**tok).last_hidden_state.float()
    m_doc = tok["attention_mask"]
    y_all = torch.tensor(labels, dtype=torch.long)
    print(f"  Encoded {len(docs)} long documents (shape={tuple(h_doc.shape)}) in {time.perf_counter() - t0:.2f}s")

    train_idx = [i for i in range(len(docs)) if (i % 8) < 6]
    val_idx = [i for i in range(len(docs)) if (i % 8) >= 6]

    cfg = PrimeCaterpillarConfig(
        in_dim=in_dim, d_model=128, num_heads=4, num_segments=4,
        simplex_dim=16, plane_multiplier=2, sigma_max=0.18, target_volume=0.06,
    )

    models = {
        "1_StdRoPE_Long": StandardRoPEBaseline(cfg),
        "2_v3_FullChordal_Long": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            dynamic_cantor_gate=True, transport_mode="full_chordal",
        ),
        "3_v3_AlephSignaled_Long": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            learnable_cantor_gate=True, transport_mode="full_chordal",
            use_aleph_signaling=True, aleph_tau=0.25,
        ),
    }

    reg_max = math.sqrt(5.0) / 96.0 * (2.5 ** 2)
    S = h_doc.shape[1]
    half = S // 2
    results: Dict[str, Dict] = {}

    def split_delta(hidden: torch.Tensor, mask: torch.Tensor):
        early = mean_pool(hidden[:, :half], mask[:, :half])
        late = mean_pool(hidden[:, half:], mask[:, half:])
        return late - early, early * late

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

        t_tr = time.perf_counter()
        backbone.train()
        head.train()
        tok_recon.train()
        for _ in range(40):
            opt.zero_grad()
            x_clean = h_doc[train_idx]
            x_in = x_clean + 0.08 * torch.randn_like(x_clean)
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

        tr_sec = time.perf_counter() - t_tr
        backbone.eval()
        head.eval()
        tok_recon.eval()

        def eval_long(noise_std: float):
            with torch.no_grad():
                torch.manual_seed(999)
                x_clean = h_doc[val_idx]
                x_in = x_clean + noise_std * torch.randn_like(x_clean)
                m, y = m_doc[val_idx], y_all[val_idx]

                out = backbone(x_in, m)
                delta, prod = split_delta(out["hidden"], m)
                delta_n = F.normalize(delta, dim=-1)
                acc = (head(torch.cat([delta, prod], dim=-1)).argmax(dim=-1) == y).float().mean().item()

                sim = delta_n @ delta_n.T
                same = (y[:, None] == y[None, :]).float()
                eye = torch.eye(len(val_idx))
                pos_cos = (sim * (same - eye)).sum() / (same - eye).sum().clamp_min(1.0)
                neg_cos = (sim * (1.0 - same)).sum() / (1.0 - same).sum().clamp_min(1.0)
                sep = (pos_cos - neg_cos).item()

                rec = F.normalize(tok_recon(out["hidden"]), dim=-1)
                tgt = F.normalize(x_clean, dim=-1)
                fid = ((rec * tgt).sum(dim=-1) * m.float()).sum().item() / m.float().sum().item()
                div = token_directional_diversity(out["hidden"], m)
                return acc, sep, fid, div, out.get("layer_metrics", [])

        c_acc, c_sep, c_fid, c_div, lm = eval_long(0.0)
        n_acc, n_sep, n_fid, _, _ = eval_long(0.45)
        vol_str, gate_str, aleph_str = format_metrics_summary(lm, reg_max)

        print(
            f"\n  {name} ({tr_sec:.2f}s):\n"
            f"    Val Clean : acc={c_acc*100:5.1f}% | dir_sep={c_sep:+.3f} | tok_fid={c_fid:.3f} | div={c_div:.3f}\n"
            f"    Val Noisy : acc={n_acc*100:5.1f}% | dir_sep={n_sep:+.3f} | tok_fid={n_fid:.3f} (sigma=0.45)\n"
            f"    Pentachoron V4 (% reg): {vol_str}\n"
            f"    Cantor gates (seg 0..3): {gate_str}"
        )

        if getattr(backbone, "use_aleph_signaling", False):
            print(f"    Aleph telemetry        : {aleph_str}")
            backbone.set_aleph_dispatch(False)
            off_acc, off_sep, off_fid, _, _ = eval_long(0.0)
            off_n_acc, off_n_sep, _, _, _ = eval_long(0.45)
            backbone.set_aleph_dispatch(True)
            print(
                f"    Aleph Toggle OFF (causal): Clean acc={off_acc*100:5.1f}% (d={c_acc-off_acc:+.1%}) | "
                f"dir_sep={off_sep:+.3f} (d={c_sep-off_sep:+.3f}) | tok_fid={off_fid:.3f} (d={c_fid-off_fid:+.3f})\n"
                f"                               Noisy acc={off_n_acc*100:5.1f}% (d={n_acc-off_n_acc:+.1%}) | "
                f"dir_sep={off_n_sep:+.3f} (d={n_sep-off_n_sep:+.3f})"
            )

        mean_g = float(np.mean([m["cantor_gates"].mean().item() for m in lm if "cantor_gates" in m])) if lm else float("nan")
        results[name] = {
            "clean_acc": c_acc, "clean_sep": c_sep, "noisy_acc": n_acc, "noisy_sep": n_sep,
            "tok_fid": c_fid, "div": c_div, "mean_gate": mean_g,
        }

    return results


def main(encoder_name: str = "answerdotai/ModernBERT-base", max_prime: int = 100_000_000):
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(42)
    np.random.seed(42)

    print(f"Building Prime-Cantor space up to N = {max_prime:,}...")
    space = PrimeCantorSpace(max_value=max_prime, staircase_levels=20)
    print(f"  pi({max_prime:,}) = {space.num_primes:,} primes ({space.sieve_seconds:.2f}s)")

    print(f"Loading pretrained RoPE encoder: {encoder_name}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    in_dim = int(encoder.config.hidden_size)
    print(f"  Loaded in {time.perf_counter() - t0:.2f}s (hidden_size={in_dim})")

    def enc(texts: List[str]):
        tok = tokenizer(texts, padding=True, truncation=True, max_length=32, return_tensors="pt")
        with torch.no_grad():
            h = encoder(**tok).last_hidden_state.float()
        return h, tok["attention_mask"]

    h_src, m_src = enc([p[0] for p in RELATIONAL_PAIRS])
    h_dst, m_dst = enc([p[1] for p in RELATIONAL_PAIRS])
    rel_labels = torch.tensor([p[2] for p in RELATIONAL_PAIRS], dtype=torch.long)

    s_res = run_short_suite(space, h_src, m_src, h_dst, m_dst, rel_labels, in_dim)
    l_res = run_long_suite(space, tokenizer, encoder, in_dim)

    print("\n" + "=" * 80)
    print("DYNAMIC / ALEPH CANTOR GATE ADAPTATION (Short S=15 vs Long S~165):")
    print(f"  FullChordal+DynGate : short g={s_res['3_v3_FullChordal+DynGate']['mean_gate']:.4f} | "
          f"long g={l_res['2_v3_FullChordal_Long']['mean_gate']:.4f}")
    print(f"  AlephSignaled       : short g={s_res['4_v3_AlephSignaled']['mean_gate']:.4f} | "
          f"long g={l_res['3_v3_AlephSignaled_Long']['mean_gate']:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
