"""
Experiment 2: Learnable Cantor-Gate + Unit-Sphere Tangent Chordal Differential
==============================================================================

Evaluates two core differential upgrades to the Prime-Cantor Caterpillar
Pentachoron QKV architecture against Standard RoPE and v1 (4D pairwise):

1. Learnable Per-Head Cantor-vs-Linear Phase Differential Gate:
       phi_h(m) = (1 - g_h) * m + g_h * (S - 1) * psi_prime(m),  g_h = sigmoid(logit_h)
2. Per-Head Unit-Sphere Riemannian Tangent Chordal Differential (O(S * D_plane)):
       v_hat = normalize(W_lift(h)) in S^{Dh_plane - 1}
       u_bar = sum_n attn_{mn} * v_hat_n
       delta_tan = u_bar - <u_bar, v_hat_m> * v_hat_m   (orthogonal to v_hat_m)

Tests run on frozen `answerdotai/ModernBERT-base` (RoPE text encoder):
  [1] Short-sequence relational & token-preservation ablation (S=15, 32 pairs)
  [2] Sequence scaling & forward+backward latency (S=64, 128, 256, 512)
  [3] Long-context distant-anchor relational retrieval (S~192 tokens) +
      learned Cantor gate comparison (short vs long context)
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


RELATIONAL_PAIRS: List[Tuple[str, str, int]] = [
    # 0: Cause -> Effect
    ("Heavy rain poured steadily over the dry valley.", "The swollen river overflowed its muddy banks.", 0),
    ("A sudden spark ignited the dry pine needles.", "Thick smoke rose quickly above the forest ridge.", 0),
    ("Bitter winter wind swept across the shallow pond.", "A solid sheet of clear ice sealed the water.", 0),
    ("The engineer tightened the loose steel bolt.", "The rattling turbine frame became completely steady.", 0),
    ("Sunlight warmed the dark slate roof all afternoon.", "Heat radiated softly into the attic below.", 0),
    ("The baker added fresh yeast to warm dough.", "The soft loaf doubled in volume before baking.", 0),
    ("Strong ocean tides eroded the sandstone cliff.", "Smooth pebbles gathered along the narrow cove.", 0),
    ("A power surge tripped the basement breaker.", "Every overhead lamp in the hallway went dark.", 0),
    # 1: Physical -> Abstract Geometry
    ("Five rigid rods meet symmetrically at equal angles.", "A regular pentachoron encloses positive four-dimensional volume.", 1),
    ("The violinist plucked a taut string at rational nodes.", "Harmonic overtones resonate along orthogonal frequency axes.", 1),
    ("A soap film stretches tightly across a wire loop.", "Minimal surfaces equalize mean curvature at every point.", 1),
    ("A compass traces an exact arc across parchment.", "Rotational symmetry preserves distance under orthogonal transforms.", 1),
    ("Stacked triangular tiles interlock without leaving gaps.", "Simplicial complexes glue local tangent frames continuously.", 1),
    ("Light bends smoothly around a dense glass lens.", "Geodesic paths curve through a Riemannian metric tensor.", 1),
    ("A spinning gyroscope resists changes in its axis.", "Angular momentum aligns along a conserved directional vector.", 1),
    ("Nested wooden stairs step upward by shrinking thirds.", "The Cantor staircase rises monotonically across fractal gaps.", 1),
    # 2: Warm/Bright -> Cold/Dark Contrast
    ("Golden dawn illuminated the bustling coastal harbor.", "Silent midnight shadow covered the deserted pier.", 2),
    ("Glowing embers warmed the crowded mountain cabin.", "Freezing frost glazed the empty stone cellar.", 2),
    ("Bright summer laughter echoed across the sunlit meadow.", "Hushed autumn mist drifted over the quiet marsh.", 2),
    ("Radiant noon heat shimmered over the desert dunes.", "Crisp starlight chilled the barren polar plateau.", 2),
    ("Blazing torches lit the lively courtyard festival.", "Dim moonlight barely reached the locked vault.", 2),
    ("Warm tropical breezes rustled the vivid palm leaves.", "Icy northern gales howled through bare winter pines.", 2),
    ("Freshly brewed coffee steamed in the sunny kitchen.", "Cold melted snow pooled on the dark porch.", 2),
    ("Vibrant orange lanterns brightened the busy market.", "Pale silver fog obscured the silent alley.", 2),
    # 3: Part -> Whole Structure
    ("A single brass gear turns beside a tiny escapement.", "The antique pocket watch measures every passing hour.", 3),
    ("One carved limestone arch supports the side aisle.", "The vaulted gothic cathedral towers above the square.", 3),
    ("A lone copper coil spins inside a magnetic ring.", "The hydroelectric generator powers the entire city grid.", 3),
    ("Each thin cedar rib curves gently from the keel.", "The wooden schooner glides smoothly across open sea.", 3),
    ("A tiny silicon transistor switches current in nanoseconds.", "The modern microprocessor executes billions of instructions.", 3),
    ("One fibrous leaf vein carries water from the stem.", "The towering redwood canopy shades the forest floor.", 3),
    ("A single steel suspension cable anchors the deck.", "The long bridge spans the wide tidal strait.", 3),
    ("Each painted glass tile reflects a narrow beam.", "The grand Byzantine mosaic illuminates the dome.", 3),
]

DISTRACTOR_SENTENCES: List[str] = [
    "Archival ledgers from the municipal library document routine inventory audits across several administrative districts.",
    "Standard rail timetables adjust departure intervals slightly during seasonal maintenance along the regional corridor.",
    "Botanical surveys catalog common roadside grasses alongside soil moisture readings taken at midday.",
    "Public works crews repainted crosswalk markings and inspected drainage grates along the outer avenue.",
    "Warehouse supervisors reconciled shipping manifests with weekly pallet counts before closing the loading dock.",
    "Meteorological stations archive barometric readings every thirty minutes using calibrated digital sensors.",
    "Civic committees reviewed zoning permits and updated parking regulations near the central transit hub.",
    "Printing presses produced standard reference manuals on recycled stock for regional technical colleges.",
    "Harbor pilots logged routine vessel arrivals while tugboats shifted barges between outer berths.",
    "Telecommunications technicians verified fiber splice attenuation across standard underground junction boxes.",
    "Museum registrars photographed ceramic storage vessels and updated catalog labels in the basement vault.",
    "Agricultural extension offices published quarterly summaries covering irrigation schedules and grain storage.",
]


def _extract_gate_summary(model: nn.Module) -> str:
    if not hasattr(model, "segments"):
        return "n/a"
    seg_means = []
    for seg in model.segments:
        g = seg.rope.get_cantor_gates()
        if g is None:
            return "fixed 50/50"
        vals = [f"{v:.2f}" for v in g.detach().cpu().tolist()]
        seg_means.append("[" + ",".join(vals) + "]")
    return " | ".join(seg_means)


def _mean_gate(model: nn.Module) -> float:
    if not hasattr(model, "segments"):
        return float("nan")
    gs = [seg.rope.get_cantor_gates() for seg in model.segments]
    gs = [g for g in gs if g is not None]
    if not gs:
        return float("nan")
    return float(torch.stack(gs).mean().item())


def run_short_ablation(
    space: PrimeCantorSpace,
    h_src: torch.Tensor,
    m_src: torch.Tensor,
    h_dst: torch.Tensor,
    m_dst: torch.Tensor,
    rel_labels: torch.Tensor,
    in_dim: int,
) -> Dict[str, Dict]:
    print("\n" + "=" * 78)
    print("[1] SHORT-SEQUENCE RELATIONAL ABLATION (S=15, frozen ModernBERT-base)")
    print("=" * 78)

    train_idx = [i for i in range(len(rel_labels)) if (i % 8) < 6]
    val_idx = [i for i in range(len(rel_labels)) if (i % 8) >= 6]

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
        "2_PrimeRoPE_Gated+Gauss": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=False,
            learnable_cantor_gate=True, transport_mode="tangent_chordal",
        ),
        "3_Caterpillar_v1_4DPair": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            learnable_cantor_gate=False, transport_mode="pairwise_4d",
        ),
        "4_Caterpillar_v2_TanChord": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            learnable_cantor_gate=True, transport_mode="tangent_chordal",
        ),
    }

    reg_max = math.sqrt(5.0) / 96.0 * (2.5 ** 2)
    out_results: Dict[str, Dict] = {}

    for name, backbone in models.items():
        torch.manual_seed(123)
        rel_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model * 2),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 4),
        )
        tok_recon = nn.Linear(cfg.d_model, in_dim)
        params = list(backbone.parameters()) + list(rel_head.parameters()) + list(tok_recon.parameters())
        n_params = sum(p.numel() for p in backbone.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)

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
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
                grad_ok = False
            opt.step()

        train_sec = time.perf_counter() - t0
        backbone.eval()
        rel_head.eval()
        tok_recon.eval()
        with torch.no_grad():
            def eval_split(noise_std: float):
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

                vols, energies = [], []
                if "layer_metrics" in os_out:
                    vols = [float(m["volume"].item()) for m in os_out["layer_metrics"]]
                    energies = [float(m["chordal_energy"].item()) for m in os_out["layer_metrics"]]
                return acc, sep, div, fid, vols, energies

            c_acc, c_sep, c_div, c_fid, vols, energies = eval_split(0.0)
            n_acc, n_sep, _, n_fid, _, _ = eval_split(0.45)

        out_results[name] = {
            "params": n_params,
            "train_sec": train_sec,
            "grad_ok": grad_ok,
            "clean_acc": c_acc,
            "clean_sep": c_sep,
            "noisy_acc": n_acc,
            "noisy_sep": n_sep,
            "tok_fid": c_fid,
            "noisy_fid": n_fid,
            "token_div": c_div,
            "vols": vols,
            "mean_gate": _mean_gate(backbone),
        }

        vol_str = (
            " -> ".join(f"{100 * v / reg_max:.0f}%" for v in vols)
            if vols and any(v > 0 for v in vols)
            else "n/a"
        )
        en_str = (
            " -> ".join(f"{e:.3f}" for e in energies)
            if energies and any(e > 0 for e in energies)
            else "n/a"
        )
        print(
            f"\n  {name} ({n_params:,} params, {train_sec:.2f}s, grads_ok={grad_ok}):\n"
            f"    Val Clean : acc={c_acc*100:5.1f}% | dir_sep={c_sep:+.3f} | "
            f"tok_fid={c_fid:.3f} | div={c_div:.3f}\n"
            f"    Val Noisy : acc={n_acc*100:5.1f}% | dir_sep={n_sep:+.3f} | "
            f"tok_fid={n_fid:.3f} (sigma=0.45)\n"
            f"    Pentachoron V4 (% reg): {vol_str} | Chordal energy: {en_str}\n"
            f"    Cantor gates (seg 0..3): {_extract_gate_summary(backbone)}"
        )

    return out_results


def run_scaling_stress_test(space: PrimeCantorSpace, in_dim: int = 768) -> None:
    print("\n" + "=" * 78)
    print("[2] SEQUENCE SCALING & TANGENT ORTHOGONALITY STRESS TEST (S = 64..512)")
    print("=" * 78)

    cfg = PrimeCaterpillarConfig(
        in_dim=in_dim, d_model=128, num_heads=4, num_segments=4,
        simplex_dim=16, plane_multiplier=2, sigma_max=0.18, target_volume=0.06,
    )
    m_std = StandardRoPEBaseline(cfg)
    m_v1 = PrimeCaterpillarTransformer(
        cfg, space, use_gaussian=True, use_planar_pentachoron=True,
        learnable_cantor_gate=False, transport_mode="pairwise_4d",
    )
    m_v2 = PrimeCaterpillarTransformer(
        cfg, space, use_gaussian=True, use_planar_pentachoron=True,
        learnable_cantor_gate=True, transport_mode="tangent_chordal",
    )

    # Verify exact tangent orthogonality <delta_tan, v_hat> == 0
    with torch.no_grad():
        seg = m_v2.segments[0]
        h_test = torch.randn(2, 32, cfg.d_model)
        v_plane = seg.qkv_proj(h_test)[..., 3 * cfg.d_model:].view(
            2, 32, cfg.num_heads, seg.plane_head_dim
        ).transpose(1, 2)
        v_hat = F.normalize(v_plane, dim=-1, eps=1e-5)
        attn_rand = F.softmax(torch.randn(2, cfg.num_heads, 32, 32), dim=-1)
        u_bar = torch.matmul(attn_rand, v_hat)
        delta_tan = u_bar - (u_bar * v_hat).sum(dim=-1, keepdim=True) * v_hat
        max_orth_err = (delta_tan * v_hat).sum(dim=-1).abs().max().item()
    print(f"  Exact tangent orthogonality check max|<delta_tan, v_hat>| = {max_orth_err:.2e}")

    reg_max = math.sqrt(5.0) / 96.0 * (2.5 ** 2)
    print(f"  {'SeqLen':>6} | {'StdRoPE (ms)':>13} | {'v1 4D-Pair (ms)':>16} | {'v2 TanChord (ms)':>17} | {'v2 Speedup':>10} | {'v2 V4 (% reg)':>14}")
    print("  " + "-" * 88)

    for S in (64, 128, 256, 512):
        x = torch.randn(2, S, in_dim)
        mask = torch.ones(2, S, dtype=torch.long)

        def bench(model: nn.Module) -> Tuple[float, float]:
            model.train()
            model.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            out = model(x, mask)
            loss = out["hidden"].pow(2).mean() + out["volume_loss"]
            loss.backward()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            v4 = 0.0
            if "layer_metrics" in out:
                v4 = float(out["layer_metrics"][-1]["volume"].item())
            return dt_ms, v4

        t_std, _ = bench(m_std)
        t_v2, v4_v2 = bench(m_v2)

        if S <= 256:
            t_v1, _ = bench(m_v1)
            v1_str = f"{t_v1:13.1f} ms"
            sp_str = f"{t_v1 / t_v2:8.2f}x"
        else:
            # 4D tensor [2, 512, 512, 256] float32 = 536 MB per layer (~2.1 GB across 4 segments)
            v1_str = "   >2.1 GB (skip)"
            sp_str = "  O(S) win"

        print(
            f"  {S:6d} | {t_std:10.1f} ms | {v1_str:>16} | {t_v2:14.1f} ms | "
            f"{sp_str:>10} | {100 * v4_v2 / reg_max:12.1f}%"
        )


def run_long_context_retrieval(
    space: PrimeCantorSpace,
    tokenizer,
    encoder,
    in_dim: int,
) -> Dict[str, Dict]:
    print("\n" + "=" * 78)
    print("[3] LONG-CONTEXT DISTANT-ANCHOR DIRECTIONAL RETRIEVAL (S ~ 192 tokens)")
    print("=" * 78)

    # Construct 32 long documents (~180-192 tokens) where source anchor sits near the
    # beginning and destination anchor sits ~120 tokens later amid unrelated distractor prose.
    docs: List[str] = []
    labels: List[int] = []
    rng = np.random.default_rng(77)

    for i, (src_s, dst_s, rel_y) in enumerate(RELATIONAL_PAIRS):
        lead = DISTRACTOR_SENTENCES[i % len(DISTRACTOR_SENTENCES)]
        mid_indices = rng.choice(len(DISTRACTOR_SENTENCES), size=6, replace=False)
        mid = " ".join(DISTRACTOR_SENTENCES[int(j)] for j in mid_indices)
        tail = DISTRACTOR_SENTENCES[(i + 5) % len(DISTRACTOR_SENTENCES)]
        doc = f"{lead} {src_s} {mid} {dst_s} {tail}"
        docs.append(doc)
        labels.append(rel_y)

    t0 = time.perf_counter()
    tok = tokenizer(docs, padding=True, truncation=True, max_length=224, return_tensors="pt")
    with torch.no_grad():
        h_doc = encoder(**tok).last_hidden_state.float()
    m_doc = tok["attention_mask"]
    y_all = torch.tensor(labels, dtype=torch.long)
    print(f"  Encoded {len(docs)} long documents (shape={tuple(h_doc.shape)}) "
          f"in {time.perf_counter() - t0:.2f}s")

    train_idx = [i for i in range(len(docs)) if (i % 8) < 6]
    val_idx = [i for i in range(len(docs)) if (i % 8) >= 6]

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
        "2_Caterpillar_v2_Long": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True,
            learnable_cantor_gate=True, transport_mode="tangent_chordal",
        ),
    }

    reg_max = math.sqrt(5.0) / 96.0 * (2.5 ** 2)
    results: Dict[str, Dict] = {}

    for name, backbone in models.items():
        torch.manual_seed(321)
        # Split document into early-half vs late-half pooled representations so the model
        # must route & align distant anchors across ~120 distractor tokens to recover the relation.
        head = nn.Sequential(
            nn.LayerNorm(cfg.d_model * 2),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 4),
        )
        tok_recon = nn.Linear(cfg.d_model, in_dim)
        params = list(backbone.parameters()) + list(head.parameters()) + list(tok_recon.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)

        S = h_doc.shape[1]
        half = S // 2

        def split_delta(hidden: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            early = mean_pool(hidden[:, :half], mask[:, :half])
            late = mean_pool(hidden[:, half:], mask[:, half:])
            return late - early, early * late

        t_tr = time.perf_counter()
        backbone.train()
        head.train()
        tok_recon.train()
        for _ in range(35):
            opt.zero_grad()
            x_clean = h_doc[train_idx]
            x_in = x_clean + 0.08 * torch.randn_like(x_clean)
            m = m_doc[train_idx]
            y = y_all[train_idx]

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
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        tr_sec = time.perf_counter() - t_tr
        backbone.eval()
        head.eval()
        tok_recon.eval()
        with torch.no_grad():
            def eval_long(noise_std: float):
                torch.manual_seed(999)
                x_clean = h_doc[val_idx]
                x_in = x_clean + noise_std * torch.randn_like(x_clean)
                m = m_doc[val_idx]
                y = y_all[val_idx]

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
                vols = [float(lm["volume"].item()) for lm in out.get("layer_metrics", [])]
                return acc, sep, fid, div, vols

            c_acc, c_sep, c_fid, c_div, vols = eval_long(0.0)
            n_acc, n_sep, n_fid, _, _ = eval_long(0.45)

        results[name] = {
            "train_sec": tr_sec,
            "clean_acc": c_acc,
            "clean_sep": c_sep,
            "noisy_acc": n_acc,
            "noisy_sep": n_sep,
            "tok_fid": c_fid,
            "noisy_fid": n_fid,
            "div": c_div,
            "mean_gate": _mean_gate(backbone),
        }

        vol_str = (
            " -> ".join(f"{100 * v / reg_max:.0f}%" for v in vols)
            if vols and any(v > 0 for v in vols)
            else "n/a"
        )
        print(
            f"\n  {name} ({tr_sec:.2f}s):\n"
            f"    Val Clean : acc={c_acc*100:5.1f}% | dir_sep={c_sep:+.3f} | "
            f"tok_fid={c_fid:.3f} | div={c_div:.3f}\n"
            f"    Val Noisy : acc={n_acc*100:5.1f}% | dir_sep={n_sep:+.3f} | "
            f"tok_fid={n_fid:.3f} (sigma=0.45)\n"
            f"    Pentachoron V4 (% reg): {vol_str}\n"
            f"    Cantor gates (seg 0..3): {_extract_gate_summary(backbone)}"
        )

    return results


def main(encoder_name: str = "answerdotai/ModernBERT-base", max_prime: int = 100_000_000):
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(42)
    np.random.seed(42)

    print("Building Prime-Cantor space up to N =", f"{max_prime:,}...")
    space = PrimeCantorSpace(max_value=max_prime, staircase_levels=20)
    print(f"  pi({max_prime:,}) = {space.num_primes:,} primes (sieved in {space.sieve_seconds:.2f}s)")

    print(f"Loading pretrained RoPE encoder: {encoder_name}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    in_dim = int(encoder.config.hidden_size)
    print(f"  Loaded in {time.perf_counter() - t0:.2f}s (hidden_size={in_dim})")

    # Encode short pairs once
    def enc(texts: List[str]):
        tok = tokenizer(texts, padding=True, truncation=True, max_length=32, return_tensors="pt")
        with torch.no_grad():
            h = encoder(**tok).last_hidden_state.float()
        return h, tok["attention_mask"]

    h_src, m_src = enc([p[0] for p in RELATIONAL_PAIRS])
    h_dst, m_dst = enc([p[1] for p in RELATIONAL_PAIRS])
    rel_labels = torch.tensor([p[2] for p in RELATIONAL_PAIRS], dtype=torch.long)

    short_res = run_short_ablation(space, h_src, m_src, h_dst, m_dst, rel_labels, in_dim)
    run_scaling_stress_test(space, in_dim=in_dim)
    long_res = run_long_context_retrieval(space, tokenizer, encoder, in_dim)

    g_short = short_res["4_Caterpillar_v2_TanChord"]["mean_gate"]
    g_long = long_res["2_Caterpillar_v2_Long"]["mean_gate"]
    print("\n" + "=" * 78)
    print(f"LEARNED CANTOR GATE SHIFT: short (S=15) mean g = {g_short:.4f} | long (S~192) mean g = {g_long:.4f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
