"""Tests for stabilizers, proofs, attention, losses, models, and trainers."""

from pathlib import Path
import pytest
import torch
import torch.nn as nn


def test_pentachoron_stabilizer_metrics():
    """PentachoronStabilizer must compute valid positive normalized entropy and finite regularity."""
    from geovocab2.train.utils.pentachoron_stabilizer import PentachoronStabilizer

    verts = torch.randn(2, 5, 8)
    stabilized, metrics = PentachoronStabilizer.apply(verts)
    assert stabilized.shape == (2, 5, 8)
    assert metrics["gram_entropy"] >= 0.0
    assert torch.isfinite(torch.as_tensor(metrics["validity"])).all()
    assert torch.isfinite(torch.as_tensor(metrics["regularity"])).all()


def test_beatrix_rope_checkpoint_gradients():
    """Gradient checkpointing in beatrix_rope must not alias the loop variable."""
    from geovocab2.proofs.beatrix_rope import FractalBertConfig, FractalBert

    cfg = FractalBertConfig(
        vocab_size=32,
        hidden_size=32,
        num_layers=3,
        num_heads=4,
        seq_len=16,
        fusion_window=4,
    )
    model = FractalBert(cfg)
    input_ids = torch.randint(0, 32, (2, 12))
    cantor_coords = torch.linspace(0.0, 1.0, 12).unsqueeze(0).expand(2, -1)
    routes = torch.randint(0, 12, (12, 4))
    out = model(input_ids, cantor_coords, routes)
    out.sum().backward()

    # Every layer must receive non-zero gradients
    for idx, layer in enumerate(model.layers):
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())
        assert has_grad, f"Layer {idx} received no gradient under checkpointing"


def test_cantor_gelu_triton_cpu_fallback_and_strength_grad():
    """CantorGELU must run on CPU without Triton, avoid tanh overflow, and backprop to strength."""
    from geovocab2.proofs.cantor_gelu_triton import CantorGELU

    act = CantorGELU(init_strength=0.15)
    x = torch.tensor([-50.0, -1.0, 0.0, 1.0, 50.0], requires_grad=True)
    y = act(x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert act.strength.grad is not None and torch.isfinite(act.strength.grad).all()


def test_cantor_attention_plus_and_multiheaded_fusion():
    """CantorAttentionPlus must not mutate cached routes; CantorMultiheadFusion must mask safely."""
    from geovocab2.train.model.layers.attention.cantor_global_gpt_5 import (
        CantorAttentionPlus,
        CantorAttentionPlusConfig,
    )
    from geovocab2.train.model.layers.attention.cantor_multiheaded_fusion import (
        CantorFusionConfig,
        CantorMultiheadFusion,
    )

    cfg = CantorAttentionPlusConfig(dim=32, num_heads=4, local_window=4, max_seq_len=16)
    attn = CantorAttentionPlus(cfg)
    x1 = torch.randn(2, 12, 32)
    y1 = attn(x1)
    assert y1.shape == (2, 12, 32) and torch.isfinite(y1).all()
    # Second call with a different length must still work cleanly
    x2 = torch.randn(2, 8, 32)
    y2 = attn(x2)
    assert y2.shape == (2, 8, 32) and torch.isfinite(y2).all()

    fcfg = CantorFusionConfig(
        dim=32,
        num_heads=4,
        max_seq_len=16,
        fusion_window=4,
        use_torch_compile=False,
    )
    fusion = CantorMultiheadFusion(fcfg)
    q = torch.randn(2, 8, 32, requires_grad=True)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[0, :4] = True  # partial mask
    # row 1 is all-masked (False) -> must still return finite output without NaN!
    out_dict = fusion(q, mask=mask)
    out = out_dict["output"] if isinstance(out_dict, dict) else out_dict
    assert out.shape == (2, 8, 32) and torch.isfinite(out).all()
    out.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_all_five_geometric_losses():
    """All repaired loss modules must produce finite scalars and valid gradients."""
    from geovocab2.train.losses.geometric_diversity import BatchedGeometricDiversityLoss
    from geovocab2.train.losses.cayley_menger import CayleyMengerValidator
    from geovocab2.train.config.pentachoron_flow import PentachoronFlowConfig
    from geovocab2.train.losses.geometric_coalescence_loss import GeometricCoalescenceLoss
    from geovocab2.train.losses.beatrix_losses import ContrastiveGeometricLoss
    from geovocab2.train.losses.pure_geometric import PureGeometricLoss

    # 1. BatchedGeometricDiversityLoss (expects [B, L, D] geometric_stream)
    geo_stream = torch.randn(4, 6, 16, requires_grad=True)
    vols = torch.rand(4, 6) + 0.1
    labels = torch.tensor([0, 0, 1, 1])
    loss_div = BatchedGeometricDiversityLoss()(geo_stream, vols, labels)
    val = loss_div["total"] if isinstance(loss_div, dict) else loss_div
    assert torch.isfinite(val)

    # 2. CayleyMengerValidator (expects [B, L, 5, D])
    crystals_4d = torch.randn(2, 4, 5, 16, requires_grad=True)
    cm_val = CayleyMengerValidator(PentachoronFlowConfig())
    cm_out = cm_val.compute_loss(crystals_4d)
    val_cm = cm_out[0] if isinstance(cm_out, tuple) else (cm_out["loss"] if isinstance(cm_out, dict) else cm_out)
    assert torch.isfinite(val_cm).all()

    # 3. GeometricCoalescenceLoss
    coal = GeometricCoalescenceLoss(embed_dim=16, num_anchors=16, num_simplex_samples=4, num_distance_pairs=16)
    emb = torch.randn(2, 8, 16, requires_grad=True)
    cm_meas = torch.linspace(0.05, 0.95, 8).unsqueeze(0).expand(2, -1)
    cons = torch.ones(2, 8) * 0.5
    c_out = coal(emb, cm_meas, cons, current_lr=1e-4, baseline_lr=1e-3)
    assert torch.isfinite(c_out)

    # 4. ContrastiveGeometricLoss (beatrix_losses; expects 2D [N, D])
    cgl = ContrastiveGeometricLoss()
    emb_2d = torch.randn(8, 16, requires_grad=True)
    cm_2d = torch.linspace(0.05, 0.95, 8)
    simp_3d = torch.randn(8, 5, 16)
    b_out = cgl(emb_2d, cm_2d, simp_3d)
    val_b = b_out[0] if isinstance(b_out, tuple) else b_out
    assert torch.isfinite(val_b)

    # 5. PureGeometricLoss
    pgl = PureGeometricLoss()
    compat = torch.randn(4, 5, requires_grad=True)
    y = torch.tensor([0, 1, 2, 3])
    p_out = pgl(compat, y)
    val_p = p_out[0] if isinstance(p_out, tuple) else p_out
    assert torch.isfinite(val_p)


def test_vae_lyra_v1_and_v2_forward_and_loss():
    """Both vae_lyra (v1) and vae_lyra_v2 (v2) must run forward, partial decode, and loss cleanly."""
    from geovocab2.train.model.vae import vae_lyra, vae_lyra_v2

    # v1
    cfg1 = vae_lyra.MultiModalVAEConfig(
        modality_dims={"clip": 32, "t5": 48},
        latent_dim=32,
        seq_len=8,
        encoder_layers=1,
        decoder_layers=1,
        hidden_dim=32,
        fusion_strategy="cantor",
        fusion_heads=4,
    )
    m1 = vae_lyra.MultiModalVAE(cfg1)
    inp1 = {"clip": torch.randn(2, 8, 32), "t5": torch.randn(2, 8, 48)}
    recons1, mu1, logvar1 = m1(inp1)
    proj1 = m1.project_for_cross_modal(recons1)
    loss_fn1 = vae_lyra.MultiModalVAELoss()
    loss1, comps1 = loss_fn1(inp1, recons1, mu1, logvar1, projected_recons=proj1, return_components=True)
    assert torch.isfinite(loss1) and comps1["kl"].item() >= -1e-5
    loss1.backward()

    # v2 (variable sequence lengths + adaptive_cantor + partial modality input)
    cfg2 = vae_lyra_v2.MultiModalVAEConfig(
        modality_dims={"clip_l": 32, "t5_xl": 48},
        modality_seq_lens={"clip_l": 8, "t5_xl": 12},
        binding_config={"clip_l": {"t5_xl": 0.3}, "t5_xl": {}},
        latent_dim=32,
        seq_len=8,
        encoder_layers=1,
        decoder_layers=1,
        hidden_dim=32,
        fusion_strategy="adaptive_cantor",
        fusion_heads=4,
        cantor_depth=4,
        cantor_local_window=2,
    )
    m2 = vae_lyra_v2.MultiModalVAE(cfg2)
    inp2 = {"clip_l": torch.randn(2, 8, 32), "t5_xl": torch.randn(2, 12, 48)}
    recons2, mu2, logvar2, per_mus2 = m2(inp2)
    proj2 = m2.project_for_cross_modal(recons2)
    loss_fn2 = vae_lyra_v2.MultiModalVAELoss()
    loss2, comps2 = loss_fn2(
        inp2,
        recons2,
        mu2,
        logvar2,
        per_modality_mus=per_mus2,
        alphas=m2.get_fusion_params().get("alphas"),
        projected_recons=proj2,
        return_components=True,
    )
    assert torch.isfinite(loss2) and comps2["kl"].item() >= -1e-5
    loss2.backward()

    # Partial modality inference must work without KeyError
    with torch.no_grad():
        recons_partial, _, _, _ = m2({"clip_l": inp2["clip_l"]}, target_modalities=["clip_l"])
    assert "clip_l" in recons_partial


def test_cayley_chaos_loss_state_dict_roundtrip():
    """All 5 CayleyChaosLoss/PentachoronGeometricLoss modules must round-trip state_dict cleanly."""
    from geovocab2.train.model.core.david import CayleyChaosLoss as CCL1
    from geovocab2.train.model.core.david_v2 import CayleyChaosLoss as CCL2
    from geovocab2.train.model.core.geo_david_collective import CayleyChaosLoss as CCL3
    from geovocab2.train.model.collectives.geo_zephyr import CayleyChaosLoss as CCL4
    from geovocab2.train.model.cantorion.vit_beans_moe import PentachoronGeometricLoss

    anchors = torch.randn(4, 5, 16, requires_grad=True)
    for cls in (CCL1, CCL2, CCL3, CCL4):
        m = cls()
        val = m(anchors)
        assert torch.isfinite(val)
        sd = m.state_dict()
        m2 = cls()
        m2.load_state_dict(sd, strict=True)

    pgl = PentachoronGeometricLoss()
    sd = pgl.state_dict()
    pgl2 = PentachoronGeometricLoss()
    pgl2.load_state_dict(sd, strict=True)


def test_cantor_topological_vae_forward_and_backward():
    """CantorTopologicalVAE must encode/decode images cleanly without leaking original_image."""
    from geovocab2.train.model.vae.cantor_topological_vae import (
        CantorTopologicalVAE,
        GeometricVAELoss,
    )

    model = CantorTopologicalVAE(scales=[32, 64], input_channels=3, image_size=32)
    img = torch.randn(2, 3, 32, 32)
    recon, vertices_dict, latent_positions = model(img)
    assert recon.shape == img.shape and torch.isfinite(recon).all()

    loss_fn = GeometricVAELoss(scales=[32, 64], cantor_depth=4, use_lpips=False)
    total, _ = loss_fn(img, recon, vertices_dict, latent_positions)
    assert torch.isfinite(total)
    total.backward()


def test_train_epoch_and_classifier_resume(tmp_path: Path, monkeypatch):
    """TrainEpoch must accept checkpoint_dir=None, preserve checkpoint on resume, and share class centers."""
    from geovocab2.train.config.config_train_epoch import TrainEpochConfig
    from geovocab2.train.train_classifier import TrainSimpleClassifier

    monkeypatch.chdir(tmp_path)

    # Default checkpoint_dir=None must not crash
    cfg_none = TrainEpochConfig(
        name="classifier_none_dir",
        uid="t.cls.none",
        num_epochs=1,
        checkpoint_dir=None,
        device="cpu",
    )
    t_none = TrainSimpleClassifier(cfg_none)
    assert t_none.checkpoint_dir.exists()

    # Shared class centers + save/load/resume
    cfg = TrainEpochConfig(
        name="classifier_resume",
        uid="t.cls.resume",
        num_epochs=2,
        learning_rate=1e-2,
        log_interval=100,
        val_interval=1,
        save_best=True,
        save_interval=None,
        checkpoint_dir=str(tmp_path / "ckpt"),
        device="cpu",
    )
    trainer = TrainSimpleClassifier(cfg)
    trainer.num_samples = 100
    summary = trainer.train()
    assert summary["best_checkpoint"] is not None
    # With shared centers, validation accuracy should be well above random 20%
    _, val_loader, _ = trainer.get_datasets()
    val_metrics = trainer.validate(val_loader)
    assert val_metrics["accuracy"] > 0.5

    # Resume into a fresh trainer instance and verify weights/epoch are preserved
    trainer2 = TrainSimpleClassifier(cfg)
    trainer2.num_samples = 100
    trainer2.load_checkpoint(summary["best_checkpoint"])
    loaded_epoch = trainer2.current_epoch
    assert loaded_epoch >= 1
    summary2 = trainer2.train(num_epochs=loaded_epoch + 1)
    assert trainer2.current_epoch == loaded_epoch
    assert summary2["final_train_loss"] is not None
