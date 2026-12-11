"""Tests for packaging, namespace integrity, security, and side-effect-free imports."""

import importlib
import io
import os
from contextlib import redirect_stdout
import pytest
import torch


def test_geovocab2_train_submodules_importable():
    """geovocab2.train must stay a real package even if geofractal is installed."""
    import geovocab2.train as gv_train
    assert gv_train.__name__ == "geovocab2.train"
    assert hasattr(gv_train, "__path__")

    train_epoch = importlib.import_module("geovocab2.train.train_epoch")
    assert hasattr(train_epoch, "TrainEpoch")


def test_pretrained_vocab_no_import_side_effects(monkeypatch):
    """Importing pretrained_vocab must not print HF_TOKEN or log in automatically."""
    monkeypatch.setenv("HF_TOKEN", "hf_sentinel_secret_value_12345")
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod = importlib.import_module("geovocab2.pretrained_vocab")
        importlib.reload(mod)
    out = buf.getvalue()
    assert "hf_sentinel_secret_value_12345" not in out
    assert hasattr(mod, "login_hf")


def test_formula_exports_no_shadowing_or_duplicates():
    """geovocab2.shapes.formula must expose canonical einstein.SchwarzschildMetric cleanly."""
    import geovocab2.shapes.formula as formula_pkg
    from geovocab2.shapes.formula.symbolic.einstein import SchwarzschildMetric

    assert formula_pkg.SchwarzschildMetric is SchwarzschildMetric
    assert len(formula_pkg.__all__) == len(set(formula_pkg.__all__))


def test_scripts_and_converters_import_without_side_effects():
    """Utility and inference modules must import cleanly without running training or downloads."""
    for mod_name in [
        "geovocab2.train.utils.sd15_converter",
        "geovocab2.train.utils.sd15_diagnostic",
        "geovocab2.train.utils.convert_pt_to_ckpt",
        "geovocab2.train.utils.inference_sd15",
        "geovocab2.train.trainers.cantor_relational.inference",
        "geovocab2.train.trainers.vae.lyra_inference",
        "geovocab2.train.trainers.vae.lyra_xl_multimodal",
        "geovocab2.train.trainers.vae.lyra_xl",
        "geovocab2.train.trainers.vae.lyra",
        "geovocab2.train.trainers.cantor_relational.trainer",
    ]:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_previously_broken_model_imports_and_inits():
    """Models with previously broken imports/kwargs must instantiate cleanly."""
    from geovocab2.train.model.gate.alucard import AlucardFormulaBlock
    from geovocab2.train.model.blocks.cantor_transformer import (
        CantorTransformerBlock,
        CantorTransformerBlockConfig,
    )
    from geovocab2.train.model.relational.cantor_relational import (
        create_cantor_relational,
    )
    from geovocab2.train.model.encoder.frequency_encoder import PentaFreqEncoderV2

    gate = AlucardFormulaBlock()
    assert gate is not None

    bcfg = CantorTransformerBlockConfig(dim=64, num_heads=4, cantor_max_seq_len=16, cantor_local_window=8)
    block = CantorTransformerBlock(bcfg)
    x = torch.randn(2, 16, 64)
    y = block(x)
    assert y.shape == (2, 16, 64)

    rel = create_cantor_relational(dim=64, num_heads=4, num_blocks=1, seq_len=16, local_window=8)
    clip_in = torch.randn(2, 16, 64)
    t5_in = torch.randn(2, 16, 64)
    clip_out, t5_out = rel(clip_in, t5_in, return_both=True)
    assert clip_out.shape == (2, 16, 64)
    assert t5_out.shape == (2, 16, 64)

    enc = PentaFreqEncoderV2(input_dim=64)
    assert enc is not None
