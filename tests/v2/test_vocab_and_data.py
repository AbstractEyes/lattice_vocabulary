"""Tests for geometric vocab, vocab bank, trained vocab, trie, teacher extract, and prompt pipelines."""

import numpy as np
import pytest
import torch


class _DummyVocab:
    """Minimal concrete GeometricVocab subclass for deterministic unit tests."""

    @staticmethod
    def build(n_tokens: int = 16, dim: int = 8):
        from geovocab.geometric_vocab import GeometricVocab

        class DummyGeometricVocab(GeometricVocab):
            def __init__(self, d):
                super().__init__(d)
                self.repo_id = "dummy/repo"
                self._id_to_pooled = {}

            def add_token(self, tok: str, tid: int, crystal: np.ndarray, pooled_override=None):
                self._token_to_id[tok] = tid
                self._id_to_token[tid] = tok
                self._id_to_vec[tid] = crystal.astype(np.float32)
                self._valid_token_ids.add(tid)
                self._id_to_volume[tid] = 1.0
                if pooled_override is not None:
                    self._id_to_pooled[tid] = pooled_override.astype(np.float32)
                self._invalidate_caches()

            def pooled(self, token_or_id, method: str = "mean"):
                tid = token_or_id if isinstance(token_or_id, int) else self._token_to_id.get(token_or_id)
                if tid is not None and tid in self._id_to_pooled:
                    return self._id_to_pooled[tid]
                return super().pooled(token_or_id, method=method)

            def encode(self, token: str, *, return_id: bool = False):
                tid = self._token_to_id[token]
                return (self._id_to_vec[tid], tid) if return_id else self._id_to_vec[tid]

            def get_score(self, token_or_id) -> float:
                return 1.0

        rng = np.random.default_rng(7)
        v = DummyGeometricVocab(dim)
        for i in range(n_tokens):
            center = rng.standard_normal(dim).astype(np.float32)
            raw = center[None, :] + 0.1 * rng.standard_normal((5, dim)).astype(np.float32)
            centered = raw - raw.mean(axis=0, keepdims=True)
            v.add_token(f"tok_{i}", i, centered, pooled_override=center)
        return v


def test_geometric_vocab_spatial_index_and_pool_types():
    """SpatialIndex, cosine/l1dot consistency, _dense_dirty, and combination/wordnet pool_type must work."""
    vocab = _DummyVocab.build(n_tokens=16, dim=8)

    # Spatial search & fast search must work without AttributeError
    sims = vocab.find_similar_tokens("tok_0", k=5, min_similarity=-1.0)
    assert len(sims) == 5

    vocab.set_similarity_mode("cosine")
    fast_sims = vocab.find_similar_tokens_fast("tok_0", k=5, min_similarity=-1.0)
    assert len(fast_sims) == 5
    # Top neighbor score in cosine mode must match self.similarity()
    top_tok, top_score = fast_sims[0]
    assert abs(top_score - vocab.similarity("tok_0", top_tok)) < 1e-4

    # Default crystal creation with combination and wordnet pool types must not raise ValueError
    vocab.add_token("a", 100, np.ones((5, 8), dtype=np.float32))
    vocab.add_token("b", 101, np.full((5, 8), 2.0, dtype=np.float32))
    for pool_type in ("combination", "wordnet", "unicode"):
        cfg = {
            "dim": 8,
            "pool_type": pool_type,
            "additional_definitions": ["ab"],
            "data": {"token": "ab", "token_id": 200},
            "helpers": vocab._helpers(),
        }
        crystal = vocab._default_create_crystal(cfg, vocab._default_unicode_callback)
        assert crystal.shape == (5, 8) and np.isfinite(crystal).all()


def test_vocab_device_bank_cpu_and_sharded_nearest():
    """VocabDeviceBank must preserve pre-centering pooled centroids and run sharded nearest on CPU."""
    from geovocab.vocab_bank import VocabDeviceBank

    vocab = _DummyVocab.build(n_tokens=16, dim=8)
    bank = VocabDeviceBank.from_pretrained(vocab, name="test_bank", store="full", pinned_cpu=True)

    # Pooled vectors must not be collapsed to zero
    assert torch.linalg.norm(bank._cpu_pooled, dim=-1).min().item() > 1e-3

    q = vocab.pooled("tok_3")
    idx, vals, toks = bank.nearest(q, k=3, device="cpu")
    assert toks[0][0] == "tok_3"

    idx_s, vals_s, toks_s = bank.nearest_sharded(q, devices=["cpu", "cpu"], k=3)
    assert toks_s[0][0] == "tok_3"
    assert torch.allclose(vals, vals_s, atol=1e-5)


def test_trained_vocab_snapshot_and_loader():
    """UsedVocabSnapshot and EfficientVocabLoader must record and replay transforms."""
    from geovocab.trained_vocab import (
        UsedVocabSnapshot,
        export_used_vocab,
        EfficientVocabLoader,
    )

    vocab = _DummyVocab.build(n_tokens=4, dim=8)
    snap = UsedVocabSnapshot(vocab)
    base0 = vocab.embedding(0)
    shifted0 = base0 + 0.5
    snap.record_token_use("tok_0", 0, shifted0, role="anchor")
    snap.record_token_use("tok_1", 1, vocab.embedding(1), role="context")

    exported = export_used_vocab(snap)
    loader = EfficientVocabLoader("unused", base_vocab=vocab, snapshot_data=exported)
    reconstructed = loader.get_crystal(0)
    assert reconstructed.shape == (5, 8)
    assert np.allclose(reconstructed, shifted0, atol=1e-2)


def test_lexical_trie_fuzzy_search():
    """LexicalTrie.fuzzy_search must find words longer than max_distance."""
    from geovocab2.data.trie import LexicalTrie

    trie = LexicalTrie()
    for i, word in enumerate(["pentachoron", "pentachora", "simplex", "cantor", "lattice"]):
        trie.insert(word, i, i)

    matches = trie.fuzzy_search("pentachoron", max_distance=2)
    found = {w: d for w, _, d in matches}
    assert found.get("pentachoron") == 0
    assert found.get("pentachora") == 2
    assert "lattice" not in found


def test_extraction_schema_and_prompt_pipelines():
    """ExtractionSchema, BulkCaptions, SynthesisSystem, CharacterGenerator, and BooruSynthesizer must work."""
    from geovocab2.data.teacher.extract import ExtractionSchema
    from geovocab2.data.prompt.bulk_caption_data import BulkCaptions
    from geovocab2.data.prompt.symbolic_tree import SynthesisSystem
    from geovocab2.data.prompt.character_generator import CleanCharacterGenerator
    from geovocab2.data.prompt.booru_synthesizer import BooruSynthesizer

    schema = ExtractionSchema(batch_size=16, target_layers=["mid"])
    assert schema.batch_size == 16 and schema.target_layers == ["mid"]

    rendered = BulkCaptions.render_symbolic_template(advanced=False)
    assert isinstance(rendered, str) and len(rendered) > 0
    assert "unknown" not in rendered.lower()

    synth = SynthesisSystem(seed=42)
    sample = synth.synthesize(complexity=3)
    assert isinstance(sample["text"], str) and len(sample["text"]) > 0
    assert synth.rule_engine.is_blacklisted("scene.object_view.object_left", "scene.object_view.object_left")

    cg = CleanCharacterGenerator(seed=42)
    char_caption = cg.simple_character()
    assert "wearing" in char_caption

    from geovocab2.data.prompt.booru_synthesizer import BooruConfig, BooruSynthesizer
    bs = BooruSynthesizer(BooruConfig(seed=42))
    batch = bs.generate_batch(count=5, deduplicate=True, max_attempts=50)
    assert len(batch) == 5
