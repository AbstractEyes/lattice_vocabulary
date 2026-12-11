"""Tests for shapes, factories, formulas, and fusion modules."""

import math
import numpy as np
import pytest
import torch


def test_simplex_factory_exact_and_higher_dims():
    """SimplexFactory must succeed for embed_dim == k and embed_dim > k in NumPy & PyTorch."""
    from geovocab2.shapes.factory import SimplexFactory
    from geovocab2.shapes.formula.engineering.simplex import _stable_simplex_volume

    for k, dim in [(2, 2), (3, 3), (4, 4), (4, 16)]:
        for method in ("regular", "random"):
            factory = SimplexFactory(k=k, embed_dim=dim, method=method, seed=42)
            for backend in ("numpy", "torch"):
                verts = factory.build(backend=backend, validate=True)
                assert tuple(verts.shape) == (k + 1, dim)
                vt = torch.as_tensor(verts, dtype=torch.float64)
                vol, _ = _stable_simplex_volume(vt.unsqueeze(0))
                assert torch.isfinite(vol).all()
                assert float(vol.item()) > 1e-6

                if method == "regular":
                    diffs = vt.unsqueeze(1) - vt.unsqueeze(0)
                    dists = torch.linalg.norm(diffs, dim=-1)
                    triu = dists[torch.triu(torch.ones(k + 1, k + 1, dtype=torch.bool), diagonal=1)]
                    assert torch.allclose(triu, triu[0].expand_as(triu), atol=1e-4)


def test_cantor_route_factory_all_modes_and_overflow_safety():
    """CantorRouteFactory must support 1D/2D modes, 5D pairing without overflow, and monotone staircase."""
    from geovocab2.shapes.factory.cantor_route_factory import (
        CantorRouteFactory,
        RouteMode,
        SimplexConfig,
    )

    sc = SimplexConfig(k_simplex=4)
    # 1D STAIRCASE
    for backend in ("numpy", "torch"):
        f1 = CantorRouteFactory(shape=(16,), mode=RouteMode.STAIRCASE, simplex_config=sc)
        out1 = f1.build(backend=backend, validate=True)
        assert tuple(out1.shape) == (16,)

    # 2D across STAIRCASE, NORMALIZED, FINGERPRINT, BINARY
    for mode in (RouteMode.STAIRCASE, RouteMode.NORMALIZED, RouteMode.FINGERPRINT, RouteMode.BINARY):
        for backend in ("numpy", "torch"):
            f = CantorRouteFactory(shape=(4, 4), mode=mode, simplex_config=sc)
            out = f.build(backend=backend, validate=True)
            assert tuple(out.shape) == (4, 4)

    # 5D pairing (NORMALIZED) must not overflow int64
    f5 = CantorRouteFactory(shape=(2, 2, 2, 2, 2), mode=RouteMode.NORMALIZED)
    r5 = f5.build(backend="torch", validate=True)
    assert torch.isfinite(r5).all()
    assert r5.min() >= 0.0 and r5.max() <= 1.0

    # Staircase must be monotonic on [0, 1] and fp16-safe
    fs = CantorRouteFactory(shape=(65,), mode=RouteMode.STAIRCASE, simplex_config=sc)
    s_np = fs.build(backend="numpy", validate=True)
    assert np.all(np.diff(s_np) >= -1e-6)
    s_pt = fs.build(backend="torch", dtype=torch.float16, validate=True)
    assert torch.isfinite(s_pt).all()


def test_simple_shape_factory_and_volume_estimator():
    """SimpleShapeFactory must honor cube resolution, pyramid resolution 4..8, and exact cylinder/cone radii."""
    from geovocab2.shapes.factory.shape_factory import SimpleShapeFactory
    from geovocab2.shapes.formula.validation.shape_validation import ShapeVolumeEstimator

    # Cube resolution honored (resolution >= 4)
    c4 = SimpleShapeFactory("cube", embed_dim=3, resolution=4).build(backend="numpy")
    c6 = SimpleShapeFactory("cube", embed_dim=3, resolution=6).build(backend="numpy")
    assert c6.shape[0] > c4.shape[0]

    # Pyramid works for resolution 4..8 without crashing
    for res in (4, 5, 6, 8):
        pyr = SimpleShapeFactory("pyramid", embed_dim=3, resolution=res).build(backend="numpy")
        assert pyr.shape == (res, 3) and np.isfinite(pyr).all()

    # Cylinder max radius == 1.0 (not sqrt(2)) and volume matches pi * r^2 * h
    cyl = SimpleShapeFactory("cylinder", embed_dim=3, resolution=256, scale=1.0).build(backend="torch", seed=42)
    radii = torch.linalg.norm(cyl[:, :2], dim=-1)
    assert abs(radii.max().item() - 1.0) < 1e-4

    est = ShapeVolumeEstimator(method="analytical")
    vol_cyl = est.forward(cyl, shape_type="cylinder")["volume"].item()
    height = (cyl[:, 2].max() - cyl[:, 2].min()).item()
    expected_vol = math.pi * (1.0 ** 2) * height
    assert abs(vol_cyl - expected_vol) / expected_vol < 0.02


def test_engineering_simplex_gram_formulas():
    """Simplex Gram volume, barycentric coordinates, quality, and regularizer must use E @ E.T."""
    from geovocab2.shapes.formula.engineering.simplex import (
        _stable_simplex_volume,
        BarycentricCoordinates,
        SimplexVolumeExtended,
        SimplexQualityExtended,
        CMLogDetRegularizer,
    )

    # Standard right 3-simplex in R^5: volume = 1 / 3! = 1/6
    verts = torch.zeros(1, 4, 5, dtype=torch.float64)
    verts[0, 1, 0] = 1.0
    verts[0, 2, 1] = 1.0
    verts[0, 3, 2] = 1.0

    vol, _ = _stable_simplex_volume(verts)
    assert torch.allclose(vol, torch.tensor([1.0 / 6.0], dtype=torch.float64), atol=1e-5)

    ext_vol = SimplexVolumeExtended(mode="gram").forward(verts)["volume"]
    assert torch.allclose(ext_vol, torch.tensor([1.0 / 6.0], dtype=torch.float64), atol=1e-5)

    # Barycentric coordinates of centroid must be [0.25, 0.25, 0.25, 0.25]
    centroid = verts.mean(dim=1)
    bary = BarycentricCoordinates().forward(centroid, verts)["weights"]
    assert torch.allclose(bary, torch.full((1, 4), 0.25, dtype=torch.float64), atol=1e-5)

    qual = SimplexQualityExtended().forward(verts)
    assert torch.isfinite(qual["volume_quality"]).all()
    assert bool(qual["is_well_shaped"].all())

    reg = CMLogDetRegularizer().forward(verts)
    assert torch.isfinite(reg["loss"]).all()


def test_symbolic_cantor_and_einstein_and_cayley_menger():
    """CantorFunction, SimplexCapacityController, Einstein curvature, and CayleyMenger must be exact."""
    from geovocab2.shapes.formula.symbolic.cantor import CantorFunction, SimplexCapacityController
    from geovocab2.shapes.formula.symbolic.einstein import ChristoffelSymbols, RiemannCurvature
    from geovocab2.shapes.formula.symbolic.cayley_menger import CayleyMengerFromSimplex

    cf = CantorFunction(iterations=12)
    pts = torch.tensor([0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0], dtype=torch.float64)
    vals = cf.forward(pts)["values"]
    assert abs(vals[0].item() - 0.0) < 1e-3
    assert abs(vals[1].item() - 0.5) < 1e-3
    assert abs(vals[2].item() - 0.5) < 1e-3
    assert abs(vals[3].item() - 0.5) < 1e-3
    assert abs(vals[4].item() - 1.0) < 1e-3

    # SimplexCapacityController: rank-k SVD should not divide by zero when embed_dim > k
    verts = torch.zeros(1, 5, 16)
    for i in range(4):
        verts[0, i + 1, i] = 1.0
    cap = SimplexCapacityController().forward(verts)
    assert torch.isfinite(cap["condition_number"]).all()
    assert cap["condition_number"].item() < 10.0

    # Einstein: Euclidean flat metric -> zero Christoffel & zero Riemann/Ricci
    g = torch.eye(4).unsqueeze(0)
    dg = torch.zeros(1, 4, 4, 4)
    gamma = ChristoffelSymbols().forward(g, dg)["christoffel"]
    assert torch.allclose(gamma, torch.zeros_like(gamma), atol=1e-6)

    dgamma = torch.zeros(1, 4, 4, 4, 4)
    curv = RiemannCurvature().forward(gamma, dgamma, g_inv=g)
    assert torch.allclose(curv["riemann"], torch.zeros_like(curv["riemann"]), atol=1e-6)
    assert torch.allclose(curv["ricci_scalar"], torch.zeros_like(curv["ricci_scalar"]), atol=1e-6)

    # Cayley-Menger on fp32 & fp16 standard 3-simplex
    s3 = torch.zeros(1, 4, 4, dtype=torch.float32)
    s3[0, 1, 0] = 1.0
    s3[0, 2, 1] = 1.0
    s3[0, 3, 2] = 1.0
    cm32 = CayleyMengerFromSimplex().forward(s3)
    assert abs(cm32["volume"].item() - 1.0 / 6.0) < 1e-4
    cm16 = CayleyMengerFromSimplex().forward(s3.half())
    assert torch.isfinite(cm16["volume"]).all()
    assert abs(cm16["volume"].item() - 1.0 / 6.0) < 1e-2


def test_atomic_geometric_physics_and_beatrix_formulas():
    """Atomic, geometric, Newton, Hawking, Euler, and Beatrix formulas must handle edge cases."""
    from geovocab2.shapes.formula.engineering.atomic import (
        AngleBetweenVectors,
        LinearInterpolation,
        SphericalInterpolation,
    )
    from geovocab2.shapes.formula.engineering.geometric import (
        RaySphereIntersection,
        ClosestPointOnTriangle,
    )
    from geovocab2.shapes.formula.symbolic.newton import MomentumConservation, MechanicalEnergy
    from geovocab2.shapes.formula.symbolic.hawking import KerrParameter, SingularityDetector
    from geovocab2.shapes.formula.symbolic.euler import EulerLagrange
    from geovocab2.shapes.formula.symbolic.beatrix import CantorToBarycentric, MultiScaleConsistency

    # AngleBetweenVectors in degrees: orthogonal vectors -> 90 deg
    v1 = torch.tensor([[1.0, 0.0, 0.0]])
    v2 = torch.tensor([[0.0, 1.0, 0.0]])
    ang = AngleBetweenVectors(use_degrees=True).forward(v1, v2)["angle"]
    assert abs(ang.item() - 90.0) < 1e-3

    # LinearInterpolation with 1D t and 2D vectors
    lerp = LinearInterpolation().forward(v1, v2, torch.tensor([0.5]))["result"]
    assert torch.allclose(lerp, torch.tensor([[0.5, 0.5, 0.0]]), atol=1e-5)

    # SphericalInterpolation antipodal vectors must stay finite & unit norm
    slerp = SphericalInterpolation().forward(v1, -v1, torch.tensor([0.5]))["result"]
    assert torch.isfinite(slerp).all()
    assert abs(torch.linalg.norm(slerp).item() - 1.0) < 1e-4

    # RaySphereIntersection: ray starting inside sphere must still hit forward boundary
    hit = RaySphereIntersection().forward(
        ray_origin=torch.tensor([[0.0, 0.0, 0.0]]),
        ray_direction=torch.tensor([[1.0, 0.0, 0.0]]),
        sphere_center=torch.tensor([[0.0, 0.0, 0.0]]),
        sphere_radius=torch.tensor([2.0]),
    )
    assert bool(hit["hit"].item()) is True
    assert abs(hit["t_far"].item() - 2.0) < 1e-4

    # ClosestPointOnTriangle: point outside edge AB projects onto midpoint (0.5, 0, 0)
    tri = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    cp = ClosestPointOnTriangle().forward(
        point=torch.tensor([[0.5, -1.0, 0.0]]),
        triangle_vertices=tri,
    )["closest_point"]
    assert torch.allclose(cp, torch.tensor([[0.5, 0.0, 0.0]]), atol=1e-4)

    # Batched MomentumConservation & MechanicalEnergy
    masses = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    vel = torch.ones(2, 2, 3)
    mom = MomentumConservation().forward(masses, vel)
    assert mom["total_momentum"].shape == (2, 3)

    energy = MechanicalEnergy().forward(masses, vel, potential_energy=torch.zeros(2, 2))
    assert energy["total_energy"].shape == (2,)

    # KerrParameter: a = J/M = 1.0, chi = a/M = 0.5
    kerr = KerrParameter().forward(
        mass=torch.tensor([2.0]),
        angular_momentum=torch.tensor([2.0]),
    )
    assert abs(kerr["spin_parameter"].item() - 1.0) < 1e-5
    assert abs(kerr["dimensionless_spin"].item() - 0.5) < 1e-5

    # SingularityDetector: distant points must NOT flag self-singularity
    pts = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]])
    sing = SingularityDetector(curvature_threshold=100.0).forward(pts)
    assert not bool(sing["is_singular"].any())

    # EulerLagrange: harmonic oscillator L = 0.5*v^2 - 0.5*q^2 => forces = +dL/dq = -q
    def harmonic_L(q, v):
        return 0.5 * (v ** 2).sum(dim=-1) - 0.5 * (q ** 2).sum(dim=-1)

    el = EulerLagrange().forward(
        lagrangian_fn=harmonic_L,
        positions=torch.tensor([[2.0]]),
        velocities=torch.tensor([[0.0]]),
    )
    assert abs(el["forces"].item() - (-2.0)) < 1e-5

    # Beatrix CantorToBarycentric with 3D pe_features + MultiScaleConsistency
    c2b = CantorToBarycentric(k_simplex=4)
    cm = torch.linspace(0.05, 0.95, 5).unsqueeze(0).expand(2, -1)
    pe = torch.randn(2, 5, 8)
    bary_out = c2b.forward(cm, pe_features=pe)
    assert bary_out["weights"].shape == (2, 5, 5)

    msc = MultiScaleConsistency(num_scales=3)
    pe_ms = torch.randn(2, 8)
    simp_v = torch.randn(2, 5, 8)
    ms_out = msc.forward(pe_ms, simp_v, levels=4, features_per_level=2)
    assert torch.isfinite(ms_out["consistency_loss"]).all()


def test_fusion_compositors_and_synthesizer():
    """Fusion exports, CharacterCompositor, HashCompositor, and validation formula must work."""
    from geovocab2.fusion import (
        CharacterCompositor,
        HashCompositor,
        LexicalSimplexSynthesizer,
    )

    char_vocab = {ch: np.full(8, float(ord(ch)), dtype=np.float32) for ch in "alphageometry"}
    cc = CharacterCompositor(dim=8, char_vocab=char_vocab)
    emb_c = cc.compose("alpha")
    assert emb_c.shape == (8,)

    hc = HashCompositor(dim=8)
    emb_h = hc.compose("alpha")
    assert emb_h.shape == (8,)

    # Requires-grad torch tensor conversion via _ensure_backend("numpy", ...)
    t = torch.randn(8, requires_grad=True)
    arr = cc._ensure_backend(t, "numpy", None, None)
    assert isinstance(arr, np.ndarray) and arr.shape == (8,)

    synth = LexicalSimplexSynthesizer(k=4, embed_dim=16)
    out = synth.compose("geometry", "study of shapes and spatial relations", backend="torch")
    assert tuple(out["primary"].shape) == (5, 16)
    assert torch.isfinite(out["primary"]).all()
