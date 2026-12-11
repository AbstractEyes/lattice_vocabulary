"""
Prime-Cantor Caterpillar Pentachoron QKV Prototype
==================================================

Experimental proof-of-concept testing whether five geometric ideas snap
together into a coherent QKV attention system coupled to a pretrained RoPE
text encoder (e.g., ModernBERT-base):

1. Expanded Cantor-Lebesgue Prime Space [0, 1] -> [0, 100_000_000]:
   Maps monotonic Cantor-Lebesgue coordinates onto exact primes via both
   value-space nearest-prime snapping and bijective prime-rank indexing.
2. Prime-Direction Rotary Embeddings (PrimeCantorRoPE):
   Uses Q-linearly-independent prime-anchored frequencies omega_j = ln(p_j)/sqrt(p_j)
   drawn across [2, 10^8], with hybrid heads (linear shift-invariant + Cantor-prime).
3. Gaussian Prime Neighborhoods:
   Represents prime-directed key spaces as bounded Gaussian envelopes N(mu, sigma^2 I)
   with reparameterized training noise and closed-form variance-aware QK logits.
4. Larger-Plane Directional Difference & Pentachoron Preservation:
   Lifts each token's 5-vertex pentachoron and attention values into an expanded
   planar subspace, computes normalized directional differences (counteracting
   convex-hull shrinkage), and preserves non-degenerate 4-simplex volume V_4 > 0.
5. Upward Caterpillar Architecture + Pretrained RoPE Text Spine:
   Couples stacked segments along shared pentachoron hinges while scaling upward
   from fine prime scales to coarser global scales, anchored via zero-init gates
   to a frozen pretrained RoPE text encoder.

Author: AbstractEyes / geovocab2 prototype
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from geovocab2.shapes.factory.cantor_route_factory import (
    CantorRouteFactory,
    RouteMode,
    SimplexConfig,
)
from geovocab2.shapes.factory.simplex_factory import SimplexFactory
from geovocab2.shapes.formula.engineering.simplex import _stable_simplex_volume


# ==============================================================================
# 1. EXPANDED CANTOR-LEBESGUE PRIME SPACE: [0, 1] -> [0, 100_000_000]
# ==============================================================================

def sieve_primes_up_to(limit: int) -> np.ndarray:
    """Fast vectorized odd-only Sieve of Eratosthenes returning int64 primes <= limit."""
    if limit < 2:
        return np.empty(0, dtype=np.int64)
    if limit == 2:
        return np.array([2], dtype=np.int64)

    # Represent odd numbers 3, 5, 7, ..., <= limit at indices 0, 1, 2, ...
    size = (limit - 1) // 2
    is_prime = np.ones(size, dtype=np.bool_)
    max_p = int(math.isqrt(limit))
    for p in range(3, max_p + 1, 2):
        idx = (p - 3) // 2
        if is_prime[idx]:
            start = (p * p - 3) // 2
            is_prime[start::p] = False

    odds = np.flatnonzero(is_prime).astype(np.int64) * 2 + 3
    primes = np.empty(odds.size + 1, dtype=np.int64)
    primes[0] = 2
    primes[1:] = odds
    return primes


class PrimeCantorSpace:
    """
    Expands the [0, 1] Cantor-Lebesgue staircase into [0, max_value] over primes.

    Supports both:
      - Value-space nearest-prime snapping: nearest_prime(max_value * C(t))
      - Prime-rank bijective indexing:      p_{floor((pi(N) - 1) * C(t))}
    """

    def __init__(
        self,
        max_value: int = 100_000_000,
        staircase_levels: int = 20,
        tau: float = 0.25,
    ):
        self.max_value = int(max_value)
        self.staircase_levels = int(staircase_levels)
        self.tau = float(tau)
        self._staircase_factory = CantorRouteFactory(
            shape=(1,),
            mode=RouteMode.STAIRCASE,
            simplex_config=SimplexConfig(k_simplex=4),
        )
        t0 = time.perf_counter()
        self.primes = sieve_primes_up_to(self.max_value)
        self.sieve_seconds = time.perf_counter() - t0
        self.num_primes = int(self.primes.size)
        self._phase_cache: Dict[Tuple[int, str], np.ndarray] = {}

    def cantor_coords(self, seq_len: int) -> np.ndarray:
        """Exact monotonic float64 Cantor-Lebesgue coordinates in [0, 1]."""
        if seq_len <= 1:
            return np.array([0.5], dtype=np.float64)
        # Stay strictly inside (0, 1) endpoints while preserving exact monotonicity
        t = (np.arange(seq_len, dtype=np.float64) + 0.5) / float(seq_len)
        cx, _ = self._staircase_factory.devils_staircase_numpy(
            t, levels=self.staircase_levels, tau=self.tau, base=3, alpha=0.5
        )
        return cx.astype(np.float64)

    def nearest_prime(self, values: np.ndarray) -> np.ndarray:
        """Snap continuous values in [0, max_value] to nearest prime via binary search."""
        vals = np.clip(values, 2.0, float(self.primes[-1]))
        idx = np.searchsorted(self.primes, vals, side="left")
        idx = np.clip(idx, 0, self.num_primes - 1)
        prev_idx = np.clip(idx - 1, 0, self.num_primes - 1)

        p_hi = self.primes[idx]
        p_lo = self.primes[prev_idx]
        use_lo = np.abs(vals - p_lo) <= np.abs(p_hi - vals)
        return np.where(use_lo, p_lo, p_hi)

    def rank_prime(self, cantor_01: np.ndarray) -> np.ndarray:
        """Bijective prime-rank mapping: p_{floor((pi(N)-1) * C(t))}."""
        ranks = np.clip(
            np.floor(cantor_01 * (self.num_primes - 1)).astype(np.int64),
            0,
            self.num_primes - 1,
        )
        return self.primes[ranks]

    def sample_frequency_primes(self, num_bands: int) -> np.ndarray:
        """
        Log-spaced distinct primes across [2, max_value] for RoPE frequency bands.
        Guarantees every band uses a distinct prime from the 10^8 lattice.
        """
        log_indices = np.geomspace(1, self.num_primes, num=num_bands) - 1.0
        indices = np.round(log_indices).astype(np.int64)
        indices = np.clip(indices, 0, self.num_primes - 1)
        # Ensure strictly distinct prime indices even for small tables
        for i in range(1, len(indices)):
            if indices[i] <= indices[i - 1]:
                indices[i] = min(indices[i - 1] + 1, self.num_primes - 1)
        return self.primes[indices]

    def normalized_log_prime_phase(self, seq_len: int, mode: str = "rank") -> np.ndarray:
        """
        Smooth monotonic coordinate in [0, 1] derived from prime addresses while
        preserving exact prime-gap ratios:
            psi(m) = ln(p(m) / p(0)) / ln(p(S-1) / p(0))
        """
        key = (int(seq_len), mode)
        cached = self._phase_cache.get(key)
        if cached is not None:
            return cached
        c = self.cantor_coords(seq_len)
        if mode == "nearest":
            p = self.nearest_prime(c * float(self.max_value))
        else:
            p = self.rank_prime(c)
        log_p = np.log(p.astype(np.float64))
        span = log_p[-1] - log_p[0]
        if span <= 1e-12:
            res = np.linspace(0.0, 1.0, seq_len, dtype=np.float64)
        else:
            res = (log_p - log_p[0]) / span
        self._phase_cache[key] = res
        return res


# ==============================================================================
# 2. PRIME-DIRECTION ROTARY EMBEDDINGS (Hybrid Linear + Cantor-Prime RoPE)
# ==============================================================================

class PrimeCantorRoPE(nn.Module):
    """
    Rotary positional encoding built from distinct primes in [2, 10^8].

    Frequencies:
        omega_j = ln(p_j) / p_j^0.38  (normalized so omega_0 = 1.0)
    Because {ln(p_j)} are Q-linearly independent and span [1.0, ~1e-3] across
    primes from p=2 to p~10^8, frequency planes match strong RoPE dynamic range
    while eliminating exact rational harmonic resonance.

    Hybrid head layout:
      - First half of heads: shift-invariant linear prime RoPE  (m * omega_j)
      - Second half of heads: Cantor-prime hierarchical RoPE   (scale * psi_prime(m) * omega_j)
    """

    def __init__(
        self,
        head_dim: int,
        num_heads: int,
        prime_space: PrimeCantorSpace,
        cantor_scale: float = 16.0,
        segment_scale: float = 1.0,
        use_hybrid_cantor: bool = True,
        learnable_cantor_gate: bool = False,
    ):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.prime_space = prime_space
        self.cantor_scale = cantor_scale
        self.segment_scale = segment_scale
        self.use_hybrid_cantor = use_hybrid_cantor
        self.learnable_cantor_gate = learnable_cantor_gate

        band_primes = prime_space.sample_frequency_primes(head_dim // 2)
        p_f64 = torch.from_numpy(band_primes.astype(np.float64))
        raw_freq = torch.log(p_f64) / (p_f64 ** 0.38)
        inv_freq = (raw_freq / raw_freq[0]) * float(segment_scale)
        self.register_buffer("band_primes", torch.from_numpy(band_primes))
        self.register_buffer("inv_freq_f64", inv_freq)

        if learnable_cantor_gate:
            # Staggered init across heads: early heads start mostly shift-invariant (~0.12),
            # upper heads start open (~0.50) to Cantor-prime fractal jumps.
            init_logits = torch.linspace(-2.0, 0.0, num_heads)
            self.cantor_gate_logits = nn.Parameter(init_logits)
        else:
            self.cantor_gate_logits = None

    def get_cantor_gates(self) -> Optional[torch.Tensor]:
        if self.cantor_gate_logits is None:
            return None
        return torch.sigmoid(self.cantor_gate_logits)

    def _rotate_half(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, H, S, D], cos/sin: [B_or_1, H_or_1, S, D/2]
        B, H, S, D = x.shape
        x_r, x_i = x.float().reshape(B, H, S, D // 2, 2).unbind(-1)
        out_r = x_r * cos - x_i * sin
        out_i = x_r * sin + x_i * cos
        return torch.stack([out_r, out_i], dim=-1).reshape(B, H, S, D).to(x.dtype)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cantor_phase_f64: Optional[torch.Tensor] = None,
        dynamic_gates: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q, k: [B, H, S, D]
            cantor_phase_f64: Optional [S] float64 Cantor-prime phases in [0, 1]
            dynamic_gates: Optional [B, H] or [B, H, S] gate values in (0, 1)
                signaling the Cantor-vs-linear phase warp (e.g. from context or Aleph address).
        """
        B, H, S, D = q.shape
        device = q.device

        pos = torch.arange(S, device=device, dtype=torch.float64)
        lin_angles = pos[:, None] * self.inv_freq_f64[None, :]  # [S, D/2]

        if not self.use_hybrid_cantor and not self.learnable_cantor_gate and dynamic_gates is None:
            cos = torch.cos(lin_angles).float()[None, None, :, :]
            sin = torch.sin(lin_angles).float()[None, None, :, :]
            return self._rotate_half(q, cos, sin), self._rotate_half(k, cos, sin)

        if cantor_phase_f64 is None:
            psi = self.prime_space.normalized_log_prime_phase(S, mode="rank")
            cantor_phase_f64 = torch.from_numpy(psi).to(device=device, dtype=torch.float64)

        if dynamic_gates is not None:
            # Prime coordinates and inv_freq were derived in float64 from [2, 10^8];
            # once normalized onto [0, S - 1], float32 trig uses full AVX2 SIMD width.
            g = dynamic_gates.float()
            if g.dim() == 2:
                g = g.unsqueeze(-1)  # [B, H, 1]
            span = float(max(1, S - 1))
            pos_f = pos.float()
            cantor_pos = (cantor_phase_f64 * span).float()  # [S]
            inv_f = self.inv_freq_f64.float()
            phi = (1.0 - g) * pos_f[None, None, :] + g * cantor_pos[None, None, :]  # [B, H, S]
            angles = phi.unsqueeze(-1) * inv_f[None, None, None, :]  # [B, H, S, D/2]
            cos = torch.cos(angles)
            sin = torch.sin(angles)
            return self._rotate_half(q, cos, sin), self._rotate_half(k, cos, sin)

        if self.learnable_cantor_gate:
            g = torch.sigmoid(self.cantor_gate_logits).float()  # [H]
            span = float(max(1, S - 1))
            pos_f = pos.float()
            cantor_pos = (cantor_phase_f64 * span).float()
            inv_f = self.inv_freq_f64.float()
            phi = (1.0 - g[:, None]) * pos_f[None, :] + g[:, None] * cantor_pos[None, :]  # [H, S]
            angles = phi[:, :, None] * inv_f[None, None, :]  # [H, S, D/2]
            cos = torch.cos(angles).unsqueeze(0)  # [1, H, S, D/2]
            sin = torch.sin(angles).unsqueeze(0)
            return self._rotate_half(q, cos, sin), self._rotate_half(k, cos, sin)

        if H < 2:
            cos = torch.cos(lin_angles).float()[None, None, :, :]
            sin = torch.sin(lin_angles).float()[None, None, :, :]
            return self._rotate_half(q, cos, sin), self._rotate_half(k, cos, sin)

        cantor_angles = (cantor_phase_f64[:, None] * self.cantor_scale) * self.inv_freq_f64[None, :]

        h_lin = H // 2
        h_can = H - h_lin

        cos_lin = torch.cos(lin_angles).float()[None, None, :, :].expand(1, h_lin, S, D // 2)
        sin_lin = torch.sin(lin_angles).float()[None, None, :, :].expand(1, h_lin, S, D // 2)
        cos_can = torch.cos(cantor_angles).float()[None, None, :, :].expand(1, h_can, S, D // 2)
        sin_can = torch.sin(cantor_angles).float()[None, None, :, :].expand(1, h_can, S, D // 2)

        cos = torch.cat([cos_lin, cos_can], dim=1)
        sin = torch.cat([sin_lin, sin_can], dim=1)
        return self._rotate_half(q, cos, sin), self._rotate_half(k, cos, sin)


# ==============================================================================
# 2B. CLOSED-FORM SIGNED ALEPH ADDRESS (AbstractPhil/alephlm-0)
# ==============================================================================

class AlephAddress(nn.Module):
    """
    Closed-form signed address over K unit anchor directions (AbstractPhil/alephlm-0):

        u_k = cos(x, a_k) / tau
        w_k = sinh(u_k) / sum_j cosh(u_j)     in (-1, 1)

    Properties:
      - Signed: aligned tokens recruit positively (+), orthogonal tokens are
        strictly silent (0), antipodal tokens recruit inhibitorily (-).
      - No argmax, no top-k, no softmax competition, no load-balancing loss.
      - Computed in exact overflow-free shifted-exponential form for any tau > 0.
    """

    def __init__(self, dim: int, num_anchors: int = 5, tau: float = 0.25):
        super().__init__()
        self.dim = dim
        self.num_anchors = num_anchors
        self.tau = float(tau)

        # Orthogonalized unit anchor initialization
        raw = torch.randn(num_anchors, dim)
        if num_anchors <= dim:
            q, _ = torch.linalg.qr(raw.T)
            init_a = q[:, :num_anchors].T.contiguous()
        else:
            init_a = F.normalize(raw, dim=-1)
        self.anchors = nn.Parameter(init_a.clone())
        self.register_buffer("init_anchors", init_a.clone())

    def anchor_drift_radians(self) -> torch.Tensor:
        """Mean angular movement of learned anchors from init (in radians)."""
        a_cur = F.normalize(self.anchors.detach(), dim=-1, eps=1e-6)
        a_0 = F.normalize(self.init_anchors, dim=-1, eps=1e-6)
        cos_sim = (a_cur * a_0).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        return torch.acos(cos_sim).mean()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., dim]
        Returns:
            w: [..., num_anchors] signed address weights in (-1, 1)
        """
        x_hat = F.normalize(x, dim=-1, eps=1e-6)
        a_hat = F.normalize(self.anchors, dim=-1, eps=1e-6)
        u = torch.matmul(x_hat, a_hat.T) / self.tau
        # Overflow-free exact identity:
        #   sinh(u_k) / sum_j cosh(u_j) = (e^{u_k - m} - e^{-u_k - m}) / sum_j (e^{u_j - m} + e^{-u_j - m})
        m = u.abs().max(dim=-1, keepdim=True).values.detach()
        exp_pos = torch.exp(u - m)
        exp_neg = torch.exp(-u - m)
        num = exp_pos - exp_neg
        den = (exp_pos + exp_neg).sum(dim=-1, keepdim=True)
        return num / den.clamp_min(1e-8)


# ==============================================================================
# 3. PRIME-CATERPILLAR PENTACHORON ATTENTION SEGMENT
# ==============================================================================

@dataclass
class PrimeCaterpillarConfig:
    in_dim: int = 768            # ModernBERT-base hidden dim
    d_model: int = 128           # Compact caterpillar working dimension
    num_heads: int = 4
    num_segments: int = 4        # Upward caterpillar depth
    simplex_dim: int = 16        # Pentachoron vertex dimension (>= 4)
    plane_multiplier: int = 2    # "Larger planar" expansion factor
    sigma_max: float = 0.20      # Bounded Gaussian neighborhood radius
    gaussian_logit_weight: float = 0.5
    dropout: float = 0.05
    target_volume: float = 0.05  # Minimum non-degenerate 4-simplex volume


class CaterpillarPentachoronSegment(nn.Module):
    """
    One upward-building caterpillar segment:
      1. Prime-Cantor RoPE Q/K rotation (scale coarsens upward with segment_idx)
      2. Gaussian neighborhood key representation (reparameterized noise + exact
         variance-aware QK overlap penalty)
      3. Larger-plane value lift + directional difference transport (prevents
         convex-hull collapse)
      4. Pentachoron 5-vertex frame update coupled to previous segment's hinge
         (preserves 4-simplex volume V_4 > 0)
      5. Zero-init gated spine fusion with the frozen pretrained text encoder
    """

    def __init__(
        self,
        cfg: PrimeCaterpillarConfig,
        prime_space: PrimeCantorSpace,
        segment_idx: int,
        use_gaussian: bool = True,
        use_planar_pentachoron: bool = True,
        learnable_cantor_gate: bool = False,
        dynamic_cantor_gate: bool = False,
        transport_mode: str = "pairwise_4d",
        use_aleph_signaling: bool = False,
        aleph_tau: float = 0.25,
    ):
        super().__init__()
        if transport_mode not in ("pairwise_4d", "tangent_chordal", "full_chordal"):
            raise ValueError(f"Unknown transport_mode: {transport_mode}")
        self.cfg = cfg
        self.segment_idx = segment_idx
        self.use_gaussian = use_gaussian
        self.use_planar_pentachoron = use_planar_pentachoron
        self.learnable_cantor_gate = learnable_cantor_gate
        self.dynamic_cantor_gate = dynamic_cantor_gate
        self.transport_mode = transport_mode
        self.use_aleph_signaling = use_aleph_signaling
        self.aleph_dispatch_enabled = True

        D = cfg.d_model
        H = cfg.num_heads
        assert D % H == 0
        self.head_dim = D // H
        self.num_heads = H

        # Segment scale steps upward: fine prime scale at layer 0 -> broader global scale upward
        seg_freq_scale = 1.0 / (1.5 ** segment_idx)
        seg_sigma_init = -2.2 + 0.4 * segment_idx  # Tighter locally, wider upward

        self.norm1 = nn.LayerNorm(D)
        plane_dim = D * cfg.plane_multiplier if use_planar_pentachoron else 0
        self.plane_dim = plane_dim
        self.plane_head_dim = self.head_dim * cfg.plane_multiplier if use_planar_pentachoron else 0
        # Single fused QKV (+ optional larger-plane value lift) projection: 1 GEMM instead of 4
        self.qkv_proj = nn.Linear(D, 3 * D + plane_dim, bias=False)

        self.rope = PrimeCantorRoPE(
            head_dim=self.head_dim,
            num_heads=H,
            prime_space=prime_space,
            cantor_scale=16.0 * (1.5 ** segment_idx),
            segment_scale=seg_freq_scale,
            use_hybrid_cantor=True,
            learnable_cantor_gate=(learnable_cantor_gate or dynamic_cantor_gate or use_aleph_signaling),
        )

        # Context-conditioned dynamic Cantor gate (for non-Aleph v3 comparison)
        if dynamic_cantor_gate and not use_aleph_signaling:
            self.ctx_gate_proj = nn.Linear(D, H)
            nn.init.zeros_(self.ctx_gate_proj.weight)
            nn.init.zeros_(self.ctx_gate_proj.bias)

        # Isotropic per-head Gaussian envelope predictor for prime-directed key neighborhoods
        # Rank-1 variance penalty ||q_m||^2 * sigma_n^2 eliminates the 2nd full QK^T matmul!
        if use_gaussian:
            self.k_log_sigma = nn.Linear(D, H)
            nn.init.zeros_(self.k_log_sigma.weight)
            nn.init.constant_(self.k_log_sigma.bias, seg_sigma_init)
            self.gauss_weight = nn.Parameter(torch.tensor(cfg.gaussian_logit_weight))

        # Larger-plane directional difference & pentachoron preservation
        if use_planar_pentachoron:
            self.diff_down = nn.Linear(plane_dim, D, bias=False)
            nn.init.normal_(self.diff_down.weight, std=0.02)
            self.diff_gate = nn.Parameter(torch.tensor(0.25))

            # Pentachoron [5, simplex_dim] lifted to larger planar frame
            p_dim = cfg.simplex_dim
            p_plane = p_dim * cfg.plane_multiplier
            self.penta_lift = nn.Linear(p_dim, p_plane, bias=False)
            self.penta_from_hidden = nn.Linear(D, p_plane, bias=False)
            self.penta_vertex_basis = nn.Parameter(torch.randn(5, p_plane) * 0.1)
            self.penta_down = nn.Linear(p_plane, p_dim, bias=False)
            self.penta_to_hidden = nn.Linear(5 * p_dim, D, bias=False)
            nn.init.zeros_(self.penta_to_hidden.weight)
            self.penta_gate = nn.Parameter(torch.tensor(0.2))
            self.hinge_mix = nn.Parameter(torch.tensor(0.6))
            self.register_buffer("_eye4", torch.eye(4, dtype=torch.float32))

        # Signed Aleph Address behavioral signaling (AbstractPhil/alephlm-0):
        # 5 oriented unit anchors per segment (matching pentachoron 5-axis symmetry)
        # at capacity parity (+0.25% params — pure behavioral signaling, no extra MLPs):
        #   w_0 -> signed tangent rotation modulation      (delta_tan, amplitude sin(theta))
        #   w_1 -> signed antipodal opposition modulation  (delta_opp, amplitude 1 - cos(theta))
        #   w_2 -> signed pentachoron frame modulation     (5-vertex simplex injection)
        #   w_3, w_4 -> signed per-token Cantor-vs-linear RoPE phase warp
        # All Aleph signal scales start at 0.0 so dispatch ON == dispatch OFF bit-exactly at init.
        if use_aleph_signaling:
            self.aleph = AlephAddress(dim=D, num_anchors=5, tau=aleph_tau)
            self.aleph_signal_scales = nn.Parameter(torch.zeros(3))
            self.aleph_phase_proj = nn.Linear(2, H, bias=False)
            nn.init.zeros_(self.aleph_phase_proj.weight)

        self.out_proj = nn.Linear(D, D)
        self.attn_drop = nn.Dropout(cfg.dropout)

        # Gated semantic spine coupling to pretrained text encoder
        self.spine_gate = nn.Parameter(torch.tensor(0.0))

        # Standard FFN
        self.norm2 = nn.LayerNorm(D)
        self.ffn = nn.Sequential(
            nn.Linear(D, D * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D * 2, D),
        )

    def _fast_pentachoron_volume(self, pentachoron: torch.Tensor) -> torch.Tensor:
        """
        Exact 4-simplex volume V_4 = sqrt(max(det(E E^T), 0)) / 24 in fp32.
        Because vertices sit on the unit circumradius shell, G = E E^T is well-conditioned
        at O(1) scale without needing float64 cdist + Cholesky fallback loops.
        """
        E = pentachoron[..., 1:, :] - pentachoron[..., :1, :]  # [B, S, 4, p_dim]
        G = torch.matmul(E, E.transpose(-2, -1))               # [B, S, 4, 4]
        det = torch.linalg.det(G + 1e-6 * self._eye4).clamp_min(1e-12)
        return torch.sqrt(det) / 24.0

    def forward(
        self,
        x: torch.Tensor,
        spine: torch.Tensor,
        pentachoron: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cantor_phase_f64: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            x: [B, S, D]
            spine: [B, S, D] projected frozen pretrained text encoder states
            pentachoron: [B, S, 5, simplex_dim] carried upward from previous segment
            attention_mask: [B, S] (1 = valid, 0 = pad)
        """
        B, S, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        h = self.norm1(x)

        # 0. Compute signed Aleph address (if enabled) + dynamic Cantor RoPE gates
        w_aleph: Optional[torch.Tensor] = None
        dyn_gates: Optional[torch.Tensor] = None
        if self.use_aleph_signaling:
            w_aleph = self.aleph(h)  # [B, S, 5] in (-1, 1)
            base_logits = self.rope.cantor_gate_logits[None, None, :]  # [1, 1, H]
            if self.aleph_dispatch_enabled:
                phase_delta = self.aleph_phase_proj(w_aleph[..., 3:5])  # [B, S, H]
                g_tok = torch.sigmoid(base_logits + phase_delta)  # [B, S, H]
            else:
                g_tok = torch.sigmoid(base_logits).expand(B, S, H)
            dyn_gates = g_tok.transpose(1, 2)  # [B, H, S]
        elif self.dynamic_cantor_gate:
            if attention_mask is not None:
                m_f = attention_mask.unsqueeze(-1).float()
                h_ctx = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            else:
                h_ctx = h.mean(dim=1)
            dyn_gates = torch.sigmoid(
                self.rope.cantor_gate_logits[None, :] + self.ctx_gate_proj(h_ctx)
            )  # [B, H]

        # Single fused QKV (+ larger-plane lift) projection
        qkv_all = self.qkv_proj(h)
        if self.use_planar_pentachoron:
            q_flat, k_flat, v_flat, v_plane_flat = qkv_all.split([D, D, D, self.plane_dim], dim=-1)
        else:
            q_flat, k_flat, v_flat = qkv_all.split([D, D, D], dim=-1)
            v_plane_flat = None

        q = q_flat.view(B, S, H, Dh).transpose(1, 2)  # [B, H, S, Dh]
        k = k_flat.view(B, S, H, Dh).transpose(1, 2)
        v = v_flat.view(B, S, H, Dh).transpose(1, 2)

        # 1. Prime-direction rotary encoding
        q, k = self.rope(q, k, cantor_phase_f64=cantor_phase_f64, dynamic_gates=dyn_gates)

        # 2. Isotropic Gaussian prime neighborhood envelope on K (rank-1 O(S^2) variance bias)
        mean_sigma = torch.tensor(0.0, device=x.device)
        attn_bias: Optional[torch.Tensor] = None
        if self.use_gaussian:
            sigma = self.cfg.sigma_max * torch.sigmoid(self.k_log_sigma(h))  # [B, S, H]
            sigma = sigma.transpose(1, 2).unsqueeze(-1)  # [B, H, S, 1]
            mean_sigma = sigma.detach().mean()
            k_eff = k + sigma * torch.randn_like(k) if self.training else k
            # Exact rank-1 isotropic Gaussian overlap penalty: -0.5 * gw * ||q_m||^2 * sigma_n^2 / sqrt(Dh)
            gw = F.softplus(self.gauss_weight)
            q_norm_sq = (q * q).sum(dim=-1, keepdim=True)               # [B, H, S, 1]
            sigma_sq = (sigma * sigma).transpose(-2, -1)                # [B, H, 1, S]
            attn_bias = (-0.5 * gw / math.sqrt(Dh)) * (q_norm_sq * sigma_sq)
        else:
            k_eff = k

        if attention_mask is not None:
            pad_mask = (attention_mask[:, None, None, :] == 0)
            if attn_bias is not None:
                attn_bias = attn_bias.masked_fill(pad_mask, -1e4)
            else:
                attn_bias = torch.zeros((B, 1, 1, S), device=x.device, dtype=q.dtype).masked_fill(pad_mask, -1e4)

        # 3. Fused SDPA + Larger-plane directional difference transport
        # Gaussian key perturbation already regularizes attention; skip redundant SxS Bernoulli mask.
        chordal_energy = torch.tensor(0.0, device=x.device)
        use_fast_sdpa = (not self.use_planar_pentachoron) or (
            self.transport_mode in ("tangent_chordal", "full_chordal")
        )

        if use_fast_sdpa:
            if self.use_planar_pentachoron:
                # Fuse attn @ v and attn @ v_hat into ONE C++ scaled_dot_product_attention pass!
                v_plane = v_plane_flat.view(B, S, H, self.plane_head_dim).transpose(1, 2)
                v_hat = F.normalize(v_plane, dim=-1, eps=1e-5)
                v_cat = torch.cat([v, v_hat], dim=-1)  # [B, H, S, Dh + Dh_plane]
                out_cat = F.scaled_dot_product_attention(
                    q, k_eff, v_cat, attn_mask=attn_bias, dropout_p=0.0
                )
                v_conv_h, u_bar = out_cat.split([Dh, self.plane_head_dim], dim=-1)
                v_conv = v_conv_h.transpose(1, 2).contiguous().view(B, S, D)

                if self.transport_mode == "full_chordal" and not self.use_aleph_signaling:
                    # Exact algebraic identity: delta_tan + delta_opp == u_bar - v_hat
                    # (amplitude 2*sin(theta/2), monotonic across [0, pi], zero extra ops!)
                    delta_chord = (u_bar - v_hat).transpose(1, 2).contiguous().view(B, S, -1)
                    v_out = v_conv + torch.tanh(self.diff_gate) * self.diff_down(delta_chord)
                    if not self.training:
                        with torch.no_grad():
                            chordal_energy = (1.0 - (u_bar * v_hat).sum(dim=-1)).mean()
                else:
                    radial_dot = (u_bar * v_hat).sum(dim=-1, keepdim=True)
                    delta_tan = u_bar - radial_dot * v_hat
                    delta_opp = -(1.0 - radial_dot) * v_hat
                    if not self.training:
                        chordal_energy = (1.0 - radial_dot).detach().mean()

                    tan_flat = delta_tan.transpose(1, 2).contiguous().view(B, S, -1)
                    opp_flat = delta_opp.transpose(1, 2).contiguous().view(B, S, -1)
                    base_dir = (tan_flat + opp_flat) if self.transport_mode == "full_chordal" else tan_flat
                    v_base = torch.tanh(self.diff_gate) * self.diff_down(base_dir)

                    if self.use_aleph_signaling and self.aleph_dispatch_enabled and w_aleph is not None:
                        s0 = torch.tanh(self.aleph_signal_scales[0])
                        s1 = torch.tanh(self.aleph_signal_scales[1])
                        aleph_dir = (w_aleph[..., 0:1] * s0) * tan_flat
                        if self.transport_mode == "full_chordal":
                            aleph_dir = aleph_dir + (w_aleph[..., 1:2] * s1) * opp_flat
                        v_out = v_conv + v_base + self.diff_down(aleph_dir)
                    else:
                        v_out = v_conv + v_base
            else:
                v_conv_h = F.scaled_dot_product_attention(
                    q, k_eff, v, attn_mask=attn_bias, dropout_p=0.0
                )
                v_out = v_conv_h.transpose(1, 2).contiguous().view(B, S, D)
        else:
            # Explicit 4D pairwise reference path (transport_mode == "pairwise_4d")
            logits = torch.matmul(q, k_eff.transpose(-2, -1)) / math.sqrt(Dh)
            if attn_bias is not None:
                logits = logits + attn_bias
            attn = self.attn_drop(F.softmax(logits, dim=-1))
            v_conv = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, D)
            v_plane = v_plane_flat  # [B, S, D_plane]
            a_mean = attn.mean(dim=1)  # [B, S, S]
            diff = v_plane.unsqueeze(1) - v_plane.unsqueeze(2)
            unit_diff = diff / (diff.norm(dim=-1, keepdim=True) + 1e-5)
            dir_transport = torch.einsum("bij,bijd->bid", a_mean, unit_diff)
            v_out = v_conv + torch.tanh(self.diff_gate) * self.diff_down(dir_transport)

        x = x + self.out_proj(v_out)

        # 4. Upward caterpillar pentachoron update (larger planar directional difference)
        volume = torch.tensor(0.0, device=x.device)
        if self.use_planar_pentachoron:
            p_dim = self.cfg.simplex_dim
            # Lift previous segment's pentachoron onto the larger plane
            u_prev = self.penta_lift(pentachoron)  # [B, S, 5, p_plane]
            u_drive = (
                self.penta_from_hidden(x).unsqueeze(2)
                + self.penta_vertex_basis[None, None, :, :]
            )  # [B, S, 5, p_plane]

            # Caterpillar hinge: couple previous segment's frame with new upward drive
            alpha = torch.sigmoid(self.hinge_mix)
            u = alpha * u_prev + (1.0 - alpha) * u_drive

            # Directional difference from local pentachoron centroid on the larger plane
            u_centroid = u.mean(dim=-2, keepdim=True)  # [B, S, 1, p_plane]
            u_rel = u - u_centroid
            u_unit = u_rel / (u_rel.norm(dim=-1, keepdim=True) + 1e-5)

            # Project back and normalize simplex radial shell to unit circumradius
            # so V4 is scale-invariant (regular 4-simplex max V4 ~= 0.1456)
            p_cand = self.penta_down(u_centroid + u_unit)
            p_next = pentachoron + 0.30 * (p_cand - pentachoron)
            p_cent = p_next.mean(dim=-2, keepdim=True)
            p_rel = p_next - p_cent
            p_rel = p_rel / (p_rel.norm(dim=-1, keepdim=True) + 1e-5)
            pentachoron = p_cent + p_rel

            # Feed pentachoron geometric context back into token stream
            p_flat = pentachoron.reshape(B, S, 5 * p_dim)
            p_proj = self.penta_to_hidden(p_flat)
            x = x + torch.tanh(self.penta_gate) * p_proj
            if self.use_aleph_signaling and self.aleph_dispatch_enabled and w_aleph is not None:
                x = x + (w_aleph[..., 2:3] * torch.tanh(self.aleph_signal_scales[2])) * p_proj

            # Exact 4-simplex Gram volume in fp32 (unit-shell well-conditioned)
            vols = self._fast_pentachoron_volume(pentachoron)
            if attention_mask is not None:
                m_f = attention_mask.float()
                volume = (vols * m_f).sum() / m_f.sum().clamp_min(1.0)
            else:
                volume = vols.mean()

        # 5. Pretrained text encoder semantic spine anchor + FFN
        x = x + torch.tanh(self.spine_gate) * spine
        x = x + self.ffn(self.norm2(x))

        metrics: Dict[str, torch.Tensor] = {
            "volume": volume,
            "mean_sigma": mean_sigma,
            "chordal_energy": chordal_energy,
        }
        if dyn_gates is not None:
            metrics["cantor_gates"] = dyn_gates.detach().mean(dim=tuple(i for i in range(dyn_gates.dim()) if i != 1))
        else:
            gates = self.rope.get_cantor_gates()
            if gates is not None:
                metrics["cantor_gates"] = gates.detach()
        if w_aleph is not None:
            metrics["aleph_abs_w"] = w_aleph.detach().abs().mean()
            metrics["aleph_neg_frac"] = (w_aleph.detach() < 0).float().mean()
            metrics["aleph_drift_rad"] = self.aleph.anchor_drift_radians()
        return x, pentachoron, metrics


# ==============================================================================
# 4. FULL PROTOTYPE MODEL & MATCHED STANDARD-ROPE BASELINE
# ==============================================================================

class PrimeCaterpillarTransformer(nn.Module):
    """
    Upward-building Prime-Cantor Caterpillar Pentachoron Transformer sitting on
    top of a pretrained RoPE text encoder's token representations.
    """

    def __init__(
        self,
        cfg: PrimeCaterpillarConfig,
        prime_space: PrimeCantorSpace,
        use_gaussian: bool = True,
        use_planar_pentachoron: bool = True,
        learnable_cantor_gate: bool = False,
        dynamic_cantor_gate: bool = False,
        transport_mode: str = "pairwise_4d",
        use_aleph_signaling: bool = False,
        aleph_tau: float = 0.25,
    ):
        super().__init__()
        self.cfg = cfg
        self.prime_space = prime_space
        self.use_planar_pentachoron = use_planar_pentachoron
        self.learnable_cantor_gate = learnable_cantor_gate
        self.dynamic_cantor_gate = dynamic_cantor_gate
        self.transport_mode = transport_mode
        self.use_aleph_signaling = use_aleph_signaling

        self.in_proj = nn.Sequential(
            nn.LayerNorm(cfg.in_dim),
            nn.Linear(cfg.in_dim, cfg.d_model),
        )

        # Canonical regular 4-simplex (5 vertices in R^{simplex_dim}) for non-degenerate init
        base_simplex = SimplexFactory(
            k=4, embed_dim=cfg.simplex_dim, method="regular", scale=1.0
        ).build(backend="torch", dtype=torch.float32)  # [5, simplex_dim]
        self.register_buffer("base_pentachoron", base_simplex)
        self.init_penta_proj = nn.Linear(cfg.d_model, cfg.simplex_dim)

        self.segments = nn.ModuleList([
            CaterpillarPentachoronSegment(
                cfg=cfg,
                prime_space=prime_space,
                segment_idx=i,
                use_gaussian=use_gaussian,
                use_planar_pentachoron=use_planar_pentachoron,
                learnable_cantor_gate=learnable_cantor_gate,
                dynamic_cantor_gate=dynamic_cantor_gate,
                transport_mode=transport_mode,
                use_aleph_signaling=use_aleph_signaling,
                aleph_tau=aleph_tau,
            )
            for i in range(cfg.num_segments)
        ])
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def set_aleph_dispatch(self, enabled: bool) -> None:
        """Toggle signed Aleph behavioral signaling ON/OFF for causal toggle diagnostics."""
        for seg in self.segments:
            seg.aleph_dispatch_enabled = enabled

    def forward(
        self,
        text_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor | List[Dict[str, torch.Tensor]]]:
        """
        Args:
            text_hidden: [B, S, in_dim] from pretrained RoPE text encoder
            attention_mask: [B, S]
        """
        B, S, _ = text_hidden.shape
        device = text_hidden.device

        spine = self.in_proj(text_hidden)  # [B, S, D]
        x = spine

        # Initialize each token's pentachoron centered at projected semantic state
        center = self.init_penta_proj(spine).unsqueeze(2)  # [B, S, 1, simplex_dim]
        pentachoron = center + self.base_pentachoron[None, None, :, :].to(device)

        # Compute Cantor-prime phase once in float64 per sequence length
        psi = self.prime_space.normalized_log_prime_phase(S, mode="rank")
        cantor_phase_f64 = torch.from_numpy(psi).to(device=device, dtype=torch.float64)

        layer_metrics: List[Dict[str, torch.Tensor]] = []
        layer_states: List[torch.Tensor] = [x]
        vol_loss = torch.tensor(0.0, device=device)

        for seg in self.segments:
            x, pentachoron, m = seg(
                x,
                spine=spine,
                pentachoron=pentachoron,
                attention_mask=attention_mask,
                cantor_phase_f64=cantor_phase_f64,
            )
            layer_metrics.append(m)
            layer_states.append(x)
            if self.use_planar_pentachoron:
                vol_loss = vol_loss + F.relu(self.cfg.target_volume - m["volume"])

        out = self.final_norm(x)
        return {
            "hidden": out,
            "pentachoron": pentachoron,
            "volume_loss": vol_loss / max(1, len(self.segments)),
            "layer_metrics": layer_metrics,
            "layer_states": layer_states,
        }


class StandardRoPEBaseline(nn.Module):
    """Matched-depth standard geometric RoPE Transformer baseline for fair comparison."""

    def __init__(self, cfg: PrimeCaterpillarConfig, rope_theta: float = 10_000.0):
        super().__init__()
        self.cfg = cfg
        D, H = cfg.d_model, cfg.num_heads
        self.head_dim = D // H
        self.num_heads = H

        self.in_proj = nn.Sequential(
            nn.LayerNorm(cfg.in_dim),
            nn.Linear(cfg.in_dim, D),
        )
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.LayerNorm(D),
                "q": nn.Linear(D, D, bias=False),
                "k": nn.Linear(D, D, bias=False),
                "v": nn.Linear(D, D, bias=False),
                "o": nn.Linear(D, D),
                "norm2": nn.LayerNorm(D),
                "ffn": nn.Sequential(
                    nn.Linear(D, D * 2),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(D * 2, D),
                ),
            })
            for _ in range(cfg.num_segments)
        ])
        self.final_norm = nn.LayerNorm(D)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        B, H, S, D = x.shape
        pos = torch.arange(S, device=x.device, dtype=torch.float32)
        angles = pos[:, None] * self.inv_freq[None, :]
        cos = torch.cos(angles)[None, None, :, :]
        sin = torch.sin(angles)[None, None, :, :]
        xr, xi = x.reshape(B, H, S, D // 2, 2).unbind(-1)
        return torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1).reshape(B, H, S, D)

    def forward(
        self,
        text_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        B, S, _ = text_hidden.shape
        H, Dh = self.num_heads, self.head_dim
        x = self.in_proj(text_hidden)
        layer_states = [x]

        for layer in self.layers:
            h = layer["norm1"](x)
            q = self._apply_rope(layer["q"](h).view(B, S, H, Dh).transpose(1, 2))
            k = self._apply_rope(layer["k"](h).view(B, S, H, Dh).transpose(1, 2))
            v = layer["v"](h).view(B, S, H, Dh).transpose(1, 2)

            logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)
            if attention_mask is not None:
                logits = logits.masked_fill(attention_mask[:, None, None, :] == 0, -1e4)
            attn = F.softmax(logits, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, -1)
            x = x + layer["o"](out)
            x = x + layer["ffn"](layer["norm2"](x))
            layer_states.append(x)

        return {
            "hidden": self.final_norm(x),
            "volume_loss": torch.tensor(0.0, device=x.device),
            "layer_states": layer_states,
        }


# ==============================================================================
# 5. DIAGNOSTICS & REAL PRETRAINED RoPE TEXT ENCODER BENCHMARK
# ==============================================================================

def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


def token_directional_diversity(hidden: torch.Tensor, mask: torch.Tensor) -> float:
    """1 - mean off-diagonal cosine similarity across valid tokens (detects collapse)."""
    vals = []
    for b in range(hidden.shape[0]):
        valid = hidden[b, mask[b].bool()]
        if valid.shape[0] < 2:
            continue
        vn = F.normalize(valid, dim=-1)
        sim = vn @ vn.T
        n = sim.shape[0]
        off_diag = (sim.sum() - sim.trace()) / (n * (n - 1))
        vals.append(1.0 - off_diag.item())
    return float(np.mean(vals)) if vals else 0.0


def run_benchmark(encoder_name: str = "answerdotai/ModernBERT-base", max_prime: int = 100_000_000):
    """
    End-to-end verification using a real pretrained RoPE text encoder:
      A. Prime-Cantor [0, 10^8] lattice geometry & RoPE aliasing audit
      B. Pentachoron volume & token diversity across caterpillar depth
      C. Directional relation / analogy learning & Gaussian noise robustness
         comparing Standard RoPE vs Prime+Gaussian vs Full Caterpillar Pentachoron
    """
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 76)
    print("PRIME-CANTOR CATERPILLAR PENTACHORON QKV PROTOTYPE BENCHMARK")
    print("=" * 76)

    # ------------------------------------------------------------------
    # PART A: [0, 1] -> [0, 100_000_000] Prime-Cantor Space Verification
    # ------------------------------------------------------------------
    print(f"\n[A] Building Prime-Cantor space up to N = {max_prime:,}...")
    space = PrimeCantorSpace(max_value=max_prime, staircase_levels=20)
    print(f"    pi({max_prime:,}) = {space.num_primes:,} primes "
          f"(sieved in {space.sieve_seconds:.2f}s, "
          f"table={space.primes.nbytes / 1e6:.1f} MB)")

    c_grid = space.cantor_coords(4096)
    p_nearest = space.nearest_prime(c_grid * float(max_prime))
    p_rank = space.rank_prime(c_grid)
    assert np.all(np.diff(p_nearest) >= 0), "nearest_prime must be monotonic!"
    assert np.all(np.diff(p_rank) >= 0), "rank_prime must be monotonic!"
    uniq_nearest = int(np.unique(p_nearest).size)
    uniq_rank = int(np.unique(p_rank).size)
    print(f"    4096-point staircase -> unique primes: nearest={uniq_nearest}, rank={uniq_rank} "
          f"(monotonic=True)")
    print(f"    Sample rank primes (first 6): {p_rank[:6].tolist()} ... last 3: {p_rank[-3:].tolist()}")

    # Check RoPE cross-position kernel sharpness (Standard geometric vs Log-Prime)
    D_probe = 32
    rope_prime = PrimeCantorRoPE(D_probe, num_heads=2, prime_space=space, use_hybrid_cantor=False)
    unit_v = torch.ones(1, 2, 128, D_probe) / math.sqrt(D_probe)
    q_p, k_p = rope_prime(unit_v, unit_v)
    kern_p = (q_p[0, 0] @ k_p[0, 0].T).abs()
    off_p = kern_p - torch.eye(128)

    # Compare against standard RoPE (theta=10_000)
    inv_std = 1.0 / (10_000.0 ** (torch.arange(0, D_probe, 2).float() / D_probe))
    pos_probe = torch.arange(128, dtype=torch.float32)
    ang_s = pos_probe[:, None] * inv_std[None, :]
    cos_s, sin_s = torch.cos(ang_s), torch.sin(ang_s)
    u_r, u_i = unit_v[0, 0].reshape(128, D_probe // 2, 2).unbind(-1)
    q_s = torch.stack([u_r * cos_s - u_i * sin_s, u_r * sin_s + u_i * cos_s], dim=-1).reshape(128, D_probe)
    kern_s = (q_s @ q_s.T).abs()
    off_s = kern_s - torch.eye(128)
    print(f"    Standard  RoPE kernel (S=128): max off-diag={off_s.max().item():.4f}, "
          f"mean off-diag={off_s.mean().item():.4f}")
    print(f"    Log-Prime RoPE kernel (S=128): max off-diag={off_p.max().item():.4f}, "
          f"mean off-diag={off_p.mean().item():.4f}")

    # ------------------------------------------------------------------
    # PART B: Load Pretrained RoPE Text Encoder (ModernBERT-base)
    # ------------------------------------------------------------------
    print(f"\n[B] Loading pretrained RoPE text encoder: {encoder_name}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    in_dim = int(encoder.config.hidden_size)
    print(f"    Loaded in {time.perf_counter() - t0:.2f}s | hidden_size={in_dim} | "
          f"global_rope_theta={getattr(encoder.config, 'global_rope_theta', 'n/a')}")

    # Directional relational pairs across 4 distinct semantic relations:
    # (0) Cause -> Effect, (1) Physical -> Abstract Geometry,
    # (2) Light/Warm -> Dark/Cold Contrast, (3) Part -> Whole Structure
    pairs = [
        # Cause -> Effect (relation 0)
        ("Heavy rain poured steadily over the dry valley.", "The swollen river overflowed its muddy banks.", 0),
        ("A sudden spark ignited the dry pine needles.", "Thick smoke rose quickly above the forest ridge.", 0),
        ("Bitter winter wind swept across the shallow pond.", "A solid sheet of clear ice sealed the water.", 0),
        ("The engineer tightened the loose steel bolt.", "The rattling turbine frame became completely steady.", 0),
        ("Sunlight warmed the dark slate roof all afternoon.", "Heat radiated softly into the attic below.", 0),
        ("The baker added fresh yeast to warm dough.", "The soft loaf doubled in volume before baking.", 0),
        ("Strong ocean tides eroded the sandstone cliff.", "Smooth pebbles gathered along the narrow cove.", 0),
        ("A power surge tripped the basement breaker.", "Every overhead lamp in the hallway went dark.", 0),
        # Physical -> Abstract Geometry (relation 1)
        ("Five rigid rods meet symmetrically at equal angles.", "A regular pentachoron encloses positive four-dimensional volume.", 1),
        ("The violinist plucked a taut string at rational nodes.", "Harmonic overtones resonate along orthogonal frequency axes.", 1),
        ("A soap film stretches tightly across a wire loop.", "Minimal surfaces equalize mean curvature at every point.", 1),
        ("A compass traces an exact arc across parchment.", "Rotational symmetry preserves distance under orthogonal transforms.", 1),
        ("Stacked triangular tiles interlock without leaving gaps.", "Simplicial complexes glue local tangent frames continuously.", 1),
        ("Light bends smoothly around a dense glass lens.", "Geodesic paths curve through a Riemannian metric tensor.", 1),
        ("A spinning gyroscope resists changes in its axis.", "Angular momentum aligns along a conserved directional vector.", 1),
        ("Nested wooden stairs step upward by shrinking thirds.", "The Cantor staircase rises monotonically across fractal gaps.", 1),
        # Warm/Bright -> Cold/Dark Contrast (relation 2)
        ("Golden dawn illuminated the bustling coastal harbor.", "Silent midnight shadow covered the deserted pier.", 2),
        ("Glowing embers warmed the crowded mountain cabin.", "Freezing frost glazed the empty stone cellar.", 2),
        ("Bright summer laughter echoed across the sunlit meadow.", "Hushed autumn mist drifted over the quiet marsh.", 2),
        ("Radiant noon heat shimmered over the desert dunes.", "Crisp starlight chilled the barren polar plateau.", 2),
        ("Blazing torches lit the lively courtyard festival.", "Dim moonlight barely reached the locked vault.", 2),
        ("Warm tropical breezes rustled the vivid palm leaves.", "Icy northern gales howled through bare winter pines.", 2),
        ("Freshly brewed coffee steamed in the sunny kitchen.", "Cold melted snow pooled on the dark porch.", 2),
        ("Vibrant orange lanterns brightened the busy market.", "Pale silver fog obscured the silent alley.", 2),
        # Part -> Whole Structure (relation 3)
        ("A single brass gear turns beside a tiny escapement.", "The antique pocket watch measures every passing hour.", 3),
        ("One carved limestone arch supports the side aisle.", "The vaulted gothic cathedral towers above the square.", 3),
        ("A lone copper coil spins inside a magnetic ring.", "The hydroelectric generator powers the entire city grid.", 3),
        ("Each thin cedar rib curves gently from the keel.", "The wooden schooner glides smoothly across open sea.", 3),
        ("A tiny silicon transistor switches current in nanoseconds.", "The modern microprocessor executes billions of instructions.", 3),
        ("One fibrous leaf vein carries water from the stem.", "The towering redwood canopy shades the forest floor.", 3),
        ("A single steel suspension cable anchors the deck.", "The long bridge spans the wide tidal strait.", 3),
        ("Each painted glass tile reflects a narrow beam.", "The grand Byzantine mosaic illuminates the dome.", 3),
    ]

    src_texts = [p[0] for p in pairs]
    dst_texts = [p[1] for p in pairs]
    rel_labels = torch.tensor([p[2] for p in pairs], dtype=torch.long)

    # Split 6 train + 2 val per relation (24 train, 8 val)
    train_idx = [i for i in range(len(pairs)) if (i % 8) < 6]
    val_idx = [i for i in range(len(pairs)) if (i % 8) >= 6]

    def encode_texts(texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        tok = tokenizer(texts, padding=True, truncation=True, max_length=32, return_tensors="pt")
        with torch.no_grad():
            out = encoder(**tok)
        return out.last_hidden_state.float(), tok["attention_mask"]

    t0 = time.perf_counter()
    h_src, m_src = encode_texts(src_texts)
    h_dst, m_dst = encode_texts(dst_texts)
    print(f"    Encoded {len(pairs)} relational pairs (shape={tuple(h_src.shape)}) "
          f"in {time.perf_counter() - t0:.2f}s")

    raw_div = token_directional_diversity(h_src, m_src)
    print(f"    Raw ModernBERT token directional diversity: {raw_div:.4f}")

    # ------------------------------------------------------------------
    # PART C: Head-to-Head Training & Geometry Preservation Benchmark
    # ------------------------------------------------------------------
    cfg = PrimeCaterpillarConfig(
        in_dim=in_dim,
        d_model=128,
        num_heads=4,
        num_segments=4,
        simplex_dim=16,
        plane_multiplier=2,
        sigma_max=0.18,
        target_volume=0.06,  # Regular unit-circumradius 4-simplex max V4 ~= 0.1456
    )

    models = {
        "1_StdRoPE_Baseline": StandardRoPEBaseline(cfg),
        "2_PrimeRoPE+Gauss": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=False
        ),
        "3_Full_PrimeCaterpillar": PrimeCaterpillarTransformer(
            cfg, space, use_gaussian=True, use_planar_pentachoron=True
        ),
    }

    print("\n[C] Training & evaluating 3 QKV architectures on frozen ModernBERT representations...")
    results = {}

    for name, backbone in models.items():
        torch.manual_seed(123)
        rel_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model * 2),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 4),
        )
        # Token-level reconstruction probe to prevent trivial token collapse
        tok_recon = nn.Linear(cfg.d_model, in_dim)
        params = (
            list(backbone.parameters())
            + list(rel_head.parameters())
            + list(tok_recon.parameters())
        )
        n_params = sum(p.numel() for p in backbone.parameters())
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)

        t_train = time.perf_counter()
        backbone.train()
        rel_head.train()
        tok_recon.train()
        grad_ok = True
        for step in range(50):
            opt.zero_grad()
            s_clean = h_src[train_idx]
            d_clean = h_dst[train_idx]
            s_in = s_clean + 0.08 * torch.randn_like(s_clean)
            d_in = d_clean + 0.08 * torch.randn_like(d_clean)
            ms = m_src[train_idx]
            md = m_dst[train_idx]
            y = rel_labels[train_idx]

            os_out = backbone(s_in, ms)
            od_out = backbone(d_in, md)

            ps = mean_pool(os_out["hidden"], ms)
            pd = mean_pool(od_out["hidden"], md)
            delta = pd - ps
            delta_n = F.normalize(delta, dim=-1)

            # 1. Directional relation classification from [delta, ps * pd]
            logits = rel_head(torch.cat([delta, ps * pd], dim=-1))
            cls_loss = F.cross_entropy(logits, y)

            # 2. Analogy directional consistency (same relation aligns, different separates)
            sim = delta_n @ delta_n.T
            same = (y[:, None] == y[None, :]).float()
            eye = torch.eye(len(train_idx))
            pos_mask = same - eye
            neg_mask = 1.0 - same
            pos_loss = ((1.0 - sim) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
            neg_loss = (F.relu(sim - 0.1) * neg_mask).sum() / neg_mask.sum().clamp_min(1.0)

            # 3. Token-level pretrained semantic preservation (tests non-collapsing QKV)
            rec_s = F.normalize(tok_recon(os_out["hidden"]), dim=-1)
            tgt_s = F.normalize(s_clean, dim=-1)
            tok_cos = (rec_s * tgt_s).sum(dim=-1)
            tok_loss = ((1.0 - tok_cos) * ms.float()).sum() / ms.float().sum().clamp_min(1.0)

            # 4. Pentachoron 4-volume preservation
            vol_reg = 0.5 * (os_out["volume_loss"] + od_out["volume_loss"])
            loss = cls_loss + 0.5 * (pos_loss + neg_loss) + 0.5 * tok_loss + 0.5 * vol_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
                grad_ok = False
            opt.step()

        train_sec = time.perf_counter() - t_train

        backbone.eval()
        rel_head.eval()
        tok_recon.eval()
        with torch.no_grad():
            def eval_split(noise_std: float):
                torch.manual_seed(999)
                s_clean = h_src[val_idx]
                d_clean = h_dst[val_idx]
                s_in = s_clean + noise_std * torch.randn_like(s_clean)
                d_in = d_clean + noise_std * torch.randn_like(d_clean)
                ms = m_src[val_idx]
                md = m_dst[val_idx]
                y = rel_labels[val_idx]

                os_out = backbone(s_in, ms)
                od_out = backbone(d_in, md)
                ps = mean_pool(os_out["hidden"], ms)
                pd = mean_pool(od_out["hidden"], md)
                delta = pd - ps
                delta_n = F.normalize(delta, dim=-1)

                logits = rel_head(torch.cat([delta, ps * pd], dim=-1))
                acc = (logits.argmax(dim=-1) == y).float().mean().item()

                sim = delta_n @ delta_n.T
                same = (y[:, None] == y[None, :]).float()
                eye = torch.eye(len(val_idx))
                pos_cos = (sim * (same - eye)).sum() / (same - eye).sum().clamp_min(1.0)
                neg_cos = (sim * (1.0 - same)).sum() / (1.0 - same).sum().clamp_min(1.0)
                sep = (pos_cos - neg_cos).item()
                div = token_directional_diversity(os_out["hidden"], ms)

                rec_s = F.normalize(tok_recon(os_out["hidden"]), dim=-1)
                tgt_s = F.normalize(s_clean, dim=-1)
                tok_fid = ((rec_s * tgt_s).sum(dim=-1) * ms.float()).sum().item() / ms.float().sum().item()

                vols = []
                if "layer_metrics" in os_out:
                    vols = [float(m["volume"].item()) for m in os_out["layer_metrics"]]
                return acc, sep, div, tok_fid, vols

            clean_acc, clean_sep, clean_div, clean_fid, layer_vols = eval_split(0.0)
            noisy_acc, noisy_sep, _, noisy_fid, _ = eval_split(0.45)

        results[name] = {
            "params": n_params,
            "train_sec": train_sec,
            "grad_ok": grad_ok,
            "clean_acc": clean_acc,
            "clean_sep": clean_sep,
            "noisy_acc": noisy_acc,
            "noisy_sep": noisy_sep,
            "token_div": clean_div,
            "token_fid": clean_fid,
            "noisy_fid": noisy_fid,
            "layer_vols": layer_vols,
        }

        reg_max = math.sqrt(5.0) / 96.0 * (2.5 ** 2)  # ~0.1456
        vol_str = (
            " -> ".join(f"{v:.4f} ({100*v/reg_max:.0f}% reg)" for v in layer_vols)
            if layer_vols and any(v > 0 for v in layer_vols)
            else "n/a"
        )
        print(
            f"\n    {name} ({n_params:,} backbone params, {train_sec:.2f}s, grads_ok={grad_ok}):\n"
            f"      Val Clean : acc={clean_acc*100:5.1f}% | dir_sep={clean_sep:+.3f} | "
            f"tok_fid={clean_fid:.3f} | token_div={clean_div:.3f}\n"
            f"      Val Noisy : acc={noisy_acc*100:5.1f}% | dir_sep={noisy_sep:+.3f} | "
            f"tok_fid={noisy_fid:.3f} (sigma_in=0.45)\n"
            f"      Pentachoron V4 (unit shell): {vol_str}"
        )

    print("\n" + "=" * 76)
    return results


if __name__ == "__main__":
    run_benchmark()
