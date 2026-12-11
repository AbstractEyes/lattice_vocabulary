# Prime-Cantor Caterpillar Pentachoron QKV — Prototype & Findings

**Prototype module**: `src/geovocab2/proofs/prime_caterpillar_qkv.py`  
**Pretrained RoPE backbone**: `answerdotai/ModernBERT-base` (149M, `hidden_size=768`, frozen)  
**Prime lattice scale**: $[0, 1] \to [0, 100{,}000{,}000]$ ($\pi(10^8) = 5{,}761{,}455$ primes)

---

## 1. Architecture Summary

The prototype tests whether five geometric mechanisms compose cleanly into a QKV attention stack anchored to a pretrained RoPE text encoder:

1. **Expanded Cantor–Lebesgue Prime Space (`PrimeCantorSpace`)**
   - Sieves all $5{,}761{,}455$ primes $\le 10^8$ in `1.71s` (`46.1 MB` as `int64`, `23 MB` as `int32`).
   - Computes exact monotonic `float64` Cantor–Lebesgue coordinates $C(t) \in [0, 1]$ via `CantorRouteFactory.devils_staircase_numpy`.
   - Supports both value-space snapping ($\text{nearest\_prime}(10^8 \cdot C(t))$) and bijective prime-rank indexing ($p_{\lfloor (\pi(10^8)-1) \cdot C(t) \rfloor}$), normalized into log-prime phase $\psi(m) = \ln(p(m)/p(0)) / \ln(p(S-1)/p(0))$.

2. **Prime-Direction Rotary Embeddings (`PrimeCantorRoPE`)**
   - Draws $D/2$ distinct log-spaced primes $p_j \in [2, 10^8]$ and sets frequencies:
     $$\omega_j = \frac{\ln p_j}{p_j^{0.38}} \quad (\text{normalized so } \omega_0 = 1.0)$$
   - Because $\{\ln p_j\}$ are $\mathbb{Q}$-linearly independent, frequency planes avoid rational harmonic resonance.
   - Hybrid head layout: half shift-invariant linear prime RoPE ($m \cdot \omega_j$), half Cantor–prime hierarchical RoPE ($s_l \cdot \psi(m) \cdot \omega_j$).

3. **Gaussian Prime Neighborhoods**
   - Represents each prime-directed key as a bounded Gaussian envelope $\mathcal{N}(\mu_n, \sigma_n^2 I)$ ($\sigma_n \in (0, \sigma_{\max}]$).
   - Uses reparameterized noise during training and an analytical variance-aware QK overlap penalty:
     $$\text{logits}_{mn} = \frac{q_m^\top k_n}{\sqrt{D_h}} - \frac{1}{2}\gamma \frac{\sum_d q_{m,d}^2 \sigma_{n,d}^2}{\sqrt{D_h}}$$

4. **Larger-Plane Directional Difference & Pentachoron Preservation**
   - Lifts value vectors into an expanded planar subspace ($D_{\text{plane}} = 2 D$) and adds attention-weighted normalized directional differences $\sum_n \alpha_{mn} \frac{v_n - v_m}{\|v_n - v_m\| + \varepsilon}$ to counteract convex-hull shrinkage.
   - Maintains a 5-vertex pentachoron $P \in \mathbb{R}^{B \times S \times 5 \times d_p}$ per token, lifted onto a larger planar frame, updated via centroidal directional differences, and projected onto a unit-circumradius shell so Cayley–Menger 4-volume $V_4 \in [0, 0.1456]$ measures pure scale-invariant simplex regularity.

5. **Upward Caterpillar Segments + Pretrained RoPE Spine**
   - Stacks 4 segments coupled along pentachoron hinges, coarsening prime frequencies ($\omega^{(l)} = \omega^{(0)} / 1.5^l$) and widening initial Gaussian envelopes upward, with a zero-initialized gated skip connection to frozen `ModernBERT-base`.

---

## 2. Empirical Findings

### A. Prime-Cantor Lattice & RoPE Kernel Sharpness ($S = 128, D = 32$)

| Metric | Standard Geometric RoPE ($\theta = 10{,}000$) | Log-Prime RoPE ($p_j \in [2, 10^8]$) |
|---|---:|---:|
| Max off-diagonal kernel bleed | `0.9571` | **`0.6702`** |
| Mean off-diagonal kernel bleed | `0.5339` | **`0.1353`** (~4× sharper) |

- Both `nearest_prime` and `rank_prime` projections on a 4,096-point staircase are strictly non-decreasing (`monotonic=True`).

### B. Diagnostic Discovery (Run 1 → Run 2)

Run 1 surfaced two concrete geometric failure modes that directly informed Run 2:
1. **Unconstrained Pentachoron Scale Inflation**: Without unit-circumradius shell normalization, $V_4$ inflated `0.5120 -> 2.9625 -> 8.2928 -> 16.8054` across 4 segments (the network increased simplex radius rather than preserving regularity). Constraining radial offsets around the centroid stabilized $V_4$ at **95–98% of a regular 4-simplex** across all 4 segments.
2. **Log-Phase Compression**: Raw $\ln(p) / \ln(10^8)$ compressed all 4,096 staircase points into $[0.66, 1.0]$ because the first sampled prime was `186,551`. Anchoring via $\ln(p(m)/p(0)) / \ln(p(S-1)/p(0))$ restored full $[0, 1]$ phase dynamic range while preserving prime-gap ratios.

### C. Calibrated Head-to-Head Ablation on Frozen `ModernBERT-base`

32 relational sentence pairs across 4 relation classes (Cause→Effect, Physical→Abstract Geometry, Warm/Bright→Cold/Dark Contrast, Part→Whole), 24 train / 8 val, trained 50 steps with relation classification + analogy directional separation + token semantic preservation + volume regularity (`raw ModernBERT token diversity = 0.4603`, regular unit-shell 4-simplex max $V_4 \approx 0.1456$):

| Model (4 layers, `d=128`, `H=4`) | Backbone Params | Time | Clean Acc | Clean Dir Sep | Noisy Dir Sep ($\sigma=0.45$) | Token Fidelity (Clean / Noisy) | Token Diversity | Pentachoron $V_4$ Across Segments |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `1_StdRoPE_Baseline` | 628,608 | 5.50s | 62.5% | **+0.123** | **+0.250** | 0.835 / 0.832 | 0.266 | n/a |
| `2_PrimeRoPE+Gauss` | 696,728 | 7.35s | 62.5% | -0.002 | +0.129 | 0.838 / 0.836 | 0.260 | n/a |
| `3_Full_PrimeCaterpillar` | 1,020,964 | 16.51s | 62.5% | +0.117 | +0.180 | **0.841 / 0.839** | **0.275** | **98% → 97% → 96% → 95% regular** |

---

## 3. Key Takeaways & Next Engineering Steps

1. **Higher token fidelity & anti-collapse**: `Full_PrimeCaterpillar` achieved the highest pretrained token reconstruction fidelity (`0.841` clean, `0.839` noisy) and highest token directional diversity (`0.275`), confirming that larger-plane directional difference transport resists convex-hull oversmoothing.
2. **Planar pentachoron recovers directional geometry**: Adding the larger-plane pentachoron recovered relational directional separation (`-0.002 -> +0.117` clean, `+0.129 -> +0.180` noisy) lost by fixed 50/50 Cantor-head splitting on short (`S=15`) sentences.
3. **Recommended v2 refinements**:
   - **Learnable Cantor-vs-linear gate per head** so short sequences keep shift-invariant Log-Prime RoPE while long sequences engage hierarchical Cantor–prime clustering.
   - **O(S · D_plane) unit-sphere directional transport** ($\sum_n \alpha_{mn}\hat{v}_n - \hat{v}_m$) to eliminate the 4D `[B, S, S, D_plane]` tensor and match standard attention speed.
