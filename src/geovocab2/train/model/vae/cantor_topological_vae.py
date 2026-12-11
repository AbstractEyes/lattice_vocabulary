import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from geovocab2.train.model.core.david import CantorScaleFusion


class CantorDustLoss(nn.Module):
    """
    Loss that pulls latent representations toward Cantor dust structure.

    Cantor dust properties:
    - Fractal dimension D ≈ 0.6309 (log(2)/log(3))
    - Self-similar at all scales
    - Nowhere dense but uncountably infinite
    - Measure zero but dimensionally rich
    """

    def __init__(self, depth=8, num_scales=4):
        super().__init__()
        self.depth = depth
        self.num_scales = num_scales

        # Pre-compute Cantor set at depth
        self.register_buffer(
            'cantor_points',
            self._generate_cantor_set(depth)
        )

        # Pre-compute scale positions in Cantor space
        self.register_buffer(
            'scale_cantor_coords',
            torch.tensor([
                self._cantor_coordinate(i, num_scales, depth)
                for i in range(num_scales)
            ])
        )

    def _generate_cantor_set(self, depth):
        """
        Generate Cantor set up to given depth.

        Start with [0, 1]
        Remove middle third: [0, 1/3] ∪ [2/3, 1]
        Remove middle thirds again: [0, 1/9] ∪ [2/9, 1/3] ∪ [2/3, 7/9] ∪ [8/9, 1]
        Continue...
        """
        intervals = [[0.0, 1.0]]

        for _ in range(depth):
            new_intervals = []
            for start, end in intervals:
                length = end - start
                third = length / 3
                # Keep left third and right third
                new_intervals.append([start, start + third])
                new_intervals.append([end - third, end])
            intervals = new_intervals

        # Convert intervals to points (midpoints)
        points = torch.tensor([
            [(start + end) / 2] for start, end in intervals
        ])

        return points  # [2^depth, 1]

    def _cantor_coordinate(self, position, max_len, depth):
        """Map position to Cantor coordinate (as in your David model)."""
        x = position / max(1, max_len - 1)
        x = max(1e-6, min(x, 1.0 - 1e-6))

        cantor_val = 0.0
        factor = 0.5

        for _ in range(depth):
            x *= 3.0
            digit = int(x)
            x -= digit

            if digit == 2:
                cantor_val += factor

            factor *= 0.5

        return cantor_val

    def forward(self, latent_positions, scale_idx=None):
        """
        Compute distance from latent to Cantor dust.

        Args:
            latent_positions: [B, num_scales] - position in [0,1] for each scale
            scale_idx: Optional scale index to enforce specific position

        Returns:
            loss: scalar - distance to Cantor dust
        """
        # 1. Distance to nearest Cantor point
        # latent_positions: [B, num_scales]
        # cantor_points: [2^depth, 1]

        distances = torch.cdist(
            latent_positions.unsqueeze(-1),  # [B, num_scales, 1]
            self.cantor_points.unsqueeze(0).expand(latent_positions.shape[0], -1, -1)  # [B, 2^depth, 1]
        )  # [B, num_scales, 2^depth]

        # Minimum distance to any Cantor point
        min_distances, _ = distances.min(dim=-1)  # [B, num_scales]

        # 2. If scale_idx provided, enforce specific Cantor coordinate
        if scale_idx is not None:
            target_coords = self.scale_cantor_coords[scale_idx]  # [num_scales]
            position_loss = (latent_positions - target_coords.unsqueeze(0)) ** 2
            min_distances = min_distances + position_loss

        # 3. Self-similarity penalty
        # Cantor set is self-similar: f(3x) = f(x) for x in Cantor set
        # Check if 3x also near Cantor points
        scaled_positions = (latent_positions * 3) % 1.0  # Wrap around
        scaled_distances = torch.cdist(
            scaled_positions.unsqueeze(-1),
            self.cantor_points.unsqueeze(0).expand(latent_positions.shape[0], -1, -1)
        )
        min_scaled_distances, _ = scaled_distances.min(dim=-1)

        # Should be similar (self-similarity)
        self_similarity_loss = torch.abs(min_distances - min_scaled_distances)

        # 4. Fractal dimension penalty
        # Box-counting dimension should be ≈ 0.6309
        box_dimension = self._estimate_box_dimension(latent_positions)
        target_dimension = np.log(2) / np.log(3)  # ≈ 0.6309
        dimension_loss = (box_dimension - target_dimension) ** 2

        # Combined loss
        cantor_loss = (
                min_distances.mean() +  # Near Cantor points
                0.1 * self_similarity_loss.mean() +  # Self-similar
                0.01 * dimension_loss  # Correct fractal dimension
        )

        return cantor_loss

    def _estimate_box_dimension(self, positions):
        """
        Estimate box-counting dimension of point set.
        D = lim_{ε→0} log(N(ε)) / log(1/ε)
        """
        B, S = positions.shape

        # Count boxes at different scales
        scales = [0.1, 0.05, 0.01]
        counts = []

        for epsilon in scales:
            # Discretize into boxes
            boxes = (positions / epsilon).long()
            # Count unique boxes
            unique_boxes = len(torch.unique(boxes, dim=0))
            counts.append(unique_boxes)

        # Linear regression on log-log plot
        log_counts = np.log(counts)
        log_inv_scales = np.log([1 / s for s in scales])

        # Slope is dimension
        dimension = np.polyfit(log_inv_scales, log_counts, 1)[0]

        return torch.tensor(dimension, device=positions.device)


class TopologicalPentachoronLoss(nn.Module):
    """
    Ensure pentachora maintain correct topology.

    Pentachoron (4-simplex) topology:
    - Betti numbers: β_0=1, β_1=0, β_2=0, β_3=0, β_4=0
    - Euler characteristic: χ = 1
    - Connected, simply connected, contractible
    """

    def __init__(self):
        super().__init__()

    def forward(self, vertices):
        """
        Verify pentachoron topology.

        Args:
            vertices: [B, 5, dim] - 5 vertices of pentachoron

        Returns:
            loss: scalar - topology violation penalty
        """
        B, V, D = vertices.shape
        assert V == 5, "Must have 5 vertices for pentachoron"

        # 1. Connectivity loss - all vertices must be connected
        # Compute pairwise distances
        distances = torch.cdist(vertices, vertices)  # [B, 5, 5]

        # All distances should be > 0 (no degenerate vertices)
        # But not too large (stays compact)
        min_dist = distances[distances > 0].min()
        max_dist = distances.max()

        connectivity_loss = F.relu(0.1 - min_dist) + F.relu(max_dist - 10.0)

        # 2. Simplicial structure - verify edges form valid simplex
        # A 4-simplex has C(5,2)=10 edges, C(5,3)=10 faces, C(5,4)=5 tetrahedra

        # Volume should be positive (non-degenerate)
        volume = self._compute_volume(vertices)
        volume_loss = F.relu(-volume + 1e-6)  # Penalize if volume <= 0

        # 3. Euler characteristic should be 1
        # For simplex: χ = Σ(-1)^k * f_k where f_k = # of k-faces
        # 4-simplex: χ = 1 - 10 + 10 - 5 + 1 = 1 ✓ (always true for simplex)
        # But we can check if structure is simplicial

        euler_loss = torch.tensor(0.0, device=vertices.device)  # Always satisfied

        # 4. Persistent homology - no spurious holes
        # Compute persistence diagram and ensure β_1 = β_2 = β_3 = 0
        persistence_loss = self._persistent_homology_loss(vertices)

        # Combined
        topo_loss = (
                connectivity_loss +
                volume_loss +
                euler_loss +
                0.1 * persistence_loss
        )

        return topo_loss

    def _compute_volume(self, vertices):
        """Compute 4-simplex volume using Cayley-Menger."""
        B = vertices.shape[0]

        # Compute distance matrix
        distances = torch.cdist(vertices, vertices)

        # Build Cayley-Menger matrix
        n = 5
        CM = torch.zeros(B, n + 1, n + 1, device=vertices.device)
        CM[:, 0, 1:] = 1
        CM[:, 1:, 0] = 1
        CM[:, 1:, 1:] = distances ** 2

        # Zero diagonal
        for i in range(1, n + 1):
            CM[:, i, i] = 0

        # Compute determinant
        det = torch.linalg.det(CM)

        # Volume for 4-simplex: V^2 = -det(CM) / (2^4 * (4!)^2) = -det(CM) / 9216
        volume = torch.sqrt((-det / 9216.0).clamp(min=0.0) + 1e-12)

        return volume

    def _persistent_homology_loss(self, vertices):
        """
        Compute persistent homology proxy and penalize unexpected 1-cycles per batch item.
        """
        B, V, D = vertices.shape
        distances = torch.cdist(vertices, vertices)
        persistence_loss = vertices.sum() * 0.0

        max_dist = distances.detach().max()
        epsilons = torch.linspace(0, max_dist, 10, device=vertices.device)

        for eps in epsilons:
            adj = (distances < eps).float()
            # Zero diagonal so self-loops are excluded
            eye = torch.eye(V, device=vertices.device).unsqueeze(0)
            adj = adj * (1.0 - eye)

            batch_cycle_penalty = vertices.sum() * 0.0
            for b in range(B):
                components = self._count_connected_components(adj[b])
                n_edges = adj[b].sum() / 2.0
                # Maximum acyclic edges in a forest on V vertices with c components is V - c
                max_tree_edges = float(V - components)
                batch_cycle_penalty = batch_cycle_penalty + F.relu(n_edges - max_tree_edges)
            persistence_loss = persistence_loss + (batch_cycle_penalty / max(1, B))

        return persistence_loss / len(epsilons)

    def _count_connected_components(self, adj):
        """Count connected components in a single [V, V] adjacency matrix."""
        if adj.ndim == 3:
            adj = adj[0]
        n = adj.shape[0]
        visited = [False] * n
        components = 0

        for i in range(n):
            if not visited[i]:
                queue = [i]
                visited[i] = True
                while queue:
                    node = queue.pop(0)
                    neighbors = torch.where(adj[node] > 0)[0]
                    for neighbor in neighbors:
                        nb = int(neighbor.item())
                        if not visited[nb]:
                            visited[nb] = True
                            queue.append(nb)
                components += 1

        return components


class GeometricVAELoss(nn.Module):
    """
    Combined loss for Geometric VAE with Cantor dust and topology.
    """

    def __init__(
            self,
            scales=[512, 4096, 8192, 16384],
            cantor_depth=8,
            use_lpips=False
    ):
        super().__init__()
        self.scales = scales

        if use_lpips:
            try:
                import lpips
                self.lpips_model = lpips.LPIPS(net='vgg')
            except ImportError:
                self.lpips_model = None
        else:
            self.lpips_model = None

        self.cantor_loss_fn = CantorDustLoss(
            depth=cantor_depth,
            num_scales=len(scales)
        )
        self.topo_loss_fn = TopologicalPentachoronLoss()

    def forward(
            self,
            image,
            reconstructed,
            vertices_dict,
            latent_positions,
            discriminator=None
    ):
        B = image.shape[0]

        if self.lpips_model is not None:
            recon_loss = self.lpips_model(image, reconstructed).mean()
        else:
            recon_loss = F.mse_loss(image, reconstructed)

        cantor_loss = self.cantor_loss_fn(latent_positions).mean()

        topo_loss = image.sum() * 0.0
        for scale, vertices in vertices_dict.items():
            topo_loss = topo_loss + self.topo_loss_fn(vertices).mean()
        topo_loss = topo_loss / max(1, len(vertices_dict))

        volume_consistency_loss = image.sum() * 0.0
        volumes = []
        for scale, vertices in vertices_dict.items():
            vol = self.topo_loss_fn._compute_volume(vertices)
            volumes.append(vol)

        if len(volumes) > 1:
            volumes_tensor = torch.stack(volumes, dim=1)
            volume_std = volumes_tensor.std(dim=1).mean()
            target_volume = 0.29514
            volume_target_loss = ((volumes_tensor.mean(dim=1) - target_volume) ** 2).mean()
            volume_consistency_loss = volume_std + volume_target_loss

        adversarial_loss = image.sum() * 0.0
        if discriminator is not None:
            fake_pred = discriminator(reconstructed)
            adversarial_loss = -fake_pred.mean()

        geometric_consistency_loss = image.sum() * 0.0
        if len(vertices_dict) > 1:
            scale_list = sorted(vertices_dict.keys())
            for i in range(len(scale_list) - 1):
                scale_a = scale_list[i]
                scale_b = scale_list[i + 1]
                dist_a = torch.cdist(vertices_dict[scale_a], vertices_dict[scale_a])
                dist_b = torch.cdist(vertices_dict[scale_b], vertices_dict[scale_b])
                dist_a_norm = dist_a / (dist_a.mean(dim=(1, 2), keepdim=True) + 1e-8)
                dist_b_norm = dist_b / (dist_b.mean(dim=(1, 2), keepdim=True) + 1e-8)
                geometric_consistency_loss = geometric_consistency_loss + F.mse_loss(dist_a_norm, dist_b_norm)

        total_loss = (
                1.0 * recon_loss +
                0.5 * adversarial_loss +
                0.1 * cantor_loss +
                0.1 * topo_loss +
                0.05 * volume_consistency_loss +
                0.05 * geometric_consistency_loss
        )

        loss_dict = {
            'total': total_loss.item(),
            'reconstruction': recon_loss.item(),
            'adversarial': adversarial_loss.item(),
            'cantor': cantor_loss.item(),
            'topology': topo_loss.item(),
            'volume_consistency': volume_consistency_loss.item(),
            'geometric_consistency': geometric_consistency_loss.item(),
        }

        return total_loss, loss_dict


class CantorScaleFusion(nn.Module):
    """Multi-scale feature fusion projecting per-scale pentachoron centroids into a unified latent."""

    def __init__(self, feature_dim: int, scales: list, num_heads: int = 8, cantor_depth: int = 8):
        super().__init__()
        self.feature_dim = feature_dim
        self.scales = scales
        self.scale_projs = nn.ModuleList([nn.Linear(s, feature_dim) for s in scales])
        self.base_proj = nn.Linear(1024, feature_dim)
        self.weights = nn.Parameter(torch.ones(len(scales)))

    def forward(self, features: torch.Tensor, scale_features: list) -> torch.Tensor:
        w = F.softmax(self.weights, dim=0)
        fused = self.base_proj(features)
        for i, (proj, sf) in enumerate(zip(self.scale_projs, scale_features)):
            fused = fused + w[i] * proj(sf)
        return fused


class CantorTopologicalVAE(nn.Module):
    """
    VAE with Cantor dust structure and topological pentachoron constraints.
    """

    def __init__(
            self,
            scales=[64, 128],
            input_channels=3,
            image_size=64
    ):
        super().__init__()
        self.scales = list(scales)
        self.num_scales = len(self.scales)
        self.input_channels = input_channels
        self.image_size = image_size
        self.latent_dim = max(self.scales)

        self.image_encoder = self._build_encoder(input_channels)

        self.pentachoron_extractors = nn.ModuleDict({
            str(scale): nn.Sequential(
                nn.Linear(1024, scale * 2),
                nn.LayerNorm(scale * 2),
                nn.GELU(),
                nn.Linear(scale * 2, 5 * scale)
            )
            for scale in self.scales
        })

        self.position_predictor = nn.Sequential(
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Linear(256, self.num_scales),
            nn.Sigmoid()
        )

        self.cantor_fusion = CantorScaleFusion(
            feature_dim=self.latent_dim,
            scales=self.scales,
            num_heads=8,
            cantor_depth=8
        )

        self.decoder_fc = nn.Sequential(
            nn.Linear(self.latent_dim, 64 * 8 * 8),
            nn.GELU(),
        )
        self.decoder_conv = self._build_decoder(input_channels, image_size)
        self.loss_fn = GeometricVAELoss(scales=self.scales, use_lpips=False)

    def _build_encoder(self, in_channels):
        """CNN encoder for images mapping [B, C, H, W] -> [B, 1024]."""
        return nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 1024)
        )

    def _build_decoder(self, out_channels, image_size):
        """CNN decoder mapping [B, 64, 8, 8] -> [B, C, H, W]."""
        return nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, out_channels, 3, 1, 1),
            nn.Sigmoid()
        )

    def encode(self, image):
        B = image.shape[0]
        features = self.image_encoder(image)  # [B, 1024]
        latent_positions = self.position_predictor(features)  # [B, num_scales]

        vertices_dict = {}
        features_list = []

        for scale in self.scales:
            vertices_flat = self.pentachoron_extractors[str(scale)](features)
            vertices = vertices_flat.view(B, 5, scale)
            vertices = F.normalize(vertices, dim=-1)
            vertices_dict[scale] = vertices
            features_list.append(vertices.mean(dim=1))

        fused = self.cantor_fusion(features=features, scale_features=features_list)
        return vertices_dict, latent_positions, fused

    def decode(self, fused_features, target_size=None):
        """Decode purely from fused latent features (no target image leakage)."""
        B = fused_features.shape[0]
        h = self.decoder_fc(fused_features).view(B, 64, 8, 8)
        out = self.decoder_conv(h)
        size = target_size or (self.image_size, self.image_size)
        if out.shape[-2:] != size:
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)
        return out

    def forward(self, image):
        vertices_dict, latent_positions, fused = self.encode(image)
        reconstructed = self.decode(fused, target_size=(image.shape[-2], image.shape[-1]))
        return reconstructed, vertices_dict, latent_positions