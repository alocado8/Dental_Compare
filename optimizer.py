"""
The Tracker: Online Pose Optimization Module for AI Oral Twin

This module performs rigid body registration by optimizing 6DoF pose parameters
to align a pre-trained Neural SDF with a 2D target image.

Core Philosophy:
    - The SDF network is FROZEN (rigid body constraint)
    - Only the pose parameters are optimized
    - Uses differentiable rendering to compute silhouette loss

Pipeline:
    1. Load frozen SDF network (T0 geometry)
    2. Load target 2D image/mask (T1 observation)
    3. Initialize pose parameters
    4. Optimize pose via gradient descent on rendering loss
    5. Output: 4x4 transformation matrix + residual heatmap
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, Dict, Optional
from tqdm import tqdm
import time
import matplotlib.pyplot as plt

from model import SDFNet, PoseParameters
from baker import SDFBaker


class DifferentiableRenderer:
    """
    Simplified differentiable renderer for SDF-based silhouette projection.

    Method: Orthographic projection with SDF querying
        1. Transform 3D points using current pose
        2. Project to 2D image plane
        3. Query SDF to determine if point is on surface
        4. Generate binary silhouette
        5. Compare with target mask
    """

    def __init__(
        self,
        image_height: int,
        image_width: int,
        device: str = 'cuda'
    ):
        """
        Initialize the renderer.

        Args:
            image_height: Target image height
            image_width: Target image width
            device: Computation device
        """
        self.H = image_height
        self.W = image_width
        self.device = device

        # Create pixel grid for projection
        self.pixel_grid = self._create_pixel_grid()

    def _create_pixel_grid(self) -> torch.Tensor:
        """Create a grid of pixel coordinates."""
        y_coords = torch.linspace(-1, 1, self.H, device=self.device)
        x_coords = torch.linspace(-1, 1, self.W, device=self.device)

        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')

        # Stack to (H, W, 2)
        grid = torch.stack([xx, yy], dim=-1)

        return grid

    def render_silhouette(
        self,
        sdf_net: SDFNet,
        pose: PoseParameters,
        num_depth_samples: int = 128,
        sdf_threshold: float = 0.02,
        depth_range: Tuple[float, float] = (-2.0, 2.0)
    ) -> torch.Tensor:
        """
        Render a silhouette by ray marching through the SDF.

        Args:
            sdf_net: Frozen SDF network
            pose: Current pose parameters
            num_depth_samples: Number of samples along each ray
            sdf_threshold: Threshold for surface detection
            depth_range: (near, far) clipping planes

        Returns:
            Silhouette mask of shape (H, W) with values in [0, 1]
        """
        # Generate 3D rays for each pixel
        rays = self._generate_rays(num_depth_samples, depth_range)  # (H, W, D, 3)

        # Transform rays by inverse pose (world to object space)
        rays_transformed = self._transform_rays(rays, pose)

        # Query SDF for all points
        batch_size = 100000
        H, W, D, _ = rays_transformed.shape
        rays_flat = rays_transformed.reshape(-1, 3)

        sdf_values = []
        for i in range(0, len(rays_flat), batch_size):
            batch = rays_flat[i:i+batch_size]
            sdf_batch = sdf_net(batch)
            sdf_values.append(sdf_batch)

        sdf_values = torch.cat(sdf_values, dim=0).reshape(H, W, D)

        # Find surface intersection (where SDF ≈ 0)
        # For each ray, if any sample is near surface, mark pixel as occupied
        surface_mask = (torch.abs(sdf_values) < sdf_threshold).any(dim=-1).float()

        return surface_mask

    def render_silhouette_fast(
        self,
        sdf_net: SDFNet,
        pose: PoseParameters,
        num_points: int = 50000,
        sdf_threshold: float = 0.02,
        sigma: float = 2.0
    ) -> torch.Tensor:
        """
        Fast silhouette rendering using surface point projection.

        Instead of ray marching, we:
        1. Sample points from the SDF near the surface
        2. Transform them by the pose
        3. Project to 2D
        4. Rasterize with Gaussian splatting

        Args:
            sdf_net: Frozen SDF network
            pose: Current pose parameters
            num_points: Number of surface points to sample
            sdf_threshold: SDF threshold for surface points
            sigma: Gaussian sigma for splatting

        Returns:
            Silhouette mask of shape (H, W)
        """
        # Sample points in 3D space
        points_3d = self._sample_surface_points(sdf_net, num_points, sdf_threshold)

        if len(points_3d) == 0:
            return torch.zeros(self.H, self.W, device=self.device)

        # Transform points by pose
        points_transformed = pose.transform_points(points_3d)

        # Project to 2D (orthographic projection: just drop Z)
        points_2d = points_transformed[:, :2]  # (N, 2)

        # Rasterize using differentiable Gaussian splatting
        silhouette = self._rasterize_points(points_2d, sigma)

        return silhouette

    def _generate_rays(
        self,
        num_depth_samples: int,
        depth_range: Tuple[float, float]
    ) -> torch.Tensor:
        """
        Generate 3D rays for each pixel.

        Args:
            num_depth_samples: Samples along each ray
            depth_range: (near, far) depth

        Returns:
            Rays of shape (H, W, D, 3)
        """
        # Depth samples
        z_vals = torch.linspace(
            depth_range[0],
            depth_range[1],
            num_depth_samples,
            device=self.device
        )

        # Expand grid to 3D
        H, W = self.H, self.W
        x = self.pixel_grid[:, :, 0].unsqueeze(-1).expand(H, W, num_depth_samples)
        y = self.pixel_grid[:, :, 1].unsqueeze(-1).expand(H, W, num_depth_samples)
        z = z_vals.reshape(1, 1, -1).expand(H, W, num_depth_samples)

        rays = torch.stack([x, y, z], dim=-1)  # (H, W, D, 3)

        return rays

    def _transform_rays(
        self,
        rays: torch.Tensor,
        pose: PoseParameters
    ) -> torch.Tensor:
        """Apply inverse pose transformation to rays."""
        H, W, D, _ = rays.shape

        # Get transformation matrix
        T = pose.get_transformation_matrix()

        # Inverse transformation (world to object)
        T_inv = torch.inverse(T)
        R_inv = T_inv[:3, :3]
        t_inv = T_inv[:3, 3]

        # Apply transformation
        rays_flat = rays.reshape(-1, 3)
        rays_transformed = (R_inv @ rays_flat.T).T + t_inv

        return rays_transformed.reshape(H, W, D, 3)

    def _sample_surface_points(
        self,
        sdf_net: SDFNet,
        num_points: int,
        sdf_threshold: float
    ) -> torch.Tensor:
        """Sample points near the SDF surface."""
        # Sample random points in [-1, 1]^3
        points = torch.rand(num_points * 3, 3, device=self.device) * 2 - 1

        # Query SDF
        with torch.no_grad():
            batch_size = 100000
            sdf_values = []
            for i in range(0, len(points), batch_size):
                batch = points[i:i+batch_size]
                sdf_batch = sdf_net(batch)
                sdf_values.append(sdf_batch)

            sdf_values = torch.cat(sdf_values, dim=0).squeeze()

        # Filter points near surface
        mask = torch.abs(sdf_values) < sdf_threshold
        surface_points = points[mask]

        # If not enough points, return what we have
        if len(surface_points) < num_points:
            return surface_points

        # Randomly select num_points
        indices = torch.randperm(len(surface_points))[:num_points]
        return surface_points[indices]

    def _rasterize_points(
        self,
        points_2d: torch.Tensor,
        sigma: float
    ) -> torch.Tensor:
        """
        Rasterize 2D points onto image grid using Gaussian splatting.

        Args:
            points_2d: Points of shape (N, 2) in [-1, 1]
            sigma: Gaussian standard deviation

        Returns:
            Rasterized image of shape (H, W)
        """
        # Convert points from [-1, 1] to pixel coordinates
        points_pixel = (points_2d + 1) * 0.5  # [0, 1]
        points_pixel[:, 0] *= self.W
        points_pixel[:, 1] *= self.H

        # Create pixel grid in pixel coordinates
        y_coords = torch.arange(self.H, device=self.device, dtype=torch.float32)
        x_coords = torch.arange(self.W, device=self.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixel_coords = torch.stack([xx, yy], dim=-1)  # (H, W, 2)

        # Compute Gaussian influence for each point
        # This is memory intensive, so we process in batches
        image = torch.zeros(self.H, self.W, device=self.device)

        batch_size = 1000
        for i in range(0, len(points_pixel), batch_size):
            batch_points = points_pixel[i:i+batch_size]  # (B, 2)

            # Compute distance from each pixel to each point
            # (H, W, 1, 2) - (1, 1, B, 2) -> (H, W, B)
            diff = pixel_coords.unsqueeze(2) - batch_points.unsqueeze(0).unsqueeze(0)
            dist_sq = (diff ** 2).sum(dim=-1)

            # Gaussian kernel
            gaussian = torch.exp(-dist_sq / (2 * sigma ** 2))

            # Accumulate
            image += gaussian.sum(dim=-1)

        # Normalize to [0, 1]
        image = torch.clamp(image / (image.max() + 1e-8), 0, 1)

        return image


class PoseOptimizer:
    """
    Optimizes 6DoF pose to align SDF with target 2D image.

    The optimization minimizes:
        Loss = MSE(rendered_silhouette, target_mask)
    """

    def __init__(
        self,
        sdf_net: SDFNet,
        target_image: np.ndarray,
        device: str = 'cuda'
    ):
        """
        Initialize the pose optimizer.

        Args:
            sdf_net: Pre-trained (frozen) SDF network
            target_image: Target image/mask (H, W) or (H, W, 3)
            device: Computation device
        """
        self.device = device

        # Freeze SDF network (CRITICAL!)
        self.sdf_net = sdf_net.to(device)
        self.sdf_net.freeze()
        self.sdf_net.eval()

        # Process target image
        self.target_mask = self._preprocess_target(target_image)

        # Create renderer
        H, W = self.target_mask.shape
        self.renderer = DifferentiableRenderer(H, W, device)

        print(f"🎯 Pose Optimizer initialized")
        print(f"  - Image size: {H}x{W}")
        print(f"  - Device: {device}")
        print(f"  - SDF network frozen: {not any(p.requires_grad for p in self.sdf_net.parameters())}")

    def _preprocess_target(self, image: np.ndarray) -> torch.Tensor:
        """Convert target image to binary mask."""
        if len(image.shape) == 3:
            # Convert to grayscale
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0

        # Threshold to binary
        mask = (image > 0.5).astype(np.float32)

        # Convert to torch
        mask_tensor = torch.FloatTensor(mask).to(self.device)

        return mask_tensor

    def optimize(
        self,
        init_translation: np.ndarray = np.array([0.0, 0.0, 0.0]),
        init_rotation: np.ndarray = np.array([0.0, 0.0, 0.0]),
        num_iterations: int = 200,
        learning_rate: float = 0.01,
        render_mode: str = 'fast'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Optimize pose parameters to match target mask.

        Args:
            init_translation: Initial translation vector
            init_rotation: Initial rotation (axis-angle)
            num_iterations: Number of optimization iterations
            learning_rate: Learning rate for optimizer
            render_mode: 'fast' or 'raymarching'

        Returns:
            transformation_matrix: 4x4 transformation matrix
            residual_map: Pixel-wise error heatmap
        """
        print("\n" + "=" * 70)
        print("🚀 STARTING POSE OPTIMIZATION")
        print("=" * 70)

        # Initialize pose parameters
        pose = PoseParameters(
            translation=init_translation,
            rotation=init_rotation,
            rotation_mode='axis_angle'
        ).to(self.device)

        # Optimizer (only updates pose!)
        optimizer = optim.Adam(pose.parameters(), lr=learning_rate)

        # Loss criterion
        criterion = nn.MSELoss()

        # Optimization loop
        losses = []
        best_loss = float('inf')
        best_pose_state = None

        print(f"\n📊 Optimization settings:")
        print(f"  - Iterations: {num_iterations}")
        print(f"  - Learning rate: {learning_rate}")
        print(f"  - Render mode: {render_mode}")

        start_time = time.time()

        pbar = tqdm(range(num_iterations), desc="Optimizing")

        for iteration in pbar:
            optimizer.zero_grad()

            # Render silhouette with current pose
            if render_mode == 'fast':
                rendered = self.renderer.render_silhouette_fast(
                    self.sdf_net,
                    pose,
                    num_points=50000
                )
            else:
                rendered = self.renderer.render_silhouette(
                    self.sdf_net,
                    pose,
                    num_depth_samples=64
                )

            # Compute loss
            loss = criterion(rendered, self.target_mask)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Track statistics
            loss_value = loss.item()
            losses.append(loss_value)

            pbar.set_postfix({'loss': f'{loss_value:.6f}'})

            # Save best pose
            if loss_value < best_loss:
                best_loss = loss_value
                best_pose_state = {
                    'translation': pose.translation.detach().clone(),
                    'rotation': pose.rotation.detach().clone()
                }

            # Print periodic updates
            if (iteration + 1) % 50 == 0:
                T = pose.get_transformation_matrix()
                print(f"\nIter {iteration+1:3d} | Loss: {loss_value:.6f} | "
                      f"Trans: [{pose.translation[0]:.3f}, {pose.translation[1]:.3f}, {pose.translation[2]:.3f}]")

        optimization_time = time.time() - start_time

        # Restore best pose
        if best_pose_state is not None:
            pose.translation.data = best_pose_state['translation']
            pose.rotation.data = best_pose_state['rotation']

        # Get final transformation matrix
        transformation_matrix = pose.get_transformation_matrix().detach().cpu().numpy()

        # Compute residual map
        with torch.no_grad():
            if render_mode == 'fast':
                final_rendered = self.renderer.render_silhouette_fast(
                    self.sdf_net, pose
                )
            else:
                final_rendered = self.renderer.render_silhouette(
                    self.sdf_net, pose
                )

            residual_map = torch.abs(final_rendered - self.target_mask)
            residual_map = residual_map.cpu().numpy()

        print("\n" + "=" * 70)
        print("✅ OPTIMIZATION COMPLETE")
        print("=" * 70)
        print(f"⏱️  Time: {optimization_time:.2f}s")
        print(f"📉 Final loss: {best_loss:.6f}")
        print(f"\n🎯 Final pose:")
        print(f"  Translation: {pose.translation.detach().cpu().numpy()}")
        print(f"  Rotation: {pose.rotation.detach().cpu().numpy()}")
        print(f"\n🔄 Transformation matrix:")
        print(transformation_matrix)

        return transformation_matrix, residual_map

    def visualize_results(
        self,
        transformation_matrix: np.ndarray,
        residual_map: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        Visualize optimization results.

        Args:
            transformation_matrix: Final 4x4 transformation
            residual_map: Residual error heatmap
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Target mask
        axes[0].imshow(self.target_mask.cpu().numpy(), cmap='gray')
        axes[0].set_title('Target Mask')
        axes[0].axis('off')

        # Render with final pose
        pose_final = PoseParameters(
            translation=transformation_matrix[:3, 3],
            rotation=np.array([0.0, 0.0, 0.0])
        ).to(self.device)

        with torch.no_grad():
            final_rendered = self.renderer.render_silhouette_fast(
                self.sdf_net, pose_final
            )

        axes[1].imshow(final_rendered.cpu().numpy(), cmap='gray')
        axes[1].set_title('Rendered Result')
        axes[1].axis('off')

        # Residual heatmap
        im = axes[2].imshow(residual_map, cmap='hot')
        axes[2].set_title('Residual Error')
        axes[2].axis('off')
        plt.colorbar(im, ax=axes[2])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 Visualization saved to: {save_path}")

        plt.show()


if __name__ == "__main__":
    """Test the optimizer with synthetic data."""
    print("Testing pose optimizer with synthetic data...")

    # Create a simple test case
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Create a dummy SDF network
    sdf_net = SDFNet().to(device)
    sdf_net.freeze()

    # Create a dummy target mask
    target_mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.circle(target_mask, (128, 128), 50, 255, -1)

    # Initialize optimizer
    optimizer = PoseOptimizer(sdf_net, target_mask, device)

    print("✓ Optimizer initialized successfully")
    print("  Run with actual trained model for real optimization")
