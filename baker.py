"""
The Baker: Offline SDF Training Module for AI Oral Twin

This module converts a raw 3D mesh (.obj, .stl, .ply) into a lightweight Neural SDF.
The network is overfitted to the T0 CT scan data, creating a "memory" of the ground truth geometry.

Philosophy:
    "Bake once, use forever"
    - This is done ONCE per patient
    - The resulting .pth file is the digital twin's geometric memory
    - Training should converge to near-zero error (overfitting is GOOD here)

Output:
    - tooth_t0.pth: Trained network weights
    - training_stats.json: Loss curves and metrics
"""

import torch
import torch.nn as nn
import torch.optim as optim
import trimesh
import numpy as np
from pathlib import Path
import json
from typing import Tuple, Optional, Dict
from tqdm import tqdm
import time

try:
    from mesh_to_sdf import mesh_to_sdf, sample_sdf_near_surface
except ImportError:
    print("Warning: mesh_to_sdf not installed. Install with: pip install mesh-to-sdf")
    sample_sdf_near_surface = None

from model import SDFNet


class SDFBaker:
    """
    Converts a 3D mesh into a trained Neural SDF network.

    The training process:
        1. Load and normalize mesh to [-1, 1] bounding box
        2. Sample points near the surface with ground truth SDF values
        3. Train MLP to minimize |pred_sdf - true_sdf|
        4. Save the trained weights
    """

    def __init__(
        self,
        mesh_path: str,
        output_dir: str = "./trained_models",
        device: str = None
    ):
        """
        Initialize the Baker.

        Args:
            mesh_path: Path to input mesh file (.obj, .stl, .ply)
            output_dir: Directory to save trained model
            device: Device for training ('cuda' or 'cpu')
        """
        self.mesh_path = Path(mesh_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Auto-detect device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        print(f"🔧 Initializing Baker on device: {self.device}")

        # Load and preprocess mesh
        self.mesh = None
        self.normalized_mesh = None
        self.scale = None
        self.center = None

        self._load_mesh()

    def _load_mesh(self):
        """Load and normalize the mesh to [-1, 1] bounding box."""
        print(f"📂 Loading mesh from: {self.mesh_path}")

        # Load mesh
        self.mesh = trimesh.load(str(self.mesh_path))

        if not isinstance(self.mesh, trimesh.Trimesh):
            # Handle scene or multiple meshes
            if isinstance(self.mesh, trimesh.Scene):
                self.mesh = trimesh.util.concatenate(
                    tuple(trimesh.Trimesh(vertices=g.vertices, faces=g.faces)
                          for g in self.mesh.geometry.values())
                )
            else:
                raise ValueError("Could not load mesh as Trimesh object")

        # Normalize to [-1, 1]
        bounds = self.mesh.bounds
        self.center = (bounds[0] + bounds[1]) / 2
        self.scale = np.max(bounds[1] - bounds[0]) / 2

        vertices = (self.mesh.vertices - self.center) / self.scale
        self.normalized_mesh = trimesh.Trimesh(vertices=vertices, faces=self.mesh.faces)

        print(f"✓ Mesh loaded: {len(self.mesh.vertices)} vertices, {len(self.mesh.faces)} faces")
        print(f"✓ Normalized to bounds: {self.normalized_mesh.bounds}")
        print(f"  - Center: {self.center}")
        print(f"  - Scale: {self.scale}")

    def sample_sdf_points(
        self,
        num_samples: int = 250000,
        surface_ratio: float = 0.5,
        variance: float = 0.01
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample points with ground truth SDF values.

        Strategy:
            - 50% near surface (importance sampling)
            - 50% uniformly in space (global coverage)

        Args:
            num_samples: Total number of points to sample
            surface_ratio: Ratio of points near surface vs. uniform
            variance: Variance for near-surface sampling

        Returns:
            points: (N, 3) array of 3D coordinates
            sdf_values: (N,) array of ground truth SDF values
        """
        print(f"\n🎲 Sampling {num_samples:,} SDF points...")

        num_surface = int(num_samples * surface_ratio)
        num_uniform = num_samples - num_surface

        # Sample near surface
        print(f"  - {num_surface:,} near-surface points (variance={variance})")
        points_surface, sdf_surface = sample_sdf_near_surface(
            self.normalized_mesh,
            number_of_points=num_surface,
            surface_point_method='scan',
            sign_method='normal',
            scan_count=100,
            scan_resolution=400,
            sample_point_count=10000000,
            normal_sample_count=11,
            min_size=0.0,
            return_gradients=False
        )

        # Sample uniformly in bounding box
        print(f"  - {num_uniform:,} uniform points")
        bounds = self.normalized_mesh.bounds
        bbox_min = bounds[0] - 0.1  # Slight padding
        bbox_max = bounds[1] + 0.1

        points_uniform = np.random.uniform(
            bbox_min,
            bbox_max,
            size=(num_uniform, 3)
        )

        # Compute SDF for uniform points
        sdf_uniform = mesh_to_sdf(
            self.normalized_mesh,
            points_uniform,
            surface_point_method='scan',
            sign_method='normal',
            scan_count=100,
            scan_resolution=400
        )

        # Combine samples
        points = np.vstack([points_surface, points_uniform])
        sdf_values = np.concatenate([sdf_surface, sdf_uniform])

        print(f"✓ Sampled {len(points):,} total points")
        print(f"  - SDF range: [{sdf_values.min():.4f}, {sdf_values.max():.4f}]")
        print(f"  - Surface points (|SDF| < 0.01): {np.sum(np.abs(sdf_values) < 0.01):,}")

        return points.astype(np.float32), sdf_values.astype(np.float32)

    def train(
        self,
        num_samples: int = 250000,
        batch_size: int = 16384,
        num_epochs: int = 500,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-6,
        hidden_dim: int = 256,
        num_layers: int = 8,
        activation: str = 'relu',
        save_interval: int = 100,
        convergence_threshold: float = 1e-5
    ) -> Dict:
        """
        Train the SDF network to overfit to the mesh.

        Args:
            num_samples: Number of SDF samples to generate
            batch_size: Training batch size
            num_epochs: Maximum number of training epochs
            learning_rate: Initial learning rate
            weight_decay: L2 regularization strength
            hidden_dim: Hidden dimension of network
            num_layers: Number of hidden layers
            activation: Activation function
            save_interval: Save checkpoint every N epochs
            convergence_threshold: Stop if loss below this value

        Returns:
            Training statistics dictionary
        """
        print("\n" + "=" * 70)
        print("🔥 BAKING NEURAL SDF")
        print("=" * 70)

        # Sample training data
        points, sdf_gt = self.sample_sdf_points(num_samples=num_samples)

        # Convert to torch tensors
        points_tensor = torch.FloatTensor(points).to(self.device)
        sdf_tensor = torch.FloatTensor(sdf_gt).reshape(-1, 1).to(self.device)

        # Create network
        network = SDFNet(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation
        ).to(self.device)

        print(f"\n📊 Network Architecture:")
        print(f"  - Parameters: {sum(p.numel() for p in network.parameters()):,}")
        print(f"  - Hidden dim: {hidden_dim}")
        print(f"  - Layers: {num_layers}")
        print(f"  - Activation: {activation}")

        # Optimizer and loss
        optimizer = optim.Adam(
            network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=50,
            verbose=True
        )

        criterion = nn.L1Loss()  # L1 loss is more robust for SDF

        # Training statistics
        stats = {
            'losses': [],
            'best_loss': float('inf'),
            'converged_epoch': None,
            'training_time': 0
        }

        # Training loop
        print(f"\n🚀 Starting training...")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Learning rate: {learning_rate}")
        print(f"  - Samples: {len(points):,}")
        print(f"  - Batches per epoch: {len(points) // batch_size}")

        start_time = time.time()
        best_loss = float('inf')

        for epoch in range(num_epochs):
            network.train()
            epoch_loss = 0.0
            num_batches = 0

            # Shuffle data
            indices = torch.randperm(len(points_tensor))

            # Mini-batch training
            pbar = tqdm(
                range(0, len(points_tensor), batch_size),
                desc=f"Epoch {epoch+1}/{num_epochs}",
                leave=False
            )

            for i in pbar:
                batch_indices = indices[i:i+batch_size]
                batch_points = points_tensor[batch_indices]
                batch_sdf_gt = sdf_tensor[batch_indices]

                # Forward pass
                batch_sdf_pred = network(batch_points)

                # Compute loss
                loss = criterion(batch_sdf_pred, batch_sdf_gt)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # Track statistics
                epoch_loss += loss.item()
                num_batches += 1

                pbar.set_postfix({'loss': f'{loss.item():.6f}'})

            # Epoch statistics
            avg_loss = epoch_loss / num_batches
            stats['losses'].append(avg_loss)

            # Update learning rate
            scheduler.step(avg_loss)

            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{num_epochs} | Loss: {avg_loss:.6f} | "
                      f"Best: {best_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

            # Save best model
            if avg_loss < best_loss:
                best_loss = avg_loss
                stats['best_loss'] = best_loss

                # Save checkpoint
                checkpoint_path = self.output_dir / "best_model.pth"
                self._save_model(network, checkpoint_path, stats)

            # Save periodic checkpoints
            if (epoch + 1) % save_interval == 0:
                checkpoint_path = self.output_dir / f"checkpoint_epoch_{epoch+1}.pth"
                self._save_model(network, checkpoint_path, stats)

            # Check convergence
            if avg_loss < convergence_threshold:
                print(f"\n🎯 Converged at epoch {epoch+1} with loss {avg_loss:.6f}")
                stats['converged_epoch'] = epoch + 1
                break

        stats['training_time'] = time.time() - start_time

        # Save final model
        final_path = self.output_dir / "tooth_t0.pth"
        self._save_model(network, final_path, stats)

        # Save training statistics
        stats_path = self.output_dir / "training_stats.json"
        with open(stats_path, 'w') as f:
            json.dump({
                'best_loss': stats['best_loss'],
                'converged_epoch': stats['converged_epoch'],
                'training_time': stats['training_time'],
                'num_epochs': len(stats['losses']),
                'final_loss': stats['losses'][-1],
                'mesh_path': str(self.mesh_path),
                'num_samples': num_samples,
                'batch_size': batch_size
            }, f, indent=2)

        print("\n" + "=" * 70)
        print("✅ BAKING COMPLETE")
        print("=" * 70)
        print(f"⏱️  Training time: {stats['training_time']:.2f}s")
        print(f"📉 Best loss: {stats['best_loss']:.6f}")
        print(f"💾 Model saved to: {final_path}")
        print(f"📊 Stats saved to: {stats_path}")

        return stats

    def _save_model(
        self,
        network: SDFNet,
        save_path: Path,
        stats: Optional[Dict] = None
    ):
        """Save model weights and metadata."""
        checkpoint = {
            'model_state_dict': network.state_dict(),
            'model_config': {
                'input_dim': network.input_dim,
                'hidden_dim': network.hidden_dim,
                'num_layers': network.num_layers,
                'skip_connection': network.skip_connection
            },
            'normalization': {
                'center': self.center.tolist(),
                'scale': float(self.scale)
            },
            'mesh_path': str(self.mesh_path),
            'stats': stats
        }

        torch.save(checkpoint, save_path)

    @staticmethod
    def load_model(
        model_path: str,
        device: str = None
    ) -> Tuple[SDFNet, Dict]:
        """
        Load a trained SDF model.

        Args:
            model_path: Path to .pth file
            device: Device to load model on

        Returns:
            network: Loaded SDFNet
            metadata: Dictionary with normalization and training info
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        checkpoint = torch.load(model_path, map_location=device)

        # Reconstruct network
        config = checkpoint['model_config']
        network = SDFNet(
            input_dim=config['input_dim'],
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            skip_connection=config['skip_connection']
        )

        network.load_state_dict(checkpoint['model_state_dict'])
        network.to(device)
        network.eval()

        metadata = {
            'normalization': checkpoint['normalization'],
            'mesh_path': checkpoint.get('mesh_path', 'unknown'),
            'stats': checkpoint.get('stats', {})
        }

        print(f"✓ Model loaded from: {model_path}")
        print(f"  - Device: {device}")
        print(f"  - Parameters: {sum(p.numel() for p in network.parameters()):,}")

        return network, metadata


def main():
    """Example usage of the Baker."""
    import argparse

    parser = argparse.ArgumentParser(description="Bake a mesh into a Neural SDF")
    parser.add_argument('mesh_path', type=str, help='Path to input mesh (.obj, .stl, .ply)')
    parser.add_argument('--output_dir', type=str, default='./trained_models',
                        help='Output directory for trained model')
    parser.add_argument('--num_samples', type=int, default=250000,
                        help='Number of SDF samples')
    parser.add_argument('--batch_size', type=int, default=16384,
                        help='Training batch size')
    parser.add_argument('--num_epochs', type=int, default=500,
                        help='Maximum training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Initial learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden layer dimension')
    parser.add_argument('--num_layers', type=int, default=8,
                        help='Number of hidden layers')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda or cpu)')

    args = parser.parse_args()

    # Create baker
    baker = SDFBaker(
        mesh_path=args.mesh_path,
        output_dir=args.output_dir,
        device=args.device
    )

    # Train
    stats = baker.train(
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers
    )

    print("\n🎉 Baking complete! Your digital twin is ready.")


if __name__ == "__main__":
    main()
