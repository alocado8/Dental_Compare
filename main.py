"""
AI Oral Twin: Complete Workflow Example

This script demonstrates the complete pipeline:
    1. Baking: Convert T0 mesh to Neural SDF
    2. Tracking: Align SDF with T1 image via pose optimization

Usage:
    # Full pipeline
    python main.py --mesh tooth.obj --target_image tooth_photo.jpg --mode full

    # Just baking
    python main.py --mesh tooth.obj --mode bake

    # Just tracking (requires pre-trained model)
    python main.py --model tooth_t0.pth --target_image tooth_photo.jpg --mode track
"""

import argparse
import torch
import numpy as np
import cv2
from pathlib import Path
import json
import time

from baker import SDFBaker
from optimizer import PoseOptimizer
from model import SDFNet


class AIoralTwin:
    """
    Complete AI Oral Twin pipeline orchestrator.
    """

    def __init__(self, device: str = None):
        """
        Initialize the AI Oral Twin system.

        Args:
            device: Computation device ('cuda' or 'cpu')
        """
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        print("=" * 70)
        print("🦷 AI ORAL TWIN - SDF-Based Rigid Body Registration")
        print("=" * 70)
        print(f"Device: {self.device}")
        print()

    def run_full_pipeline(
        self,
        mesh_path: str,
        target_image_path: str,
        output_dir: str = "./output",
        # Baking parameters
        num_samples: int = 250000,
        num_epochs: int = 500,
        batch_size: int = 16384,
        # Tracking parameters
        num_iterations: int = 200,
        learning_rate: float = 0.01,
        init_translation: np.ndarray = None,
        init_rotation: np.ndarray = None
    ) -> Dict:
        """
        Run the complete pipeline from mesh to pose estimation.

        Args:
            mesh_path: Path to T0 mesh file
            target_image_path: Path to T1 image/mask
            output_dir: Directory for outputs
            num_samples: Number of SDF samples for training
            num_epochs: Training epochs
            batch_size: Training batch size
            num_iterations: Optimization iterations
            learning_rate: Optimization learning rate
            init_translation: Initial translation guess
            init_rotation: Initial rotation guess

        Returns:
            Results dictionary with transformation and statistics
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        results = {
            'mesh_path': str(mesh_path),
            'target_image_path': str(target_image_path),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }

        # ==========================================
        # PHASE 1: BAKING (T0 → Neural SDF)
        # ==========================================
        print("\n" + "=" * 70)
        print("PHASE 1: BAKING - Converting Mesh to Neural SDF")
        print("=" * 70)

        model_dir = output_path / "models"
        baker = SDFBaker(mesh_path, output_dir=str(model_dir), device=self.device)

        baking_stats = baker.train(
            num_samples=num_samples,
            batch_size=batch_size,
            num_epochs=num_epochs,
            learning_rate=1e-4,
            save_interval=100
        )

        results['baking'] = {
            'final_loss': baking_stats['best_loss'],
            'training_time': baking_stats['training_time'],
            'converged_epoch': baking_stats['converged_epoch']
        }

        model_path = model_dir / "tooth_t0.pth"

        # ==========================================
        # PHASE 2: TRACKING (T1 Image → Pose)
        # ==========================================
        print("\n" + "=" * 70)
        print("PHASE 2: TRACKING - Optimizing Pose")
        print("=" * 70)

        # Load the trained model
        sdf_net, metadata = SDFBaker.load_model(str(model_path), device=self.device)

        # Load target image
        target_image = cv2.imread(str(target_image_path), cv2.IMREAD_GRAYSCALE)
        if target_image is None:
            raise ValueError(f"Could not load image: {target_image_path}")

        print(f"✓ Target image loaded: {target_image.shape}")

        # Initialize pose optimizer
        optimizer = PoseOptimizer(sdf_net, target_image, device=self.device)

        # Set initial pose if not provided
        if init_translation is None:
            init_translation = np.array([0.0, 0.0, 0.0])
        if init_rotation is None:
            init_rotation = np.array([0.0, 0.0, 0.0])

        # Run optimization
        transformation_matrix, residual_map = optimizer.optimize(
            init_translation=init_translation,
            init_rotation=init_rotation,
            num_iterations=num_iterations,
            learning_rate=learning_rate,
            render_mode='fast'
        )

        results['tracking'] = {
            'transformation_matrix': transformation_matrix.tolist(),
            'translation': transformation_matrix[:3, 3].tolist(),
            'residual_mean': float(np.mean(residual_map)),
            'residual_max': float(np.max(residual_map))
        }

        # ==========================================
        # PHASE 3: VISUALIZATION & EXPORT
        # ==========================================
        print("\n" + "=" * 70)
        print("PHASE 3: EXPORTING RESULTS")
        print("=" * 70)

        # Save transformation matrix
        transform_path = output_path / "transformation_matrix.npy"
        np.save(transform_path, transformation_matrix)
        print(f"💾 Transformation saved: {transform_path}")

        # Save residual map
        residual_path = output_path / "residual_map.png"
        residual_vis = (residual_map * 255).astype(np.uint8)
        cv2.imwrite(str(residual_path), residual_vis)
        print(f"💾 Residual map saved: {residual_path}")

        # Save results JSON
        results_path = output_path / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"💾 Results JSON saved: {results_path}")

        # Visualize
        vis_path = output_path / "visualization.png"
        optimizer.visualize_results(transformation_matrix, residual_map, str(vis_path))

        print("\n" + "=" * 70)
        print("✅ PIPELINE COMPLETE")
        print("=" * 70)
        print(f"📁 All outputs saved to: {output_path}")

        return results

    def run_baking_only(
        self,
        mesh_path: str,
        output_dir: str = "./output/models",
        num_samples: int = 250000,
        num_epochs: int = 500,
        batch_size: int = 16384
    ) -> str:
        """
        Run only the baking phase.

        Args:
            mesh_path: Path to mesh file
            output_dir: Output directory for model
            num_samples: Number of SDF samples
            num_epochs: Training epochs
            batch_size: Batch size

        Returns:
            Path to trained model
        """
        print("\n" + "=" * 70)
        print("BAKING MODE - Converting Mesh to Neural SDF")
        print("=" * 70)

        baker = SDFBaker(mesh_path, output_dir=output_dir, device=self.device)

        baker.train(
            num_samples=num_samples,
            batch_size=batch_size,
            num_epochs=num_epochs,
            save_interval=100
        )

        model_path = Path(output_dir) / "tooth_t0.pth"

        print(f"\n✅ Model saved to: {model_path}")

        return str(model_path)

    def run_tracking_only(
        self,
        model_path: str,
        target_image_path: str,
        output_dir: str = "./output",
        num_iterations: int = 200,
        learning_rate: float = 0.01,
        init_translation: np.ndarray = None,
        init_rotation: np.ndarray = None
    ) -> Dict:
        """
        Run only the tracking phase with a pre-trained model.

        Args:
            model_path: Path to trained SDF model
            target_image_path: Path to target image
            output_dir: Output directory
            num_iterations: Optimization iterations
            learning_rate: Learning rate
            init_translation: Initial translation
            init_rotation: Initial rotation

        Returns:
            Results dictionary
        """
        print("\n" + "=" * 70)
        print("TRACKING MODE - Optimizing Pose")
        print("=" * 70)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Load model
        sdf_net, metadata = SDFBaker.load_model(model_path, device=self.device)

        # Load target image
        target_image = cv2.imread(target_image_path, cv2.IMREAD_GRAYSCALE)
        if target_image is None:
            raise ValueError(f"Could not load image: {target_image_path}")

        # Initialize optimizer
        optimizer = PoseOptimizer(sdf_net, target_image, device=self.device)

        # Set defaults
        if init_translation is None:
            init_translation = np.array([0.0, 0.0, 0.0])
        if init_rotation is None:
            init_rotation = np.array([0.0, 0.0, 0.0])

        # Optimize
        transformation_matrix, residual_map = optimizer.optimize(
            init_translation=init_translation,
            init_rotation=init_rotation,
            num_iterations=num_iterations,
            learning_rate=learning_rate
        )

        # Save results
        transform_path = output_path / "transformation_matrix.npy"
        np.save(transform_path, transformation_matrix)

        residual_path = output_path / "residual_map.png"
        cv2.imwrite(str(residual_path), (residual_map * 255).astype(np.uint8))

        vis_path = output_path / "visualization.png"
        optimizer.visualize_results(transformation_matrix, residual_map, str(vis_path))

        results = {
            'transformation_matrix': transformation_matrix.tolist(),
            'translation': transformation_matrix[:3, 3].tolist(),
            'residual_mean': float(np.mean(residual_map)),
            'residual_max': float(np.max(residual_map))
        }

        results_path = output_path / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n✅ Results saved to: {output_path}")

        return results


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="AI Oral Twin: SDF-based Dental Monitoring",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline
  python main.py --mesh tooth.obj --target_image tooth_photo.jpg --mode full

  # Just baking
  python main.py --mesh tooth.obj --mode bake

  # Just tracking
  python main.py --model tooth_t0.pth --target_image tooth_photo.jpg --mode track
        """
    )

    parser.add_argument('--mode', type=str, required=True,
                        choices=['full', 'bake', 'track'],
                        help='Execution mode')

    parser.add_argument('--mesh', type=str,
                        help='Path to input mesh (.obj, .stl, .ply)')

    parser.add_argument('--model', type=str,
                        help='Path to trained model (.pth)')

    parser.add_argument('--target_image', type=str,
                        help='Path to target image/mask')

    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Output directory')

    # Baking parameters
    parser.add_argument('--num_samples', type=int, default=250000,
                        help='Number of SDF samples for training')

    parser.add_argument('--num_epochs', type=int, default=500,
                        help='Number of training epochs')

    parser.add_argument('--batch_size', type=int, default=16384,
                        help='Training batch size')

    # Tracking parameters
    parser.add_argument('--num_iterations', type=int, default=200,
                        help='Number of optimization iterations')

    parser.add_argument('--learning_rate', type=float, default=0.01,
                        help='Optimization learning rate')

    parser.add_argument('--init_tx', type=float, default=0.0,
                        help='Initial translation X')
    parser.add_argument('--init_ty', type=float, default=0.0,
                        help='Initial translation Y')
    parser.add_argument('--init_tz', type=float, default=0.0,
                        help='Initial translation Z')

    parser.add_argument('--init_rx', type=float, default=0.0,
                        help='Initial rotation X (axis-angle)')
    parser.add_argument('--init_ry', type=float, default=0.0,
                        help='Initial rotation Y (axis-angle)')
    parser.add_argument('--init_rz', type=float, default=0.0,
                        help='Initial rotation Z (axis-angle)')

    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda or cpu)')

    args = parser.parse_args()

    # Validate arguments
    if args.mode == 'full':
        if not args.mesh or not args.target_image:
            parser.error("--mesh and --target_image required for 'full' mode")
    elif args.mode == 'bake':
        if not args.mesh:
            parser.error("--mesh required for 'bake' mode")
    elif args.mode == 'track':
        if not args.model or not args.target_image:
            parser.error("--model and --target_image required for 'track' mode")

    # Create system
    system = AIoralTwin(device=args.device)

    # Run appropriate mode
    if args.mode == 'full':
        init_translation = np.array([args.init_tx, args.init_ty, args.init_tz])
        init_rotation = np.array([args.init_rx, args.init_ry, args.init_rz])

        system.run_full_pipeline(
            mesh_path=args.mesh,
            target_image_path=args.target_image,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            num_iterations=args.num_iterations,
            learning_rate=args.learning_rate,
            init_translation=init_translation,
            init_rotation=init_rotation
        )

    elif args.mode == 'bake':
        system.run_baking_only(
            mesh_path=args.mesh,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size
        )

    elif args.mode == 'track':
        init_translation = np.array([args.init_tx, args.init_ty, args.init_tz])
        init_rotation = np.array([args.init_rx, args.init_ry, args.init_rz])

        system.run_tracking_only(
            model_path=args.model,
            target_image_path=args.target_image,
            output_dir=args.output_dir,
            num_iterations=args.num_iterations,
            learning_rate=args.learning_rate,
            init_translation=init_translation,
            init_rotation=init_rotation
        )


if __name__ == "__main__":
    main()
