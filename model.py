"""
Neural SDF Network Architecture for AI Oral Twin

This module defines the core implicit neural representation for dental geometry.
The network learns to represent the Signed Distance Field (SDF) of a tooth mesh.

Philosophy:
- Frozen during registration (rigid body assumption)
- Pre-trained (overfitted) to T0 CT data
- Lightweight but expressive MLP architecture
"""

import torch
import torch.nn as nn
import numpy as np


class SDFNet(nn.Module):
    """
    Multi-Layer Perceptron for Signed Distance Field representation.

    Architecture:
        - 8 hidden layers with 256 neurons each
        - Skip connection at layer 4 (concatenates input with intermediate features)
        - Sine activation (better for coordinate networks) or ReLU
        - Final layer outputs single SDF value

    Input: (x, y, z) coordinates in normalized space [-1, 1]
    Output: Signed distance value (negative inside, positive outside, 0 at surface)
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 8,
        skip_connection: int = 4,
        activation: str = 'relu'
    ):
        """
        Initialize the SDF Network.

        Args:
            input_dim: Dimension of input coordinates (default: 3 for xyz)
            hidden_dim: Number of neurons in hidden layers
            num_layers: Total number of hidden layers
            skip_connection: Layer index where skip connection is added
            activation: Activation function ('relu', 'sine', or 'softplus')
        """
        super(SDFNet, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.skip_connection = skip_connection

        # Select activation function
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'sine':
            self.activation = lambda x: torch.sin(x)
        elif activation == 'softplus':
            self.activation = nn.Softplus(beta=100)
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build network layers
        self.layers = nn.ModuleList()

        # First layer
        self.layers.append(nn.Linear(input_dim, hidden_dim))

        # Hidden layers
        for i in range(1, num_layers):
            if i == skip_connection:
                # Skip connection: concatenate input with current features
                self.layers.append(nn.Linear(hidden_dim + input_dim, hidden_dim))
            else:
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))

        # Output layer (no activation, raw SDF value)
        self.output_layer = nn.Linear(hidden_dim, 1)

        # Initialize weights using Xavier initialization
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights for better convergence."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            coords: Input coordinates of shape (N, 3) or (batch, N, 3)

        Returns:
            SDF values of shape (N, 1) or (batch, N, 1)
        """
        x = coords
        input_coords = coords  # Save for skip connection

        # Process through hidden layers
        for i, layer in enumerate(self.layers):
            if i == self.skip_connection:
                # Concatenate input with current features
                x = torch.cat([x, input_coords], dim=-1)

            x = layer(x)
            x = self.activation(x)

        # Output layer (no activation)
        sdf = self.output_layer(x)

        return sdf

    def get_surface_points(
        self,
        bbox_min: np.ndarray = np.array([-1, -1, -1]),
        bbox_max: np.ndarray = np.array([1, 1, 1]),
        resolution: int = 64,
        threshold: float = 0.01,
        device: str = 'cuda'
    ) -> np.ndarray:
        """
        Extract surface points where SDF ≈ 0 using marching cubes approach.

        Args:
            bbox_min: Minimum corner of bounding box
            bbox_max: Maximum corner of bounding box
            resolution: Grid resolution for sampling
            threshold: SDF threshold for surface detection
            device: Device for computation

        Returns:
            Surface points as numpy array of shape (M, 3)
        """
        self.eval()

        # Create a 3D grid
        x = np.linspace(bbox_min[0], bbox_max[0], resolution)
        y = np.linspace(bbox_min[1], bbox_max[1], resolution)
        z = np.linspace(bbox_min[2], bbox_max[2], resolution)

        xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
        points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

        # Query SDF in batches
        batch_size = 100000
        sdf_values = []

        with torch.no_grad():
            for i in range(0, len(points), batch_size):
                batch = torch.FloatTensor(points[i:i+batch_size]).to(device)
                sdf_batch = self(batch).cpu().numpy()
                sdf_values.append(sdf_batch)

        sdf_values = np.concatenate(sdf_values, axis=0).reshape(-1)

        # Extract points near the surface
        surface_mask = np.abs(sdf_values) < threshold
        surface_points = points[surface_mask]

        return surface_points

    def freeze(self):
        """Freeze all parameters (for rigid body registration)."""
        for param in self.parameters():
            param.requires_grad = False
        print("✓ SDFNet frozen - Shape is now immutable (Rigid Body Mode)")

    def unfreeze(self):
        """Unfreeze all parameters (for shape training)."""
        for param in self.parameters():
            param.requires_grad = True
        print("✓ SDFNet unfrozen - Ready for shape learning")


class PoseParameters(nn.Module):
    """
    Learnable 6DoF Pose parameters for rigid body transformation.

    Representation:
        - Translation: 3D vector (tx, ty, tz)
        - Rotation: Axis-angle representation (3D vector) or quaternion

    This is the ONLY learnable component during registration.
    """

    def __init__(
        self,
        translation: np.ndarray = np.array([0.0, 0.0, 0.0]),
        rotation: np.ndarray = np.array([0.0, 0.0, 0.0]),
        rotation_mode: str = 'axis_angle'
    ):
        """
        Initialize pose parameters.

        Args:
            translation: Initial translation vector [tx, ty, tz]
            rotation: Initial rotation (axis-angle or quaternion)
            rotation_mode: 'axis_angle' or 'quaternion'
        """
        super(PoseParameters, self).__init__()

        self.rotation_mode = rotation_mode

        # Learnable translation
        self.translation = nn.Parameter(
            torch.FloatTensor(translation).reshape(3)
        )

        # Learnable rotation
        if rotation_mode == 'axis_angle':
            # Axis-angle: 3D vector where direction = axis, magnitude = angle
            self.rotation = nn.Parameter(
                torch.FloatTensor(rotation).reshape(3)
            )
        elif rotation_mode == 'quaternion':
            # Quaternion: [w, x, y, z]
            if len(rotation) == 3:
                # Convert axis-angle to quaternion
                rotation = self._axis_angle_to_quaternion(rotation)
            self.rotation = nn.Parameter(
                torch.FloatTensor(rotation).reshape(4)
            )
        else:
            raise ValueError(f"Unknown rotation mode: {rotation_mode}")

    @staticmethod
    def _axis_angle_to_quaternion(axis_angle: np.ndarray) -> np.ndarray:
        """Convert axis-angle to quaternion."""
        angle = np.linalg.norm(axis_angle)
        if angle < 1e-6:
            return np.array([1.0, 0.0, 0.0, 0.0])

        axis = axis_angle / angle
        half_angle = angle / 2.0
        w = np.cos(half_angle)
        xyz = axis * np.sin(half_angle)

        return np.array([w, xyz[0], xyz[1], xyz[2]])

    def get_rotation_matrix(self) -> torch.Tensor:
        """
        Convert rotation parameters to 3x3 rotation matrix.

        Returns:
            Rotation matrix of shape (3, 3)
        """
        if self.rotation_mode == 'axis_angle':
            return self._axis_angle_to_matrix(self.rotation)
        elif self.rotation_mode == 'quaternion':
            return self._quaternion_to_matrix(self.rotation)

    @staticmethod
    def _axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
        """Convert axis-angle to rotation matrix using Rodrigues' formula."""
        angle = torch.norm(axis_angle)

        if angle < 1e-6:
            return torch.eye(3, device=axis_angle.device)

        axis = axis_angle / angle
        K = torch.zeros(3, 3, device=axis_angle.device)
        K[0, 1] = -axis[2]
        K[0, 2] = axis[1]
        K[1, 0] = axis[2]
        K[1, 2] = -axis[0]
        K[2, 0] = -axis[1]
        K[2, 1] = axis[0]

        # Rodrigues' formula: R = I + sin(θ)K + (1-cos(θ))K²
        I = torch.eye(3, device=axis_angle.device)
        R = I + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)

        return R

    @staticmethod
    def _quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
        """Convert quaternion [w, x, y, z] to rotation matrix."""
        # Normalize quaternion
        q = q / torch.norm(q)

        w, x, y, z = q[0], q[1], q[2], q[3]

        R = torch.zeros(3, 3, device=q.device)
        R[0, 0] = 1 - 2*y*y - 2*z*z
        R[0, 1] = 2*x*y - 2*w*z
        R[0, 2] = 2*x*z + 2*w*y
        R[1, 0] = 2*x*y + 2*w*z
        R[1, 1] = 1 - 2*x*x - 2*z*z
        R[1, 2] = 2*y*z - 2*w*x
        R[2, 0] = 2*x*z - 2*w*y
        R[2, 1] = 2*y*z + 2*w*x
        R[2, 2] = 1 - 2*x*x - 2*y*y

        return R

    def get_transformation_matrix(self) -> torch.Tensor:
        """
        Get the complete 4x4 transformation matrix.

        Returns:
            Transformation matrix of shape (4, 4)
        """
        R = self.get_rotation_matrix()
        t = self.translation

        T = torch.eye(4, device=R.device)
        T[:3, :3] = R
        T[:3, 3] = t

        return T

    def transform_points(self, points: torch.Tensor) -> torch.Tensor:
        """
        Apply transformation to 3D points.

        Args:
            points: Points of shape (N, 3)

        Returns:
            Transformed points of shape (N, 3)
        """
        R = self.get_rotation_matrix()
        t = self.translation

        # Apply rotation and translation: p' = R @ p + t
        transformed = (R @ points.T).T + t

        return transformed


if __name__ == "__main__":
    """Test the network architecture."""
    print("=" * 60)
    print("Testing SDFNet Architecture")
    print("=" * 60)

    # Create network
    net = SDFNet(hidden_dim=256, num_layers=8)
    print(f"\n✓ Network created with {sum(p.numel() for p in net.parameters()):,} parameters")

    # Test forward pass
    test_points = torch.randn(1000, 3)
    sdf_values = net(test_points)
    print(f"✓ Forward pass: {test_points.shape} -> {sdf_values.shape}")

    # Test freeze/unfreeze
    net.freeze()
    net.unfreeze()

    # Test pose parameters
    print("\n" + "=" * 60)
    print("Testing PoseParameters")
    print("=" * 60)

    pose = PoseParameters(
        translation=np.array([0.1, 0.2, 0.3]),
        rotation=np.array([0.0, 0.0, 0.1])
    )

    T = pose.get_transformation_matrix()
    print(f"\n✓ Transformation matrix:\n{T}")

    # Test point transformation
    points = torch.randn(100, 3)
    transformed = pose.transform_points(points)
    print(f"✓ Point transformation: {points.shape} -> {transformed.shape}")

    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
