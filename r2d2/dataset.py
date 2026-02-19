import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
import random
import os
import torch.nn.functional as F

class ImagePairDataset(Dataset):
    """
    Dataset that returns a pair of images (original and warped) and the affine transformation matrix.
    """
    def __init__(self, image_paths, size=(192, 192)):
        self.image_paths = image_paths
        self.size = size

    def __len__(self):
        if not self.image_paths:
            return 100 # Dummy length
        return len(self.image_paths)

    def __getitem__(self, idx):
        if not self.image_paths:
             # Dummy data for testing if no paths provided
             img = Image.fromarray(np.random.randint(0, 255, (self.size[0], self.size[1], 3), dtype=np.uint8))
        else:
            try:
                img = Image.open(self.image_paths[idx]).convert('RGB')
                img = TF.resize(img, self.size)
            except Exception as e:
                print(f"Error loading image: {e}")
                # Fallback to random noise
                img = Image.fromarray(np.random.randint(0, 255, (self.size[0], self.size[1], 3), dtype=np.uint8))

        # Convert to tensor (C, H, W) in [0, 1]
        img_tensor = TF.to_tensor(img)

        # Generate random affine transformation matrix (2x3) suitable for F.affine_grid
        # The transformation maps output coordinates (grid) to input coordinates.
        # Identity is:
        # [[1, 0, 0],
        #  [0, 1, 0]]

        # Random parameters
        angle = random.uniform(-30, 30) * (np.pi / 180.0)
        scale = random.uniform(0.8, 1.2)
        # Translation in normalized coordinates [-1, 1]
        tx = random.uniform(-0.1, 0.1)
        ty = random.uniform(-0.1, 0.1)
        shear_x = random.uniform(-0.1, 0.1)
        shear_y = random.uniform(-0.1, 0.1)

        # Build transformation matrices
        # 1. Rotation + Scale
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        # Matrix M = [[s*cos, -s*sin, tx], [s*sin, s*cos, ty]] ?
        # Actually, let's just compose them.
        # Start with identity
        M = np.eye(3)

        # Center the transformation? Usually good practice.
        # But for simplicity, let's just use the basic affine form:
        # x_new = a*x + b*y + c
        # y_new = d*x + e*y + f
        # This maps output to input for grid_sample (inverse warp)
        # OR input to output depending on interpretation.
        # F.affine_grid takes theta (N, 2, 3).
        # It generates a grid of coordinates in the source image corresponding to each pixel in the output image.
        # So theta maps output coordinates (x_out, y_out) -> (x_in, y_in).
        # This is the INVERSE transformation if we think of warping img1 -> img2.
        # If we want img2 to be warped version of img1, we sample img1 at locations determined by theta.

        # Rotation
        R = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])

        # Scale (around center? no, global)
        S = np.array([
            [scale, 0, 0],
            [0, scale, 0],
            [0, 0, 1]
        ])

        # Shear
        Sh = np.array([
            [1, shear_x, 0],
            [shear_y, 1, 0],
            [0, 0, 1]
        ])

        # Translation
        T = np.array([
            [1, 0, tx],
            [0, 1, ty],
            [0, 0, 1]
        ])

        # Compose: T * Sh * S * R
        M = T @ Sh @ S @ R

        # Extract 2x3 matrix for grid_sample
        # Note: grid_sample expects (N, 2, 3)
        theta = torch.tensor(M[:2, :], dtype=torch.float32)

        # Warp img1 to create img2 using this theta
        # img_tensor is (C, H, W)
        # We need (1, C, H, W)
        img_batch = img_tensor.unsqueeze(0)
        grid = F.affine_grid(theta.unsqueeze(0), img_batch.size(), align_corners=False)
        img2_batch = F.grid_sample(img_batch, grid, align_corners=False)

        img2_tensor = img2_batch.squeeze(0)

        return img_tensor, img2_tensor, theta

if __name__ == '__main__':
    # Test
    ds = ImagePairDataset([], size=(128, 128))
    img1, img2, params = ds[0]
    print("Img1 shape:", img1.shape)
    print("Img2 shape:", img2.shape)
    print("Theta shape:", params.shape)
