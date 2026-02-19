import torch
import torch.nn.functional as F
import argparse
import os
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
from r2d2.model import R2D2

def extract(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    model = R2D2(is_gray=False).to(device)
    if args.model_path and os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded model from {args.model_path}")
    else:
        print("Model path not found or not provided. Using random weights.")
    model.eval()

    # Load Image
    if not os.path.exists(args.image_path):
        print(f"Image not found: {args.image_path}")
        # Create dummy image
        img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
        print("Using random noise image.")
    else:
        img = Image.open(args.image_path).convert('RGB')

    # Preprocess
    # Resize if needed? Or operate on full resolution?
    # R2D2 usually operates on multiple scales. Here: single scale.
    img_tensor = TF.to_tensor(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img_tensor)

    descriptors = out['descriptors'] # (1, 128, H, W)
    reliability = out['reliability'] # (1, 1, H, W)
    repeatability = out['repeatability'] # (1, 1, H, W)

    # Score = Reliability * Repeatability
    score_map = reliability * repeatability

    # Find local maxima
    # Simple NMS: MaxPool with stride 1
    # kernel size 3
    local_max = F.max_pool2d(score_map, kernel_size=3, stride=1, padding=1)
    is_local_max = (score_map == local_max)

    # Filter by threshold? Or just top-k
    # Get indices where is_local_max is true
    # And score is above 0?

    score_flat = score_map.view(-1)
    is_max_flat = is_local_max.view(-1)

    candidates = torch.nonzero(is_max_flat).squeeze()
    candidate_scores = score_flat[candidates]

    # Top-K
    k = min(args.top_k, len(candidates))
    top_scores, top_indices = torch.topk(candidate_scores, k)

    original_indices = candidates[top_indices]

    # Convert flat indices back to (y, x)
    H, W = score_map.shape[2], score_map.shape[3]
    y = original_indices // W
    x = original_indices % W

    # Coordinates in the feature map
    # Feature map is downsampled by factor of 4 (2 max pools)
    scale_factor = 4
    keypoints = torch.stack([x, y], dim=1).float() * scale_factor

    # Get descriptors at these locations
    # descriptors: (1, 128, H, W)
    # We can use the flat indices directly if we permute
    desc_flat = descriptors.view(128, -1).t() # (H*W, 128)
    keypoint_descriptors = desc_flat[original_indices]

    print(f"Extracted {k} keypoints.")

    if args.output:
        np.savez(args.output,
                 keypoints=keypoints.cpu().numpy(),
                 descriptors=keypoint_descriptors.cpu().numpy(),
                 scores=top_scores.cpu().numpy())
        print(f"Saved results to {args.output}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract R2D2 features')
    parser.add_argument('--image_path', type=str, required=True, help='Path to image')
    parser.add_argument('--model_path', type=str, default=None, help='Path to model checkpoint')
    parser.add_argument('--top_k', type=int, default=500, help='Number of keypoints')
    parser.add_argument('--output', type=str, default=None, help='Output .npz file')

    args = parser.parse_args()
    extract(args)
