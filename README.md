# R2D2: Reliable and Repeatable Detector and Descriptor

This repository contains a PyTorch implementation of the R2D2 network for local feature detection and description.

## Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Training

To train the model, use `train.py`. If no data directory is provided, it will run on synthetic data.

```bash
python train.py --data_dir /path/to/images --epochs 25 --batch_size 4
```

### Feature Extraction

To extract keypoints and descriptors from an image:

```bash
python extract.py --image_path /path/to/image.jpg --output results.npz --top_k 500
```

This will save a `.npz` file containing:
*   `keypoints`: (N, 2) array of (x, y) coordinates.
*   `descriptors`: (N, 128) array of descriptors.
*   `scores`: (N,) array of keypoint scores.

### Testing

Run the tests:

```bash
python -m unittest discover tests
```

## Structure

*   `r2d2/`: Source code package.
    *   `model.py`: R2D2 network architecture.
    *   `loss.py`: Loss functions (Reliability-weighted AP Loss proxy).
    *   `dataset.py`: Image pair dataset with random homographies.
*   `train.py`: Training script.
*   `extract.py`: Inference script.
*   `tests/`: Unit tests.

## References

*   Revaud, J., et al. "R2D2: Reliable and Repeatable Detector and Descriptor." NeurIPS 2019.
