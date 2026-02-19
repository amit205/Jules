import torch
import torch.nn as nn
import torch.nn.functional as F

class L2Net(nn.Module):
    def __init__(self):
        super(L2Net, self).__init__()
        # Standard L2-Net backbone
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32, affine=False),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32, affine=False),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, affine=False),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64, affine=False),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128, affine=False),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128, affine=False),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=8, padding=0, bias=False), # Bottleneck/final feature
            nn.BatchNorm2d(128, affine=False),
        )

    def forward(self, x):
        return self.features(x)

class R2D2(nn.Module):
    def __init__(self, is_gray=True):
        super(R2D2, self).__init__()
        in_channels = 1 if is_gray else 3

        # Backbone: A simplified fully convolutional version of L2-Net or similar
        # For R2D2, we need pixel-wise predictions, so we might want to avoid too much downsampling
        # or use upsampling/dilated convolutions.
        # However, the original R2D2 uses a dense feature map.
        # Let's implement a standard FCN structure suitable for dense extraction.

        # Modified backbone to preserve spatial resolution or handle it appropriately
        # Using a sequence of convs similar to L2-Net but fully convolutional (no FC at end)
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2), # Downsample 1

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2), # Downsample 2

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        # Heads
        # Descriptor head: 128-d output
        self.descriptor_head = nn.Conv2d(128, 128, kernel_size=1)

        # Reliability head: 1-d output (confidence)
        self.reliability_head = nn.Sequential(
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # Detection head: 1-d output (repeatability/score)
        self.detection_head = nn.Sequential(
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Softplus() # Enforce positivity
        )

    def forward(self, x):
        features = self.backbone(x)

        # Descriptors
        descriptors = self.descriptor_head(features)
        # L2 normalize descriptors
        descriptors = F.normalize(descriptors, p=2, dim=1)

        # Reliability
        reliability = self.reliability_head(features)

        # Detection (Repeatability)
        repeatability = self.detection_head(features)

        return {
            'descriptors': descriptors,
            'reliability': reliability,
            'repeatability': repeatability
        }

if __name__ == '__main__':
    # Simple test
    model = R2D2()
    x = torch.randn(1, 1, 256, 256)
    out = model(x)
    print("Descriptors shape:", out['descriptors'].shape)
    print("Reliability shape:", out['reliability'].shape)
    print("Repeatability shape:", out['repeatability'].shape)
