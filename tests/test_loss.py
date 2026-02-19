import unittest
import torch
from r2d2.loss import R2D2Loss

class TestR2D2Loss(unittest.TestCase):
    def setUp(self):
        self.loss_fn = R2D2Loss()

    def test_loss_computation(self):
        # Dummy data
        B, C, H, W = 2, 128, 64, 64
        out1 = {
            'descriptors': torch.randn(B, C, H, W, requires_grad=True),
            'reliability': torch.sigmoid(torch.randn(B, 1, H, W, requires_grad=True)),
            'repeatability': torch.rand(B, 1, H, W, requires_grad=True)
        }
        out2 = {
            'descriptors': torch.randn(B, C, H, W, requires_grad=True),
            'reliability': torch.sigmoid(torch.randn(B, 1, H, W, requires_grad=True)),
            'repeatability': torch.rand(B, 1, H, W, requires_grad=True)
        }

        loss = self.loss_fn(out1, out2)

        self.assertIsInstance(loss, torch.Tensor)
        self.assertTrue(loss.requires_grad)
        # Loss should be positive-ish (depends on implementation)
        # But we just check if it runs.
        self.assertFalse(torch.isnan(loss))

if __name__ == '__main__':
    unittest.main()
