import unittest
import torch
from r2d2.model import R2D2

class TestR2D2Model(unittest.TestCase):
    def setUp(self):
        self.model = R2D2(is_gray=False)

    def test_forward_pass(self):
        x = torch.randn(1, 3, 256, 256)
        out = self.model(x)

        self.assertIn('descriptors', out)
        self.assertIn('reliability', out)
        self.assertIn('repeatability', out)

        # Check shapes
        # Output should be downsampled by 4
        self.assertEqual(out['descriptors'].shape, (1, 128, 64, 64))
        self.assertEqual(out['reliability'].shape, (1, 1, 64, 64))
        self.assertEqual(out['repeatability'].shape, (1, 1, 64, 64))

if __name__ == '__main__':
    unittest.main()
