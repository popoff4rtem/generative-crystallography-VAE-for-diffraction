"""CPU checks for physical direction, angular orientation, FOV, and gradients."""

import unittest

import torch

from Experiments.physical.bragg import warp_from_reference


class BraggWarpTest(unittest.TestCase):
    def test_bragg_peak_moves_at_fixed_angle(self):
        wavelength = torch.linspace(.1, 10., 496)
        angles = torch.tensor([-150., -60., 30., 120.])
        sine = torch.sin(torch.deg2rad(angles.abs()) / 2)
        reference_d = 2.2
        profile = torch.exp(-.5 * ((wavelength[:, None] - 2 * reference_d * sine) / .06)**2)
        image = (2 * profile - 1)[None, None].repeat(2, 1, 1, 1)
        target_d = torch.tensor([[1.8], [3.0]])
        predicted = warp_from_reference(image, target_d, reference_d)
        actual = wavelength[predicted[:, 0].argmax(dim=1)]
        torch.testing.assert_close(actual, 2 * target_d * sine, rtol=0., atol=.03)
        same = warp_from_reference(image, reference_d, reference_d)
        torch.testing.assert_close(same, image, rtol=0., atol=.0001)

    def test_full_background_outside_reference_and_finite_gradients(self):
        ref = torch.ones(2, 1, 100, 8, dtype=torch.float16, requires_grad=True)
        target = torch.tensor([[1.0], [4.0]], requires_grad=True)
        dest = warp_from_reference(ref, target, 2.)
        self.assertEqual(dest.dtype, ref.dtype)
        self.assertTrue((dest[0, :, -1, :] == -1).all())
        self.assertTrue((dest[1, :, 0, :] == -1).all())
        self.assertTrue((dest[:, :, 8, :] == 1).all())
        dest.float().sum().backward()
        self.assertTrue(torch.isfinite(ref.grad).all() and torch.isfinite(target.grad).all())
        self.assertGreater(ref.grad.abs().sum().item(), 0.)
        with self.assertRaises(ValueError):
            warp_from_reference(ref, 0., 2.)


if __name__ == "__main__":
    unittest.main()
