"""Tests for probe metrics and frozen-state auditing."""
import unittest

import numpy as np
import torch
from torch import nn

from stage2_author_v2_diagnostics import image_metrics, frozen_fingerprints, verify_frozen


class DiagnosticsTests(unittest.TestCase):
    def test_luminance_metrics_keep_scales_and_count_both_directions(self):
        # Equal RGB channels give the same luminance code values. Horizontal
        # differences are 10 and 20, while vertical differences are 0 and 10.
        image = np.repeat(np.array([[10, 20], [10, 30]], dtype=np.uint8)[..., None], 3, axis=2)
        metrics = image_metrics(image)
        self.assertAlmostEqual(metrics["span_p95_p05_codes"], 18.5)
        self.assertAlmostEqual(metrics["gradient_mae_codes"], 10.0)

    def test_frozen_check_detects_changed_batchnorm_buffer(self):
        model = nn.Module()
        for name in ("E", "G", "clip"):
            setattr(model, name, nn.BatchNorm2d(3).eval().requires_grad_(False))
        before = frozen_fingerprints(model)
        self.assertEqual(verify_frozen(model, before), before)
        with torch.no_grad():
            model.clip.running_mean[0] += 1
        with self.assertRaisesRegex(AssertionError, "clip"):
            verify_frozen(model, before)


if __name__ == "__main__":
    unittest.main()
