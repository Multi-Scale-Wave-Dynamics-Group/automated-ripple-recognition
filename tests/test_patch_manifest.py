import tempfile
import unittest
from pathlib import Path

import numpy as np

from ripple_rebuttal.ablation_train import PatchDataset
from ripple_rebuttal.patch_manifest import _background_point, _finite_stats


class PatchManifestTests(unittest.TestCase):
    def test_background_sampling_is_deterministic_and_separated(self):
        kwargs = dict(seed=7, width=426, height=408, patch_size=41,
                      forbidden=[(200, 200)], reserved=[], exclusion_pixels=60,
                      radius_fraction=0.45)
        left = _background_point(**kwargs)
        right = _background_point(**kwargs)
        self.assertEqual(left, right)
        self.assertGreaterEqual(np.hypot(left[0] - 200, left[1] - 200), 60)

    def test_recorded_frame_normalizations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "patch.npy"
            patch = np.arange(41 * 41, dtype=np.float32).reshape(41, 41)
            np.save(path, patch)
            stats = _finite_stats(patch, 1e-6)
            row = {"patch_path": str(path), "class_index": "1", "image_or_patch_id": "p", **stats}
            mad, label, _ = PatchDataset([row], "mad", augment=False, seed=3)[0]
            standard, _, _ = PatchDataset([row], "standard", augment=False, seed=3)[0]
            self.assertEqual(label, 1)
            self.assertTrue(np.isfinite(mad.numpy()).all())
            self.assertTrue(np.isfinite(standard.numpy()).all())
            self.assertFalse(np.array_equal(mad.numpy(), standard.numpy()))


if __name__ == "__main__":
    unittest.main()
