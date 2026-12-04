import math
import unittest

from ripple_rebuttal.preprocessing import (
    circular_fov_mask, deterministic_augment, extract_patches, normalize,
    reconstruct_score_map, time_difference,
)


class PreprocessingTests(unittest.TestCase):
    def test_time_difference_signed_and_absolute(self):
        old = [[1, 4], [2, 8]]
        new = [[3, 1], [2, 10]]
        self.assertEqual(time_difference(old, new), [[2.0, -3.0], [0.0, 2.0]])
        self.assertEqual(time_difference(old, new, absolute=True), [[2.0, 3.0], [0.0, 2.0]])

    def test_mad_and_conventional_normalization(self):
        image = [[0, 1, 2], [3, 4, 5]]
        for method in ("mad", "standard"):
            result = normalize(image, method=method)
            self.assertTrue(all(0 <= value <= 1 for row in result for value in row))
        self.assertAlmostEqual(normalize(image, method="mad")[0][2], 0.4583333333333333)

    def test_zero_mad_is_finite(self):
        result = normalize([[5, 5], [5, 5]], method="mad", epsilon=1e-6)
        self.assertEqual(result, [[0.5, 0.5], [0.5, 0.5]])

    def test_invalid_pixels_and_mask(self):
        result = normalize([[1, math.nan], [3, 100]], method="standard", valid_mask=[[True, False], [True, False]])
        self.assertTrue(math.isnan(result[0][1]))
        self.assertTrue(math.isnan(result[1][1]))
        self.assertLess(result[0][0], result[1][0])

    def test_patch_extraction_and_field_mask(self):
        image = [[y * 5 + x for x in range(5)] for y in range(5)]
        self.assertEqual(len(extract_patches(image, 3, 2)), 4)
        mask = circular_fov_mask(5, 5, 1.0)
        self.assertFalse(mask[0][0])
        self.assertEqual(len(extract_patches(image, 3, 1, valid_mask=mask, minimum_valid_fraction=1)), 5)

    def test_score_map_reconstruction(self):
        score = reconstruct_score_map(3, 3, [(0, 0, 2, 0.2), (1, 1, 2, 0.8)])
        self.assertAlmostEqual(score[1][1], 0.5)
        self.assertTrue(math.isnan(score[0][2]))

    def test_deterministic_augmentation(self):
        image = [[1, 2], [3, 4]]
        self.assertEqual(deterministic_augment(image, 9), deterministic_augment(image, 9))


if __name__ == "__main__":
    unittest.main()
