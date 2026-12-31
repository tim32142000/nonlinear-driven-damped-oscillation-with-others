import unittest
import numpy as np
from basin import (GRID, X, TARGET, TAU, boundary, classify, metrics,
                   reference, rk4)


class BasinTests(unittest.TestCase):
    def test_controls(self):
        points = GRID[[156, 162]]
        np.testing.assert_allclose(points, [[0, 0], [np.pi/2, 0]])
        m = metrics(reference(points))
        np.testing.assert_array_equal(classify(m, 1e-8), [-1, 1])
        self.assertLess(max(m[0]), 1e-9)

    def test_halving(self):
        # 用一個外力週期檢查步長收斂，避免只檢驗最終標籤。
        points = GRID[[156, 162]]
        expected = reference(points, 1)[-1]
        errors = [np.max(abs(rk4(points, n, 1)[-1]-expected)) for n in (64, 128, 256)]
        for e, f in zip(errors, errors[1:]):
            self.assertTrue(10 < e/f < 22)

    def test_consecutive(self):
        z = np.zeros((4, 1, 3))
        z[:, 0, 2] = np.cumsum([0, TARGET, -TARGET, TARGET+TAU])
        self.assertEqual(classify(metrics(z, 3, 3))[0], 0)
        self.assertEqual(classify(metrics(z, 3, 1))[0], 1)
        z[-1, 0, 0] = TAU
        self.assertEqual(classify(metrics(z, 3, 1))[0], 0)

    def test_neighbors(self):
        grid = np.ones_like(X)
        grid[0, 0] = -1
        mask = boundary(grid.ravel()).reshape(X.shape)
        self.assertTrue(mask[0, -1])
        self.assertFalse(mask[-1, 0])
        self.assertEqual(mask.sum(), 4)


if __name__ == '__main__':
    unittest.main()
