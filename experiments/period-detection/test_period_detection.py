"""在實驗目錄執行 python -m unittest。檢查判準、積分及已輸出的 CSV。"""
import unittest
from pathlib import Path

import numpy as np

from period_detection import classify, diagnostics, drive, python_rk4, TAU, CASES


class TestPeriod(unittest.TestCase):
    def test_smallest_period(self):
        # 角度完全相同，角速度卻有週期 3。檢查完整狀態與倍週期排除。
        x = np.tile([[1., 2.], [1., 4.], [1., 6.]], (20, 1))
        e = diagnostics(x)
        self.assertEqual(classify(e, 1e-12), (3, 3, 3))
        self.assertEqual(e[5, 2], 0.)
        self.assertEqual(classify(diagnostics(np.ones_like(x)), 1e-12), (1, 1, 1))

    def test_ma_scaling(self):
        x = np.random.default_rng(23).normal(size=(60, 2))
        e = diagnostics(x)
        np.testing.assert_allclose(e[:, 2], e[:, 4], rtol=1e-13)
        self.assertLess(e[:, 5].max(), 1e-13)
        self.assertEqual(classify(e, 1e-12), (0, 0, 0))

    def test_python_baseline(self):
        for turns, p in CASES:
            x = python_rk4(turns*TAU, 0., 700, drive(800))[-60:]
            e = diagnostics(x)
            self.assertEqual(classify(e, 1e-4), (p, p, p))
            if p == 5:
                self.assertAlmostEqual(e[4, 2], 3.26746e-6, delta=2e-8)
                self.assertEqual(classify(e, 1e-6), (0, 5, 0))
            else:
                self.assertLess(e[2, 2], 1e-10)

    def test_export(self):
        # 這裡檢查隨附快照，重跑後的末位數值可能受平台影響。
        def read(file):
            return np.genfromtxt(Path(__file__).parent/file, names=True, delimiter=',')

        g = read('grid.csv')
        self.assertEqual(len(g), 51*25)
        for key in g.dtype.names:
            if key.startswith('D_'):
                np.testing.assert_array_equal(g[key], g['C'+key[1:]])
        self.assertEqual(np.count_nonzero(g['D_800_700_e5'] != g['A_800_700_e5']), 1134)
        np.testing.assert_array_equal(g['A_800_700_e5'], g['D_800_1500_e5'])
        labels = read('classification.csv')
        self.assertEqual(len(labels), 800)
        np.testing.assert_array_equal(labels['D_label'], labels['C_label'])
        self.assertEqual(np.count_nonzero(labels['A_label'] == 9), 5)


if __name__ == '__main__':
    unittest.main()
