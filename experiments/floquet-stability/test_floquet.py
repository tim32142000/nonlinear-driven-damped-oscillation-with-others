"""在實驗目錄執行 python -m unittest -v。可用 FLOQUET_OUT 指定重跑結果。"""
import csv
import math
import os
from pathlib import Path
import unittest

import floquet_stability as fs
from mpmath import mp

OUT = Path(os.environ.get("FLOQUET_OUT", Path(__file__).parent))


def rows(name, p):
    with (OUT / (name + ".csv")).open(encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if int(r["p"]) == p]


class TestFloquet(unittest.TestCase):
    def test_derivative(self):
        # 額外檢查 RK4 映射對兩個基向量的方向導數，不用差分求極小乘數。
        with mp.workdps(40):
            field = fs.phase_table(200)
            z = (mp.mpf("-1.25"), mp.mpf("4.67"))
            matrix = fs.flow(z, 1, field)[2]
            eps = mp.mpf("1e-11")
            for j in range(2):
                def shifted(sign):
                    v = list(z)
                    v[j] += sign*eps
                    return fs.flow(v, 1, field)[1]
                pos, neg = shifted(1), shifted(-1)
                for i in range(2):
                    self.assertLess(abs((pos[i]-neg[i])/(2*eps)-matrix[i, j]), mp.mpf("1e-17"))

    def test_points_and_closure(self):
        for p in (3, 5):
            tab = rows("points", p)
            for m in fs.GRIDS:
                pts = [(float(r["theta"]), float(r["omega"])) for r in tab if int(r["m"]) == m]
                self.assertEqual(len(pts), p)
                self.assertGreater(min(math.dist(x, y) for j, x in enumerate(pts)
                                       for y in pts[:j]), .7)
                for x, y in zip(pts, pts[1:]+pts[:1]):
                    self.assertLess(math.dist(fs.samples(x, 1, m)[0], y), 1e-11)

    def test_refinement_and_liouville(self):
        with mp.workdps(40):
            for p in (3, 5):
                tab = rows("convergence", p)
                self.assertEqual([int(r["m"]) for r in tab], list(fs.GRIDS))
                for r in tab:
                    slow, fast = mp.mpf(r["mu_slow"]), mp.mpf(r["mu_fast"])
                    self.assertTrue(0 < fast < slow < 1)
                    self.assertLess(float(r["residual"]), 1e-24)
                    self.assertLess(abs(slow*fast/mp.mpf(r["det"])-1), mp.mpf("1e-23"))
                    self.assertLess(abs(slow*fast*mp.exp(6*p)-1), 4e-6)
                for col in ("order_x", "order_mu"):
                    self.assertAlmostEqual(float(tab[-1][col]), 4, delta=.01)
                self.assertLess(float(tab[-1]["det_rel"]), 5e-11)
                check, = rows("precision", p)
                for key in ("mu_slow", "mu_fast", "det"):
                    self.assertLess(abs(mp.mpf(tab[-1][key])/mp.mpf(check[key])-1), mp.mpf("1e-23"))

    def test_decay(self):
        for p, end in ((3, 60), (5, 3000)):
            data = rows("decay", p)
            self.assertEqual([int(r["t"]) for r in data], list(range(0, end+1, p)))
            mu = float(next(r for r in rows("convergence", p) if int(r["m"]) == fs.BASE)["mu_slow"])
            for r in data:
                for col in ("plus", "minus"):
                    self.assertLess(abs(float(r[col])/mu**int(r["returns"])-1), .001)

    def test_original_transient(self):
        # 雙精度長軌跡會受平台影響，只檢查衰減比與局部預測的接近程度。
        d = {int(r["n"]): float(r["Dp"]) for r in rows("transients", 5)}
        self.assertAlmostEqual(d[1500]/d[700], .25332, delta=.015)


if __name__ == "__main__":
    unittest.main()
