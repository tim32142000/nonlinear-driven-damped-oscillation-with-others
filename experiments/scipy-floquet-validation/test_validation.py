"""重跑積分檢查數值特徵，不依賴上次產生的 results/。"""
import unittest

import numpy as np
import validate as v


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = v.compute()

    def test_seed_precision(self):
        for p, printed in v.PRINTED.items():
            full = list(v.reference(p))[-1][1][0]
            np.testing.assert_array_equal(np.round(full, 10), printed)
            self.assertGreater(v.norm(full-printed), 0)

    def test_reported_residuals(self):
        expected = {3: 1.46e-10, 5: 1.21e-10}
        for row in self.data["comparison"]:
            with self.subTest(period=row["p"], source=row["source"]):
                if row["source"] == "README_10dp":
                    self.assertAlmostEqual(row["before"]/expected[row["p"]], 1, delta=.01)
                else:
                    self.assertLess(row["before"], 3e-11)
                self.assertLess(row["after"], 1e-13)
                self.assertLess(row["audit_same_root"], 1e-11)
                self.assertLess(row["shift"], 1e-8)

    def test_phase_alignment(self):
        self.assertEqual(len(self.data["phases"]), 8)
        for point in self.data["phases"]:
            self.assertLess(point["gap"], 2e-9)
        for row in self.data["stability"]:
            self.assertGreater(row["min_distance"], .75)
            self.assertLess(row["audit_refit"], 1e-12)

    def test_grid_order_and_cross_solver_gap(self):
        for p in v.PRINTED:
            rows = [r for r in self.data["convergence"] if r["p"] == p]
            self.assertEqual([r["m"] for r in rows], list(v.GRIDS))
            for r in rows[2:]:
                for key in ("q_x", "q_mu"):
                    self.assertAlmostEqual(r[key], 4, delta=.03)
            for key in ("point_gap", "mu_gap", "closure_dop853"):
                self.assertTrue(np.all(np.diff([r[key] for r in rows]) < 0))

    def test_floquet(self):
        for row in self.data["stability"]:
            self.assertLess(row["mu_gap"], 1e-8)
            self.assertLess(row["mu_scipy"], 1)
            # 週期五的行列式有嚴重消去誤差，不能要求兩者有同樣的相對精度。
            threshold = 1e-6 if row["p"] == 3 else .03
            self.assertLess(row["det_rel"], threshold)
            self.assertLess(abs(row["mu_fast_direct"]/row["mu_fast_identity"]-1), threshold)

    def test_tangent_map(self):
        # 用方向差分檢查變分矩陣，精度僅適合檢查矩陣整體，無法驗證極小根。
        for row in self.data["stability"]:
            p = row["p"]
            point = next(r for r in self.data["phases"] if r["p"] == p and r["j"] == 0)
            z = np.array([point["theta"], point["omega"]])
            matrix = np.array([[row["M11"], row["M12"]], [row["M21"], row["M22"]]])
            eps = 1e-6
            for unit, column in zip(np.eye(2), matrix.T):
                plus = v.integrate(v.rhs, z+eps*unit, p, v.AUDIT)[-1]
                minus = v.integrate(v.rhs, z-eps*unit, p, v.AUDIT)[-1]
                np.testing.assert_allclose((plus-minus)/(2*eps), column, atol=4e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
