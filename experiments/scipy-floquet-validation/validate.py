"""以獨立的 SciPy 射擊法，交叉驗證磁針的週期三與週期五軌道。"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from numpy.linalg import norm
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.spatial.distance import pdist

REFERENCE = Path(__file__).resolve().parent / "reference"
GRIDS = (200, 400, 800, 1600, 3200)
# 直接抄錄 README，避免用 CSV 反推原文的顯示精度。
PRINTED = {3: (-1.6419962078, 2.1644446400), 5: (-1.2548300518, 4.6709582701)}
BASE = dict(rtol=1e-12, atol=1e-14)
AUDIT = dict(rtol=1e-13, atol=1e-15, max_step=1/128)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference(p):
    """依相位序號對齊原實驗的五層 RK4 網格。"""
    points = read_csv(REFERENCE / "points.csv")
    stats = read_csv(REFERENCE / "convergence.csv")
    for m in GRIDS:
        def matches(row):
            return (int(row["p"]), int(row["m"])) == (p, m)

        rows = sorted(filter(matches, points), key=lambda r: int(r["j"]))
        if [int(r["j"]) for r in rows] != list(range(p)):
            raise ValueError(f"週期點缺漏或重複：p={p}, m={m}")
        xy = np.array([(float(r["theta"]), float(r["omega"])) for r in rows])
        stat, = filter(matches, stats)
        yield m, xy, float(stat["mu_slow"])


def rhs(t, state):
    theta, omega = state
    return [omega, -6*omega - 36*math.sin(theta)
            + 103.2*math.cos(theta)*math.cos(math.tau*t)]


def augmented_rhs(t, y):
    # Φ 以列優先順序攤平。每一欄追蹤一個初始擾動的演化。
    theta, omega, a, b, c, d = y
    k = -36*math.cos(theta) - 103.2*math.sin(theta)*math.cos(math.tau*t)
    return [*rhs(t, (theta, omega)), c, d, k*a - 6*c, k*b - 6*d]


def integrate(fun, y0, p, settings, sample=False):
    # 每圈只呼叫一次積分器，時間從 0 走到 p，角度不做模 2π 運算。
    times = np.arange(p+1) if sample else None
    result = solve_ivp(fun, (0, p), y0, method="DOP853", t_eval=times, **settings)
    if not result.success or result.t[-1] != p or not np.isfinite(result.y).all():
        raise ArithmeticError(f"積分失敗：p={p}, {result.message}")
    return result.y.T


def defect(z, p, settings):
    return integrate(rhs, z, p, settings)[-1] - z


def shoot(z, p, settings):
    # 僅積分二維狀態。把變分矩陣一起送進自適應控制器會改變步序。
    fit = root(defect, z, args=(p, settings), method="hybr", options={"xtol": 1e-12})
    residual = norm(defect(fit.x, p, settings))
    if not fit.success or not residual < 1e-11:
        raise ArithmeticError(f"求根未通過：p={p}, R={residual}, {fit.message}")
    return fit.x, residual, fit.nfev


def compare_seeds(p, full):
    rows = []
    for label, z in [("README_10dp", np.array(PRINTED[p])), ("CSV_float64", full)]:
        fixed, after, calls = shoot(z, p, BASE)
        rows.append(dict(p=p, source=label, theta=z[0], omega=z[1],
                         before=norm(defect(z, p, BASE)), after=after,
                         audit_same_root=norm(defect(fixed, p, AUDIT)),
                         shift=norm(fixed-z), theta_root=fixed[0], omega_root=fixed[1],
                         root_calls=calls, below_1e_13=after < 1e-13))
    return rows


def spectrum(p, z, rk_mu):
    y = integrate(augmented_rhs, np.r_[z, 1., 0., 0., 1.], p, AUDIT)[-1]
    matrix = y[2:].reshape(2, 2)
    slow, fast = sorted(np.linalg.eigvals(matrix), key=abs, reverse=True)
    if not np.isrealobj(slow) or not 0 < fast < slow < 1:
        raise ArithmeticError(f"乘數超出本案例預期：{slow}, {fast}")
    exact = math.exp(-6*p)
    det = np.linalg.det(matrix)
    # 直接計算的小根與利用解析恆等式重建的小根分欄保留。
    return dict(mu_rk4=rk_mu, mu_scipy=slow, mu_gap=abs(slow-rk_mu),
                mu_fast_direct=fast, mu_fast_identity=exact/slow,
                det_direct=det, det_exact=exact, det_rel=abs(det/exact-1),
                tau=-p/math.log(slow), augmented_residual=norm(y[:2]-z),
                M11=y[2], M12=y[3], M21=y[4], M22=y[5])


def grid_study(p, grids, orbit, slow):
    """從原始座標及乘數重算相鄰網格差，另以 DOP853 檢查各網格的起點。"""
    rows = []
    for i, (m, points, mu) in enumerate(grids):
        dx = dm = qx = qm = ""
        if i:
            _, old_points, old_mu = grids[i-1]
            dx = norm(points-old_points, axis=1).max()
            dm = abs(mu-old_mu)
        if i >= 2:
            qx = math.log2(rows[-1]["dx"]/dx)
            qm = math.log2(rows[-1]["dmu"]/dm)
        rows.append(dict(p=p, m=m, dx=dx, q_x=qx, dmu=dm, q_mu=qm,
                         closure_dop853=norm(defect(points[0], p, AUDIT)),
                         point_gap=norm(points-orbit, axis=1).max(),
                         mu_gap=abs(mu-slow)))
    return rows


def compute():
    comparison, stability, convergence, phases = [], [], [], []
    for p in PRINTED:
        grids = list(reference(p))
        _, points, rk_mu = grids[-1]
        comparison.extend(compare_seeds(p, points[0]))
        # 這裡重新求根，與上方「保留原根再積分」的敏感度檢查不同。
        z, residual, _ = shoot(points[0], p, AUDIT)
        orbit = integrate(rhs, z, p, AUDIT, sample=True)[:-1]
        spec = spectrum(p, z, rk_mu)
        stability.append(dict(p=p, audit_refit=residual, min_distance=pdist(orbit).min(),
                              **spec))
        convergence.extend(grid_study(p, grids, orbit, spec["mu_scipy"]))
        for j, (x, ref) in enumerate(zip(orbit, points, strict=True)):
            phases.append(dict(p=p, j=j, theta=x[0], omega=x[1],
                               rk_theta=ref[0], rk_omega=ref[1], gap=norm(x-ref)))
    return dict(comparison=comparison, stability=stability, convergence=convergence,
                phases=phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    data = compute()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        write_csv(args.out / f"{name}.csv", rows)
    for row in data["comparison"]:
        print("p={p} {source:12} {before:.6e} -> {after:.6e}  audit={audit_same_root:.6e}"
              .format(**row))
    from plot_convergence import draw
    draw(data["convergence"], args.out / "convergence.png")


if __name__ == "__main__":
    main()
