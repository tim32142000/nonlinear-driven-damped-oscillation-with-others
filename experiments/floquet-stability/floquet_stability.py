"""以固定相位的 Poincaré 映射檢查磁針振盪的週期 3、5。詳見 README.md。"""
import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mpmath import mp

GRIDS = (200, 400, 800, 1600, 3200)
TURNS = {3: 0.278, 5: 0.0}
DIGITS = 40
BASE = 800


def write_table(path, names, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(names.split())
        writer.writerows(rows)


def samples(initial, n, m=BASE):
    """與原實驗相同的雙精度狀態積分，回傳第 1 到 n 期的狀態。"""
    x, v = initial
    h = 1.0 / m
    field = [103.2 * math.cos(math.tau * j / (2*m)) for j in range(2*m+1)]

    def acc(q, w, b):
        return -6.0*w - 36.0*math.sin(q) + b*math.cos(q)

    states = []
    for _ in range(n):
        for j in range(0, 2*m, 2):
            a = acc(x, v, field[j])
            v2 = v + h*a/2
            b = acc(x + h*v/2, v2, field[j+1])
            v3 = v + h*b/2
            c = acc(x + h*v2/2, v3, field[j+1])
            v4 = v + h*c
            d = acc(x + h*v3, v4, field[j+2])
            x += h*(v + 2*v2 + 2*v3 + v4)/6
            v += h*(a + 2*b + 2*c + d)/6
        states.append((x, v))
    return states


def phase_table(m):
    # 直接從十進位字串建立常數，避免先經過 binary64 捨入。
    return [mp.mpf("103.2") * mp.cos(mp.pi*j/m) for j in range(2*m+1)]


def rhs(y, field):
    """y 的後四項是基本解矩陣的兩欄，與狀態共用每個 RK4 子步。"""
    x, v, a, c, b, d = y
    cos_x, sin_x = mp.cos_sin(x)
    slope = -36*cos_x - field*sin_x
    return (v, -6*v - 36*sin_x + field*cos_x, c, slope*a - 6*c, d, slope*b - 6*d)


def flow(z, p, field):
    """從單位矩陣開始，回傳 p 個週期點（含起點）、終點及整圈導矩陣。"""
    m = len(field)//2
    h = mp.mpf(1)/m
    half, sixth = h/2, h/6
    y = (*z, mp.one, mp.zero, mp.zero, mp.one)
    points = []
    for _ in range(p):
        points.append(y[:2])
        for j in range(0, 2*m, 2):
            k1 = rhs(y, field[j])
            k2 = rhs(tuple(u + half*k for u, k in zip(y, k1)), field[j+1])
            k3 = rhs(tuple(u + half*k for u, k in zip(y, k2)), field[j+1])
            k4 = rhs(tuple(u + h*k for u, k in zip(y, k3)), field[j+2])
            y = tuple(u + sixth*(a + 2*(b+c) + d)
                      for u, a, b, c, d in zip(y, k1, k2, k3, k4))
    return points, y[:2], mp.matrix([[y[2], y[4]], [y[3], y[5]]])


def distance(u, v):
    return mp.hypot(u[0]-v[0], u[1]-v[1])


def shoot(seed, p, field):
    z = tuple(map(mp.mpf, seed))
    for iteration in range(12):
        points, end, matrix = flow(z, p, field)
        residual = distance(z, end)
        if residual < mp.mpf("1e-24"):
            return points, matrix, residual, iteration
        # P^p(z)-z 的導矩陣是 M-I。相位固定，無需額外的相位條件。
        step = mp.lu_solve(matrix - mp.eye(2), mp.matrix(z) - mp.matrix(end))
        z = (z[0]+step[0], z[1]+step[1])
    raise RuntimeError(f"period {p}: shooting failed")


def spectrum(matrix):
    a, b, c, d = matrix
    det = a*d - b*c
    # 直接求兩根以獨立檢查 Liouville。減法會丟失有效位數，因此保留 40 位運算。
    gap = mp.sqrt((a-d)**2 + 4*b*c)
    return (a+d+gap)/2, (a+d-gap)/2, det


def solve_case(p):
    mp.dps = DIGITS
    history = samples((TURNS[p]*math.tau, 0.0), 1500)
    seed = history[-1]
    target = mp.exp(-6*p)
    previous = old_mu = old_dx = old_dm = None
    convergence, coordinates, matrices = [], [], []

    def fmt(x):
        return "" if x is None else mp.nstr(x, 25)

    for m in GRIDS:
        points, matrix, residual, iterations = shoot(seed, p, phase_table(m))
        mu, small, det = spectrum(matrix)
        sep = min(distance(x, y) for j, x in enumerate(points) for y in points[:j])
        if sep < mp.mpf("1e-6"):
            raise ArithmeticError("Two cycle points coincide within tolerance")
        dx = dm = order_x = order_mu = None
        if previous is not None:
            dx = max(map(distance, previous, points))
            dm = abs(mu - old_mu)
            if old_dx is not None:
                order_x = mp.log(old_dx/dx, 2)
                order_mu = mp.log(old_dm/dm, 2)
        values = (residual, sep, dx, order_x, mu, dm, order_mu, small, target/mu,
                  det, target, abs(det/target-1), -p/mp.log(mu), mu**(mp.one/p))
        convergence.append([p, m, iterations, *map(fmt, values)])
        coordinates.extend([p, m, j, fmt(x), fmt(v)] for j, (x, v) in enumerate(points))
        matrices.append([p, m, *map(fmt, matrix)])
        previous, old_mu, old_dx, old_dm = points, mu, dx, dm
        seed = points[0]
        print(f"p={p} m={m} mu={fmt(mu)} det_rel={mp.nstr(abs(det/target-1),5)}",
              flush=True)
    return convergence, coordinates, matrices


def run_grid(out, jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cases = list(pool.map(solve_case, [3, 5]))
    for i, (name, header) in enumerate([
        ("convergence", "p m newton_steps residual min_separation dx order_x mu_slow "
         "dmu order_mu mu_fast fast_liouville det det_exact det_rel tau per_drive"),
        ("points", "p m j theta omega"),
        ("matrices", "p m M11 M12 M21 M22")]):
        write_table(out / (name+".csv"), header, [row for case in cases for row in case[i]])


def decay_rows(p, z, mu, direction):
    """同時追蹤正負兩側，直接比較非線性軌跡與未擾動軌跡。"""
    amplitude = 1e-5
    norm = math.hypot(*direction)
    delta = [amplitude*u/norm for u in direction]
    n = 60 if p == 3 else 3000

    def trajectory(sign):
        start = tuple(x + sign*d for x, d in zip(z, delta))
        return [start] + samples(start, n)

    center, plus, minus = [trajectory(sign) for sign in (0, 1, -1)]
    for t in range(0, n+1, p):
        predicted = mu**(t//p)
        pos = math.dist(plus[t], center[t])/amplitude
        neg = math.dist(minus[t], center[t])/amplitude
        yield (p, t, t//p, amplitude, predicted, pos, neg, math.dist(center[t], z))


def comparisons(out):
    # 從已輸出的矩陣重建慢方向。對 2×2 矩陣可取 (M12, μ-M11)。
    def read(name):
        with (out / name).open(encoding="utf-8") as stream:
            return [r for r in csv.DictReader(stream) if int(r["m"]) == BASE]

    decay, controls = [], []
    for p in (3, 5):
        def row(name):
            return next(r for r in read(name) if int(r["p"]) == p and r.get("j", "0") == "0")

        point, matrix = row("points.csv"), row("matrices.csv")
        z = float(point["theta"]), float(point["omega"])
        mu = float(row("convergence.csv")["mu_slow"])
        direction = float(matrix["M12"]), mu - float(matrix["M11"])
        decay.extend(decay_rows(p, z, mu, direction))

        # 重算前篇的末 60 點延遲差，再檢查終點與相應週期點的距離。
        history = samples((TURNS[p]*math.tau, 0.0), 1500)
        cycle = [(float(r["theta"]), float(r["omega"]))
                 for r in read("points.csv") if int(r["p"]) == p]
        for n in (100, 200, 400, 700, 1000, 1500):
            window = history[n-60:n]
            delay = max(map(math.dist, window, window[p:]))
            error = math.dist(history[n-1], cycle[n % p])
            controls.append([p, n, delay, error])
    write_table(out/"decay.csv", "p t returns epsilon prediction plus minus center_drift", decay)
    write_table(out/"transients.csv", "p n Dp endpoint_distance", controls)


def precision_check(out):
    """用 60 位重積最細網格。從 CSV 讀回的起點只有 25 位，因此再次射擊。"""
    mp.dps = 60
    with (out/"points.csv").open(encoding="utf-8") as stream:
        points = list(csv.DictReader(stream))
    field = phase_table(GRIDS[-1])
    checks = []
    for row in points:
        if int(row["m"]) != GRIDS[-1] or int(row["j"]) != 0:
            continue
        p = int(row["p"])
        z = (mp.mpf(row["theta"]), mp.mpf(row["omega"]))
        _, end, matrix = flow(z, p, field)
        step = mp.lu_solve(matrix - mp.eye(2), mp.matrix(z) - mp.matrix(end))
        z = (z[0]+step[0], z[1]+step[1])
        _, end, matrix = flow(z, p, field)
        # 以通用矩陣特徵值演算法重算，無需在二次公式中手動相減。
        small, mu = sorted(mp.eig(matrix, left=False, right=False))
        values = (distance(z, end), mu, small, mp.det(matrix))
        checks.append([p, GRIDS[-1], *[mp.nstr(x, 35) for x in values]])
    write_table(out/"precision.csv", "p m residual mu_slow mu_fast det", checks)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    with (out/"decay.csv").open(encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    names = set(font_manager.get_font_names())
    font = next((f for f in ("Noto Sans CJK TC", "Microsoft JhengHei",
                 "PingFang TC", "Noto Sans CJK JP", "Noto Sans CJK SC") if f in names), None)

    def label(zh, en):
        return zh if font else en

    ink, blue, orange, gray = "#172e45", "#00766f", "#c14b1c", "#d6dfe5"
    plt.rcParams.update({"font.family": font or "DejaVu Sans", "font.size": 11,
                         "text.color": ink, "axes.labelcolor": ink, "axes.unicode_minus": False,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": gray})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), height_ratios=(2.4, 1))
    fig.subplots_adjust(left=.106, right=.966, top=.755, bottom=.105, wspace=.24, hspace=.15)
    fig.text(.046, .928, label("磁針擾動衰減需要多久？", "How fast do perturbations decay?"),
             fontsize=20, weight="bold")
    fig.text(.048, .869, label("沿慢特徵向量施加正負擾動，僅在完整回歸時取樣。兩圖時間尺度不同。",
                              "Slow eigenvector, both signs. Full returns only. Time axes differ."))
    for col, p in enumerate((3, 5)):
        rows = [r for r in data if int(r["p"]) == p]
        t = [int(r["t"]) for r in rows]
        pred = [float(r["prediction"]) for r in rows]
        top, below = axes[:, col]
        for ax in (top, below):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=gray, alpha=.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(0, t[-1])
        top.set_yscale("log")
        top.set_ylim(1e-4, 1.65)
        top.set_yticks([1, .1, .01, .001, .0001])
        top.tick_params(labelbottom=False)
        tau = -p/math.log(pred[1])
        top.set_title(label(f"週期 {p}", f"Period {p}") + f"     τ ≈ {tau:.2f}" +
                      label(" 個外力週期", " drive periods"), loc="left", weight="bold", pad=11)
        top.plot(t, pred, c=ink, lw=2, label=label("線性預測", "Linear prediction"))
        top.axhline(math.exp(-1), color="#8195a5", ls="--", lw=1)
        top.text(t[-1]*.96, .46, "1/e", ha="right", color="#526779")
        below.axhline(0, color="#8195a5", lw=1)
        for key, color, marker, name in [("plus", blue, "o", label("正向", "Positive")),
                                         ("minus", orange, "+", label("負向", "Negative"))]:
            obs = [float(r[key]) for r in rows]
            top.plot(t, obs, ls="none", marker=marker, ms=7, mfc="none", color=color,
                     markevery=(1 if p == 3 else 25), label=name, clip_on=False)
            below.plot(t, [a/b-1 for a, b in zip(obs, pred)], color=color, lw=1.5)
        below.yaxis.set_major_formatter(PercentFormatter(1, decimals=3))
        below.set_xlabel(label("經過的外力週期數", "Elapsed drive periods"))
        if col == 0:
            top.set_ylabel(label("擾動距離 / 初始振幅", "Distance / initial amplitude"))
            below.set_ylabel(label("相對預測偏差", "Relative deviation"))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.979, .983), ncol=3, frameon=False, columnspacing=1.1)
    fig.savefig(out/"decay.png", dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    parser.add_argument("--plot-only", action="store_true", help="從既有 decay.csv 重畫")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        run_grid(args.out, args.jobs)
        precision_check(args.out)
        comparisons(args.out)
    plot(args.out)


if __name__ == "__main__":
    main()
