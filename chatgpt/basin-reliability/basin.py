"""磁針週期一吸引域。陣列軸依序為時間、初值、狀態。"""
from pathlib import Path
import csv
import numpy as np
from scipy.integrate import solve_ivp

OUT = Path(__file__).resolve().parent
TAU = 2*np.pi
ANGLE = np.arange(-180, 180, 15)
SPEED = np.linspace(-2, 2, 13)
X, Y = np.meshgrid(ANGLE, SPEED)
GRID = np.column_stack((np.deg2rad(X.ravel()), TAU*Y.ravel()))
TARGET = 0.4703420684169656
STEPS = (32, 64, 128, 256, 512)


def rhs(t, z):
    # 第三個分量累積未折返角度的積分，兩個整期端點相減就得到週期平均。
    a, v, _ = z.reshape(3, -1)
    return np.array([v, -6*v-36*np.sin(a)+95*np.cos(a)*np.cos(TAU*t), a]).reshape(z.shape)


def reference(points, periods=100):
    z = np.vstack((points.T, np.zeros(len(points))))
    sol = solve_ivp(rhs, (0, periods), z.ravel(), method='DOP853',
                    rtol=1e-11, atol=1e-13, t_eval=np.arange(periods+1))
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T.reshape(periods+1, 3, -1).transpose(0, 2, 1)


def rk4(points, steps, periods=100):
    h = 1/steps
    z = np.vstack((points.T, np.zeros(len(points))))
    history = [z.T]
    for _ in range(periods):
        # 外力每期重複，直接用期內時間計算相位，第一步從 t=0 起算。
        for j in range(steps):
            t = j*h
            k1 = rhs(t, z)
            k2 = rhs(t+h/2, z+h*k1/2)
            k3 = rhs(t+h/2, z+h*k2/2)
            k4 = rhs(t+h, z+h*k3)
            z = z + h/6*(k1+2*k2+2*k3+k4)
        history.append(z.T)
    return np.array(history)


def simulate():
    # 每列共用自適應步長，另以單條軌跡重算兩個控制點。
    runs = {'DOP853': np.concatenate([reference(row) for row in np.split(GRID, 13)], axis=1)}
    for n in STEPS:
        runs[f'RK4-{n}'] = rk4(GRID, n)
    controls = np.concatenate([reference(np.array([[a, 0.]])) for a in (0., np.pi/2)], axis=1)
    return runs, controls


def wrap(a):
    return (a+np.pi) % TAU - np.pi


def metrics(history, end=100, count=5):
    """最後 count 期都要回到原狀，且平均角都接近同一目標。"""
    if not 1 <= count <= end < len(history):
        raise ValueError('觀測窗超出軌跡範圍')
    delta = np.diff(history[end-count:end+1], axis=0)
    # 保留角度整圈變化，避免把每期多轉一圈的運動算入振盪。
    residual = np.linalg.norm(delta[:, :, :2], axis=2).max(axis=0)
    means = wrap(delta[:, :, 2])
    errors = [np.abs(wrap(means-sign*TARGET)).max(axis=0) for sign in (-1, 1)]
    return residual, means[-1], *errors


def classify(data, tol=1e-5, state_tol=1e-9):
    residual, _, neg, pos = data
    # 兩個目標都不符合或同時符合時，保留 0。
    return (residual <= state_tol)*((pos <= tol).astype(int)-(neg <= tol).astype(int))


def boundary(labels):
    grid = labels.reshape(X.shape)
    edge = np.zeros_like(grid, dtype=bool)
    for shift in (-1, 1):
        edge |= grid*np.roll(grid, shift, axis=1) == -1
    # 角度首尾相接，速度上下端則沒有相鄰關係。
    pair = grid[:-1]*grid[1:] == -1
    edge[:-1] |= pair
    edge[1:] |= pair
    return edge.ravel()


def zoom():
    angles = np.linspace(56.55, 56.62, 141)
    points = np.column_stack((np.deg2rad(angles), np.zeros_like(angles)))
    runs = {'DOP853': reference(points)}
    for n in STEPS:
        runs[f'RK4-{n}'] = rk4(points, n)
    return angles, runs


def save(name, header, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(rows)


def report(runs, controls, angles, local):
    data = {k: metrics(z) for k, z in runs.items()}
    labels = {k: classify(m) for k, m in data.items()}
    base = labels['DOP853']
    edge = boundary(base)
    save('grid.csv', 'theta_deg omega_over_2pi edge '+' '.join(labels),
         zip(X.ravel(), Y.ravel(), edge.astype(int), *labels.values()))
    r, a, _, _ = metrics(controls)
    save('controls.csv', 'theta_deg last_mean max_return label',
         zip([0, 90], a, r, classify(metrics(controls))))

    rows = []
    for key, z in runs.items():
        # 每次只改動指定條件，固定比較對象為第 100 期 DOP853 基準。
        cases = [(end, count, 1e-5, 1e-9) for end in (20, 25, 30, 35, 40, 50, 100)
                 for count in (1, 5, 10)]
        cases += [(100, 5, tol, 1e-9) for tol in (1e-3, 1e-6, 1e-7, 1e-8)]
        cases += [(30, 5, 1e-5, eps) for eps in (1e-6, 1e-8, 1e-10)]
        for end, count, tol, eps in cases:
            m = metrics(z, end, count)
            lab = classify(m, tol, eps)
            diff = lab != base
            rows.append([key, end, count, tol, eps, *np.bincount(lab+1, minlength=3),
                         sum(lab*base == -1), sum(diff & edge), sum(diff & ~edge),
                         sum(lab != labels[key]), max(m[0]), max(np.minimum(m[2], m[3]))])
    save('comparison.csv', 'method end count mean_tol state_tol minus unknown plus flips '
         'edge_diff interior_diff changed_vs_self max_return max_mean_error', rows)

    # 局部切片採較寬的平均角門檻，讓粗步長也能參與正負態比較。
    cut = {k: classify(metrics(z), 1e-3) for k, z in local.items()}
    save('slice.csv', 'theta_deg '+' '.join(cut), zip(angles, *cut.values()))
    plot(base, edge, classify(metrics(runs['DOP853'], 35)), angles, cut)


def plot(base, edge, early, angles, cut):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors = ['#2365a2', '#cdd4dd', '#c84030']
    cmap = ListedColormap(colors)
    fig = plt.figure(figsize=(11, 7), layout='constrained')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1])
    for i, (values, title) in enumerate([(base, '100 periods  /  DOP853'),
                                          (early, '35 periods  /  DOP853')]):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(values.reshape(X.shape), origin='lower', cmap=cmap, aspect='auto',
                  interpolation='nearest', extent=(-187.5, 172.5, -13/6, 13/6), vmin=-1, vmax=1)
        ax.scatter(X.ravel()[edge], Y.ravel()[edge], s=6, c='white', linewidths=0)
        ax.set(xticks=np.arange(-180, 166, 45), yticks=range(-2, 3),
               xlabel='Initial angle (deg)', ylabel=r'$\omega_0/(2\pi)$')
        ax.set_title(title+'   •   '+str(sum(values == 0))+' unresolved', loc='left')
    ax = fig.add_subplot(gs[1, :])
    step = angles[1]-angles[0]
    ax.imshow(list(cut.values()), cmap=cmap, aspect='auto', interpolation='nearest',
              extent=(angles[0]-step/2, angles[-1]+step/2, len(cut)-.5, -.5), vmin=-1, vmax=1)
    ax.set_yticks(range(len(cut)), cut.keys())
    ax.set_xlabel('Initial angle (deg)')
    ax.set_title('Zero initial velocity  /  100 periods  /  mean tolerance 0.001 rad', loc='left')
    fig.suptitle('Magnetic needle   |   Period-one basins at b₂ = 95', fontsize=17)
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(colors, ['P1 −', 'Unresolved', 'P1 +'])],
               loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(OUT/'basins.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    report(*simulate(), *zoom())
