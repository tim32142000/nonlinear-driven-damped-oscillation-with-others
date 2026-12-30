"""磁針振盪的週期辨識。執行 python period_detection.py 可重建數據和圖。"""
import argparse
import csv
import ctypes
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

TAU = 2 * math.pi
GAMMA, B1, B2 = 6., 36., 103.2
CASES = [(0., 5), (.278, 3)]  # 初始角度以圈數表示，第二欄只用於追蹤預期週期
STEPS = [200, 400, 800, 1600, 3200]
ENDS = [100, 200, 400, 700, 1000, 1500]
WINDOW, PMAX = 60, 15
TOLS = [10.**(-k) for k in range(3, 13)]


def drive(m, offset=0):
    """每個外力週期重用同一張半步相位表，避免累加時間造成相位漂移。"""
    return np.array([B2 * math.cos(TAU * (j + 2*offset) / (2*m))
                     for j in range(2*m+1)])


def python_rk4(angle, speed, periods, forcing):
    """純 Python 參考實作。每列為週期末的未折返角度與角速度，不含初值。"""
    m = len(forcing) // 2
    h = 1. / m
    out = np.empty((periods, 2))
    f = forcing.tolist()

    def acc(x, v, b):
        return -GAMMA*v - B1*math.sin(x) + b*math.cos(x)

    x, v = float(angle), float(speed)
    for n in range(periods):
        for j in range(0, 2*m, 2):
            a = acc(x, v, f[j])
            v2 = v + h*a/2
            b = acc(x + h*v/2, v2, f[j+1])
            v3 = v + h*b/2
            c = acc(x + h*v2/2, v3, f[j+1])
            v4 = v + h*c
            d = acc(x + h*v3, v4, f[j+2])
            x += h*(v + 2*v2 + 2*v3 + v4)/6
            v += h*(a + 2*b + 2*c + d)/6
        out[n] = x, v
    return out


# 大量初值重複相同的 RK4 迴圈。可選用本機 C 編譯器加速，無需另抓程式庫。
KERNEL = r"""
#include <math.h>
void solve(double x, double v, int periods, int m, double g, double b1,
           const double *f, double *out) {
    const double h = 1.0/m;
    for(int n=0; n<periods; ++n) {
        for(int j=0; j<2*m; j+=2) {
            double a = -g*v - b1*sin(x) + f[j]*cos(x);
            double x2 = x+h*v/2, v2 = v+h*a/2;
            double b = -g*v2 - b1*sin(x2) + f[j+1]*cos(x2);
            double x3 = x+h*v2/2, v3 = v+h*b/2;
            double c = -g*v3 - b1*sin(x3) + f[j+1]*cos(x3);
            double x4 = x+h*v3, v4 = v+h*c;
            double d = -g*v4 - b1*sin(x4) + f[j+2]*cos(x4);
            x += h*(v + 2*v2 + 2*v3 + v4)/6;
            v += h*(a + 2*b + 2*c + d)/6;
        }
        out[2*n] = x;
        out[2*n+1] = v;
    }
}
"""


def fast_solver():
    """從固定原始碼編譯暫存函式庫。關閉浮點融合，保留與 Python 相同的運算順序。"""
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'rk4.so'
        subprocess.run(['cc', '-O3', '-std=c99', '-fPIC', '-shared', '-ffp-contract=off',
                        '-x', 'c', '-', '-lm', '-o', str(lib)], input=KERNEL,
                       text=True, check=True)
        fun = ctypes.CDLL(str(lib)).solve
    dbl, integer = ctypes.c_double, ctypes.c_int
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    fun.argtypes = [dbl, dbl, integer, integer, dbl, dbl, array, array]
    fun.restype = None

    def integrate(angle, speed, periods, forcing):
        out = np.empty((periods, 2))
        fun(angle, speed, periods, len(forcing)//2, GAMMA, B1, forcing, out)
        return out
    return integrate


def diagnostics(samples):
    """只比較兩端都落在觀測窗內的配對。MA 直接加總各窗，獨立驗算差分。"""
    assert samples.shape == (WINDOW, 2) and np.isfinite(samples).all()
    rows = []
    for p in range(1, PMAX+1):
        delay = samples[p:] - samples[:-p]
        means = sliding_window_view(samples, p, axis=0).mean(axis=-1)
        delta = np.diff(means, axis=0)
        angle, speed = np.max(np.abs(delay), axis=0)
        d = np.hypot(*delay.T).max()
        a = np.hypot(*delta.T).max()
        mismatch = np.hypot(*(p*delta - delay).T).max()
        rows.append((angle, speed, d, a, p*a, mismatch))
    return np.array(rows)


def classify(errors, tol):
    """分別找延遲差、固定 MA、校正 MA 的最小合格週期。0 保留給未判定。"""
    return tuple(next((i for i, e in enumerate(col, 1) if e <= tol), 0)
                 for col in errors[:, 2:5].T)


def save(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(rows)


def grid_study(solve, out, jobs):
    """主網格包含兩組基準初值。細步長另算一遍，檢查相同格點的分類。"""
    xs = np.linspace(0., .278, 51)
    ys = np.linspace(-.06, .06, 25)
    coords = [(x, y) for y in ys for x in xs]
    tables = {m: drive(m) for m in (800, 1600)}

    def one(point):
        x, y = point
        row = [round(x, 8), round(y, 8)]
        for m, ends in [(800, [700, 1500]), (1600, [700])]:
            z = solve(x*TAU, y*TAU, max(ends), tables[m])
            for n in ends:
                e = diagnostics(z[n-WINDOW:n])
                row.extend([f'{e[2,2]:.10g}', f'{e[4,2]:.10g}'])
                for tol in (1e-4, 1e-5, 1e-6):
                    row.extend(classify(e, tol))
        return row

    header = 'theta0_turns omega0_turns'
    for suffix in ['800_700', '800_1500', '1600_700']:
        header += f' D3_{suffix} D5_{suffix}'
        for k in [4, 5, 6]:
            header += ' ' + ' '.join(f'{method}_{suffix}_e{k}' for method in ['D','A','C'])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = []
        for i, row in enumerate(pool.map(one, coords), 1):
            rows.append(row)
            if i % 100 == 0:
                print(f'grid {i}/{len(coords)}', flush=True)
    save(out / 'grid.csv', header, rows)


def cycle_distance(a, b):
    """在所有循環位移中，找出兩組週期點最小的最大距離。保留點的先後順序。"""
    return min(np.hypot(*(a-np.roll(b, k, axis=0)).T).max() for k in range(len(a)))


def study(solve, out):
    errors, labels, samples, controls, refinement = [], [], [], [], []
    for u, p in CASES:
        previous = {}
        for m in STEPS:
            z = solve(TAU*u, 0., 12000, drive(m))
            if m == 800:
                # 讓讀者只靠這兩條軌跡的資料，就能重算基準門檻與暫態表。
                samples.extend((u, i, x, v) for i, (x, v) in enumerate(z[:1500], 1))
                for shift in [0, 1]:
                    w = z if shift == 0 else solve(TAU*u, 0., 700, drive(m, shift))
                    e = diagnostics(w[640:700])
                    d60 = w[640:700] - w[640-p:700-p]
                    controls.append([u, p, shift, e[p-1,2], np.hypot(*d60.T).max(),
                                     *classify(e, 1e-5)])
                # 獨立以純 Python 重跑指定基準，防止加速版的運算順序出錯。
                if solve is not python_rk4:
                    check = python_rk4(TAU*u, 0., 700, drive(m))
                    print('Python vs C, max component difference:', np.max(abs(check-z[:700])))
            for n in ENDS + [3000, 12000]:
                e = diagnostics(z[n-WINDOW:n])
                for lag, row in enumerate(e, 1):
                    errors.append([u, m, n, lag, *row])
                for tol in TOLS:
                    labels.append([u, m, n, tol, *classify(e, tol)])
                if n in (700, 12000):
                    if n in previous:
                        dist = cycle_distance(previous[n], z[n-p:n])
                        refinement.append([u, p, n, m//2, m, dist])
                    previous[n] = z[n-p:n]
    save(out/'errors.csv', 'turns m N p angle_max speed_max D A C identity_residual', errors)
    save(out/'classification.csv', 'turns m N epsilon D_label A_label C_label', labels)
    save(out/'samples.csv', 'turns n theta omega', samples)
    save(out/'controls.csv', 'turns p phase_steps D_inside D_60pairs D_e5 A_e5 C_e5', controls)
    save(out/'refinement.csv', 'turns p N coarse_m fine_m cyclic_distance', refinement)


def plots(out):
    """從 CSV 作圖，沒有中文字型的環境會自動切換成英文標籤。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fonts = set(font_manager.get_font_names())
    font = next((f for f in ['Noto Sans CJK TC', 'Microsoft JhengHei', 'PingFang TC',
                             'Noto Sans CJK JP', 'Noto Sans CJK SC'] if f in fonts), None)

    def tr(zh, en):
        return zh if font else en

    def read(name):
        return np.atleast_1d(np.genfromtxt(out/name, names=True, delimiter=','))

    ink, teal, orange, gray = '#142e48', '#106781', '#e98536', '#e1e6eb'
    plt.rcParams.update({'font.family': font or 'DejaVu Sans', 'font.size': 11,
                         'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': '#9aaab8',
                         'xtick.color': ink, 'ytick.color': ink, 'axes.unicode_minus': False})
    g = read('grid.csv')
    x, y = np.unique(g['theta0_turns']), np.unique(g['omega0_turns'])
    dx, dy = (x[1]-x[0])/2, (y[1]-y[0])/2
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.7), sharex=True, sharey=True)
    fig.subplots_adjust(top=.795, bottom=.115, left=.095, right=.97, wspace=.095, hspace=.43)
    fig.text(.054, .935, tr('磁針振盪的初始條件與辨識週期', 'Period labels by initial condition'),
             weight='bold', fontsize=19)
    fig.text(.055, .877, tr('相同的 1,275 個初值，固定門檻', 'Same 1,275 initial states, fixed tolerance')
             + r' $\varepsilon=10^{-5}$  ·  $b_2=103.2$  ·  ' + tr('末 60 點', 'last 60 samples'))
    names = [tr('未判定', 'Unresolved'), tr('週期 3','Period 3'), tr('週期 5','Period 5')]
    fig.legend(handles=[Patch(facecolor=c, label=t) for c,t in zip([gray,orange,teal],names)],
               loc='upper right', bbox_to_anchor=(.98,.965), ncol=3, frameon=False)
    for ax, key, letter in zip(axs.flat, ['D_800_700_e5', 'A_800_700_e5',
                                           'D_800_1500_e5', 'D_1600_700_e5'], 'ABCD'):
        method, m, n, _ = key.split('_')
        label = (tr('延遲差','Delay') if method=='D' else tr('相鄰移動平均差','Adjacent MA'))
        z = g[key].astype(int).reshape(len(y), len(x))
        # 不將搜尋到的其他週期硬歸為 3 或 5。
        other = sorted(set(z.flat) - {0,3,5})
        if other:
            raise ValueError(f'Extend the color legend for periods {other}')
        ax.imshow(np.searchsorted([0,3,5], z), interpolation='nearest', aspect='auto',
                  origin='lower', extent=[x[0]-dx,x[-1]+dx,y[0]-dy,y[-1]+dy],
                  vmin=0, vmax=2, cmap=ListedColormap([gray,orange,teal]))
        ax.set_title(f'{letter}    {label}     N = {n}     h = 1/{m}', loc='left',
                     color=ink, pad=10, fontsize=12, weight='bold')
        ax.set_yticks([-.06, -.03, 0., .03, .06])
        ax.set_xticks([0,.05,.10,.15,.20,.25,.278], ['0','.05','.10','.15','.20','.25','.278'])
        if ax in axs[0]:
            ax.tick_params(labelbottom=True)
    fig.text(.53,.025,tr('初始角度','Initial angle') + r'  $\theta_0/(2\pi)$',ha='center')
    fig.text(.018,.46,tr('初始角速度','Initial angular velocity') + r'  $\omega_0/(2\pi)$',
             va='center',rotation=90)
    fig.savefig(out/'period_map.png', dpi=160)
    plt.close(fig)

    e = read('errors.csv')
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12,5.35))
    fig.subplots_adjust(left=.085, right=.97, top=.735, bottom=.16, wspace=.27)
    fig.text(.05,.905,tr('固定門檻如何改變判定', 'How a fixed threshold changes detection'),
             fontsize=19, weight='bold')
    fig.text(.052,.836,tr('實線為延遲差，虛線為相鄰移動平均差，水平點線為各圖的門檻',
                           'Solid lines show delay, dashes show adjacent MA and dots show the threshold')
             + '    ·    h = 1/800')
    for axis in (ax,bx):
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y', color=gray)
        axis.set_axisbelow(True)
        axis.set_yscale('log')
    for method, style, color in [('D','o-',teal), ('A','s--','#b64f17')]:
        t = e[(e['turns']==0)&(e['m']==800)&(e['p']==5)&(e['N']<=1500)]
        ax.plot(t['N'], t[method],style, color=color,lw=2,label=rf'${method}_5$')
        t = e[(e['turns']==.278)&(e['m']==800)&(e['N']==200)&(e['p']%3==0)]
        bx.plot(t['p'], t[method],style,color=color,lw=2,label=method)
    ax.axhline(1e-6,ls=':',color=ink,lw=1.6)
    bx.axhline(1e-11,ls=':',color=ink,lw=1.6)
    ax.set_title(tr('A    初始角度為 0，檢查週期 5','A    Initial angle 0, lag 5'),loc='left',pad=12)
    bx.set_title(tr('B    初始角度為 0.278 圈，N = 200','B    Initial angle 0.278 turns, N = 200'),
                 loc='left',pad=12)
    ax.set_xticks([100,400,700,1000,1500])
    bx.set_xticks([3,6,9,12,15])
    ax.set_xlabel(tr('積分總週期數 N','Integration length N'))
    bx.set_xlabel(tr('候選週期 p（僅列 3 的倍數）','Candidate lag p (multiples of 3 only)'))
    ax.set_ylabel(tr('最大誤差','Maximum error'))
    ax.legend(frameon=False)
    bx.legend(frameon=False,loc='center right')
    ax.set_ylim(1e-7,1.5e-5)
    bx.set_ylim(5e-12,1.6e-10)
    fig.savefig(out/'thresholds.png',dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--jobs', type=int, default=4, help='平行計算的執行緒數')
    parser.add_argument('--python', action='store_true', help='只使用純 Python 積分')
    parser.add_argument('--mode', choices=['full','study','grid','plot'], default='full')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode != 'plot':
        solve = python_rk4
        if not args.python and shutil.which('cc'):
            try:
                solve = fast_solver()
            except (OSError, subprocess.CalledProcessError):
                print('Compiler unavailable, using Python.')
        if args.mode in ('full','study'):
            study(solve, args.out)
        if args.mode in ('full','grid'):
            grid_study(solve, args.out, args.jobs if solve is not python_rk4 else 1)
    if args.mode in ('full','plot'):
        plots(args.out)


if __name__ == '__main__':
    main()
