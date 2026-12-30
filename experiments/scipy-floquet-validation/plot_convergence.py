"""用同一組刻度比較兩條軌道，可直接讀取已有的 CSV 重畫。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullLocator


def draw(rows, path):
    # 缺少中文字型時使用英文標示，避免產生空白方框。
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Noto Sans CJK TC", "Noto Sans CJK JP",
                                "Microsoft JhengHei", "PingFang TC") if f in fonts), None)

    def label(zh, en):
        return zh if family else en

    navy = "#132E45"
    gray = "#4C6375"
    plt.rcParams.update({"font.family": family or "DejaVu Sans", "text.color": navy,
                         "xtick.color": gray, "ytick.color": gray, "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.8), sharey=True)
    fig.subplots_adjust(left=.093, right=.972, wspace=.105, bottom=.205, top=.72)
    fig.text(.05, .915, label("步長減半，RK4 與 DOP853 的差距如何變化？",
                              "How does halving the RK4 step change the gap to DOP853?"),
             fontsize=19, weight="bold")
    series = [
        ("mu_gap", "#A54B14", "s", label("主乘數絕對差", "Dominant multiplier gap")),
        ("point_gap", "#1A609E", "o", label("最大同相位點距", "Maximum phase-matched gap")),
        ("closure_dop853", "#00806B", "D", label("RK4 起點的 DOP853 閉合殘差",
                                               "DOP853 closure at RK4 seed")),
    ]
    for ax, p in zip(axes, [3, 5]):
        group = [r for r in rows if int(r["p"]) == p]
        m = [int(r["m"]) for r in group]
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(m, [str(n) for n in m])
        ax.set_yticks([10.**k for k in range(-12, -3, 2)])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set(xlim=(180, 3550), ylim=(1e-12, 3e-4))
        ax.grid(axis="y", color="#DDE5EB", linewidth=.85)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.set_title(label(f"週期 {p}", f"Period {p}"), loc="left", fontsize=14,
                     weight="bold", pad=12)
        for key, color, marker, text in series:
            ax.plot(m, [float(r[key]) for r in group], lw=2, marker=marker, ms=6,
                    mew=1.2, mec="white", color=color, label=text)
        # 只展示斜率，縱向位置不代表誤差界。
        guide = [500, 1000, 2000]
        ax.plot(guide, [8e-5*(500/n)**4 for n in guide], "--", color=gray, lw=1.35)
        ax.text(1130, 9e-6, r"$m^{-4}$", color=gray, fontsize=12)
    axes[0].set_ylabel(label("差距或殘差", "Gap or residual"), color=gray, labelpad=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.04, .886), ncol=3, frameon=False, columnspacing=2.3)
    fig.text(.53, .106, label("每個外力週期的 RK4 步數  m", "RK4 steps per driving period  m"),
             ha="center", fontsize=12)
    fig.text(.05, .034, label("虛線表示四階收斂的斜率。實線採用固定的 DOP853 複核設定，差距未經嚴格誤差估計。",
                              "Dashed lines show fourth-order scaling. Differences use the same DOP853 audit settings and are not error bounds."),
             color=gray, fontsize=10)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    folder = Path("results")
    with (folder / "convergence.csv").open(encoding="utf-8") as stream:
        draw(list(csv.DictReader(stream)), folder / "convergence.png")
