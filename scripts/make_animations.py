"""生成 kaggle-playbook 的 5 个动画 GIF（真实原理演示，非装饰）。

运行：python scripts/make_animations.py    -> 输出 figures/anim*.gif
依赖：matplotlib + pillow（PillowWriter）。GitHub Markdown 可直接显示 GIF。
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.animation import FuncAnimation, PillowWriter

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)

C_BLUE = "#2F6FED"
C_ORANGE = "#F2994A"
C_GREEN = "#27AE60"
C_RED = "#EB5757"
C_GREY = "#9AA0A6"
DS = 90  # 保存 dpi


def save_gif(fig, anim, name, fps=8):
    anim.save(FIG / name, writer=PillowWriter(fps=fps), dpi=DS)
    plt.close(fig)
    print("saved", name)


def gauss(x, mu, sig):
    return np.exp(-((x - mu) ** 2) / (2 * sig ** 2)) / (sig * np.sqrt(2 * np.pi))


# ---------------------------------------------------------------- 1) K 折 / OOF
def anim_kfold():
    n = 5
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    def draw(k):
        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis("off")
        ax.set_title("K 折交叉验证与 OOF：橙色=验证，蓝色=训练", fontsize=12, fontweight="bold")
        for i in range(n):
            y = 5.7 - i * 0.95
            for j in range(n):
                x = 0.6 + j * 0.95
                is_val = (j == k) if k < n else False
                color = C_ORANGE if is_val else C_BLUE
                alpha = 0.95 if is_val else 0.22
                ax.add_patch(Rectangle((x, y), 0.9, 0.8, facecolor=color, edgecolor="white", alpha=alpha))
            ax.text(0.5, y + 0.4, f"折{i + 1}", ha="right", va="center", fontsize=9)
        ax.text(7.7, 6.35, "OOF 预测", ha="center", fontsize=10, fontweight="bold")
        for i in range(n):
            y = 5.7 - i * 0.95
            done = i < k
            cur = (i == k) and (k < n)
            col = C_GREEN if done else (C_ORANGE if cur else "#DDDDDD")
            ax.add_patch(Rectangle((7.2, y), 1.1, 0.8, facecolor=col, edgecolor="white", alpha=0.92))
        if k < n:
            txt = f"第 {k + 1} 折：橙色列做验证、其余列训练；该折验证预测填入右侧 OOF 第 {k + 1} 格"
            col = "#333"
        else:
            txt = "5 折全部完成 → OOF = 所有验证预测拼起来；用它算分 / 学融合权重才无偏（不漏自己）"
            col = C_GREEN
        ax.text(5, 0.35, txt, ha="center", fontsize=9.3, color=col)

    frames = []
    for k in range(n):
        frames += [k] * 4
    frames += [n] * 22
    anim = FuncAnimation(fig, lambda f: draw(f if f <= n else n), frames=frames, interval=200)
    save_gif(fig, anim, "anim01_kfold_oof.gif", fps=5)


# ---------------------------------------------------------------- 2) 融合方差 vs ρ
def anim_fusion():
    x = np.linspace(-4, 4, 400)
    sigma = 1.0
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    def draw(rho):
        ax.clear()
        sig_f = np.sqrt((1 + rho) / 2) * sigma
        ax.fill_between(x, gauss(x, 0, sig_f), color=C_BLUE, alpha=0.30)
        ax.plot(x, gauss(x, 0, sigma), color=C_GREY, lw=2, label="单个模型的误差分布（σ）")
        ax.plot(x, gauss(x, 0, sig_f), color=C_BLUE, lw=2.6, label="两模型等权融合后（σ·√((1+ρ)/2)）")
        ax.set_xlim(-4, 4)
        ax.set_ylim(0, 1.05)
        ax.set_title("融合降的是误差的波动：σ融合 = σ·√((1+ρ)/2)", fontsize=12, fontweight="bold")
        ax.set_xlabel("预测误差")
        ax.legend(loc="upper right", fontsize=9)
        ax.text(0.02, 0.92, f"ρ = {rho:+.3f}", transform=ax.transAxes, fontsize=14, color=C_RED, fontweight="bold")
        ax.text(0.02, 0.82, f"融合标准差 ≈ {sig_f:.3f} σ", transform=ax.transAxes, fontsize=11.5)
        if rho > 0.99:
            note, c = "ρ≈1：融合曲线和最宽的一样 → 几乎不降，白融合", C_RED
        elif rho > 0.9:
            note, c = "ρ≈0.995（真实 GBDT）：只降一点点 → +0.0003 天花板", C_RED
        elif rho > 0.3:
            note, c = "ρ 越低，融合曲线越窄 → 方差明显下降", C_GREEN
        else:
            note, c = "ρ→−1：误差互相抵消，理想情况", C_GREEN
        ax.text(0.5, -0.2, note, transform=ax.transAxes, ha="center", fontsize=10, color=c)

    rhos = np.concatenate([np.linspace(0.995, 0.995, 6), np.linspace(0.995, -0.9, 44)])
    anim = FuncAnimation(fig, draw, frames=rhos, interval=200)
    save_gif(fig, anim, "anim02_fusion_variance.gif", fps=6)


# ---------------------------------------------------------------- 3) 目标编码泄漏 / 折内 / 平滑
def anim_target_encoding():
    labels = [1, 0, 1, 0, 1, 0]
    n = len(labels)
    prior, m = 0.30, 8
    full_mean = np.mean(labels)
    fig, ax = plt.subplots(figsize=(7.6, 5.0))

    def draw(state):
        idx = state % (n + 6)          # 前 n 帧：折内逐行；后 6 帧：平滑
        phase2 = state >= n
        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis("off")
        ax.set_title("目标编码：全量算 = 泄漏自己；折内算 = 挖掉自己；再平滑", fontsize=12, fontweight="bold")

        # 样本 chips
        ax.text(0.3, 6.3, "类别A的 6 个样本标签：", fontsize=10)
        for i, v in enumerate(labels):
            x = 3.3 + i * 0.95
            hl = (not phase2) and (i == idx)
            col = C_ORANGE if hl else "#E8EAED"
            ax.add_patch(Rectangle((x, 5.9), 0.8, 0.7, facecolor=col, edgecolor="#bbb"))
            ax.text(x + 0.4, 6.25, str(v), ha="center", va="center", fontsize=11,
                    fontweight="bold" if hl else "normal")

        # 全量编码（固定红条）
        ax.text(0.3, 4.7, "全量编码：", fontsize=10)
        ax.add_patch(Rectangle((2.6, 4.5), 6.5 * full_mean, 0.5, facecolor=C_RED, alpha=0.55))
        ax.text(2.6 + 6.5 * full_mean + 0.15, 4.75, f"{full_mean:.3f}（把每一行自己的 y 都算进去了）",
                va="center", fontsize=9.5, color=C_RED)

        # 折内编码（绿条，随扫描更新）
        if not phase2:
            loo = (sum(labels) - labels[idx]) / (n - 1)
            val = ((n - 1) * loo + m * prior) / ((n - 1) + m)
            ax.text(0.3, 3.6, "折内编码：", fontsize=10)
            ax.add_patch(Rectangle((2.6, 3.4), 6.5 * val, 0.5, facecolor=C_GREEN, alpha=0.65))
            ax.text(2.6 + 6.5 * val + 0.15, 3.65, f"{val:.3f}（挖掉第 {idx + 1} 行后重算）",
                    va="center", fontsize=9.5, color=C_GREEN)
            # 箭头：全量泄漏
            ax.annotate("", xy=(2.6 + 6.5 * full_mean, 5.2), xytext=(3.7 + idx * 0.95, 5.9),
                        arrowprops=dict(arrowstyle="->", color=C_RED, lw=2))
            ax.text(5, 2.55, "全量：这根红箭头就是“泄漏”——模型能从特征里看到自己的答案 → CV 虚高",
                    ha="center", fontsize=9.6, color=C_RED)
            ax.text(5, 2.0, "折内：第 i 行的编码只用“不含它”的其他行算，自己算不到自己 → 干净",
                    ha="center", fontsize=9.6, color=C_GREEN)
        else:
            loo = (sum(labels) - labels[idx % n]) / (n - 1)
            val = ((n - 1) * loo + m * prior) / ((n - 1) + m)
            ax.text(0.3, 3.6, "平滑后：", fontsize=10)
            ax.add_patch(Rectangle((2.6, 3.4), 6.5 * val, 0.5, facecolor=C_GREEN, alpha=0.65))
            ax.text(2.6 + 6.5 * val + 0.15, 3.65, f"{val:.3f} = (n·该类均值 + m·全局先验)/(n+m)，m={m}",
                    va="center", fontsize=9.5, color=C_GREEN)
            ax.annotate("", xy=(2.6 + 6.5 * val, 3.65), xytext=(2.6 + 6.5 * loo, 3.65),
                        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=2))
            ax.text(5, 2.2, f"平滑 m 把稀类别的编码往全局先验({prior})拉 —— 本质是降方差（向先验收缩）",
                    ha="center", fontsize=9.8, color=C_BLUE)

    frames = list(range(n + 6))
    anim = FuncAnimation(fig, draw, frames=frames, interval=650)
    save_gif(fig, anim, "anim03_target_encoding.gif", fps=2)


# ---------------------------------------------------------------- 4) GBDT 逐棵拟合残差
def anim_boosting():
    x = np.linspace(0, 1, 80)
    ytrue = 0.8 * np.sin(2 * np.pi * 1.3 * x) + 0.15 * np.cos(6 * np.pi * x) + 0.2
    lr, nbins, rounds = 0.35, 4, 14

    def bin_fit(xtr, r):
        edges = np.linspace(0, 1, nbins + 1)
        out = np.zeros_like(xtr)
        for b in range(nbins):
            m = (xtr >= edges[b]) & (xtr <= edges[b + 1])
            if m.any():
                out[m] = r[m].mean()
        return out

    preds = [np.full_like(x, ytrue.mean())]
    for _ in range(rounds):
        r = ytrue - preds[-1]
        preds.append(preds[-1] + lr * bin_fit(x, r))

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    def draw(t):
        ax.clear()
        pred = preds[t]
        resid = ytrue - pred
        ax.plot(x, ytrue, color="#222", lw=2.2, label="真实值 y")
        ax.plot(x, pred, color=C_BLUE, lw=2.4, label="累加预测 ŷ（t 棵树之和）")
        ax.vlines(x, pred, ytrue, color=C_RED, alpha=0.35, lw=1.2)
        ax.set_ylim(min(ytrue) - 0.35, max(ytrue) + 0.35)
        ax.set_title("GBDT：一棵接一棵去拟合“当前的残差”，预测逐步贴住真实值", fontsize=12, fontweight="bold")
        ax.set_xlabel("x")
        ax.legend(loc="upper right", fontsize=9)
        ax.text(0.02, 0.06, f"第 {t} 棵树之后    残差标准差 = {resid.std():.3f}",
                transform=ax.transAxes, fontsize=11.5, color=C_RED,
                bbox=dict(boxstyle="round", facecolor="#FFF3F0", edgecolor=C_RED))

    anim = FuncAnimation(fig, draw, frames=len(preds), interval=420)
    save_gif(fig, anim, "anim04_gbdt_boosting.gif", fps=3)


# ---------------------------------------------------------------- 5) AUC / ROC 阈值滑动
def anim_roc():
    rng = np.random.default_rng(7)
    neg = rng.normal(0.0, 0.9, 120)
    pos = rng.normal(1.7, 0.9, 90)
    scores = np.concatenate([neg, pos])
    ytrue = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    order = np.argsort(-scores)
    s_sorted = scores[order]
    y_sorted = ytrue[order]
    # 逐阈值累计
    tps, fps, thr = [], [], []
    tp = fp = 0
    P, N = ytrue.sum(), len(ytrue) - ytrue.sum()
    for i in range(len(s_sorted)):
        if y_sorted[i] == 1:
            tp += 1
        else:
            fp += 1
        tps.append(tp / P)
        fps.append(fp / N)
        thr.append(s_sorted[i])
    tps = np.array([0] + tps)
    fps = np.array([0] + fps)
    auc = np.trapezoid(tps, fps) if hasattr(np, "trapezoid") else np.trapz(tps, fps)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.6, 4.9))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.07, right=0.97, wspace=0.22)
    fig.suptitle("AUC 的本质：所有阈值下，正样本排在负样本前面的累计能力", fontsize=12.5, fontweight="bold")

    def draw(f):
        m = max(1, int(f / (FRAMES - 1) * (len(thr) - 1))) if FRAMES > 1 else len(thr) - 1
        axL.clear(); axR.clear()
        cur_thr = thr[m - 1] if m - 1 < len(thr) else thr[-1]
        # 左：分数轴
        axL.scatter(neg, np.zeros(len(neg)), color=C_BLUE, alpha=0.5, s=22, label="负样本")
        axL.scatter(pos, np.ones(len(pos)), color=C_RED, alpha=0.5, s=22, label="正样本")
        axL.axvline(cur_thr, color=C_GREEN, lw=2.5)
        axL.set_yticks([0, 1]); axL.set_yticklabels(["负", "正"])
        axL.set_ylim(-0.6, 1.6); axL.set_xlim(-3.5, 5)
        axL.set_title(f"阈值 = {cur_thr:.2f}（右侧判为正）", fontsize=11)
        axL.legend(loc="upper right", fontsize=9)
        # 右：ROC
        axR.plot(fps[:m], tps[:m], color=C_BLUE, lw=2.6)
        axR.fill_between(fps[:m], tps[:m], color=C_BLUE, alpha=0.18)
        axR.plot([0, 1], [0, 1], color=C_GREY, ls="--", lw=1.2)
        axR.scatter([fps[m - 1]], [tps[m - 1]], color=C_GREEN, s=60, zorder=5)
        axR.set_xlim(0, 1); axR.set_ylim(0, 1)
        axR.set_xlabel("FPR（假正率）"); axR.set_ylabel("TPR（真正率）")
        axR.set_title("ROC 曲线：AUC = 曲线下面积", fontsize=11)
        axR.text(0.05, 0.08, f"AUC ≈ {auc:.3f}", transform=axR.transAxes, fontsize=13,
                 color=C_RED, fontweight="bold")

    FRAMES = 42
    anim = FuncAnimation(fig, draw, frames=FRAMES, interval=180)
    save_gif(fig, anim, "anim05_roc_auc.gif", fps=6)


if __name__ == "__main__":
    anim_kfold()
    anim_fusion()
    anim_target_encoding()
    anim_boosting()
    anim_roc()
    print("All GIFs generated into", FIG)