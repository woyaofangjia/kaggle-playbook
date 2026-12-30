"""
生成 kaggle-playbook 教程所用图表（真实数据，非示意图）。

数据来源（均取自本工作区四个竞赛项目的实验记录）：
- House Prices      : House Prices/experiments.csv
- Predicting Employee Attrition : Predicting Employee Attrition/REPORT.md
- Novartis 乳腺癌   : Novartis .../results/experiments.md
- Santa 2026        : Santa 2026 .../PLAN.md, README.md

运行：
    python scripts/make_figures.py
输出：
    figures/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# 统一配色
C_BLUE = "#2F6FED"
C_ORANGE = "#F2994A"
C_GREEN = "#27AE60"
C_RED = "#EB5757"
C_GREY = "#9AA0A6"
C_PURPLE = "#8E5BE0"
C_TEAL = "#1FA2A6"


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig01_methodology_flow():
    """总流程图：Kaggle 通用工作流 8 阶段（蛇形，2 行 x 4 列）。"""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    stages = [
        "1. 读懂赛题\n与评价指标",
        "2. 数据诊断\n与 EDA",
        "3. 先固定\n验证策略(CV)",
        "4. 跑通基线\n形成闭环",
        "5. 特征工程\n折内防泄漏",
        "6. 模型选择\n与集成",
        "7. 提交\n与 CV-LB 诊断",
        "8. 榜单策略\n识别套利",
    ]
    colors = [C_BLUE, C_BLUE, C_TEAL, C_TEAL, C_GREEN, C_GREEN, C_ORANGE, C_RED]

    # 位置：上排 4 个从左到右，下排 4 个从右到左（蛇形）
    coords = []
    for i in range(4):
        coords.append((0.4 + i * 2.45, 3.2))
    for i in range(4):
        coords.append((0.4 + (3 - i) * 2.45, 0.9))

    w, h = 2.0, 1.15
    for (x, y), text, color in zip(coords, stages, colors):
        box = FancyBboxPatch((x, y), w, h,
                             boxstyle="round,pad=0.02,rounding_size=0.12",
                             facecolor=color, edgecolor="white", linewidth=2, alpha=0.92)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color="white", fontsize=12.5, fontweight="bold")

    def arrow(p1, p2, rad=0.0):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=20,
                                     color="#555555", linewidth=2.2,
                                     connectionstyle=f"arc3,rad={rad}"))

    # 上排横向
    for i in range(3):
        arrow((coords[i][0] + w, coords[i][1] + h / 2), (coords[i + 1][0], coords[i + 1][1] + h / 2))
    # 右上 -> 右下（转折）
    arrow((coords[3][0] + w / 2, coords[3][1]), (coords[4][0] + w / 2, coords[4][1] + h), rad=0.0)
    # 下排横向（从右到左）
    for i in range(4, 7):
        arrow((coords[i][0], coords[i][1] + h / 2), (coords[i + 1][0] + w, coords[i + 1][1] + h / 2))

    ax.text(5, 4.7, "Kaggle 竞赛通用方法论：从读题到提交的 8 个阶段",
            ha="center", fontsize=15, fontweight="bold", color="#222")

    # 底部注：反馈回路
    ax.text(5, 0.15,
            "反馈回路：CV-LB 诊断结果持续回流到「特征工程 / 模型 / 验证策略」，而不是盲目调参堆融合",
            ha="center", fontsize=10.5, color="#666", style="italic")

    save(fig, "fig01_methodology_flow.png")


def fig02_house_prices_cv_vs_lb():
    """House Prices：不同融合方案的 CV 与 Public LB（数据取自 experiments.csv）。"""
    plans = ["初始融合\n(NNLS)", "CatBoost融合", "7模型NNLS", "固定等权\n(E/S/C)"]
    cv = [0.11279, 0.11083, 0.10768, 0.10784]
    lb = [0.12585, 0.12340, 0.12469, 0.12505]

    x = range(len(plans))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bw = 0.36
    b1 = ax.bar([i - bw / 2 for i in x], cv, bw, label="CV (log-RMSE, 越低越好)", color=C_BLUE)
    b2 = ax.bar([i + bw / 2 for i in x], lb, bw, label="Public LB", color=C_ORANGE)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.0004,
                    f"{r.get_height():.5f}", ha="center", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(plans, fontsize=10)
    ax.set_ylabel("误差（越小越好）")
    ax.set_ylim(0.10, 0.132)
    ax.set_title("House Prices：CV 一路下降，Public LB 却不升反降", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    ax.annotate("7模型NNLS 的 CV 最低(0.10768)，LB 反而最差(0.12469)\n—— 同套 CV 反复选模 + 元层过拟合",
                xy=(0.5, -0.17), xycoords="axes fraction", ha="center",
                fontsize=9, color=C_RED)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig02_house_prices_cv_vs_lb.png")


def fig03_attrition_models():
    """Attrition：8 个 GBDT 的 OOF AUC 高度同质（数据取自 REPORT.md）。"""
    models = ["v3_xgb", "v3_lgb", "xgb_f10", "lgb_f10", "xgb", "lgb", "lgbm", "cat"]
    auc = [0.83649, 0.83639, 0.83619, 0.83598, 0.83568, 0.83541, 0.83535, 0.83528]
    mean_all = 0.83647

    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.barh(range(len(models)), auc, color=C_TEAL, alpha=0.9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.axvline(mean_all, color=C_RED, linestyle="--", linewidth=2,
               label=f"8 模型均值 = {mean_all:.5f}")
    for i, (b, v) in enumerate(zip(bars, auc)):
        ax.text(v + 0.00005, b.get_y() + b.get_height() / 2, f"{v:.5f}",
                va="center", fontsize=9)
    ax.set_xlim(0.8350, 0.8369)
    ax.set_xlabel("OOF AUC（越高越好）")
    ax.set_title("Attrition：8 个 GBDT 两两相关 ρ≈0.995，其实是「同一个模型」", fontsize=13.5, fontweight="bold")
    ax.legend(loc="lower right")
    ax.text(0.03, 0.06, "", transform=ax.transAxes)
    ax.annotate("均值(0.83647) < 最好单模(0.83649)：任何加权/rank/stacking 融合上限仅 +0.0003",
                xy=(0.5, -0.13), xycoords="axes fraction", ha="center", fontsize=9, color="#444")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "fig03_attrition_models.png")


def fig04_novartis_cv():
    """Novartis：ST2 层 C-index 随实验推进（数据取自 experiments.md）。"""
    labels = ["exp6\nAFT·main", "exp8\n+ECOG", "exp13\n特征集K", "exp14\n集成K",
              "exp15\nBIO-22", "exp17\nv5+v6融合"]
    cidx = [0.6131, 0.6161, 0.6305, 0.6306, 0.6335, 0.6356]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(range(len(labels)), cidx, marker="o", markersize=9, linewidth=2.5,
            color=C_PURPLE, markerfacecolor="white", markeredgewidth=2)
    for i, v in enumerate(cidx):
        ax.text(i, v + 0.0025, f"{v:.4f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.605, 0.655)
    ax.set_ylabel("ST2 层 C-index")
    ax.set_title("Novartis：ST2 层信号天花板约 0.64，0.72+ 需靠 ST1 / 榜单套利", fontsize=13, fontweight="bold")
    ax.axhspan(0.605, 0.64, color=C_PURPLE, alpha=0.08)
    ax.text(0.02, 0.632, "本地可验证区间", color=C_PURPLE, fontsize=10)
    ax.text(0.98, 0.05, "社区 0.72–0.73：靠 ST1 专处理 + 榜单套利\n本地无法复现，非真实信号",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=C_RED,
            bbox=dict(boxstyle="round", facecolor="#FFF3F0", edgecolor=C_RED))
    ax.grid(alpha=0.3)
    save(fig, "fig04_novartis_cv.png")


def fig05_santa_descent():
    """Santa：总指令数下降（对数轴阶梯，数据取自 PLAN.md / README.md）。"""
    steps = [
        ("官方 baseline", 1490379),
        ("自研 radix\n(split 路由)", 343467),
        ("合并公开前沿", 123810),
        ("公开池刷新", 123790),
        ("二次刷新", 123651),
        ("三次刷新", 123597),
        ("终刷(−1步)", 123596),
    ]
    labels = [s[0] for s in steps]
    vals = [s[1] for s in steps]

    fig, ax = plt.subplots(figsize=(11, 5.4))
    xs = range(len(vals))
    ax.step(list(xs), vals, where="mid", color=C_GREEN, linewidth=2.5)
    ax.scatter(list(xs), vals, color=C_RED, zorder=5, s=70)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:,}", (i, v), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=9.5, fontweight="bold")
    ax.axhline(26988, color=C_GREY, linestyle=":", linewidth=2)
    ax.text(len(vals) - 0.4, 26988 * 1.12, "理论下界 26,988（Σ|targets\\start|）",
            ha="right", fontsize=9.5, color="#666")
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("1000 道题总指令数（对数轴，越低越好）")
    ax.set_title("Santa 2026：从 baseline 到公开前沿，总步数降 12.0×（1,490,379 → 123,596）",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, which="both")
    save(fig, "fig05_santa_descent.png")


def fig06_validation_oof():
    """验证策略：K 折 OOF 拼接示意 + 折内编码防泄漏。"""
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    n = 5
    w = 1.7
    x0 = 0.5
    y_fold = [4.2, 3.4, 2.6, 1.8, 1.0]

    ax.text(5, 6.6, "K 折交叉验证与 OOF（Out-Of-Fold）拼接", ha="center",
            fontsize=14, fontweight="bold")
    for i in range(n):
        y = y_fold[i]
        for j in range(n):
            color = C_ORANGE if j == i else C_BLUE
            alpha = 0.9 if j == i else 0.25
            ax.add_patch(Rectangle((x0 + j * w, y), w - 0.05, 0.6,
                                   facecolor=color, edgecolor="white", alpha=alpha))
            if j == i:
                ax.text(x0 + j * w + (w - 0.05) / 2, y + 0.3, "验证", ha="center",
                        va="center", color="white", fontsize=9, fontweight="bold")
            else:
                ax.text(x0 + j * w + (w - 0.05) / 2, y + 0.3, "训练", ha="center",
                        va="center", color="#333", fontsize=8.5)
        ax.text(x0 - 0.2, y + 0.3, f"第{i + 1}折", ha="right", va="center", fontsize=9.5)

    ax.text(5, 0.35,
            "每一行：橙色块做验证、蓝色块做训练；5 折验证预测拼起来就是 OOF 预测 → 用 OOF 算分/融合才无偏",
            ha="center", fontsize=10, color="#555")
    ax.text(9.95, 5.2,
            "折内目标编码：\n验证折绝不参与编码映射，\n训练折内部再切一次 OOF\n→ 防标签泄漏",
            ha="right", va="center", fontsize=9.5, color=C_RED,
            bbox=dict(boxstyle="round", facecolor="#FFF3F0", edgecolor=C_RED))
    save(fig, "fig06_validation_oof.png")


def fig07_corr_vs_gain():
    """模型相关性 vs 融合增益（真实点，取自 Attrition REPORT.md）。"""
    rho = [0.9952, 0.9814, 0.9735]
    gain = [0.00032, 0.00006, 0.00177]
    tags = ["8 GBDT greedy 融合\n(ρ≈0.995)", "MLP 异构模型\n(ρ≈0.981)", "公开提交 V54 rank 混合\n(ρ≈0.974)"]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(rho, gain, s=[260, 200, 220], c=[C_GREY, C_BLUE, C_GREEN],
               alpha=0.85, edgecolors="white", linewidths=2, zorder=5)
    meta = [
        (0.9952, 0.00032, "8 GBDT greedy 融合 (ρ≈0.995)", (-6, -42), "right"),
        (0.9814, 0.00006, "MLP 异构模型 (ρ≈0.981)", (0, 20), "center"),
        (0.9735, 0.00177, "公开提交 V54 rank 混合 (ρ≈0.974)", (16, -30), "left"),
    ]
    for x, y, t, off, ha in meta:
        ax.annotate(t, (x, y), textcoords="offset points", xytext=off,
                    fontsize=9.5, horizontalalignment=ha)
    # 趋势示意
    ax.plot([0.97, 0.996], [0.0018, 0.0001], linestyle="--", color=C_RED, linewidth=1.8)
    ax.set_xlabel("与主模型的相关性 ρ（越低越互补）")
    ax.set_ylabel("融合带来的真实增益")
    ax.set_title("融合增益几乎只由「相关性」决定：ρ 越低，解耦红利越大", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0.97, 1.0)
    ax.set_ylim(-0.0003, 0.0022)
    ax.grid(alpha=0.3)
    ax.text(0.03, 0.63,
            "ρ≈0.995 → +0.0003（几乎为零）\nρ≈0.974 → +0.0018（首次实测为正）",
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round", facecolor="#EAF7EC", edgecolor=C_GREEN))
    save(fig, "fig07_corr_vs_gain.png")


def fig08_technique_matrix():
    """跨案例「技巧 → 是否有效」矩阵（方法论沉淀）。"""
    techniques = [
        "对数目标变换",
        "缺失值语义填充",
        "有序/自定义编码",
        "折内目标编码(防泄漏)",
        "手工交互/比值特征",
        "纵向子表聚合",
        "多 seed 重复 CV",
        "模型多样性融合",
        "公开提交/榜单套利",
        "公开前沿合并",
        "局部搜索精修",
    ]
    cases = ["House\nPrices", "Novartis\n乳腺癌", "Attrition\n二分类", "Santa\n程序综合"]
    # 2=有效  1=有限/中性  0=无效/证伪  -1=不适用
    M = [
        [2, -1, -1, -1],   # 对数目标
        [2, 1, 1, -1],     # 缺失值语义填充
        [2, -1, -1, -1],   # 有序编码
        [1, 1, 2, -1],     # 折内目标编码
        [0, -1, 0, -1],    # 手工交互
        [-1, 0, -1, -1],   # 子表聚合
        [1, 2, 1, -1],     # 重复CV
        [2, 1, 1, 0],      # 模型融合
        [-1, 2, 2, -1],    # 榜单套利
        [-1, -1, 1, 2],    # 公开前沿合并
        [-1, -1, -1, 0],   # 局部搜索
    ]
    cmap_vals = {2: C_GREEN, 1: "#F2C94C", 0: C_RED, -1: "#E0E0E0"}
    text_map = {2: "有效", 1: "有限/稳定", 0: "无效", -1: "—"}

    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    for i, row in enumerate(M):
        for j, val in enumerate(row):
            ax.add_patch(Rectangle((j, len(M) - 1 - i), 1, 1,
                                   facecolor=cmap_vals[val], edgecolor="white", linewidth=3))
            ax.text(j + 0.5, len(M) - 1 - i + 0.5, text_map[val], ha="center", va="center",
                    fontsize=10, color="white" if val in (2, 0) else "#333",
                    fontweight="bold" if val == 2 else "normal")
    ax.set_xlim(0, len(cases))
    ax.set_ylim(0, len(techniques))
    ax.set_xticks([j + 0.5 for j in range(len(cases))])
    ax.set_xticklabels(cases, fontsize=10.5, fontweight="bold")
    ax.set_yticks([len(M) - 1 - i + 0.5 for i in range(len(M))])
    ax.set_yticklabels(techniques, fontsize=10.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("跨案例「技巧 → 效果」矩阵：同一套手法，不同题型结论完全不同",
                 fontsize=13, fontweight="bold", pad=32)
    save(fig, "fig08_technique_matrix.png")


if __name__ == "__main__":
    fig01_methodology_flow()
    fig02_house_prices_cv_vs_lb()
    fig03_attrition_models()
    fig04_novartis_cv()
    fig05_santa_descent()
    fig06_validation_oof()
    fig07_corr_vs_gain()
    fig08_technique_matrix()
    print("All figures generated into", FIG)