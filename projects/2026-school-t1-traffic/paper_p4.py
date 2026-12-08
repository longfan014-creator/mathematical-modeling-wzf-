# -*- coding: utf-8 -*-
"""
问题四可视化 (论文版) — 精选 3 张图
========================================
基于 λ 扫描结果(11 个数据点),直接绘制:
图1: λ 扫描权衡曲线 (双 Y 轴: 排放 + 拥堵 + 综合得分 w)
图2: 三种管理目标方案对比 (效率优先 / 综合 / 低碳)
图3: 决策变量演化轨迹 (β 和 g 随 λ 变化)

数据来自 q4结果_时间优化_.md (Beam Search K=2000 的输出),
直接以常量形式内嵌,无需外部文件。

直接运行此文件即可生成 3 张图到脚本所在目录。
"""

import os
import platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

# ============================================================
# 字体设置
# ============================================================
def setup_chinese_font():
    system = platform.system()
    if system == 'Windows':
        cands = ['Microsoft YaHei', 'SimHei']
    elif system == 'Darwin':
        cands = ['PingFang SC', 'Heiti SC', 'STHeiti']
    else:
        cands = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC',
                 'Source Han Sans SC', 'Microsoft YaHei', 'SimHei']
    plt.rcParams['font.sans-serif'] = cands + ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

setup_chinese_font()
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.0

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Beam Search 结果数据 (来自 q4 结果文件)
# λ 从 0.0 到 1.0,步长 0.1
# 每行: λ, 总排放(kg), 总拥堵, T1, T2, T3, T4, w 值
# T_i 用 (β%, g(s)) 二元组
# ============================================================
LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

TOTAL_EM = [1572.53, 1199.71, 1015.82, 998.76, 999.87,
            982.83, 982.83, 982.83, 978.62, 978.62, 978.62]
TOTAL_CG = [4.5929, 4.8927, 5.1719, 5.2108, 5.2054,
            5.2655, 5.2655, 5.2655, 5.3168, 5.3168, 5.3168]
W_VALUES = [4.998823e-4, 4.998532e-4, 4.992066e-4, 4.988677e-4, 4.988314e-4,
            4.979670e-4, 4.973910e-4, 4.971022e-4, 4.962372e-4, 4.954884e-4,
            4.947849e-4]

# 每行 (β%, g)  4 列对应 T1~T4
DECISIONS = {
    0.0: [(40, 27), (40, 31), (40, 32), (40, 37)],
    0.1: [(40, 25), (17, 24), (15, 22), (18, 20)],
    0.2: [(12, 21), (10, 25), (10, 20), (10, 20)],
    0.3: [(11, 34), (10, 24), (10, 20), (10, 20)],
    0.4: [(10, 34), (10, 25), (10, 20), (10, 20)],
    0.5: [(10, 34), (10, 20), (10, 20), (10, 20)],
    0.6: [(10, 34), (10, 20), (10, 20), (10, 20)],
    0.7: [(10, 34), (10, 20), (10, 20), (10, 20)],
    0.8: [(10, 39), (10, 20), (10, 20), (10, 20)],
    0.9: [(10, 39), (10, 20), (10, 20), (10, 20)],
    1.0: [(10, 39), (10, 20), (10, 20), (10, 20)],
}

# 基线参照 (固定 20%+35s × 4)
BASELINE_EM = 1194.10
BASELINE_CG = 5.0476

# 三个关键点索引
IDX_EFFICIENCY = 0   # λ=0.0  效率优先
IDX_BALANCE    = 5   # λ=0.5  综合平衡
IDX_LOWCARBON  = 10  # λ=1.0  低碳优先


def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  ✓ {name}')


# ============================================================
# 图 1: λ 扫描权衡曲线 (排放 + 拥堵 + w)
# ============================================================
def fig1_lambda_scan():
    fig, ax1 = plt.subplots(figsize=(14, 8))

    # 第一根 Y 轴:总排放 (kg)
    color1 = '#E74C3C'
    line1 = ax1.plot(LAMBDAS, TOTAL_EM, 'o-', color=color1,
                     lw=3, ms=11, markeredgecolor='black',
                     markeredgewidth=1, label='总碳排放', zorder=5)
    ax1.set_xlabel('权重参数  λ  (低碳权重)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('总碳排放 (kg)', fontsize=12,
                   color=color1, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=color1)
    # ax1.set_ylim 在下面设置以容纳关键点标签

    # 在 EM 点上标数值
    for i, (l, v) in enumerate(zip(LAMBDAS, TOTAL_EM)):
        offset_y = 22 if i in [0, 1, 2] else -30
        ax1.annotate(f'{v:.0f}',
                     xy=(l, v), xytext=(0, offset_y),
                     textcoords='offset points',
                     ha='center', fontsize=9.5,
                     color=color1, fontweight='bold')

    # 基线参照虚线
    ax1.axhline(BASELINE_EM, color=color1, linestyle=':', lw=1.5, alpha=0.6)
    ax1.text(0.02, BASELINE_EM + 8, f'基线排放 {BASELINE_EM} kg',
             color=color1, fontsize=9, style='italic')

    # 第二根 Y 轴:总拥堵
    ax2 = ax1.twinx()
    color2 = '#3498DB'
    line2 = ax2.plot(LAMBDAS, TOTAL_CG, 's-', color=color2,
                     lw=3, ms=11, markeredgecolor='black',
                     markeredgewidth=1, label='总拥堵系数', zorder=5)
    ax2.set_ylabel('总拥堵系数', fontsize=12,
                   color=color2, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(4.40, 5.45)

    for i, (l, v) in enumerate(zip(LAMBDAS, TOTAL_CG)):
        offset_y = -25 if i in [0, 1, 2] else 18
        ax2.annotate(f'{v:.3f}',
                     xy=(l, v), xytext=(0, offset_y),
                     textcoords='offset points',
                     ha='center', fontsize=9.5,
                     color=color2, fontweight='bold')

    ax2.axhline(BASELINE_CG, color=color2, linestyle=':', lw=1.5, alpha=0.6)
    ax2.text(0.98, BASELINE_CG - 0.03, f'基线拥堵 {BASELINE_CG}',
             color=color2, fontsize=9, style='italic', ha='right')

    # 标记三个关键点
    key_points = [
        (LAMBDAS[IDX_EFFICIENCY], TOTAL_EM[IDX_EFFICIENCY],
         TOTAL_CG[IDX_EFFICIENCY], '效率优先\nλ=0'),
        (LAMBDAS[IDX_BALANCE], TOTAL_EM[IDX_BALANCE],
         TOTAL_CG[IDX_BALANCE], '综合平衡\nλ=0.5'),
        (LAMBDAS[IDX_LOWCARBON], TOTAL_EM[IDX_LOWCARBON],
         TOTAL_CG[IDX_LOWCARBON], '低碳优先\nλ=1.0'),
    ]
    for l, em, cg, lab in key_points:
        # 在 x 轴下方加垂直参考线
        ax1.axvline(l, color='gray', linestyle='--', lw=1, alpha=0.4)

    # 关键点标签放到 plot 上方
    ax1.set_ylim(900, 1750)
    for l, em, cg, lab in key_points:
        ax1.text(l, 1700, lab, ha='center', va='top',
                 fontsize=10.5, fontweight='bold',
                 bbox=dict(boxstyle="round,pad=0.4", fc='#FDF2E9',
                           ec='#B7950B', lw=1.2))

    # X 轴
    ax1.set_xticks(LAMBDAS)
    ax1.set_xticklabels([f'{l:.1f}' for l in LAMBDAS])
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.set_axisbelow(True)

    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center left',
               fontsize=11, framealpha=0.96, edgecolor='gray')

    # 标题
    ax1.set_title('图  λ 扫描下的效率-低碳权衡曲线  '
                  '(λ=0 拥堵优先 → λ=1 低碳优先)',
                  fontsize=14, fontweight='bold', pad=18)

    # 底部加分析框
    elasticity_em = (TOTAL_EM[IDX_LOWCARBON] - TOTAL_EM[IDX_EFFICIENCY]) / \
                    TOTAL_EM[IDX_EFFICIENCY] * 100
    elasticity_cg = (TOTAL_CG[IDX_LOWCARBON] - TOTAL_CG[IDX_EFFICIENCY]) / \
                    TOTAL_CG[IDX_EFFICIENCY] * 100
    note = (f'  λ=0 → λ=1:  排放 {elasticity_em:+.1f}%, 拥堵 {elasticity_cg:+.1f}%\n'
            f'  减排弹性 ≈ {abs(elasticity_em/elasticity_cg):.2f}  '
            f'(每增加 1% 拥堵换取  {abs(elasticity_em/elasticity_cg):.1f}% 减排)')
    ax1.text(0.5, -0.18, note, transform=ax1.transAxes,
             ha='center', va='top', fontsize=11,
             bbox=dict(boxstyle="round,pad=0.6", fc='#EAF2F8',
                       ec='#2980B9', lw=1.2))

    plt.tight_layout()
    save_fig(fig, '01_lambda_scan.png')


# ============================================================
# 图 2: 三种管理目标方案对比
# ============================================================
def fig2_three_objectives():
    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.30,
                  height_ratios=[1, 1.3])

    objs = [
        ('效率优先  λ=0', IDX_EFFICIENCY, '#3498DB'),
        ('综合平衡  λ=0.5', IDX_BALANCE,  '#9B59B6'),
        ('低碳优先  λ=1', IDX_LOWCARBON, '#27AE60'),
    ]

    # 上排:每种目标的方案概览
    for col, (name, idx, color) in enumerate(objs):
        ax = fig.add_subplot(gs[0, col])
        ax.axis('off')
        l = LAMBDAS[idx]
        em = TOTAL_EM[idx]
        cg = TOTAL_CG[idx]
        decs = DECISIONS[l]

        # 边框
        from matplotlib.patches import FancyBboxPatch
        box = FancyBboxPatch((0.02, 0.05), 0.96, 0.90,
                              boxstyle="round,pad=0.04",
                              facecolor='white', edgecolor=color,
                              linewidth=2.5, transform=ax.transAxes)
        ax.add_patch(box)
        # 标题
        ax.text(0.5, 0.88, name, transform=ax.transAxes,
                ha='center', va='center', fontsize=14,
                fontweight='bold', color=color)
        # 排放 / 拥堵
        em_diff = (em - BASELINE_EM) / BASELINE_EM * 100
        cg_diff = (cg - BASELINE_CG) / BASELINE_CG * 100
        em_color = '#27AE60' if em_diff < 0 else '#C0392B'
        cg_color = '#27AE60' if cg_diff < 0 else '#C0392B'
        ax.text(0.5, 0.70,
                f'总排放: {em:.1f} kg',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=12, color='#2C3E50')
        ax.text(0.5, 0.62, f'vs 基线 {em_diff:+.1f}%',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=10, color=em_color, fontweight='bold')
        ax.text(0.5, 0.50,
                f'总拥堵: {cg:.4f}',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=12, color='#2C3E50')
        ax.text(0.5, 0.42, f'vs 基线 {cg_diff:+.1f}%',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=10, color=cg_color, fontweight='bold')
        # 决策
        ax.text(0.5, 0.30, '各时段方案:',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=10, color='gray')
        decs_str = '  '.join(f'T{i+1}:{b}%/{g}s' for i, (b, g) in enumerate(decs))
        ax.text(0.5, 0.18, decs_str,
                transform=ax.transAxes, ha='center', va='center',
                fontsize=9.5, color='#2C3E50', fontweight='bold')

    # 下排:各时段决策对比 (1 个跨 3 列的柱状图)
    ax_em = fig.add_subplot(gs[1, :])
    x = np.arange(4)
    width = 0.22
    colors_for_obj = ['#3498DB', '#9B59B6', '#27AE60']

    # 画绕行比例 β (柱状)
    for k, (name, idx, color) in enumerate(objs):
        decs = DECISIONS[LAMBDAS[idx]]
        beta_vals = [b for b, _ in decs]
        offset = (k - 1) * width
        bars = ax_em.bar(x + offset, beta_vals, width,
                         color=color, edgecolor='black', linewidth=0.6,
                         label=f'{name}  (β)', alpha=0.85)
        for bar, v in zip(bars, beta_vals):
            ax_em.text(bar.get_x() + bar.get_width()/2,
                       v + 1, f'{v}%',
                       ha='center', va='bottom', fontsize=9,
                       fontweight='bold', color=color)

    ax_em.set_xticks(x)
    ax_em.set_xticklabels(['时段1', '时段2', '时段3', '时段4'],
                          fontsize=12, fontweight='bold')
    ax_em.set_ylabel('绕行比例 β (%)', fontsize=12)
    ax_em.set_ylim(0, 55)
    ax_em.set_title('三种目标下各时段决策变量 (绕行比例 β)',
                    fontsize=13, fontweight='bold', pad=10)
    ax_em.legend(loc='upper right', fontsize=10, framealpha=0.95)
    ax_em.grid(True, axis='y', linestyle='--', alpha=0.4)
    ax_em.set_axisbelow(True)

    # 在底部加绿灯时长信息(用文字)
    for k, (name, idx, color) in enumerate(objs):
        decs = DECISIONS[LAMBDAS[idx]]
        for t in range(4):
            g_val = decs[t][1]
            offset = (k - 1) * width
            ax_em.text(t + offset, -3.5,
                       f'g={g_val}s',
                       ha='center', va='top', fontsize=8.5,
                       color=color, fontweight='bold')

    fig.suptitle('图  三种管理目标下的最优策略对比 '
                 '(效率优先 / 综合平衡 / 低碳优先)',
                 fontsize=15, fontweight='bold', y=1.00)
    save_fig(fig, '02_three_objectives.png')


# ============================================================
# 图 3: 决策变量演化轨迹 (β 和 g 随 λ 变化)
# ============================================================
def fig3_decision_evolution():
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)

    period_colors = ['#E74C3C', '#E67E22', '#9B59B6', '#3498DB']

    # 上图:β 随 λ 变化
    ax = axes[0]
    for t in range(4):
        beta_vals = [DECISIONS[l][t][0] for l in LAMBDAS]
        ax.plot(LAMBDAS, beta_vals, 'o-',
                lw=2.5, ms=10, color=period_colors[t],
                markeredgecolor='black', markeredgewidth=0.7,
                label=f'时段 {t+1}')
        # 数值
        for i, (l, v) in enumerate(zip(LAMBDAS, beta_vals)):
            if t == 0:  # 只在时段1标数值,避免拥挤
                ax.annotate(f'{v}', xy=(l, v), xytext=(0, 10),
                            textcoords='offset points',
                            ha='center', fontsize=8.5,
                            color=period_colors[t])

    ax.set_ylabel('绕行比例 β (%)', fontsize=12, fontweight='bold')
    ax.set_title('(a)  绕行比例 β 随 λ 的演化轨迹',
                 fontsize=13, fontweight='bold', pad=10)
    ax.legend(loc='center right', fontsize=10.5, framealpha=0.95, ncol=2)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 50)

    # 阴影标记 "敏感转换区" λ∈[0.0, 0.2]
    ax.axvspan(0.0, 0.2, color='#FCE4EC', alpha=0.5, zorder=0)
    ax.text(0.1, 47, '政策切换敏感区\n(β 剧烈变化)',
            ha='center', va='center', fontsize=10,
            color='#C2185B', fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", fc='white',
                      ec='#C2185B', lw=1, alpha=0.9))
    # 阴影 λ∈[0.5, 1.0] 收敛区
    ax.axvspan(0.5, 1.0, color='#E8F5E9', alpha=0.4, zorder=0)
    ax.text(0.75, 47, '收敛区\n(方案稳定为 10%)',
            ha='center', va='center', fontsize=10,
            color='#2E7D32', fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", fc='white',
                      ec='#2E7D32', lw=1, alpha=0.9))

    # 下图:g 随 λ 变化
    ax = axes[1]
    for t in range(4):
        g_vals = [DECISIONS[l][t][1] for l in LAMBDAS]
        ax.plot(LAMBDAS, g_vals, 's-',
                lw=2.5, ms=10, color=period_colors[t],
                markeredgecolor='black', markeredgewidth=0.7,
                label=f'时段 {t+1}')

    ax.set_xlabel('权重参数 λ  (低碳权重)', fontsize=12, fontweight='bold')
    ax.set_ylabel('主通道绿灯 g (s)', fontsize=12, fontweight='bold')
    ax.set_title('(b)  主通道绿灯时长 g 随 λ 的演化轨迹',
                 fontsize=13, fontweight='bold', pad=10)
    ax.legend(loc='center right', fontsize=10.5, framealpha=0.95, ncol=2)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_xticks(LAMBDAS)
    ax.set_ylim(15, 45)

    ax.axvspan(0.0, 0.2, color='#FCE4EC', alpha=0.5, zorder=0)
    ax.axvspan(0.5, 1.0, color='#E8F5E9', alpha=0.4, zorder=0)

    fig.suptitle('图  Beam Search 下决策变量随 λ 的演化轨迹',
                 fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    save_fig(fig, '03_decision_evolution.png')


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    print('=' * 60)
    print('  问题四可视化 (论文版)  —  生成 3 张精选图')
    print('=' * 60)
    print(f'  λ 扫描数据点: {len(LAMBDAS)}')
    print(f'  λ=0  (效率):  排放={TOTAL_EM[0]:.1f}kg  拥堵={TOTAL_CG[0]:.4f}')
    print(f'  λ=0.5(平衡):  排放={TOTAL_EM[5]:.1f}kg  拥堵={TOTAL_CG[5]:.4f}')
    print(f'  λ=1  (低碳):  排放={TOTAL_EM[10]:.1f}kg  拥堵={TOTAL_CG[10]:.4f}')
    print(f'  基线参照:     排放={BASELINE_EM}kg     拥堵={BASELINE_CG}')
    print()
    fig1_lambda_scan()
    fig2_three_objectives()
    fig3_decision_evolution()
    print(f'\n  全部完成! 输出目录: {OUTPUT_DIR}')