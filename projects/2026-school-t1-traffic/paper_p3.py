# -*- coding: utf-8 -*-
"""
问题三可视化 (论文版) — 精选 3 张图
========================================
图1: Pareto 散点图 (65536 策略 + 最优/基线对比)
图2: 时段斜率对比图 (最优 vs 基线的排放和拥堵)
图3: W 值等高线图 (排放-拥堵平面 + 综合得分)

需要同目录下的 q3_all_strategies.csv 文件。
直接运行此文件即可生成 3 张图到脚本所在目录。
"""

import os
import platform
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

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
# 数据加载
# ============================================================
def load_data():
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'q3_all_strategies.csv')
    data = {'p1_dr': [], 'p1_gt': [], 'p2_dr': [], 'p2_gt': [],
            'p3_dr': [], 'p3_gt': [], 'p4_dr': [], 'p4_gt': [],
            'em1': [], 'em2': [], 'em3': [], 'em4': [],
            'cg1': [], 'cg2': [], 'cg3': [], 'cg4': [],
            'total_em': [], 'total_cg': [], 'w': [],
            's1': [], 's2': [], 's3': [], 's4': []}
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data['p1_dr'].append(float(row['时段1绕行%']))
            data['p1_gt'].append(int(row['时段1绿灯s']))
            data['p2_dr'].append(float(row['时段2绕行%']))
            data['p2_gt'].append(int(row['时段2绿灯s']))
            data['p3_dr'].append(float(row['时段3绕行%']))
            data['p3_gt'].append(int(row['时段3绿灯s']))
            data['p4_dr'].append(float(row['时段4绕行%']))
            data['p4_gt'].append(int(row['时段4绿灯s']))
            data['em1'].append(float(row['时段1排放_g']))
            data['em2'].append(float(row['时段2排放_g']))
            data['em3'].append(float(row['时段3排放_g']))
            data['em4'].append(float(row['时段4排放_g']))
            data['cg1'].append(float(row['时段1拥堵系数']))
            data['cg2'].append(float(row['时段2拥堵系数']))
            data['cg3'].append(float(row['时段3拥堵系数']))
            data['cg4'].append(float(row['时段4拥堵系数']))
            data['total_em'].append(float(row['总排放_g']))
            data['total_cg'].append(float(row['总拥堵系数']))
            data['w'].append(float(row['w值']))
            data['s1'].append(str(row['时段1方案']))
            data['s2'].append(str(row['时段2方案']))
            data['s3'].append(str(row['时段3方案']))
            data['s4'].append(str(row['时段4方案']))
    for k in data:
        if k in ['s1', 's2', 's3', 's4']:
            data[k] = np.array(data[k], dtype=object)
        else:
            data[k] = np.array(data[k])
    return data


print('加载 65536 条策略数据中...')
data = load_data()
N = len(data['w'])
total_em_kg = data['total_em'] / 1000

# 基线 (20%+35s)×4
mask_base = ((data['p1_dr'] == 20) & (data['p1_gt'] == 35) &
             (data['p2_dr'] == 20) & (data['p2_gt'] == 35) &
             (data['p3_dr'] == 20) & (data['p3_gt'] == 35) &
             (data['p4_dr'] == 20) & (data['p4_gt'] == 35))
idx_base = int(np.where(mask_base)[0][0])
# 最优
idx_opt = int(np.argmin(data['w']))

baseline = {
    'em': total_em_kg[idx_base], 'cg': data['total_cg'][idx_base],
    'w': data['w'][idx_base],
    'em_p': [data[f'em{t+1}'][idx_base]/1000 for t in range(4)],
    'cg_p': [data[f'cg{t+1}'][idx_base] for t in range(4)],
}
optimal = {
    'em': total_em_kg[idx_opt], 'cg': data['total_cg'][idx_opt],
    'w': data['w'][idx_opt],
    'em_p': [data[f'em{t+1}'][idx_opt]/1000 for t in range(4)],
    'cg_p': [data[f'cg{t+1}'][idx_opt] for t in range(4)],
    's': [str(data[f's{t+1}'][idx_opt]) for t in range(4)],
}

print(f'  数据量: {N}')
print(f'  基线: 排放={baseline["em"]:.2f}kg  拥堵={baseline["cg"]:.4f}')
print(f'  最优: 排放={optimal["em"]:.2f}kg  拥堵={optimal["cg"]:.4f}')
print(f'  最优方案: {optimal["s"]}')

# 采样以加速绘图
rng = np.random.default_rng(42)
sample_n = min(15000, N)
sample_idx = rng.choice(N, sample_n, replace=False)

PERIOD_LABELS = [f'时段{t+1}' for t in range(4)]


def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  ✓ {name}')


# ============================================================
# 图 1: Pareto 散点图
# ============================================================
def fig1_pareto():
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_facecolor('#F8F9FA')

    cmap = LinearSegmentedColormap.from_list(
        'pareto', ['#1A5276', '#2980B9', '#1ABC9C', '#F1C40F', '#E74C3C'])

    em_sample = total_em_kg[sample_idx]
    cg_sample = data['total_cg'][sample_idx]
    w_sample = data['w'][sample_idx]

    sc = ax.scatter(em_sample, cg_sample, c=w_sample,
                    cmap=cmap, s=8, alpha=0.55, edgecolors='none')

    # 最优点
    ax.scatter([optimal['em']], [optimal['cg']],
               marker='*', s=600, c='#F1C40F',
               edgecolors='black', linewidths=2,
               zorder=10, label=f'最优:  {optimal["em"]:.2f} kg  /  {optimal["cg"]:.4f}')
    # 基线
    ax.scatter([baseline['em']], [baseline['cg']],
               marker='D', s=220, c='#E74C3C',
               edgecolors='black', linewidths=2,
               zorder=10, label=f'基线 (20%+35s × 4):  {baseline["em"]:.2f} kg  /  {baseline["cg"]:.4f}')

    # 连线 + 变化注释
    ax.annotate('', xy=(optimal['em'], optimal['cg']),
                xytext=(baseline['em'], baseline['cg']),
                arrowprops=dict(arrowstyle='->', color='gray',
                                lw=2, linestyle='--'))
    mid_x = (optimal['em'] + baseline['em']) / 2
    mid_y = (optimal['cg'] + baseline['cg']) / 2
    delta_em = (optimal['em'] - baseline['em']) / baseline['em'] * 100
    delta_cg = (optimal['cg'] - baseline['cg']) / baseline['cg'] * 100
    ax.annotate(f'排放 {delta_em:+.1f}%\n拥堵 {delta_cg:+.1f}%',
                xy=(mid_x, mid_y), xytext=(mid_x - 50, mid_y - 0.12),
                fontsize=11, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.4", fc='#FEF9E7',
                          ec='#B7950B', lw=1.2),
                arrowprops=dict(arrowstyle='-', color='gray', lw=0.8))

    cbar = plt.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('综合得分 w (越低越优)', fontsize=11)
    cbar.formatter.set_scientific(True)
    cbar.formatter.set_powerlimits((0, 0))
    cbar.update_ticks()

    ax.set_xlabel('总碳排放 (kg)', fontsize=12, fontweight='bold')
    ax.set_ylabel('总拥堵系数', fontsize=12, fontweight='bold')
    ax.set_title(f'图  问题三 Pareto 前沿:  排放 vs 拥堵\n'
                 f'(共 {N} 条策略, 显示采样 {sample_n} 点)',
                 fontsize=14, fontweight='bold', pad=12)
    ax.legend(loc='lower right', fontsize=10.5, framealpha=0.96,
              edgecolor='gray')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)

    save_fig(fig, '01_pareto_frontier.png')


# ============================================================
# 图 2: 时段斜率对比
# ============================================================
def fig2_period_slope():
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    x = np.arange(4)
    x_labels = PERIOD_LABELS

    # (a) 排放
    ax = axes[0]
    ax.fill_between(x, optimal['em_p'], baseline['em_p'],
                    where=[a < b for a, b in zip(optimal['em_p'], baseline['em_p'])],
                    color='#27AE60', alpha=0.15, label='最优更低区域')
    ax.plot(x, baseline['em_p'], 'o-', lw=2.5, ms=12,
            color='#E74C3C', markeredgecolor='black', markeredgewidth=1,
            label=f'基线  (20%+35s × 4)\n总排放 {baseline["em"]:.1f} kg')
    ax.plot(x, optimal['em_p'], 'o-', lw=2.5, ms=12,
            color='#27AE60', markeredgecolor='black', markeredgewidth=1,
            label=f'最优  (10%+35s / 25s×3)\n总排放 {optimal["em"]:.1f} kg')
    # 数值标签
    for i in range(4):
        ax.text(i, baseline['em_p'][i] + 8,
                f'{baseline["em_p"][i]:.1f}',
                ha='center', va='bottom', fontsize=10,
                color='#C0392B', fontweight='bold')
        ax.text(i, optimal['em_p'][i] - 14,
                f'{optimal["em_p"][i]:.1f}',
                ha='center', va='top', fontsize=10,
                color='#27AE60', fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_ylabel('单时段排放 (kg)', fontsize=11)
    ax.set_title('(a)  各时段排放对比', fontsize=13, fontweight='bold', pad=10)
    ax.legend(loc='upper left', fontsize=10.5, framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)

    # (b) 拥堵
    ax = axes[1]
    ax.fill_between(x, optimal['cg_p'], baseline['cg_p'],
                    where=[a > b for a, b in zip(optimal['cg_p'], baseline['cg_p'])],
                    color='#E67E22', alpha=0.15, label='最优拥堵更高区域')
    ax.plot(x, baseline['cg_p'], 's-', lw=2.5, ms=12,
            color='#E74C3C', markeredgecolor='black', markeredgewidth=1,
            label=f'基线  总拥堵 {baseline["cg"]:.4f}')
    ax.plot(x, optimal['cg_p'], 's-', lw=2.5, ms=12,
            color='#27AE60', markeredgecolor='black', markeredgewidth=1,
            label=f'最优  总拥堵 {optimal["cg"]:.4f}')
    for i in range(4):
        ax.text(i, baseline['cg_p'][i] - 0.04,
                f'{baseline["cg_p"][i]:.3f}',
                ha='center', va='top', fontsize=10,
                color='#C0392B', fontweight='bold')
        ax.text(i, optimal['cg_p'][i] + 0.03,
                f'{optimal["cg_p"][i]:.3f}',
                ha='center', va='bottom', fontsize=10,
                color='#27AE60', fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_ylabel('单时段拥堵系数', fontsize=11)
    ax.set_title('(b)  各时段拥堵对比', fontsize=13, fontweight='bold', pad=10)
    ax.legend(loc='upper left', fontsize=10.5, framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    # 留底部边距给数值标签
    ymin = min(min(optimal['cg_p']), min(baseline['cg_p']))
    ymax = max(max(optimal['cg_p']), max(baseline['cg_p']))
    ax.set_ylim(ymin - (ymax - ymin) * 0.12, ymax + (ymax - ymin) * 0.12)

    fig.suptitle('图  最优策略 vs 基线策略  分时段对比',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig(fig, '02_period_slope.png')


# ============================================================
# 图 3: W 值等高线图 (排放-拥堵平面 + Top策略分布)
# ============================================================
def fig3_w_contour():
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # (a) 二维散点 + Top-100 高亮
    ax = axes[0]
    ax.set_facecolor('#F8F9FA')

    # 全部散点 (浅色)
    ax.scatter(total_em_kg[sample_idx], data['total_cg'][sample_idx],
               c='#BDC3C7', s=5, alpha=0.4, edgecolors='none',
               label=f'全部策略 (采样 {len(sample_idx)})')

    # Top 100 (按 w 排序)
    top_idx = np.argsort(data['w'])[:100]
    ax.scatter(total_em_kg[top_idx], data['total_cg'][top_idx],
               c='#27AE60', s=30, alpha=0.85, edgecolors='black',
               linewidths=0.5, label='Top 100 最优策略', zorder=5)
    # Top 10
    top10_idx = np.argsort(data['w'])[:10]
    ax.scatter(total_em_kg[top10_idx], data['total_cg'][top10_idx],
               c='#F1C40F', s=80, alpha=1.0, edgecolors='black',
               linewidths=0.8, label='Top 10', zorder=7)
    # 最优 / 基线
    ax.scatter([optimal['em']], [optimal['cg']], marker='*', s=600,
               c='#E74C3C', edgecolors='black', linewidths=2,
               zorder=10, label='★ 最优')
    ax.scatter([baseline['em']], [baseline['cg']], marker='D', s=180,
               c='#3498DB', edgecolors='black', linewidths=2,
               zorder=10, label='◆ 基线')

    ax.set_xlabel('总碳排放 (kg)', fontsize=12, fontweight='bold')
    ax.set_ylabel('总拥堵系数', fontsize=12, fontweight='bold')
    ax.set_title('(a)  排放-拥堵平面上的最优策略分布',
                 fontsize=13, fontweight='bold', pad=10)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)

    # (b) W值等高线 (用全部数据)
    ax = axes[1]
    ax.set_facecolor('#F8F9FA')

    # 用 hexbin 替代等高线 (更稳定)
    em_all = total_em_kg
    cg_all = data['total_cg']
    w_all = data['w']

    cmap_w = LinearSegmentedColormap.from_list(
        'wmap', ['#1A5276', '#27AE60', '#F1C40F', '#E67E22', '#C0392B'])

    hb = ax.hexbin(em_all, cg_all, C=w_all, reduce_C_function=np.min,
                   gridsize=50, cmap=cmap_w, mincnt=1)
    cbar = plt.colorbar(hb, ax=ax, shrink=0.85)
    cbar.set_label('该网格内最低 w 值', fontsize=11)
    cbar.formatter.set_scientific(True)
    cbar.formatter.set_powerlimits((0, 0))
    cbar.update_ticks()

    ax.scatter([optimal['em']], [optimal['cg']], marker='*', s=600,
               c='#F1C40F', edgecolors='black', linewidths=2,
               zorder=10, label=f'★ 最优 w={optimal["w"]:.2e}')
    ax.scatter([baseline['em']], [baseline['cg']], marker='D', s=180,
               c='#3498DB', edgecolors='black', linewidths=2,
               zorder=10, label=f'◆ 基线 w={baseline["w"]:.2e}')

    ax.set_xlabel('总碳排放 (kg)', fontsize=12, fontweight='bold')
    ax.set_ylabel('总拥堵系数', fontsize=12, fontweight='bold')
    ax.set_title('(b)  W 值分布热图  (颜色越绿越优)',
                 fontsize=13, fontweight='bold', pad=10)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_axisbelow(True)

    fig.suptitle('图  65536 策略的双目标分布与综合得分热图',
                 fontsize=15, fontweight='bold', y=1.0)
    plt.tight_layout()
    save_fig(fig, '03_w_distribution.png')


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    print('=' * 60)
    print('  问题三可视化 (论文版)  —  生成 3 张精选图')
    print('=' * 60)
    fig1_pareto()
    fig2_period_slope()
    fig3_w_contour()
    print(f'\n  全部完成! 输出目录: {OUTPUT_DIR}')