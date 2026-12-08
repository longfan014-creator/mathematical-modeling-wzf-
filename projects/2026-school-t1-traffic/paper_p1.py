# -*- coding: utf-8 -*-
"""
问题一可视化 (论文版) — 精选 3 张图
========================================
图1: 路段拥堵热力图矩阵 (在路车辆数 + 超出量 + 拥堵次数)
图2: 路段走廊级联图 (主通道 E1→E2→E3 流量级联)
图3: 拥堵时空甘特图 (6 路段 × 4 时段拥堵分布)

直接运行此文件即可生成 3 张图到 ./fig_q1/ 目录。
"""

import os
import platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

# ============================================================
# 字体自动设置 (跨平台)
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
# 题目基础数据
# ============================================================
TIME_PERIODS = 4
EDGES = ['E1', 'E2', 'E3', 'E4', 'E5', 'E6']
O_ENTRY = [520, 640, 610, 500]
S_ENTRY = [180, 220, 210, 170]
ROAD_INFO = {
    'E1': {'name': 'O→A', 'length_km': 0.8, 'congestion_ref': 300},
    'E2': {'name': 'A→B', 'length_km': 0.7, 'congestion_ref': 280},
    'E3': {'name': 'B→D', 'length_km': 0.9, 'congestion_ref': 320},
    'E4': {'name': 'O→C', 'length_km': 1.5, 'congestion_ref': 220},
    'E5': {'name': 'C→D', 'length_km': 1.4, 'congestion_ref': 240},
    'E6': {'name': 'S→B', 'length_km': 0.5, 'congestion_ref': 180},
}
FIXED_CAPACITY = {'E1': 420, 'E3': 500, 'E4': 210, 'E5': 260}
INITIAL_VEHICLES = {'E1': 60, 'E2': 80, 'E3': 40, 'E4': 20, 'E5': 30, 'E6': 30}
GREEN_TABLE = {25: {'E2': 225, 'E6': 262}, 30: {'E2': 270, 'E6': 225},
               35: {'E2': 315, 'E6': 187}, 40: {'E2': 360, 'E6': 150}}
PREDECESSORS = {'E1': [], 'E2': ['E1'], 'E3': ['E2', 'E6'],
                'E4': [], 'E5': ['E4'], 'E6': []}

EDGE_COLORS = {
    'E1': '#E74C3C', 'E2': '#E67E22', 'E3': '#F1C40F',
    'E4': '#3498DB', 'E5': '#2ECC71', 'E6': '#9B59B6',
}
EDGE_NAMES = [f'{e} {ROAD_INFO[e]["name"]}' for e in EDGES]
PERIOD_LABELS = [f'时段{t+1}' for t in range(TIME_PERIODS)]


def get_capacity(edge, green_time):
    if edge in FIXED_CAPACITY:
        return FIXED_CAPACITY[edge]
    return GREEN_TABLE[green_time][edge]


def simulate(detour_ratio, green_time):
    """守恒方程逐时段递推"""
    in_flow = {e: [0]*TIME_PERIODS for e in EDGES}
    now_flow = {e: [0]*TIME_PERIODS for e in EDGES}
    out_flow = {e: [0]*TIME_PERIODS for e in EDGES}

    for t in range(TIME_PERIODS):
        # 当前时段初路上已有车辆数
        if t == 0:
            for e in EDGES:
                now_flow[e][t] = INITIAL_VEHICLES[e]
        else:
            for e in EDGES:
                now_flow[e][t] = now_flow[e][t-1] + in_flow[e][t-1] - out_flow[e][t-1]
        # 计算流入
        for e in EDGES:
            preds = PREDECESSORS[e]
            if t == 0 or not preds:
                if e == 'E1':
                    in_flow[e][t] = O_ENTRY[t] * (1 - detour_ratio)
                elif e == 'E4':
                    in_flow[e][t] = O_ENTRY[t] * detour_ratio
                elif e == 'E6':
                    in_flow[e][t] = S_ENTRY[t]
                else:
                    in_flow[e][t] = 0
            else:
                in_flow[e][t] = sum(out_flow[p][t-1] for p in preds)
        # 计算流出
        for e in EDGES:
            cap = get_capacity(e, green_time)
            out_flow[e][t] = min(cap, now_flow[e][t] + in_flow[e][t])

    return {'in_flow': in_flow, 'now_flow': now_flow, 'out_flow': out_flow}


# ── 基准方案数据 ──
result = simulate(detour_ratio=0.20, green_time=35)
in_flow = result['in_flow']
now_flow = result['now_flow']
out_flow = result['out_flow']

# 矩阵化: 在路车辆数 / 超出量 / 拥堵掩码
total_on_road = np.zeros((len(EDGES), TIME_PERIODS))
excess = np.zeros((len(EDGES), TIME_PERIODS))
congestion_mask = np.zeros((len(EDGES), TIME_PERIODS), dtype=bool)
for i, e in enumerate(EDGES):
    ref = ROAD_INFO[e]['congestion_ref']
    for t in range(TIME_PERIODS):
        total_on_road[i, t] = now_flow[e][t] + in_flow[e][t]
        excess[i, t] = max(0, total_on_road[i, t] - ref)
        congestion_mask[i, t] = total_on_road[i, t] > ref


def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  ✓ {name}')


# ============================================================
# 图 1: 拥堵热力图矩阵 (在路车辆数 + 超出量 + 拥堵次数)
# ============================================================
def fig1_heatmap_matrix():
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5),
                             gridspec_kw={'width_ratios': [2.5, 2.5, 1]})

    cmap_reds = LinearSegmentedColormap.from_list(
        'reds', ['#FFF5F5', '#FECACA', '#F87171', '#DC2626', '#7F1D1D'])

    # 左:在路车辆数
    ax = axes[0]
    im = ax.imshow(total_on_road, cmap=cmap_reds, aspect='auto',
                   vmin=0, vmax=max(800, total_on_road.max()*1.05))
    for i in range(len(EDGES)):
        for t in range(TIME_PERIODS):
            v = total_on_road[i, t]
            color = 'white' if v > 350 else '#1B2631'
            ax.text(t, i, f'{v:.0f}', ha='center', va='center',
                    fontsize=13, fontweight='bold', color=color)
            if congestion_mask[i, t]:
                # 拥堵标记:红框
                rect = plt.Rectangle((t-0.48, i-0.48), 0.96, 0.96,
                                     fill=False, edgecolor='#B91C1C',
                                     linewidth=2.5)
                ax.add_patch(rect)
    ax.set_xticks(range(TIME_PERIODS))
    ax.set_xticklabels(PERIOD_LABELS, fontsize=11)
    ax.set_yticks(range(len(EDGES)))
    ax.set_yticklabels(EDGE_NAMES, fontsize=11)
    ax.set_title('(a)  各路段在路车辆数 (辆)', fontsize=13, fontweight='bold', pad=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    # 中:超出拥堵参考的部分
    ax = axes[1]
    im2 = ax.imshow(excess, cmap=cmap_reds, aspect='auto',
                    vmin=0, vmax=max(400, excess.max()*1.05))
    for i in range(len(EDGES)):
        for t in range(TIME_PERIODS):
            v = excess[i, t]
            txt = f'+{v:.0f}' if v > 0 else '0'
            color = 'white' if v > 200 else '#1B2631'
            ax.text(t, i, txt, ha='center', va='center',
                    fontsize=12, fontweight='bold', color=color)
    ax.set_xticks(range(TIME_PERIODS))
    ax.set_xticklabels(PERIOD_LABELS, fontsize=11)
    ax.set_yticks(range(len(EDGES)))
    ax.set_yticklabels(EDGE_NAMES, fontsize=11)
    ax.set_title('(b)  超出拥堵阈值量 (辆)', fontsize=13, fontweight='bold', pad=10)
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.02)

    # 右:每条路段拥堵时段数
    ax = axes[2]
    cong_counts = congestion_mask.sum(axis=1)
    colors_bar = [EDGE_COLORS[e] for e in EDGES]
    bars = ax.barh(range(len(EDGES)), cong_counts, color=colors_bar,
                   edgecolor='black', linewidth=0.8)
    for i, (bar, cnt) in enumerate(zip(bars, cong_counts)):
        ax.text(cnt + 0.1, i, f'{cnt}/4',
                va='center', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 5)
    ax.set_yticks(range(len(EDGES)))
    ax.set_yticklabels(EDGE_NAMES, fontsize=11)
    ax.set_xlabel('拥堵时段数', fontsize=11)
    ax.set_title('(c)  拥堵频次  (满分 4)', fontsize=13, fontweight='bold', pad=10)
    ax.set_axisbelow(True)
    ax.grid(True, axis='x', linestyle='--', alpha=0.4)

    fig.suptitle('图  各路段拥堵特征综合分析 (基准方案: 20% 绕行 + 35s 绿灯)',
                 fontsize=15, fontweight='bold', y=1.02)
    save_fig(fig, '01_congestion_heatmap.png')


# ============================================================
# 图 2: 主通道走廊级联图 (上方时序 + 下方流量平衡)
# ============================================================
def fig2_cascade_corridor():
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.3,
                  height_ratios=[1, 1.4])

    # 顶部:主通道 + 支路的在路车辆数演化 (横向时间轴)
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.set_xlim(-0.5, TIME_PERIODS + 0.2)
    ax_top.set_ylim(-0.5, 4.2)
    ax_top.axis('off')

    track_edges = ['E1', 'E2', 'E3', 'E6']
    track_labels = ['E1\nO→A\n阈值:300', 'E2\nA→B\n阈值:280',
                    'E3\nB→D\n阈值:320', 'E6\nS→B\n阈值:180']

    for row, (e, lbl) in enumerate(zip(track_edges, track_labels)):
        y = 3 - row
        ax_top.text(-0.4, y, lbl, ha='right', va='center',
                    fontsize=10, fontweight='bold', color=EDGE_COLORS[e])
        ref = ROAD_INFO[e]['congestion_ref']
        for t in range(TIME_PERIODS):
            x = t + 0.2
            v = now_flow[e][t] + in_flow[e][t]
            congested = v > ref
            color = '#E74C3C' if congested else '#7CB342'
            rect = plt.Rectangle((x, y-0.32), 0.7, 0.64,
                                 facecolor=color, edgecolor='black',
                                 linewidth=0.8, alpha=0.85)
            ax_top.add_patch(rect)
            txt_color = 'white' if congested else '#1B2631'
            ax_top.text(x + 0.35, y, f'{v:.0f}',
                        ha='center', va='center',
                        fontsize=11, fontweight='bold', color=txt_color)
            # 时段间箭头(只在 E1→E2、E2→E3)
            if row < 2 and t < TIME_PERIODS - 1:
                ax_top.annotate('', xy=(t + 1.2, y - 0.5),
                                xytext=(t + 0.9, y - 0.3),
                                arrowprops=dict(arrowstyle='->',
                                                color='gray', alpha=0.5, lw=1))

    # 时段标签
    for t in range(TIME_PERIODS):
        ax_top.text(t + 0.55, -0.3, f'时段{t+1}',
                    ha='center', va='center',
                    fontsize=11, fontweight='bold')
    ax_top.axhline(-0.05, xmin=0.06, xmax=0.99, color='black', lw=0.8)
    ax_top.set_title('主通道走廊在路车辆数演化  (红=拥堵, 绿=畅通)',
                     fontsize=13, fontweight='bold')

    # 底部:E1、E2、E3 各自的 in/out 柱状对比
    bottom_edges = ['E1', 'E2', 'E3']
    bottom_labels = ['E1 (O→A)', 'E2 (A→B,主瓶颈)', 'E3 (B→D)']
    for col, (e, lbl) in enumerate(zip(bottom_edges, bottom_labels)):
        ax = fig.add_subplot(gs[1, col])
        x = np.arange(TIME_PERIODS)
        width = 0.36
        ins = [in_flow[e][t] for t in range(TIME_PERIODS)]
        outs = [out_flow[e][t] for t in range(TIME_PERIODS)]
        cap = get_capacity(e, 35)
        b1 = ax.bar(x - width/2, ins, width, label='流入 (in)',
                    color='#3498DB', edgecolor='black', linewidth=0.6)
        b2 = ax.bar(x + width/2, outs, width, label='流出 (out)',
                    color='#E74C3C', edgecolor='black', linewidth=0.6)
        ax.axhline(cap, color='#F39C12', ls='--', lw=2,
                   label=f'容量 = {cap}')
        # 数值标签
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 8,
                    f'{h:.0f}', ha='center', fontsize=9, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(PERIOD_LABELS, fontsize=10)
        ax.set_title(lbl, fontsize=12, fontweight='bold')
        ax.set_ylabel('车辆数 / 5min', fontsize=10)
        ax.legend(loc='upper left', fontsize=9, framealpha=0.95)
        ax.set_ylim(0, max(max(ins), max(outs), cap) * 1.18)
        ax.grid(True, axis='y', linestyle='--', alpha=0.35)
        ax.set_axisbelow(True)

    fig.suptitle('图  主通道流量级联分析 (基准方案)',
                 fontsize=15, fontweight='bold', y=1.0)
    save_fig(fig, '02_cascade_corridor.png')


# ============================================================
# 图 3: 拥堵时空甘特图
# ============================================================
def fig3_congestion_gantt():
    fig, ax = plt.subplots(figsize=(15, 7))

    bar_h = 0.65
    for i, e in enumerate(EDGES):
        y = len(EDGES) - 1 - i
        ref = ROAD_INFO[e]['congestion_ref']
        for t in range(TIME_PERIODS):
            x = t
            v = now_flow[e][t] + in_flow[e][t]
            congested = v > ref
            color = '#E74C3C' if congested else '#7CB342'
            alpha = 0.85
            rect = plt.Rectangle((x + 0.05, y - bar_h/2), 0.9, bar_h,
                                 facecolor=color, edgecolor='black',
                                 linewidth=0.8, alpha=alpha)
            ax.add_patch(rect)
            txt_color = 'white' if congested else 'white'
            label = f'{v:.0f}'
            if congested:
                excess_val = v - ref
                label += f'\n△ +{excess_val:.0f}'
            ax.text(x + 0.5, y, label, ha='center', va='center',
                    fontsize=10.5, fontweight='bold', color=txt_color)

    ax.set_xlim(-0.05, TIME_PERIODS + 0.05)
    ax.set_ylim(-0.6, len(EDGES) - 0.4)
    ax.set_xticks([t + 0.5 for t in range(TIME_PERIODS)])
    ax.set_xticklabels(PERIOD_LABELS, fontsize=12, fontweight='bold')
    ax.set_yticks(range(len(EDGES)))
    ax.set_yticklabels([f'{e}  {ROAD_INFO[e]["name"]}'
                        for e in reversed(EDGES)], fontsize=11)
    ax.set_xlabel('时段', fontsize=12)
    ax.set_title('图  各路段拥堵时空分布甘特图  '
                 '(红=拥堵, 绿=畅通; △ 标注超出拥堵阈值的车辆数)',
                 fontsize=13, fontweight='bold', pad=15)

    # 图例
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor='#E74C3C', label='拥堵 (V > 阈值)'),
        Patch(facecolor='#7CB342', label='畅通 (V ≤ 阈值)'),
    ]
    ax.legend(handles=legend_elems, loc='upper right',
              fontsize=11, framealpha=0.95, edgecolor='gray')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    save_fig(fig, '03_congestion_gantt.png')


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    print('=' * 60)
    print('  问题一可视化 (论文版)  —  生成 3 张精选图')
    print('=' * 60)
    fig1_heatmap_matrix()
    fig2_cascade_corridor()
    fig3_congestion_gantt()
    print(f'\n  全部完成! 输出目录: {OUTPUT_DIR}')  