"""
问题一可视化 — 丰富多样、创新的图表集合
长沙五一商圈交通疏导策略研究
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from question1 import (
    simulate, analyze_congestion, EDGES, ROAD_INFO, TIME_PERIODS,
    INITIAL_VEHICLES, GREEN_TABLE, FIXED_CAPACITY
)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc, Wedge, Polygon, Circle
from matplotlib.patches import ConnectionPatch, FancyArrow
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.gridspec import GridSpec
from scipy.interpolate import make_interp_spline, interp1d
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ── 获取问题一仿真数据 ──
result = simulate(detour_ratio=0.20, green_time=35)
in_flow = result['in_flow']
now_flow = result['now_flow']
out_flow = result['out_flow']
congestion = analyze_congestion(in_flow, now_flow)

# 构建数据矩阵
total_on_road = np.zeros((len(EDGES), TIME_PERIODS))
excess = np.zeros((len(EDGES), TIME_PERIODS))
congestion_mask = np.zeros((len(EDGES), TIME_PERIODS), dtype=bool)
for i, e in enumerate(EDGES):
    for t in range(TIME_PERIODS):
        total_on_road[i, t] = now_flow[e][t] + in_flow[e][t]
        excess[i, t] = congestion[e][t]['excess']
        congestion_mask[i, t] = congestion[e][t]['congested']

EDGE_NAMES = [ROAD_INFO[e]['name'] for e in EDGES]
PERIOD_LABELS = [f'时段{t+1}' for t in range(TIME_PERIODS)]

# ── 自定义配色 ──
ORANGE_RED = '#E74C3C'
DEEP_BLUE = '#2C3E50'
TEAL = '#1ABC9C'
GOLD = '#F39C12'
PURPLE = '#9B59B6'
GREEN = '#27AE60'
DARK = '#1a1a2e'
LIGHT_BG = '#f8f9fa'
SOFT_RED = '#e74c3c'
SOFT_GREEN = '#2ecc71'
SOFT_BLUE = '#3498db'
SOFT_ORANGE = '#f39c12'

CMAP_CONGESTION = LinearSegmentedColormap.from_list('congestion',
    ['#2ECC71', '#F1C40F', '#E67E22', '#E74C3C'])
CMAP_BLUES = plt.cm.Blues
CMAP_REDS = LinearSegmentedColormap.from_list('reds_custom',
    ['#FFF5F5', '#FECACA', '#F87171', '#DC2626', '#991B1B'])

EDGE_COLORS = {
    'E1': '#E74C3C', 'E2': '#E67E22', 'E3': '#F1C40F',
    'E4': '#3498DB', 'E5': '#2ECC71', 'E6': '#9B59B6',
}
EDGE_COLOR_LIST = [EDGE_COLORS[e] for e in EDGES]


def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f'  ✓ 已保存: {name}')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图1: Sankey 流量流向图 (车辆在各路段间的流动关系)              ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig1_sankey_flow():
    """手工绘制 Sankey 风格流量图：展示路网结构 + 各时段流量"""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()

    node_positions = {
        'O': (0.05, 0.75), 'A': (0.35, 0.75), 'B': (0.65, 0.65),
        'C': (0.35, 0.30), 'D': (0.75, 0.50), 'S': (0.45, 0.10),
    }

    for idx, t in enumerate(range(TIME_PERIODS)):
        ax = axes[idx]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.axis('off')

        total_vehicles = sum(total_on_road[i, t] for i in range(len(EDGES)))
        ax.set_title(f'时段 {t+1}  在路总车辆: {total_vehicles:.0f}', fontsize=13,
                     fontweight='bold', color=DEEP_BLUE, pad=10)

        # 画节点
        for node, (nx, ny) in node_positions.items():
            circle = Circle((nx, ny), 0.045, facecolor='white', edgecolor=DEEP_BLUE,
                          linewidth=2, zorder=5)
            ax.add_patch(circle)
            ax.text(nx, ny, node, ha='center', va='center', fontsize=11,
                   fontweight='bold', color=DEEP_BLUE, zorder=6)

        # 画路段 (带宽与流量成正比)
        edges_data = [
            ('E1', 'O', 'A', in_flow['E1'][t], '#E74C3C'),
            ('E2', 'A', 'B', out_flow['E1'][t], '#E67E22'),
            ('E3', 'B', 'D', out_flow['E2'][t] + out_flow['E6'][t], '#F1C40F'),
            ('E4', 'O', 'C', in_flow['E4'][t], '#3498DB'),
            ('E5', 'C', 'D', out_flow['E4'][t], '#2ECC71'),
            ('E6', 'S', 'B', in_flow['E6'][t], '#9B59B6'),
        ]

        max_w = 0.06
        scale = max_w / max(info[3] for info in edges_data) if max(info[3] for info in edges_data) > 0 else max_w / 400

        for ename, n1, n2, flow_val, color in edges_data:
            x1, y1 = node_positions[n1]
            x2, y2 = node_positions[n2]
            width = max(0.008, flow_val * scale)
            alpha = 0.85 if flow_val > 50 else 0.45

            if n1 == 'O' and n2 == 'A':   offset = (0, -0.02)
            elif n1 == 'A' and n2 == 'B': offset = (0, -0.04)
            elif n1 == 'B' and n2 == 'D': offset = (0, 0.03)
            elif n1 == 'O' and n2 == 'C': offset = (-0.02, 0)
            elif n1 == 'C' and n2 == 'D': offset = (0.02, 0)
            elif n1 == 'S' and n2 == 'B': offset = (0.03, 0)
            else:                         offset = (0, 0)

            if n1 == 'O' and n2 == 'C':
                _draw_curved_arrow(ax, x1, y1, x2, y2, width, color, alpha, offset, curve=-0.15)
            elif n1 == 'C' and n2 == 'D':
                _draw_curved_arrow(ax, x1, y1, x2, y2, width, color, alpha, offset, curve=0)
            elif n1 == 'S' and n2 == 'B':
                _draw_curved_arrow(ax, x1, y1, x2, y2, width, color, alpha, offset, curve=-0.08)
            else:
                _draw_curved_arrow(ax, x1, y1, x2, y2, width, color, alpha, offset, curve=0)

            mx, my = (x1 + x2) / 2 + offset[0], (y1 + y2) / 2 + offset[1] + 0.03
            ax.text(mx, my, f'{ename}\n{flow_val:.0f}辆', fontsize=7,
                   ha='center', va='bottom', color=color, fontweight='bold',
                   path_effects=[pe.withStroke(linewidth=2, foreground='white')])

        # 拥堵标记
        for i_e, e in enumerate(EDGES):
            if congestion_mask[i_e, t]:
                pos_map = {'E1': (0.2, 0.82), 'E2': (0.5, 0.78), 'E3': (0.72, 0.58),
                          'E4': (0.2, 0.52), 'E5': (0.55, 0.38), 'E6': (0.58, 0.28)}
                ax.text(*pos_map[e], '⚠', fontsize=18, ha='center', va='center',
                       color='#DC2626', fontweight='bold')

    fig.suptitle('路网交通流量桑基图  —  各时段车辆流向与拥堵分布', fontsize=18,
                 fontweight='bold', color=DEEP_BLUE, y=1.01)
    save_fig(fig, '01_sankey_flow.png')


def _draw_curved_arrow(ax, x1, y1, x2, y2, width, color, alpha, offset, curve=0):
    """绘制带弯曲的连接带"""
    dx, dy = x2 - x1 + offset[0], y2 - y1 + offset[1]
    mid_x, mid_y = (x1 + x2) / 2 + offset[0] / 2, (y1 + y2) / 2 + offset[1] / 2

    if curve != 0:
        t_vals = np.linspace(0, 1, 50)
        x_vals = x1 + offset[0] * 0.5 + dx * t_vals
        y_vals = y1 + offset[1] * 0.5 + dy * t_vals + curve * np.sin(np.pi * t_vals)
        ax.plot(x_vals, y_vals, color=color, alpha=alpha, linewidth=width*80,
               solid_capstyle='round')
    else:
        ax.annotate('', xy=(x2, y2), xytext=(x1 + offset[0] * 0.5, y1 + offset[1] * 0.5),
                   arrowprops=dict(arrowstyle='-', color=color, alpha=alpha,
                                   lw=width*80, connectionstyle='arc3,rad=0'),
                   zorder=3)


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图2: 三维柱状图 — 时间×路段×在路车辆                            ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig2_3d_bar():
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    x = np.arange(len(EDGES))
    y = np.arange(TIME_PERIODS)
    xpos, ypos = np.meshgrid(x + 0.15, y + 0.15, indexing='ij')
    xpos = xpos.ravel()
    ypos = ypos.ravel()
    zpos = np.zeros_like(xpos)
    dx = dy = 0.7
    dz = total_on_road.T.ravel()

    colors = []
    for i in range(len(EDGES)):
        for t in range(TIME_PERIODS):
            val = total_on_road[i, t]
            ref = ROAD_INFO[EDGES[i]]['congestion_ref']
            ratio = min(1.0, val / (ref * 2))
            if val > ref:
                r, g, b = 0.9, 0.15 + 0.3 * (1 - ratio), 0.15
            else:
                r, g, b = 0.15, 0.55 + 0.3 * ratio, 0.35
            colors.append((r, g, b, 0.9))

    ax.bar3d(xpos, ypos, zpos, dx, dy, dz, color=colors, edgecolor='white', linewidth=0.3, alpha=0.9)

    ax.set_xlabel('路段', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('时段', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_zlabel('在路车辆数 (辆)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_xticks(x + 0.5)
    ax.set_xticklabels([f'{e}\n{ROAD_INFO[e]["name"]}' for e in EDGES], fontsize=9)
    ax.set_yticks(y + 0.5)
    ax.set_yticklabels(PERIOD_LABELS, fontsize=9)
    ax.view_init(elev=25, azim=-55)
    ax.set_title('三维交通流分布  —  各路段各时段在路车辆数', fontsize=16,
                fontweight='bold', color=DEEP_BLUE, pad=20)

    for i in range(len(EDGES)):
        ref = ROAD_INFO[EDGES[i]]['congestion_ref']
        ax.plot([i, i + 1], [0, 0], [ref, ref], '--', color='red', linewidth=1.2, alpha=0.6)
    ax.legend([Line2D([0], [0], linestyle='--', color='red', alpha=0.6)],
             ['拥堵参考阈值'], loc='upper left', fontsize=10)

    save_fig(fig, '02_3d_bar_chart.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图3: 拥堵热力图 — 高度风格化的矩阵热力图                          ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig3_heatmap():
    fig, axes = plt.subplots(1, 3, figsize=(22, 7), gridspec_kw={'width_ratios': [2.5, 2.5, 1]})

    # 子图1: 总在路车辆热力图
    ax1 = axes[0]
    im1 = ax1.imshow(total_on_road, cmap='YlOrRd', aspect='auto', vmin=0, vmax=800)
    for i in range(len(EDGES)):
        for j in range(TIME_PERIODS):
            val = total_on_road[i, j]
            ref = ROAD_INFO[EDGES[i]]['congestion_ref']
            text_color = 'white' if val > ref else ('#333' if val < ref * 0.6 else '#333')
            ax1.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=12,
                    fontweight='bold', color=text_color)
            if val > ref:
                ax1.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=False,
                               edgecolor='#DC2626', linewidth=3, linestyle='-'))

    ax1.set_xticks(range(TIME_PERIODS))
    ax1.set_xticklabels(PERIOD_LABELS, fontsize=11)
    ax1.set_yticks(range(len(EDGES)))
    ax1.set_yticklabels([f'{e} ({ROAD_INFO[e]["name"]})' for e in EDGES], fontsize=10)
    ax1.set_title('在路总车辆数 (辆)', fontsize=14, fontweight='bold', color=DEEP_BLUE)
    plt.colorbar(im1, ax=ax1, shrink=0.85, pad=0.02)
    for _, spine in ax1.spines.items():
        spine.set_visible(True)
        spine.set_color('#ccc')

    # 子图2: 超出拥堵阈值量
    ax2 = axes[1]
    im2 = ax2.imshow(excess, cmap=CMAP_REDS, aspect='auto', vmin=0, vmax=400)
    for i in range(len(EDGES)):
        for j in range(TIME_PERIODS):
            if excess[i, j] > 0:
                ax2.text(j, i, f'+{excess[i,j]:.0f}', ha='center', va='center',
                        fontsize=11, fontweight='bold', color='white')
            else:
                ax2.text(j, i, '0', ha='center', va='center', fontsize=11,
                        color='#aaa', fontweight='bold')

    ax2.set_xticks(range(TIME_PERIODS))
    ax2.set_xticklabels(PERIOD_LABELS, fontsize=11)
    ax2.set_yticks(range(len(EDGES)))
    ax2.set_yticklabels([f'{e} ({ROAD_INFO[e]["name"]})' for e in EDGES], fontsize=10)
    ax2.set_title('超出拥堵阈值量 (辆)', fontsize=14, fontweight='bold', color=DEEP_BLUE)
    plt.colorbar(im2, ax=ax2, shrink=0.85, pad=0.02)
    for _, spine in ax2.spines.items():
        spine.set_visible(True)
        spine.set_color('#ccc')

    # 子图3: 拥堵时段统计
    ax3 = axes[2]
    congestion_counts = [sum(congestion_mask[i]) for i in range(len(EDGES))]
    bars = ax3.barh(range(len(EDGES)), congestion_counts,
                   color=[EDGE_COLORS[e] for e in EDGES], height=0.6,
                   edgecolor='white', linewidth=2)
    for i, (cnt, bar) in enumerate(zip(congestion_counts, bars)):
        ax3.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                f'{cnt}/4', va='center', fontsize=12, fontweight='bold', color=DEEP_BLUE)

    ax3.set_yticks(range(len(EDGES)))
    ax3.set_yticklabels([f'{e} {ROAD_INFO[e]["name"]}' for e in EDGES], fontsize=10)
    ax3.set_xlim(0, 5)
    ax3.set_xlabel('拥堵时段数', fontsize=11)
    ax3.set_title('各路段拥堵频率\n(共4时段)', fontsize=14, fontweight='bold', color=DEEP_BLUE)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)

    fig.suptitle('拥堵时空分布分析', fontsize=18, fontweight='bold', color=DEEP_BLUE, y=1.02)
    save_fig(fig, '03_heatmap_matrix.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图4: 极坐标柱状图 — 环形拥堵强度图                               ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig4_circular_bar():
    fig = plt.figure(figsize=(16, 12))

    for t_idx in range(TIME_PERIODS):
        ax = fig.add_subplot(2, 2, t_idx + 1, projection='polar')
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)

        n_edges = len(EDGES)
        angles = np.linspace(0, 2 * np.pi, n_edges, endpoint=False)
        values = total_on_road[:, t_idx]
        refs = [ROAD_INFO[e]['congestion_ref'] for e in EDGES]
        ratios = values / np.array(refs)

        width = 2 * np.pi / n_edges * 0.8
        bars = ax.bar(angles, values, width=width, bottom=0,
                     color=[EDGE_COLORS[e] for e in EDGES],
                     alpha=0.85, edgecolor='white', linewidth=2)

        for ref_val in [200, 400, 600, 800]:
            ax.plot(np.linspace(0, 2*np.pi, 100), [ref_val]*100, '--',
                   color='#ccc', linewidth=0.6, alpha=0.5)

        for ang, val, ratio in zip(angles, values, ratios):
            ax.annotate(f'{val:.0f}', xy=(ang, val + 40), ha='center', va='center',
                       fontsize=10, fontweight='bold',
                       color='#DC2626' if ratio > 1 else DEEP_BLUE)

        ax.set_xticks(angles)
        ax.set_xticklabels([f'{e}\n{ROAD_INFO[e]["name"]}' for e in EDGES], fontsize=8)
        ax.set_ylim(0, max(values) * 1.3)
        ax.set_title(f'时段 {t_idx+1}', fontsize=14, fontweight='bold',
                    color=DEEP_BLUE, pad=20)

    fig.suptitle('环形拥堵强度分布  —  各路段在路车辆极坐标视图', fontsize=17,
                fontweight='bold', color=DEEP_BLUE, y=1.01)
    save_fig(fig, '04_circular_polar_bar.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图5: 雷达图 — 各时段拥堵轮廓对比                                 ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig5_radar_chart():
    n_edges = len(EDGES)
    angles = np.linspace(0, 2 * np.pi, n_edges, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    colors_period = ['#3498DB', '#E67E22', '#E74C3C', '#8E44AD']
    for t in range(TIME_PERIODS):
        values = total_on_road[:, t].tolist()
        values += values[:1]
        ax.fill(angles, values, alpha=0.1, color=colors_period[t])
        ax.plot(angles, values, 'o-', linewidth=2.5, color=colors_period[t],
               markersize=8, label=f'时段 {t+1}', markeredgecolor='white',
               markeredgewidth=1.5)

    ref_vals = [ROAD_INFO[e]['congestion_ref'] for e in EDGES]
    ref_vals += ref_vals[:1]
    ax.fill(angles, ref_vals, alpha=0.05, color='#DC2626')
    ax.plot(angles, ref_vals, '--', linewidth=2, color='#DC2626',
           alpha=0.6, label='拥堵阈值')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f'{e}\n{ROAD_INFO[e]["name"]}' for e in EDGES], fontsize=10)
    ax.set_ylim(0, max(total_on_road.max(), 800) + 50)
    ax.set_title('拥堵轮廓雷达图  —  各时段 vs 拥堵阈值', fontsize=16,
                fontweight='bold', color=DEEP_BLUE, pad=25)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11,
             framealpha=0.9, edgecolor='#ddd')

    save_fig(fig, '05_radar_chart.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图6: 堆叠面积流图 (Streamgraph)                                  ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig6_streamgraph():
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))

    # 子图1: 各路段 total 堆叠面积图 (密集采样)
    t_smooth = np.linspace(0, TIME_PERIODS - 1, 200)
    y_data = np.zeros((len(EDGES), len(t_smooth)))

    for i in range(len(EDGES)):
        interp_func = make_interp_spline(range(TIME_PERIODS), total_on_road[i], k=min(3, TIME_PERIODS-1))
        y_data[i] = interp_func(t_smooth)
        y_data[i] = np.maximum(y_data[i], 0)

    ax1 = axes[0]
    ax1.stackplot(t_smooth, y_data, labels=[f'{e} {ROAD_INFO[e]["name"]}' for e in EDGES],
                 colors=EDGE_COLOR_LIST, alpha=0.85)
    for t in range(TIME_PERIODS):
        ax1.axvline(t, color='white', linewidth=1.5, alpha=0.5, linestyle='--')

    ax1.set_xticks(range(TIME_PERIODS))
    ax1.set_xticklabels(PERIOD_LABELS, fontsize=11)
    ax1.set_ylabel('在路车辆数 (辆)', fontsize=12, fontweight='bold')
    ax1.set_title('各路段时间堆积面积图  —  车流构成变化', fontsize=15,
                 fontweight='bold', color=DEEP_BLUE)
    ax1.legend(loc='upper left', fontsize=9, framealpha=0.9, ncol=3)
    ax1.set_xlim(-0.3, TIME_PERIODS - 0.7)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # 子图2: 拥堵—畅通对比堆叠
    ax2 = axes[1]
    congested_total = np.zeros(TIME_PERIODS)
    free_total = np.zeros(TIME_PERIODS)
    for t in range(TIME_PERIODS):
        for i in range(len(EDGES)):
            if congestion_mask[i, t]:
                congested_total[t] += total_on_road[i, t]
            else:
                free_total[t] += total_on_road[i, t]

    ax2.fill_between(range(TIME_PERIODS), 0, congested_total, color='#E74C3C', alpha=0.6, label='拥堵路段车辆')
    ax2.fill_between(range(TIME_PERIODS), congested_total, congested_total + free_total,
                    color='#2ECC71', alpha=0.6, label='畅通路段车辆')
    for t in range(TIME_PERIODS):
        total_t = congested_total[t] + free_total[t]
        ax2.text(t, total_t + 30, f'{total_t:.0f}', ha='center', fontsize=12,
                fontweight='bold', color=DEEP_BLUE)
        ax2.text(t, congested_total[t] / 2, f'{congested_total[t]/total_t*100:.0f}%',
                ha='center', fontsize=10, fontweight='bold', color='white')

    ax2.set_xticks(range(TIME_PERIODS))
    ax2.set_xticklabels(PERIOD_LABELS, fontsize=11)
    ax2.set_ylabel('车辆总数 (辆)', fontsize=12, fontweight='bold')
    ax2.set_title('拥堵—畅通车辆比例变化  —  拥堵蔓延过程', fontsize=15,
                 fontweight='bold', color=DEEP_BLUE)
    ax2.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    fig.tight_layout(pad=3)
    save_fig(fig, '06_streamgraph_area.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图7: 气泡时间线图                                                ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig7_bubble_timeline():
    fig, ax = plt.subplots(figsize=(16, 10))

    for i, e in enumerate(EDGES):
        for t in range(TIME_PERIODS):
            val = total_on_road[i, t]
            ref = ROAD_INFO[e]['congestion_ref']
            size = val * 0.08
            alpha_val = 0.85

            is_congested = val > ref
            facecolor = EDGE_COLORS[e]
            edgecolor = '#DC2626' if is_congested else facecolor
            linewidth = 3 if is_congested else 1

            scatter = ax.scatter(t + np.random.uniform(-0.1, 0.1),
                               i + np.random.uniform(-0.08, 0.08),
                               s=size, c=facecolor, alpha=alpha_val,
                               edgecolors=edgecolor, linewidth=linewidth, zorder=5)

            ax.text(t, i, f'{val:.0f}', ha='center', va='center', fontsize=8,
                   fontweight='bold', color='white' if val > 350 else DEEP_BLUE, zorder=6)

            if is_congested:
                ax.annotate('', xy=(t, i), xytext=(t, i + 0.3),
                          arrowprops=dict(arrowstyle='->', color='#DC2626',
                                         lw=2, alpha=0.6), fontsize=8)

    for i, e in enumerate(EDGES):
        ref = ROAD_INFO[e]['congestion_ref']
        ax.axhline(y=i, color='#ccc', linewidth=0.5, alpha=0.3)
        ax.text(-0.4, i, f'{e}\n{ROAD_INFO[e]["name"]}\n[阈值:{ref}]', ha='right', va='center',
               fontsize=9, fontweight='bold', color=DEEP_BLUE)

    ax.set_xlim(-0.8, TIME_PERIODS - 0.2)
    ax.set_ylim(-0.8, len(EDGES) - 0.2)
    ax.set_xticks(range(TIME_PERIODS))
    ax.set_xticklabels(PERIOD_LABELS, fontsize=12)
    ax.set_yticks([])
    ax.set_title('气泡时间线  —  各路段车流量演变 (气泡大小=车辆数, 红圈=拥堵)',
                fontsize=15, fontweight='bold', color=DEEP_BLUE, pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)

    save_fig(fig, '07_bubble_timeline.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图8: 路段走廊级联图 — 主通道 E1→E2→E3 车流传递                    ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig8_cascade_corridor():
    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # ── 主通道级联 E1→E2→E3 ──
    ax_main = fig.add_subplot(gs[0, :])
    cascade_edges = ['E1', 'E2', 'E3', 'E6']

    for idx, e in enumerate(cascade_edges):
        y_offset = 2 - idx * 0.6
        vals = total_on_road[EDGES.index(e)]
        ref = ROAD_INFO[e]['congestion_ref']

        for t in range(TIME_PERIODS):
            width = 0.6
            if vals[t] > ref:
                color = '#E74C3C'
                alpha = 0.85
            else:
                color = '#2ECC71'
                alpha = 0.5
            rect = plt.Rectangle((t - width/2, y_offset - 0.2), width, 0.4,
                               facecolor=color, alpha=alpha, edgecolor='white', linewidth=2)
            ax_main.add_patch(rect)
            ax_main.text(t, y_offset, f'{vals[t]:.0f}', ha='center', va='center',
                        fontsize=9, fontweight='bold', color='white' if vals[t] > ref else DEEP_BLUE)

        ax_main.text(-1.2, y_offset, f'{e}\n{ROAD_INFO[e]["name"]}\n阈值:{ref}',
                    ha='center', va='center', fontsize=9, fontweight='bold', color=DEEP_BLUE)

        if idx < 2:
            for t in range(TIME_PERIODS - 1):
                ax_main.annotate('', xy=(t + 0.7, y_offset - 0.6),
                               xytext=(t + 0.3, y_offset),
                               arrowprops=dict(arrowstyle='->', color='#888',
                                             lw=1.5, alpha=0.5, connectionstyle='arc3,rad=-0.2'))

    ax_main.set_xlim(-2, TIME_PERIODS - 0.2)
    ax_main.set_ylim(-0.5, 2.5)
    ax_main.set_xticks(range(TIME_PERIODS))
    ax_main.set_xticklabels(PERIOD_LABELS, fontsize=11)
    ax_main.set_yticks([])
    ax_main.set_title('主通道级联拥堵传递  E1→E2→E3  (红色=拥堵时段)', fontsize=15,
                     fontweight='bold', color=DEEP_BLUE)
    ax_main.spines['top'].set_visible(False)
    ax_main.spines['right'].set_visible(False)
    ax_main.spines['left'].set_visible(False)

    # ── 上下子图: In/Out流量对比 ──
    for idx, pair in enumerate([('E1', 'E1输出'), ('E2', 'E2输入输出'), ('E3', 'E3输入输出')]):
        ax = fig.add_subplot(gs[1, idx])
        e = pair[0]
        i_idx = EDGES.index(e)
        x = np.arange(TIME_PERIODS)
        w = 0.35
        bars_in = ax.bar(x - w/2, in_flow[e], w, label='进入 (in)', color='#3498DB', alpha=0.8)
        bars_out = ax.bar(x + w/2, out_flow[e], w, label='离开 (out)', color='#E74C3C', alpha=0.8)

        cap = FIXED_CAPACITY[e] if e in FIXED_CAPACITY else GREEN_TABLE[35][e]
        ax.axhline(cap, color='#F39C12', linestyle='--', linewidth=2, alpha=0.7, label=f'通行能力={cap}')

        for bar in bars_in:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                   f'{bar.get_height():.0f}', ha='center', fontsize=8, fontweight='bold')
        for bar in bars_out:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                   f'{bar.get_height():.0f}', ha='center', fontsize=8, fontweight='bold')

        ax.set_title(f'{e} ({ROAD_INFO[e]["name"]})', fontsize=12, fontweight='bold', color=DEEP_BLUE)
        ax.set_xticks(x)
        ax.set_xticklabels(PERIOD_LABELS, fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    save_fig(fig, '08_cascade_corridor.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图9: 拥堵传导网络图 (Network Graph)                              ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig9_network_graph():
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()

    node_positions_net = {
        'E1': (0.15, 0.75), 'E2': (0.45, 0.75), 'E3': (0.75, 0.75),
        'E4': (0.15, 0.25), 'E5': (0.45, 0.25), 'E6': (0.75, 0.45),
    }
    connections = [('E1', 'E2'), ('E2', 'E3'), ('E4', 'E5'), ('E5', 'E3'), ('E6', 'E3')]

    for t_idx in range(TIME_PERIODS):
        ax = axes[t_idx]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title(f'时段 {t_idx+1}', fontsize=14, fontweight='bold', color=DEEP_BLUE)

        for e, (nx, ny) in node_positions_net.items():
            i_idx = EDGES.index(e)
            val = total_on_road[i_idx, t_idx]
            ref = ROAD_INFO[e]['congestion_ref']
            size = max(0.1, val / 2000 * 0.8)
            fc = EDGE_COLORS[e] if not congestion_mask[i_idx, t_idx] else '#E74C3C'
            ec = '#DC2626' if congestion_mask[i_idx, t_idx] else DEEP_BLUE
            lw = 3 if congestion_mask[i_idx, t_idx] else 2

            circle = Circle((nx, ny), size, facecolor=fc, edgecolor=ec,
                          linewidth=lw, alpha=0.85, zorder=5)
            ax.add_patch(circle)
            ax.text(nx, ny, f'{e}\n{val:.0f}', ha='center', va='center',
                   fontsize=7, fontweight='bold', color='white', zorder=6)

        for c1, c2 in connections:
            x1, y1 = node_positions_net[c1]
            x2, y2 = node_positions_net[c2]
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                       arrowprops=dict(arrowstyle='->', color='#888', lw=2, alpha=0.5))

        ax.text(0.5, 0.02, f'拥堵路段: {sum(congestion_mask[:, t_idx])}/{len(EDGES)}',
               ha='center', fontsize=10, fontweight='bold', color='#DC2626',
               transform=ax.transAxes)

    fig.suptitle('路网拓扑拥堵演化  —  节点大小=车流量, 红色节点=拥堵路段', fontsize=17,
                fontweight='bold', color=DEEP_BLUE, y=1.01)
    save_fig(fig, '09_network_topology.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图10: 哑铃图 — 时段1 vs 时段4 对比                               ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig10_dumbbell():
    fig, ax = plt.subplots(figsize=(14, 8))

    for i, e in enumerate(EDGES):
        start_val = total_on_road[i, 0]
        end_val = total_on_road[i, 3]
        ref = ROAD_INFO[e]['congestion_ref']

        color_start = '#E74C3C' if start_val > ref else '#3498DB'
        color_end = '#E74C3C' if end_val > ref else '#E67E22'

        ax.scatter([0], [start_val], s=200, c=color_start, edgecolors='white',
                  linewidth=2, zorder=5)
        ax.scatter([1], [end_val], s=200, c=color_end, edgecolors='white',
                  linewidth=2, zorder=5)
        ax.plot([0, 1], [start_val, end_val], '-', color='#aaa', linewidth=2, alpha=0.6, zorder=3)

        ax.annotate(f'{e}\n{start_val:.0f}', (0, start_val),
                   textcoords='offset points', xytext=(-65, 0),
                   ha='right', va='center', fontsize=9, fontweight='bold',
                   color=DEEP_BLUE)
        ax.annotate(f'{e}\n{end_val:.0f}', (1, end_val),
                   textcoords='offset points', xytext=(65, 0),
                   ha='left', va='center', fontsize=9, fontweight='bold',
                   color=DEEP_BLUE)

        delta = end_val - start_val
        mid_y = (start_val + end_val) / 2
        if abs(delta) > 5:
            ax.text(0.5, mid_y, f'{delta:+.0f}', ha='center', va='center',
                   fontsize=10, fontweight='bold',
                   color='#E74C3C' if delta > 0 else '#2ECC71',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    ax.axhline(0, color='#ccc', linewidth=0.5)
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['时段 1 (初始)', '时段 4 (结束)'], fontsize=13, fontweight='bold')
    ax.set_ylabel('在路车辆数 (辆)', fontsize=12, fontweight='bold')
    ax.set_title('哑铃对比图  —  时段1→时段4 各路段的拥堵演变',
                fontsize=16, fontweight='bold', color=DEEP_BLUE, pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)

    save_fig(fig, '10_dumbbell_chart.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图11: 瀑布图 — E2路段车辆累积分解                                ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig11_waterfall():
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    for ax_idx, e in enumerate(['E2', 'E3']):
        ax = axes[ax_idx]
        x_labels = []
        values = []
        colors = []

        i = EDGES.index(e)

        for t in range(TIME_PERIODS):
            now_val = now_flow[e][t]
            in_val = in_flow[e][t]
            out_val = out_flow[e][t]
            total_val = now_val + in_val

            x_labels.extend([f'时段{t+1}\n初在路', f'时段{t+1}\n+进入',
                           f'时段{t+1}\n-离开', f'时段{t+1}\n末在路'])
            values.extend([now_val, in_val, -out_val, total_val - out_val])
            colors.extend(['#3498DB', '#2ECC71', '#E74C3C', '#9B59B6'])

        x_pos = np.arange(len(x_labels))
        ax.bar(x_pos, values, color=colors, edgecolor='white', linewidth=1.5, alpha=0.85)

        for xp, v in zip(x_pos, values):
            y_pos = v + (5 if v >= 0 else -15)
            ax.text(xp, y_pos, f'{v:+.0f}' if v < 0 else f'{v:.0f}',
                   ha='center', va='bottom' if v >= 0 else 'top',
                   fontsize=8, fontweight='bold', color=DEEP_BLUE)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=7)
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_title(f'{e} ({ROAD_INFO[e]["name"]}) 车辆累积分解', fontsize=13,
                    fontweight='bold', color=DEEP_BLUE)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        legend_handles = [
            Line2D([0], [0], color='#3498DB', lw=8, label='初在路车辆'),
            Line2D([0], [0], color='#2ECC71', lw=8, label='新进入车辆'),
            Line2D([0], [0], color='#E74C3C', lw=8, label='离开车辆(负)'),
            Line2D([0], [0], color='#9B59B6', lw=8, label='末在路车辆'),
        ]
        ax.legend(handles=legend_handles, loc='upper left', fontsize=8)

    fig.suptitle('瀑布分解图  —  瓶颈路段车辆增减过程', fontsize=16,
                fontweight='bold', color=DEEP_BLUE, y=1.02)
    save_fig(fig, '11_waterfall_chart.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图12: 山脊图 (Joyplot / Ridgeline)                              ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig12_ridgeline():
    fig, ax = plt.subplots(figsize=(16, 10))

    palette = ['#2C3E50', '#E74C3C', '#3498DB', '#2ECC71']
    overlap = 0.65

    for t_idx in range(TIME_PERIODS - 1, -1, -1):
        y_offset = t_idx * overlap
        values = total_on_road[:, t_idx]
        refs = [ROAD_INFO[e]['congestion_ref'] for e in EDGES]

        x_smooth = np.linspace(0, 800, 300)
        kde = np.zeros_like(x_smooth)
        for val in values:
            kde += np.exp(-0.5 * ((x_smooth - val) / 80) ** 2) * val / 300

        ax.fill_between(x_smooth, y_offset, y_offset + kde, color=palette[t_idx],
                       alpha=0.7, linewidth=1.5, edgecolor='white')
        ax.plot(x_smooth, y_offset + kde, color=palette[t_idx], linewidth=2)

        for val, e, ref in zip(values, EDGES, refs):
            color = '#E74C3C' if val > ref else DEEP_BLUE
            marker_y = y_offset + np.exp(-0.5 * ((x_smooth - val) / 80) ** 2).max() * val / 300 * 0.9
            ax.scatter([val], [marker_y + y_offset * 0.08], s=100, c=color,
                      edgecolors='white', linewidth=1.5, zorder=10)
            ax.text(val, marker_y + y_offset * 0.5, f'{e}\n{val:.0f}', ha='center',
                   fontsize=7, fontweight='bold', color=color)

        ax.text(10, y_offset + 0.05, f'时段 {t_idx+1}', fontsize=13, fontweight='bold',
               color='white', path_effects=[pe.withStroke(linewidth=3, foreground=palette[t_idx])])

    ax.set_xlabel('在路车辆数 (辆)', fontsize=13, fontweight='bold')
    ax.set_yticks([])
    ax.set_title('山脊密度图  —  各时段车流分布形态演变', fontsize=16,
                fontweight='bold', color=DEEP_BLUE, pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)

    save_fig(fig, '12_ridgeline_joyplot.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图13: 地平线图 (Horizon Chart) — 多层带状                         ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig13_horizon_chart():
    fig, axes = plt.subplots(len(EDGES), 1, figsize=(16, 14), sharex=True)

    for idx, e in enumerate(EDGES):
        ax = axes[idx]
        vals = total_on_road[idx]
        ref = ROAD_INFO[e]['congestion_ref']

        bands = 4
        colors_bands = ['#FFF5F5', '#FECACA', '#F87171', '#DC2626']
        band_height = ref / bands

        for b in range(bands):
            lower = b * band_height
            upper = (b + 1) * band_height
            band_vals = np.clip(vals - lower, 0, band_height)
            ax.fill_between(range(TIME_PERIODS), 0, band_vals,
                          color=colors_bands[b], alpha=0.7, linewidth=0.5)

        ax.axhline(ref, color='#DC2626', linestyle='--', linewidth=1.5, alpha=0.8)

        for t in range(TIME_PERIODS):
            ax.text(t, vals[t] + 10, f'{vals[t]:.0f}', ha='center', fontsize=9,
                   color='#DC2626' if vals[t] > ref else DEEP_BLUE, fontweight='bold')

        ax.set_ylabel(f'{e}\n{ROAD_INFO[e]["name"]}', fontsize=9, fontweight='bold', color=DEEP_BLUE)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_yticks([])

        ax.text(-0.4, 0.5, f'阈值\n{ref}', ha='center', va='center', fontsize=8, color='#DC2626',
               transform=ax.transAxes)

    axes[-1].set_xticks(range(TIME_PERIODS))
    axes[-1].set_xticklabels(PERIOD_LABELS, fontsize=12)
    fig.suptitle('地平线多层带状图  —  各路段拥堵深度可视化 (颜色越深拥堵越重)',
                fontsize=16, fontweight='bold', color=DEEP_BLUE, y=1.01)
    save_fig(fig, '13_horizon_chart.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图14: 拥堵传导桑基时间序列图                                      ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig14_congestion_propagation():
    fig, ax = plt.subplots(figsize=(18, 10))

    colors_cong = {False: '#27AE60', True: '#E74C3C'}
    y_positions = {e: (len(EDGES) - 1 - EDGES.index(e)) * 1.2 for e in EDGES}

    for e in EDGES:
        ax.axhline(y_positions[e], color='#e0e0e0', linewidth=0.8, zorder=0)

    for t in range(TIME_PERIODS):
        x_center = t * 3
        ax.axvline(x_center + 1.5, color='#e0e0e0', linewidth=1, linestyle='--', alpha=0.4)

        for e in EDGES:
            i = EDGES.index(e)
            is_cong = congestion_mask[i, t]
            val = total_on_road[i, t]
            ref = ROAD_INFO[e]['congestion_ref']
            ratio = min(1.0, val / (ref * 2))

            rect = FancyBboxPatch((x_center, y_positions[e] - 0.4), 3, 0.8,
                                boxstyle='round,pad=0.05', facecolor=colors_cong[is_cong],
                                alpha=0.7 if is_cong else 0.35,
                                edgecolor=colors_cong[is_cong], linewidth=2 if is_cong else 1)
            ax.add_patch(rect)

            ax.text(x_center + 1.5, y_positions[e], f'{val:.0f}\n{"⚠拥堵" if is_cong else " 畅通"}',
                   ha='center', va='center', fontsize=9,
                   color='white' if is_cong else DEEP_BLUE, fontweight='bold')

            if is_cong and t > 0 and not congestion_mask[i, t-1]:
                mid_x = x_center + 0.15
                ax.annotate('←新发', xy=(x_center + 0.3, y_positions[e] + 0.55),
                           fontsize=8, color='#DC2626', fontweight='bold')

    ax.set_xlim(-1, TIME_PERIODS * 3)
    ax.set_ylim(-0.5, len(EDGES) * 1.2 - 0.5)
    ax.set_yticks([y_positions[e] for e in EDGES])
    ax.set_yticklabels([f'{e}  {ROAD_INFO[e]["name"]}' for e in EDGES], fontsize=10)
    ax.set_xticks([t * 3 + 1.5 for t in range(TIME_PERIODS)])
    ax.set_xticklabels(PERIOD_LABELS, fontsize=12)
    ax.set_title('拥堵传导甘特图  —  各路段拥堵状态时间线', fontsize=16,
                fontweight='bold', color=DEEP_BLUE, pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    save_fig(fig, '14_congestion_gantt.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图15: 多维度平行坐标图                                           ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig15_parallel_coordinates():
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))

    dimensions = ['在路车辆', '进入流量', '离开流量', '通行能力', '拥堵阈值', '超出量', '长度(km)']
    dim_keys = ['total', 'in', 'out', 'capacity', 'threshold', 'excess', 'length']

    data_list = []
    labels_list = []
    for t in range(TIME_PERIODS):
        for i, e in enumerate(EDGES):
            cap = FIXED_CAPACITY[e] if e in FIXED_CAPACITY else GREEN_TABLE[35][e]
            data_list.append([
                total_on_road[i, t],
                in_flow[e][t],
                out_flow[e][t],
                cap,
                ROAD_INFO[e]['congestion_ref'],
                excess[i, t],
                ROAD_INFO[e]['length_km'],
            ])
            labels_list.append(f'{e}-T{t+1}')

    data = np.array(data_list)
    data_norm = np.zeros_like(data, dtype=float)
    for d in range(data.shape[1]):
        dmin, dmax = data[:, d].min(), data[:, d].max()
        if dmax > dmin:
            data_norm[:, d] = (data[:, d] - dmin) / (dmax - dmin)
        else:
            data_norm[:, d] = 0.5

    ax1 = axes[0]
    x_pos = np.arange(len(dimensions))
    for i in range(len(data)):
        is_congested = data[i, 5] > 0
        alpha = 0.7 if is_congested else 0.2
        color = '#E74C3C' if is_congested else '#95A5A6'
        lw = 1.5 if is_congested else 0.6
        ax1.plot(x_pos, data_norm[i], color=color, alpha=alpha, linewidth=lw)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(dimensions, fontsize=10, fontweight='bold')
    ax1.set_ylabel('归一化值', fontsize=11)
    ax1.set_title('平行坐标图  —  拥堵 vs 畅通路段的多维特征 (红色=拥堵)',
                 fontsize=13, fontweight='bold', color=DEEP_BLUE)
    ax1.legend(handles=[Line2D([0], [0], color='#E74C3C', lw=2, label='拥堵'),
                       Line2D([0], [0], color='#95A5A6', lw=2, label='畅通')],
               loc='upper right', fontsize=10)

    ax2 = axes[1]
    congestion_pct = []
    for t in range(TIME_PERIODS):
        n_cong = sum(congestion_mask[:, t])
        congestion_pct.append(n_cong / len(EDGES) * 100)

    colors_pie = ['#2ECC71', '#27AE60', '#F39C12', '#E74C3C']
    wedges, texts, autotexts = ax2.pie(
        [total_on_road[:, t].sum() for t in range(TIME_PERIODS)],
        labels=[f'时段{t+1}\n{total_on_road[:,t].sum():.0f}辆' for t in range(TIME_PERIODS)],
        autopct='%1.1f%%', colors=colors_pie,
        explode=(0, 0.03, 0.06, 0.1),
        startangle=90, pctdistance=0.6,
        wedgeprops=dict(width=0.4, edgecolor='white', linewidth=3))

    for autotext in autotexts:
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)
        autotext.set_color('white')

    ax2.set_title('各时段车流总量占比  (环形饼图)', fontsize=13,
                 fontweight='bold', color=DEEP_BLUE)

    save_fig(fig, '15_parallel_coords_donut.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图16: 综合信息仪表盘 (Dashboard)                                  ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig16_dashboard():
    fig = plt.figure(figsize=(22, 14))
    gs = GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.35,
                  height_ratios=[1.2, 1, 0.8])

    # ── (0,0): 路网示意 ──
    ax_net = fig.add_subplot(gs[0, 0])
    ax_net.set_xlim(0, 1)
    ax_net.set_ylim(0, 1)
    ax_net.axis('off')
    ax_net.set_title('路网拓扑结构', fontsize=11, fontweight='bold', color=DEEP_BLUE)
    node_pos = {
        'O': (0.1, 0.75), 'A': (0.4, 0.75), 'B': (0.65, 0.6),
        'C': (0.4, 0.25), 'D': (0.85, 0.55), 'S': (0.5, 0.1),
    }
    for node, (x, y) in node_pos.items():
        ax_net.add_patch(Circle((x, y), 0.04, fc=DEEP_BLUE, ec='white', lw=2))
        ax_net.text(x, y, node, ha='center', va='center', fontsize=10,
                   fontweight='bold', color='white')
    conns = [('O','A'),('A','B'),('B','D'),('O','C'),('C','D'),('S','B')]
    for c1, c2 in conns:
        ax_net.annotate('', xy=node_pos[c2], xytext=node_pos[c1],
                       arrowprops=dict(arrowstyle='->', color='#888', lw=1.5))

    # ── (0,1): 拥堵占比环形 ──
    ax_donut = fig.add_subplot(gs[0, 1])
    total_congested = int(congestion_mask.sum())
    total_slots = len(EDGES) * TIME_PERIODS
    wedges, texts, autotexts = ax_donut.pie(
        [total_congested, total_slots - total_congested],
        labels=['拥堵\n时段', '畅通\n时段'],
        colors=['#E74C3C', '#2ECC71'],
        autopct='%1.1f%%', startangle=90,
        wedgeprops=dict(width=0.35, edgecolor='white', linewidth=2),
        textprops={'fontsize': 10, 'fontweight': 'bold'})
    for at in autotexts:
        at.set_fontweight('bold')
        at.set_fontsize(11)
        at.set_color('white')
    ax_donut.set_title(f'拥堵时段占比\n({total_congested}/{total_slots})',
                      fontsize=11, fontweight='bold', color=DEEP_BLUE)

    # ── (0,2): 各时段拥堵路段数趋势 ──
    ax_trend = fig.add_subplot(gs[0, 2])
    n_congested = [sum(congestion_mask[:, t]) for t in range(TIME_PERIODS)]
    ax_trend.plot(range(TIME_PERIODS), n_congested, 'o-', color='#E74C3C',
                 linewidth=3, markersize=12, markerfacecolor='white',
                 markeredgewidth=2.5)
    ax_trend.fill_between(range(TIME_PERIODS), n_congested, alpha=0.15, color='#E74C3C')
    for t, n in enumerate(n_congested):
        ax_trend.text(t, n + 0.15, str(n), ha='center', fontsize=12,
                     fontweight='bold', color='#E74C3C')
    ax_trend.set_xticks(range(TIME_PERIODS))
    ax_trend.set_xticklabels(PERIOD_LABELS, fontsize=10)
    ax_trend.set_ylabel('拥堵路段数', fontsize=10, fontweight='bold')
    ax_trend.set_ylim(0, len(EDGES) + 0.5)
    ax_trend.set_title('拥堵路段数变化趋势', fontsize=11, fontweight='bold', color=DEEP_BLUE)
    ax_trend.spines['top'].set_visible(False)
    ax_trend.spines['right'].set_visible(False)

    # ── (0,3): 各路段拥堵频率条形 ──
    ax_bar = fig.add_subplot(gs[0, 3])
    freq = np.array([sum(congestion_mask[i]) for i in range(len(EDGES))])
    bar_colors = ['#E74C3C' if f >= 2 else '#F39C12' if f >= 1 else '#2ECC71' for f in freq]
    bars = ax_bar.bar(range(len(EDGES)), freq, color=bar_colors, edgecolor='white', linewidth=2)
    for bar, f in zip(bars, freq):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   f'{f}', ha='center', fontsize=12, fontweight='bold', color=DEEP_BLUE)
    ax_bar.set_xticks(range(len(EDGES)))
    ax_bar.set_xticklabels([f'{e}' for e in EDGES], fontsize=10)
    ax_bar.set_title('各路段拥堵频次', fontsize=11, fontweight='bold', color=DEEP_BLUE)
    ax_bar.set_ylim(0, 5)
    ax_bar.spines['top'].set_visible(False)
    ax_bar.spines['right'].set_visible(False)

    # ── (1,0:2): 车流堆叠面积 ──
    ax_area = fig.add_subplot(gs[1, 0:2])
    ax_area.stackplot(range(TIME_PERIODS),
                     [total_on_road[i] for i in range(len(EDGES))],
                     labels=[f'{e} {ROAD_INFO[e]["name"]}' for e in EDGES],
                     colors=EDGE_COLOR_LIST, alpha=0.8)
    for i in range(len(EDGES)):
        ax_area.plot(range(TIME_PERIODS), total_on_road[i], color='white', linewidth=1, alpha=0.5)
    ax_area.set_xticks(range(TIME_PERIODS))
    ax_area.set_xticklabels(PERIOD_LABELS, fontsize=10)
    ax_area.set_ylabel('车辆数', fontsize=10, fontweight='bold')
    ax_area.set_title('各路段在路车辆堆叠面积图', fontsize=11, fontweight='bold', color=DEEP_BLUE)
    ax_area.legend(loc='upper left', fontsize=8, ncol=3)
    ax_area.spines['top'].set_visible(False)
    ax_area.spines['right'].set_visible(False)

    # ── (1,2): 主通道瓶颈对比 ──
    ax_bottleneck = fig.add_subplot(gs[1, 2])
    x = np.arange(TIME_PERIODS)
    w = 0.25
    cap_e2 = GREEN_TABLE[35]['E2']
    cap_e6 = GREEN_TABLE[35]['E6']
    ax_bottleneck.bar(x - w, in_flow['E2'], w, label='E2 进入', color='#E67E22', alpha=0.8)
    ax_bottleneck.bar(x, out_flow['E2'], w, label='E2 离开', color='#E74C3C', alpha=0.8)
    ax_bottleneck.bar(x + w, [in_flow['E6'][t] for t in range(TIME_PERIODS)], w,
                     label='E6 进入', color='#9B59B6', alpha=0.8)
    ax_bottleneck.axhline(cap_e2, color='#E67E22', linestyle='--', linewidth=1.5, alpha=0.7, label=f'E2 cap={cap_e2}')
    ax_bottleneck.axhline(cap_e6, color='#9B59B6', linestyle='--', linewidth=1.5, alpha=0.7, label=f'E6 cap={cap_e6}')
    ax_bottleneck.set_xticks(x)
    ax_bottleneck.set_xticklabels(PERIOD_LABELS, fontsize=9)
    ax_bottleneck.set_title('B点瓶颈流量分析', fontsize=11, fontweight='bold', color=DEEP_BLUE)
    ax_bottleneck.legend(fontsize=7)
    ax_bottleneck.spines['top'].set_visible(False)
    ax_bottleneck.spines['right'].set_visible(False)

    # ── (1,3): 绕行通道利用率 ──
    ax_detour = fig.add_subplot(gs[1, 3])
    e4_ratio = [in_flow['E4'][t] / (in_flow['E1'][t] + in_flow['E4'][t]) * 100
               for t in range(TIME_PERIODS)]
    ax_detour.bar(range(TIME_PERIODS), e4_ratio, color='#3498DB', alpha=0.75, edgecolor='white', lw=2)
    ax_detour.axhline(20, color='#E74C3C', linestyle='--', linewidth=1.5, alpha=0.7, label='设定绕行率20%')
    for t, r in enumerate(e4_ratio):
        ax_detour.text(t, r + 1, f'{r:.1f}%', ha='center', fontsize=11,
                      fontweight='bold', color=DEEP_BLUE)
    ax_detour.set_xticks(range(TIME_PERIODS))
    ax_detour.set_xticklabels(PERIOD_LABELS, fontsize=9)
    ax_detour.set_ylabel('绕行比例 (%)', fontsize=10)
    ax_detour.set_title('实际绕行分流比例', fontsize=11, fontweight='bold', color=DEEP_BLUE)
    ax_detour.legend(fontsize=8)
    ax_detour.spines['top'].set_visible(False)
    ax_detour.spines['right'].set_visible(False)

    # ── (2, 0:2): 拥堵传导文字 ──
    ax_text = fig.add_subplot(gs[2, 0:2])
    ax_text.axis('off')
    text_content = (
        '🔍 拥堵传导路径分析\n\n'
        '时段1: E1(O→A)进口流量过大(416辆), 超出通行能力 → E6(S→B)支路汇入拥挤\n'
        '时段2: E1输出涌入E2(A→B) → E2形成瓶颈(420辆进入, 仅315离开) → E6持续拥堵\n'
        '时段3: E2+E6输出同时涌入E3(B→D) → E3首次拥堵(502辆, 阈值320)\n'
        '时段4: 主通道全链条拥堵, E1/E2/E3/E6全部处于拥堵状态\n\n'
        '⚠ 核心矛盾: E2(五一广场瓶颈)通行能力315远小于上游E1的420, 系统无法消化高峰流量'
    )
    ax_text.text(0.02, 0.95, text_content, transform=ax_text.transAxes,
                fontsize=10, va='top', fontfamily='monospace', color=DEEP_BLUE,
                linespacing=1.6,
                bbox=dict(boxstyle='round,pad=0.8', facecolor='#F5F5F5', edgecolor='#ddd'))

    # ── (2,2): 各路段in/out差值 ──
    ax_diff = fig.add_subplot(gs[2, 2])
    net_change = np.zeros((len(EDGES), TIME_PERIODS))
    for i, e in enumerate(EDGES):
        net_change[i] = np.array(in_flow[e]) - np.array(out_flow[e])
    x_positions = np.arange(TIME_PERIODS)
    for i, e in enumerate(EDGES):
        ax_diff.plot(x_positions, net_change[i], 'o-', label=f'{e} {ROAD_INFO[e]["name"]}',
                    color=EDGE_COLORS[e], markersize=8, linewidth=2)
    ax_diff.axhline(0, color='black', linewidth=1)
    ax_diff.fill_between(x_positions, -300, 0, color='#2ECC71', alpha=0.05)
    ax_diff.fill_between(x_positions, 0, 300, color='#E74C3C', alpha=0.05)
    ax_diff.set_xticks(x_positions)
    ax_diff.set_xticklabels(PERIOD_LABELS, fontsize=9)
    ax_diff.set_title('净流入/流出差\n(+:积累  -:消化)', fontsize=10, fontweight='bold', color=DEEP_BLUE)
    ax_diff.legend(fontsize=6, ncol=2)
    ax_diff.spines['top'].set_visible(False)
    ax_diff.spines['right'].set_visible(False)

    # ── (2,3): 总结 ──
    ax_summary = fig.add_subplot(gs[2, 3])
    ax_summary.axis('off')
    summary = (
        '📊 关键指标\n\n'
        f'总车流量峰值: {total_on_road.sum(axis=0).max():.0f} 辆\n'
        f'拥堵路段比例: {total_congested}/{total_slots}\n'
        f'最大超出量: {excess.max():.0f} 辆\n'
        f'绕行通道利用率: <60%\n\n'
        '结论: 基准方案下\n'
        '主通道严重拥堵,\n'
        '绕行通道未充分利用'
    )
    ax_summary.text(0.1, 0.9, summary, transform=ax_summary.transAxes,
                   fontsize=10, va='top', fontweight='bold', color=DEEP_BLUE,
                   linespacing=1.8,
                   bbox=dict(boxstyle='round,pad=0.8', facecolor='#FFF8E1', edgecolor='#F39C12'))

    fig.suptitle(' 五一商圈交通运行状态综合仪表盘', fontsize=19,
                fontweight='bold', color=DEEP_BLUE, y=1.01,
                path_effects=[pe.withStroke(linewidth=4, foreground='white')])
    save_fig(fig, '16_dashboard.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图17: 弦图风格流量关系图                                         ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig17_chord_style():
    fig, ax = plt.subplots(figsize=(14, 12))

    n_edges = len(EDGES)
    angles = np.linspace(0, 2 * np.pi, n_edges, endpoint=False)
    radius = 3
    node_xy = {}
    for i, e in enumerate(EDGES):
        x = radius * np.cos(angles[i] - np.pi / 2)
        y = radius * np.sin(angles[i] - np.pi / 2)
        node_xy[e] = (x, y)

    ax.set_xlim(-radius - 1.5, radius + 1.5)
    ax.set_ylim(-radius - 1.5, radius + 1.5)
    ax.set_aspect('equal')
    ax.axis('off')

    connections = {
        ('E1', 'E2'): sum(in_flow['E2']),
        ('E2', 'E3'): sum(out_flow['E2']),
        ('E4', 'E5'): sum(out_flow['E4']),
        ('E5', 'E3'): sum(out_flow['E5']),
        ('E6', 'E3'): sum(out_flow['E6']),
    }

    max_flow = max(connections.values())
    for (e1, e2), flow in connections.items():
        x1, y1 = node_xy[e1]
        x2, y2 = node_xy[e2]

        t = np.linspace(0, 1, 50)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        mid_dist = np.sqrt(cx**2 + cy**2)
        if mid_dist > 0:
            bend = np.sign(np.cross([x1, y1], [x2, y2]))
            if bend == 0: bend = 1
            offset = 0.6 * bend
            perp_x = -cy / mid_dist * offset
            perp_y = cx / mid_dist * offset
        else:
            perp_x, perp_y = 0, 0

        curve_x = x1 + (x2 - x1) * t + perp_x * np.sin(np.pi * t)
        curve_y = y1 + (y2 - y1) * t + perp_y * np.sin(np.pi * t)

        lw = 1 + flow / max_flow * 12
        alpha = 0.4 + flow / max_flow * 0.5
        ax.plot(curve_x, curve_y, color=EDGE_COLORS[e1], linewidth=lw,
               alpha=alpha, solid_capstyle='round')
        ax.text(np.mean(curve_x), np.mean(curve_y), f'{flow:.0f}',
               fontsize=8, fontweight='bold', color=DEEP_BLUE,
               bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    for e, (x, y) in node_xy.items():
        i = EDGES.index(e)
        total_across_periods = sum(total_on_road[i])
        size = 0.3 + total_across_periods / 3000 * 1.0

        is_ever_congested = any(congestion_mask[i])
        fc = EDGE_COLORS[e]
        ec = '#DC2626' if is_ever_congested else DEEP_BLUE
        circle = Circle((x, y), size, facecolor=fc, edgecolor=ec,
                       linewidth=3 if is_ever_congested else 2, alpha=0.85, zorder=5)
        ax.add_patch(circle)
        ax.text(x, y, f'{e}\n{ROAD_INFO[e]["name"]}', ha='center', va='center',
               fontsize=7, fontweight='bold', color='white', zorder=6)

    ax.set_title('路段间流量关系弦图  —  线宽=累计流量, 红圈=曾发生拥堵',
                fontsize=15, fontweight='bold', color=DEEP_BLUE, pad=10)
    save_fig(fig, '17_chord_flow.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图18: 日晷风格环形时间序列图                                      ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig18_sundial_style():
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)

    n_periods = TIME_PERIODS
    angles = np.linspace(0, 2 * np.pi, n_periods, endpoint=False)
    width = 2 * np.pi / n_periods * 0.85

    bottom = np.zeros(n_periods)
    colors_period = ['#3498DB', '#2ECC71', '#F39C12', '#E74C3C']

    for i, e in enumerate(EDGES):
        vals = total_on_road[i]
        ax.bar(angles, vals, width=width, bottom=bottom,
              color=EDGE_COLORS[e], alpha=0.7, edgecolor='white', linewidth=1.5,
              label=f'{e} {ROAD_INFO[e]["name"]}')
        bottom += vals

    for i in range(n_periods):
        ax.text(angles[i], bottom[i] + 50, f'T{i+1}', ha='center', va='center',
               fontsize=12, fontweight='bold', color=DEEP_BLUE)

    ax.set_ylim(0, bottom.max() * 1.15)
    ax.set_yticks([])
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.05), fontsize=8)
    ax.set_title('日晷环形时序图  —  各时段路段车流累计分布', fontsize=15,
                fontweight='bold', color=DEEP_BLUE, pad=25)

    save_fig(fig, '18_sundial_radial_stack.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图19: 路段拥堵深度轮廓图 (等高线风格)                             ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig19_contour_depth():
    fig = plt.figure(figsize=(16, 8))

    x_smooth = np.linspace(0, TIME_PERIODS - 1, 100)
    y_smooth = np.arange(len(EDGES))
    X, Y = np.meshgrid(x_smooth, y_smooth)

    Z = np.zeros_like(X)
    for i in range(len(EDGES)):
        interp = interp1d(range(TIME_PERIODS), total_on_road[i], kind='cubic')
        Z[i, :] = interp(x_smooth)

    levels = [200, 280, 320, 400, 500, 600, 700, 800]
    ax = fig.add_subplot(111)

    contourf = ax.contourf(X, Y, Z, levels=levels, cmap='YlOrRd',
                           extend='max', alpha=0.85)
    contour = ax.contour(X, Y, Z, levels=levels, colors='white',
                        linewidths=0.8, alpha=0.6)
    ax.clabel(contour, inline=True, fontsize=8, fmt='%.0f')

    for i in range(len(EDGES)):
        for t in range(TIME_PERIODS):
            val = total_on_road[i, t]
            color = 'white' if val > 400 else DEEP_BLUE
            ax.text(t, i, f'{val:.0f}', ha='center', va='center',
                   fontsize=10, fontweight='bold', color=color)

    ax.set_xlabel('时段', fontsize=13, fontweight='bold')
    ax.set_ylabel('路段', fontsize=13, fontweight='bold')
    ax.set_yticks(range(len(EDGES)))
    ax.set_yticklabels([f'{e} ({ROAD_INFO[e]["name"]})' for e in EDGES], fontsize=10)
    ax.set_xticks(range(TIME_PERIODS))
    ax.set_xticklabels(PERIOD_LABELS, fontsize=11)
    ax.set_title('拥堵深度等高线图  —  在路车辆数空间分布 (越红=越拥堵)',
                fontsize=15, fontweight='bold', color=DEEP_BLUE, pad=15)
    plt.colorbar(contourf, ax=ax, shrink=0.8, pad=0.02, label='在路车辆数 (辆)')

    save_fig(fig, '19_contour_depth.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  图20: 分区对比矩阵图 (Faceted Grid)                               ║
# ╚══════════════════════════════════════════════════════════════════╝

def fig20_faceted_grid():
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for idx, e in enumerate(EDGES):
        ax = axes[idx]
        vals = total_on_road[idx]
        ref = ROAD_INFO[e]['congestion_ref']
        cap = FIXED_CAPACITY[e] if e in FIXED_CAPACITY else GREEN_TABLE[35][e]

        t_vals = np.array(range(TIME_PERIODS))
        ax.fill_between(t_vals, 0, vals, color=EDGE_COLORS[e], alpha=0.2)
        ax.plot(t_vals, vals, 'o-', color=EDGE_COLORS[e], linewidth=3, markersize=12,
               markerfacecolor='white', markeredgewidth=2.5)

        ax.axhline(ref, color='#DC2626', linestyle='--', linewidth=1.5, alpha=0.7, label=f'拥堵阈值 {ref}')
        ax.axhline(cap, color='#F39C12', linestyle=':', linewidth=1.5, alpha=0.7, label=f'通行能力 {cap}')

        for t in range(TIME_PERIODS):
            if vals[t] > ref:
                ax.scatter([t], [vals[t]], s=250, c='none', edgecolors='#DC2626',
                          linewidth=3, zorder=10)
            ax.annotate(f'{vals[t]:.0f}', (t, vals[t]),
                       textcoords='offset points', xytext=(0, 12),
                       ha='center', fontsize=10, fontweight='bold',
                       color='#DC2626' if vals[t] > ref else DEEP_BLUE)

        ax.set_title(f'{e} ({ROAD_INFO[e]["name"]})  ', fontsize=12,
                    fontweight='bold', color='#DC2626' if any(congestion_mask[idx]) else DEEP_BLUE,
                    loc='center')
        ax.set_xticks(range(TIME_PERIODS))
        ax.set_xticklabels(PERIOD_LABELS, fontsize=8)
        ax.legend(fontsize=7, loc='upper left')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(alpha=0.3, linestyle='--')

        if any(congestion_mask[idx]):
            for spine in ax.spines.values():
                spine.set_color('#DC2626')
                spine.set_linewidth(2)

    fig.suptitle('分区对比矩阵  —  各路段时间序列独立分析 (红框=发生拥堵)',
                fontsize=16, fontweight='bold', color=DEEP_BLUE, y=1.01)
    save_fig(fig, '20_faceted_grid.png')


# ╔══════════════════════════════════════════════════════════════════╗
# ║  主函数                                                           ║
# ╚══════════════════════════════════════════════════════════════════╝

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("  问题一可视化 — 生成 20 张高质量图表")
    print("  方案: 20%绕行 + 35s主通道绿灯")
    print("=" * 70 + "\n")

    functions = [
        ('图1: 桑基流量流向图', fig1_sankey_flow),
        ('图2: 三维柱状图', fig2_3d_bar),
        ('图3: 拥堵热力图矩阵', fig3_heatmap),
        ('图4: 环形极坐标柱状图', fig4_circular_bar),
        ('图5: 雷达对比图', fig5_radar_chart),
        ('图6: 堆叠面积流图', fig6_streamgraph),
        ('图7: 气泡时间线图', fig7_bubble_timeline),
        ('图8: 路段走廊级联图', fig8_cascade_corridor),
        ('图9: 路网拓扑演化图', fig9_network_graph),
        ('图10: 哑铃对比图', fig10_dumbbell),
        ('图11: 瀑布分解图', fig11_waterfall),
        ('图12: 山脊密度图', fig12_ridgeline),
        ('图13: 地平线带状图', fig13_horizon_chart),
        ('图14: 拥堵传导甘特图', fig14_congestion_propagation),
        ('图15: 平行坐标+环形图', fig15_parallel_coordinates),
        ('图16: 综合信息仪表盘', fig16_dashboard),
        ('图17: 弦图流量关系图', fig17_chord_style),
        ('图18: 日晷环形时序图', fig18_sundial_style),
        ('图19: 拥堵深度等高线图', fig19_contour_depth),
        ('图20: 分区对比矩阵图', fig20_faceted_grid),
    ]

    for name, func in functions:
        try:
            print(f'  ▶ 绘制 {name}...')
            func()
        except Exception as exc:
            print(f'  ✗ {name} 生成失败: {exc}')

    print(f'\n{"=" * 70}')
    print(f'  所有图表已保存至: {OUTPUT_DIR}')
    print(f'{"=" * 70}\n')
