# -*- coding: utf-8 -*-
"""
问题二可视化 (论文版) — 精选 3 张图
========================================
图1: 16方案碳排放热力图面板 (总排放 + 排队占比 + 拥堵次数)
图2: 路段×时段排放贡献龙卷风图
图3: 最优/最劣 vs 基准方案的排放分解瀑布图

直接运行此文件即可生成 3 张图到脚本所在目录。
"""

import os
import platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

# ============================================================
# 字体自动设置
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
# 题目基础数据 + 仿真函数
# ============================================================
TIME_PERIODS = 4
EDGES = ['E1', 'E2', 'E3', 'E4', 'E5', 'E6']
O_ENTRY = [520, 640, 610, 500]
S_ENTRY = [180, 220, 210, 170]
ROAD_INFO = {
    'E1': {'name': 'O→A', 'length_km': 0.8, 'congestion_ref': 300,
           'free_speed': 55, 'min_speed': 10},
    'E2': {'name': 'A→B', 'length_km': 0.7, 'congestion_ref': 280,
           'free_speed': 50, 'min_speed': 10},
    'E3': {'name': 'B→D', 'length_km': 0.9, 'congestion_ref': 320,
           'free_speed': 55, 'min_speed': 10},
    'E4': {'name': 'O→C', 'length_km': 1.5, 'congestion_ref': 220,
           'free_speed': 45, 'min_speed': 8},
    'E5': {'name': 'C→D', 'length_km': 1.4, 'congestion_ref': 240,
           'free_speed': 45, 'min_speed': 8},
    'E6': {'name': 'S→B', 'length_km': 0.5, 'congestion_ref': 180,
           'free_speed': 40, 'min_speed': 8},
}
FIXED_CAPACITY = {'E1': 420, 'E3': 500, 'E4': 210, 'E5': 260}
INITIAL_VEHICLES = {'E1': 60, 'E2': 80, 'E3': 40, 'E4': 20, 'E5': 30, 'E6': 30}
GREEN_TABLE = {25: {'E2': 225, 'E6': 262}, 30: {'E2': 270, 'E6': 225},
               35: {'E2': 315, 'E6': 187}, 40: {'E2': 360, 'E6': 150}}
PREDECESSORS = {'E1': [], 'E2': ['E1'], 'E3': ['E2', 'E6'],
                'E4': [], 'E5': ['E4'], 'E6': []}
DETOUR_OPTIONS = [0.10, 0.20, 0.30, 0.40]
GREEN_OPTIONS = [25, 30, 35, 40]

# 排放参数
EMISSION_BINS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50)]
EMISSION_VALUES = [330, 260, 210, 180, 170]
EMISSION_ABOVE_50 = 185
IDLE_EMISSION_RATE = 2.5
PERIOD_MINUTES = 5
ETA = {'E1': 0.45, 'E2': 0.35, 'E3': 0.45,
       'E4': 0.35, 'E5': 0.35, 'E6': 0.35}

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
    in_flow = {e: [0]*TIME_PERIODS for e in EDGES}
    now_flow = {e: [0]*TIME_PERIODS for e in EDGES}
    out_flow = {e: [0]*TIME_PERIODS for e in EDGES}
    for t in range(TIME_PERIODS):
        if t == 0:
            for e in EDGES:
                now_flow[e][t] = INITIAL_VEHICLES[e]
        else:
            for e in EDGES:
                now_flow[e][t] = now_flow[e][t-1] + in_flow[e][t-1] - out_flow[e][t-1]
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
        for e in EDGES:
            cap = get_capacity(e, green_time)
            out_flow[e][t] = min(cap, now_flow[e][t] + in_flow[e][t])
    return {'in_flow': in_flow, 'now_flow': now_flow, 'out_flow': out_flow}


def compute_speed(edge, n, green_time):
    cap = get_capacity(edge, green_time)
    ref = ROAD_INFO[edge]['congestion_ref']
    N = min(cap, ref)
    eta = ETA[edge]
    n_free = eta * N
    v_free = ROAD_INFO[edge]['free_speed']
    v_min = ROAD_INFO[edge]['min_speed']
    if n <= n_free:
        return v_free
    elif n >= N:
        return v_min
    return v_free - (v_free - v_min) * (n - n_free) / (N - n_free)


def emission_factor(v):
    for (lo, hi), val in zip(EMISSION_BINS, EMISSION_VALUES):
        if lo <= v < hi:
            return val
    if v >= 50:
        return EMISSION_ABOVE_50
    return EMISSION_VALUES[0]


def compute_emissions(detour_ratio, green_time):
    r = simulate(detour_ratio, green_time)
    travel = 0.0
    queue = 0.0
    by_period = [0.0] * TIME_PERIODS
    by_edge_period = {e: [0.0]*TIME_PERIODS for e in EDGES}
    travel_by_edge = {e: 0.0 for e in EDGES}
    queue_by_edge = {e: 0.0 for e in EDGES}
    for e in EDGES:
        L = ROAD_INFO[e]['length_km']
        for t in range(TIME_PERIODS):
            n = r['now_flow'][e][t] + r['in_flow'][e][t]
            out = r['out_flow'][e][t]
            v = compute_speed(e, n, green_time)
            ef = emission_factor(v)
            t_e = out * ef * L
            q_e = max(0, n - out) * IDLE_EMISSION_RATE * PERIOD_MINUTES
            travel += t_e
            queue += q_e
            travel_by_edge[e] += t_e
            queue_by_edge[e] += q_e
            by_period[t] += t_e + q_e
            by_edge_period[e][t] = t_e + q_e
    total = travel + queue
    n_cong = 0
    for e in EDGES:
        ref = ROAD_INFO[e]['congestion_ref']
        for t in range(TIME_PERIODS):
            if r['now_flow'][e][t] + r['in_flow'][e][t] > ref:
                n_cong += 1
    return {
        'total': total, 'travel': travel, 'queue': queue,
        'by_period': by_period, 'by_edge_period': by_edge_period,
        'travel_by_edge': travel_by_edge, 'queue_by_edge': queue_by_edge,
        'n_congested': n_cong,
    }


# ── 预计算所有16种方案 ──
all_em = {}
for dr in DETOUR_OPTIONS:
    for gt in GREEN_OPTIONS:
        all_em[(dr, gt)] = compute_emissions(dr, gt)
EM_BASELINE = all_em[(0.20, 35)]
EM_BEST = all_em[(0.10, 25)]
EM_WORST = all_em[(0.40, 35)]


def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  ✓ {name}')


# ============================================================
# 图 1: 16方案碳排放热力图面板 (总排放 + 排队占比 + 拥堵时段)
# ============================================================
def fig1_scheme_panel():
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    # 构造 4x4 矩阵 (行=绕行 10/20/30/40, 列=绿灯 25/30/35/40)
    total_mat = np.zeros((4, 4))
    queue_pct_mat = np.zeros((4, 4))
    cong_mat = np.zeros((4, 4))
    for i, dr in enumerate(DETOUR_OPTIONS):
        for j, gt in enumerate(GREEN_OPTIONS):
            em = all_em[(dr, gt)]
            total_mat[i, j] = em['total'] / 1000  # kg
            queue_pct_mat[i, j] = em['queue'] / em['total'] * 100
            cong_mat[i, j] = em['n_congested']

    x_labels = [f'{g}s' for g in GREEN_OPTIONS]
    y_labels = [f'{int(d*100)}%' for d in DETOUR_OPTIONS]

    cmap_red = LinearSegmentedColormap.from_list(
        'reds', ['#FEF9F4', '#FED8B1', '#FD8D3C', '#E31A1C', '#67000D'])

    # (a) 总排放
    ax = axes[0]
    im = ax.imshow(total_mat, cmap=cmap_red, aspect='auto')
    for i in range(4):
        for j in range(4):
            v = total_mat[i, j]
            color = 'white' if v > 1300 else '#1B2631'
            ax.text(j, i, f'{v:.1f}', ha='center', va='center',
                    fontsize=12, fontweight='bold', color=color)
    # 标注最优 (10%,25s) = (0,0)
    ax.add_patch(plt.Rectangle((-0.48, -0.48), 0.96, 0.96,
                                fill=False, edgecolor='#2ECC71', lw=3))
    ax.text(0, -0.65, '★最优', ha='center', va='top',
            fontsize=10, color='#27AE60', fontweight='bold')
    # 标注基准 (20%,35s) = (1,2)
    ax.add_patch(plt.Rectangle((1.52, 0.52), 0.96, 0.96,
                                fill=False, edgecolor='#3498DB', lw=2.5,
                                linestyle='--'))
    # 标注最劣 (40%,35s) = (3,2)
    ax.add_patch(plt.Rectangle((1.52, 2.52), 0.96, 0.96,
                                fill=False, edgecolor='#C0392B', lw=3))
    ax.text(2.6, 3.0, '▲最劣', ha='left', va='center',
            fontsize=10, color='#C0392B', fontweight='bold')
    ax.set_xticks(range(4)); ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_yticks(range(4)); ax.set_yticklabels(y_labels, fontsize=11)
    ax.set_xlabel('主通道绿灯时长', fontsize=11)
    ax.set_ylabel('绕行比例', fontsize=11)
    ax.set_title('(a)  总碳排放 (kg)', fontsize=13, fontweight='bold', pad=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    # (b) 排队占比
    ax = axes[1]
    im = ax.imshow(queue_pct_mat, cmap=cmap_red, aspect='auto', vmin=0, vmax=5)
    for i in range(4):
        for j in range(4):
            v = queue_pct_mat[i, j]
            color = 'white' if v > 2.0 else '#1B2631'
            ax.text(j, i, f'{v:.1f}%', ha='center', va='center',
                    fontsize=11.5, fontweight='bold', color=color)
    ax.set_xticks(range(4)); ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_yticks(range(4)); ax.set_yticklabels(y_labels, fontsize=11)
    ax.set_xlabel('主通道绿灯时长', fontsize=11)
    ax.set_title('(b)  排队排放占比 (%)', fontsize=13, fontweight='bold', pad=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    # (c) 拥堵时段数
    ax = axes[2]
    im = ax.imshow(cong_mat, cmap=cmap_red, aspect='auto', vmin=0, vmax=24)
    for i in range(4):
        for j in range(4):
            v = cong_mat[i, j]
            color = 'white' if v > 14 else '#1B2631'
            ax.text(j, i, f'{int(v)}/24', ha='center', va='center',
                    fontsize=11.5, fontweight='bold', color=color)
    ax.set_xticks(range(4)); ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_yticks(range(4)); ax.set_yticklabels(y_labels, fontsize=11)
    ax.set_xlabel('主通道绿灯时长', fontsize=11)
    ax.set_title('(c)  拥堵时段数 (满分 24)', fontsize=13, fontweight='bold', pad=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.suptitle('图  16 种 (β, g) 组合方案的综合表现对比',
                 fontsize=15, fontweight='bold', y=1.02)
    save_fig(fig, '01_scheme_panel.png')


# ============================================================
# 图 2: 路段×时段排放贡献龙卷风图
# ============================================================
def fig2_tornado_emission():
    # 准备数据:24 个 (路段, 时段) 组合的排放
    contribs = []
    for e in EDGES:
        for t in range(TIME_PERIODS):
            contribs.append({
                'label': f'{e} T{t+1}',
                'edge': e,
                'value': EM_BASELINE['by_edge_period'][e][t],
            })
    # 按排放降序排列
    contribs.sort(key=lambda x: x['value'], reverse=True)
    total = EM_BASELINE['total']

    fig, ax = plt.subplots(figsize=(14, 9))
    y = np.arange(len(contribs))
    values = [c['value'] for c in contribs]
    colors = [EDGE_COLORS[c['edge']] for c in contribs]
    labels = [c['label'] for c in contribs]

    bars = ax.barh(y, values, color=colors, edgecolor='black',
                   linewidth=0.6, alpha=0.92)
    for i, (bar, v) in enumerate(zip(bars, values)):
        pct = v / total * 100
        ax.text(v + total*0.008, i,
                f'{v:.0f} g  ({pct:.1f}%)',
                va='center', fontsize=9.5, fontweight='bold')

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('碳排放 (g)', fontsize=12)
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_title('图  路段-时段碳排放贡献排名  (基准方案, 共 24 项)',
                 fontsize=14, fontweight='bold', pad=12)
    ax.grid(True, axis='x', linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)

    # 图例
    legend_elems = [Patch(facecolor=EDGE_COLORS[e],
                          label=f'{e}  {ROAD_INFO[e]["name"]}') for e in EDGES]
    ax.legend(handles=legend_elems, loc='lower right',
              fontsize=10, framealpha=0.95, ncol=2)

    # 总排放标注
    ax.text(0.98, 0.02,
            f'基准方案总排放\n{total/1000:.2f} kg',
            transform=ax.transAxes,
            ha='right', va='bottom',
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.5", fc='#FEF9E7',
                      ec='#B7950B', lw=1.2))

    save_fig(fig, '02_emission_tornado.png')


# ============================================================
# 图 3: 排放分解瀑布图  (最优 vs 基准 vs 最劣)
# ============================================================
def fig3_waterfall():
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # (a) 基准 → 最优 (减排路径)
    ax = axes[0]
    base = EM_BASELINE['total'] / 1000
    diffs_by_edge = []
    for e in EDGES:
        d = (EM_BEST['travel_by_edge'][e] + EM_BEST['queue_by_edge'][e] -
             EM_BASELINE['travel_by_edge'][e] - EM_BASELINE['queue_by_edge'][e]) / 1000
        diffs_by_edge.append((e, d))
    diffs_by_edge.sort(key=lambda x: x[1])  # 减少多的在前

    cur = base
    xs = [0]
    heights = [base]
    colors_w = ['#3498DB']
    labels_w = ['基准']
    for e, d in diffs_by_edge:
        xs.append(len(xs))
        new_val = cur + d
        if d < 0:
            heights.append(-d)  # 高度为正
            colors_w.append('#2ECC71')
        else:
            heights.append(d)
            colors_w.append('#E74C3C')
        labels_w.append(f'{e}\n{"-" if d<0 else "+"}{abs(d):.1f}')
        cur = new_val
    xs.append(len(xs))
    heights.append(cur)
    colors_w.append('#27AE60')
    labels_w.append(f'最优\n{cur:.1f}')

    # 画
    bottom = 0
    for i, (h, c, lab) in enumerate(zip(heights, colors_w, labels_w)):
        if i == 0 or i == len(heights) - 1:
            ax.bar(i, h, color=c, edgecolor='black', linewidth=0.8)
            ax.text(i, h + 15, f'{h:.1f}', ha='center', va='bottom',
                    fontsize=11, fontweight='bold', color=c)
        else:
            # 浮动条
            if colors_w[i] == '#2ECC71':
                # 减少
                bot = cur if i == len(heights)-1 else heights[i-1] if i==1 else None
                # 简化:重新计算累计
                pass

    # 重新简化绘制:连接折线 + 条形
    ax.clear()
    accum = [base]
    for _, d in diffs_by_edge:
        accum.append(accum[-1] + d)
    final = accum[-1]

    width = 0.6
    # 起点
    ax.bar(0, base, width, color='#3498DB',
           edgecolor='black', linewidth=0.8, label='基准')
    ax.text(0, base + 20, f'{base:.1f}', ha='center', va='bottom',
            fontsize=11.5, fontweight='bold')

    # 中间变化条
    for i, (e, d) in enumerate(diffs_by_edge):
        prev = accum[i]
        cur_val = accum[i+1]
        bottom = min(prev, cur_val)
        height = abs(d)
        c = '#2ECC71' if d < 0 else '#E74C3C'
        ax.bar(i+1, height, width, bottom=bottom,
               color=c, edgecolor='black', linewidth=0.8)
        sign = '-' if d < 0 else '+'
        ax.text(i+1, bottom + height + 8, f'{sign}{abs(d):.1f}',
                ha='center', va='bottom', fontsize=10,
                fontweight='bold', color=c)
        # 连接线
        ax.plot([i+0.5*width-0.05, i+1-0.5*width+0.05],
                [prev, prev], color='gray', lw=0.8, linestyle=':')

    # 终点
    last_idx = len(diffs_by_edge) + 1
    ax.bar(last_idx, final, width, color='#27AE60',
           edgecolor='black', linewidth=0.8, label='最优')
    ax.text(last_idx, final + 20, f'{final:.1f}',
            ha='center', va='bottom', fontsize=11.5,
            fontweight='bold', color='#27AE60')

    ax.axhline(base, color='#3498DB', linestyle=':', lw=1, alpha=0.6)
    ax.axhline(final, color='#27AE60', linestyle=':', lw=1, alpha=0.6)

    x_labels_a = ['基准\n20%/35s'] + [e for e, _ in diffs_by_edge] + \
                 ['最优\n10%/25s']
    ax.set_xticks(range(last_idx + 1))
    ax.set_xticklabels(x_labels_a, fontsize=10)
    ax.set_ylabel('累计排放 (kg)', fontsize=11)
    ax.set_ylim(0, base * 1.1)
    delta = final - base
    ax.set_title(f'(a)  基准 → 最优 (10%/25s)\n'
                 f'减排 {-delta:.1f} kg ({delta/base*100:+.1f}%)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax.set_axisbelow(True)

    # (b) 基准 → 最劣 (恶化路径)
    ax = axes[1]
    diffs_by_edge2 = []
    for e in EDGES:
        d = (EM_WORST['travel_by_edge'][e] + EM_WORST['queue_by_edge'][e] -
             EM_BASELINE['travel_by_edge'][e] - EM_BASELINE['queue_by_edge'][e]) / 1000
        diffs_by_edge2.append((e, d))
    diffs_by_edge2.sort(key=lambda x: -x[1])  # 增加多的在前

    accum = [base]
    for _, d in diffs_by_edge2:
        accum.append(accum[-1] + d)
    final = accum[-1]

    ax.bar(0, base, width, color='#3498DB',
           edgecolor='black', linewidth=0.8, label='基准')
    ax.text(0, base + 20, f'{base:.1f}', ha='center', va='bottom',
            fontsize=11.5, fontweight='bold')

    for i, (e, d) in enumerate(diffs_by_edge2):
        prev = accum[i]
        cur_val = accum[i+1]
        bottom = min(prev, cur_val)
        height = abs(d)
        c = '#E74C3C' if d > 0 else '#2ECC71'
        ax.bar(i+1, height, width, bottom=bottom,
               color=c, edgecolor='black', linewidth=0.8)
        sign = '+' if d > 0 else '-'
        ax.text(i+1, bottom + height + 8, f'{sign}{abs(d):.1f}',
                ha='center', va='bottom', fontsize=10,
                fontweight='bold', color=c)

    last_idx = len(diffs_by_edge2) + 1
    ax.bar(last_idx, final, width, color='#C0392B',
           edgecolor='black', linewidth=0.8, label='最劣')
    ax.text(last_idx, final + 20, f'{final:.1f}',
            ha='center', va='bottom', fontsize=11.5,
            fontweight='bold', color='#C0392B')

    ax.axhline(base, color='#3498DB', linestyle=':', lw=1, alpha=0.6)
    ax.axhline(final, color='#C0392B', linestyle=':', lw=1, alpha=0.6)

    x_labels_b = ['基准\n20%/35s'] + [e for e, _ in diffs_by_edge2] + \
                 ['最劣\n40%/35s']
    ax.set_xticks(range(last_idx + 1))
    ax.set_xticklabels(x_labels_b, fontsize=10)
    ax.set_ylabel('累计排放 (kg)', fontsize=11)
    ax.set_ylim(0, final * 1.1)
    delta = final - base
    ax.set_title(f'(b)  基准 → 最劣 (40%/35s)\n'
                 f'增排 {delta:.1f} kg ({delta/base*100:+.1f}%)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax.set_axisbelow(True)

    # 共用图例
    legend_elems = [
        Patch(facecolor='#3498DB', label='基准方案'),
        Patch(facecolor='#2ECC71', label='减排贡献'),
        Patch(facecolor='#E74C3C', label='增排贡献'),
        Patch(facecolor='#27AE60', label='最优终点'),
        Patch(facecolor='#C0392B', label='最劣终点'),
    ]
    fig.legend(handles=legend_elems, loc='upper center',
               ncol=5, fontsize=10, framealpha=0.95,
               bbox_to_anchor=(0.5, 0.02))

    fig.suptitle('图  各路段对总排放变化的贡献分解  (瀑布图)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig(fig, '03_emission_waterfall.png')


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    print('=' * 60)
    print('  问题二可视化 (论文版)  —  生成 3 张精选图')
    print('=' * 60)
    print(f'  基准 (20%/35s) 排放: {EM_BASELINE["total"]/1000:.2f} kg')
    print(f'  最优 (10%/25s) 排放: {EM_BEST["total"]/1000:.2f} kg '
          f'({(EM_BEST["total"]-EM_BASELINE["total"])/EM_BASELINE["total"]*100:+.1f}%)')
    print(f'  最劣 (40%/35s) 排放: {EM_WORST["total"]/1000:.2f} kg '
          f'({(EM_WORST["total"]-EM_BASELINE["total"])/EM_BASELINE["total"]*100:+.1f}%)')
    print()
    fig1_scheme_panel()
    fig2_tornado_emission()
    fig3_waterfall()
    print(f'\n  全部完成! 输出目录: {OUTPUT_DIR}')