# -*- coding: utf-8 -*-
"""
2026 湖南师大数学建模 A 题 —— 论文配图生成脚本
生成图1~图5,基于基准方案 (β=20%, g=35s) 的递推结果
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Rectangle
import numpy as np
import platform
import matplotlib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ====================================================================
# 0. 中文字体设置 (跨平台)
# ====================================================================
def setup_chinese_font():
    system = platform.system()
    if system == 'Windows':
        candidates = ['Microsoft YaHei', 'SimHei', 'KaiTi']
    elif system == 'Darwin':  # macOS
        candidates = ['PingFang SC', 'Heiti SC', 'Songti SC', 'STHeiti']
    else:  # Linux
        candidates = ['WenQuanYi Zen Hei', 'Noto Sans CJK SC',
                      'Source Han Sans SC', 'AR PL UMing CN', 'DejaVu Sans']
    from matplotlib.font_manager import findfont, FontProperties
    for name in candidates:
        try:
            fp = FontProperties(family=name)
            if findfont(fp, fallback_to_default=False):
                plt.rcParams['font.sans-serif'] = [name] + candidates
                plt.rcParams['axes.unicode_minus'] = False
                print(f"使用中文字体: {name}")
                return name
        except Exception:
            continue
    plt.rcParams['axes.unicode_minus'] = False
    print("警告: 未找到中文字体,中文可能显示为方块")
    return None

setup_chinese_font()

# 全局美化
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['savefig.dpi'] = 200
plt.rcParams['savefig.bbox'] = 'tight'

# ====================================================================
# 1. 题目数据 + 基准方案递推 (为图2、3、5提供数据)
# ====================================================================
# 路段参数 (表4、表5、表6)
seg_length     = {1: 0.8, 2: 0.7, 3: 0.9, 4: 1.5, 5: 1.4, 6: 0.5}
seg_ref_jam    = {1: 300, 2: 280, 3: 320, 4: 220, 5: 240, 6: 180}   # 拥堵参考车辆数
seg_capacity   = {1: 420, 3: 500, 4: 210, 5: 260}                    # 固定容量
seg_init       = {1: 60, 2: 80, 3: 40, 4: 20, 5: 30, 6: 30}          # 初始滞留

# B 点信号灯配时 -> (路段2容量, 路段6容量)
signal_cap = {25: (225, 262), 30: (270, 225), 35: (315, 187), 40: (360, 150)}

# 需求 (表3)
demand_O = [520, 640, 610, 500]
demand_S = [180, 220, 210, 170]

def simulate(beta_list, g_list):
    """守恒方程逐段递推,返回每路段每时段末车辆数。
       规则:每路段流出量 = min(N(t-1) + q_in, 容量);
             B 点二路汇一:若 q2_out + q6_out > C_3,按比例缩减;
             D 为吸收节点,路段 3、5 流出后即离开系统。
       返回: N (路段车辆数), qin (每路段每时段流入量)
    """
    N = {i: [seg_init[i]] for i in range(1, 7)}  # N[i][t] 表示 t 时段末
    qin = {i: [] for i in range(1, 7)}  # qin[i][t] 表示时段 t 流入量
    T = len(beta_list)
    for t in range(T):
        beta = beta_list[t]
        g    = g_list[t]
        c2, c6 = signal_cap[g]

        # O 点 / S 点本时段输入
        q1_in = (1 - beta) * demand_O[t]
        q4_in = beta * demand_O[t]
        q6_in = demand_S[t]

        # 路段 1、4:流出 = min(滞留+流入, 容量)
        q1_out = min(N[1][-1] + q1_in, seg_capacity[1])
        q4_out = min(N[4][-1] + q4_in, seg_capacity[4])

        # 路段 2、6 流入来自上游
        q2_in = q1_out
        # q6_in 已直接给出
        # 路段 2、6 请求流出 (信号灯容量限制)
        q2_req = min(N[2][-1] + q2_in, c2)
        q6_req = min(N[6][-1] + q6_in, c6)

        # B 点冲突:路段 3 容量 C_3 同时承接二者
        total_to_3 = q2_req + q6_req
        if total_to_3 > seg_capacity[3]:
            factor = seg_capacity[3] / total_to_3
            q2_out = q2_req * factor
            q6_out = q6_req * factor
        else:
            q2_out = q2_req
            q6_out = q6_req

        # 路段 3、5 流入 / 流出 (D 是吸收节点,流出即离开)
        q3_in  = q2_out + q6_out
        q5_in  = q4_out
        q3_out = min(N[3][-1] + q3_in, seg_capacity[3])
        q5_out = min(N[5][-1] + q5_in, seg_capacity[5])

        # 记录各路段流入量
        qin[1].append(q1_in)
        qin[2].append(q2_in)
        qin[3].append(q3_in)
        qin[4].append(q4_in)
        qin[5].append(q5_in)
        qin[6].append(q6_in)

        # 更新各路段车辆数
        N[1].append(N[1][-1] + q1_in - q1_out)
        N[2].append(N[2][-1] + q2_in - q2_out)
        N[3].append(N[3][-1] + q3_in - q3_out)
        N[4].append(N[4][-1] + q4_in - q4_out)
        N[5].append(N[5][-1] + q5_in - q5_out)
        N[6].append(N[6][-1] + q6_in - q6_out)
    return N, qin

# 基准方案:每时段 β=20%, g=35s
N_base, qin_base = simulate([0.20]*4, [35]*4)
# N_base[i] = [初始, t1末, t2末, t3末, t4末],我们用 t1~t4 末
veh_count = np.array([[N_base[i][t] for t in range(1, 5)] for i in range(1, 7)])
# veh_count[i-1, t-1] = 路段 i 在 t 时段末的车辆数

# 饱和度 V/C = N / N_ref
ref_arr = np.array([seg_ref_jam[i] for i in range(1, 7)]).reshape(-1, 1)
saturation = veh_count / ref_arr

# 时段通行量: Vi(t) = N_i(t-1) + q_i^in(t)
V_flow = np.zeros((6, 4))
for i in range(1, 7):
    for t in range(4):
        V_flow[i-1, t] = N_base[i][t] + qin_base[i][t]
# N_base[i][t] 是 t 时段前的车辆数 (即 N_i(t-1))
# qin_base[i][t] 是 t 时段的流入量 (index 0-based)

# 通行饱和度: SiV = Vi / N_i^ref
saturation_V = V_flow / ref_arr

print("\n基准方案下各路段车辆数 (行=路段1~6, 列=时段1~4):")
print(np.round(veh_count, 1))
print("\n饱和度 V/C (末段滞留):")
print(np.round(saturation, 2))
print("\n时段通行量 Vi(t):")
print(np.round(V_flow, 1))
print("\n通行饱和度 SiV:")
print(np.round(saturation_V, 2))

# 统一配色:主通道(暖色),绕行(冷色),支路(绿色)
COLOR_MAIN   = '#E74C3C'   # 路段 1,2,3 主通道(红/橙系)
COLOR_DETOUR = '#3498DB'   # 路段 4,5 绕行(蓝)
COLOR_SIDE   = '#27AE60'   # 路段 6 支路(绿)
SEG_COLORS = {
    1: '#F39C12',  # 主通道-O→A
    2: '#E74C3C',  # 主通道-A→B (瓶颈,最显眼的红)
    3: '#C0392B',  # 主通道-B→D
    4: '#5DADE2',  # 绕行-O→C
    5: '#3498DB',  # 绕行-C→D
    6: '#27AE60',  # 支路-S→B
}
SEG_LABELS = {
    1: '路段1: O→A',
    2: '路段2: A→B (主瓶颈)',
    3: '路段3: B→D',
    4: '路段4: O→C',
    5: '路段5: C→D',
    6: '路段6: S→B',
}

# ====================================================================
# 图 1: 简化交通网络拓扑结构
# ====================================================================
def plot_fig1_topology():
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8.5)
    ax.axis('off')

    # 节点坐标
    nodes = {
        'O': (1.0, 4.5),
        'A': (4.5, 6.0),
        'B': (8.0, 6.0),
        'C': (6.0, 2.0),
        'D': (11.5, 4.5),
        'S': (8.0, 0.8),
    }
    node_colors = {
        'O': '#34495E', 'A': '#34495E', 'D': '#34495E',
        'B': '#C0392B', 'C': '#2980B9', 'S': '#27AE60',
    }
    node_desc = {
        'O': '河西入口', 'A': '橘子洲大桥', 'B': '五一广场(瓶颈)',
        'C': '外围绕行节点', 'D': '商圈核心区', 'S': '支路入口',
    }
    # 画节点
    for name, (x, y) in nodes.items():
        circ = Circle((x, y), 0.42, facecolor=node_colors[name],
                      edgecolor='black', linewidth=1.8, zorder=5)
        ax.add_patch(circ)
        ax.text(x, y, name, ha='center', va='center',
                fontsize=18, fontweight='bold', color='white', zorder=6)
        # 节点说明:放在节点斜下/斜上,避开箭头
        if name == 'O':
            ax.text(x-0.6, y-0.7, node_desc[name], ha='right', va='center',
                    fontsize=10, color='#2C3E50')
        elif name == 'D':
            ax.text(x+0.6, y-0.7, node_desc[name], ha='left', va='center',
                    fontsize=10, color='#2C3E50')
        elif name == 'A':
            ax.text(x, y+0.7, node_desc[name], ha='center', va='bottom',
                    fontsize=10, color='#2C3E50')
        elif name == 'B':
            ax.text(x, y+0.7, node_desc[name], ha='center', va='bottom',
                    fontsize=10, color='#2C3E50', fontweight='bold')
        elif name == 'C':
            ax.text(x, y-0.7, node_desc[name], ha='center', va='top',
                    fontsize=10, color='#2C3E50')
        elif name == 'S':
            ax.text(x, y-0.7, node_desc[name], ha='center', va='top',
                    fontsize=10, color='#2C3E50')

    # 边定义: (起,终,编号,长度,容量,颜色,弧度,标签位置偏移)
    edges = [
        ('O', 'A', 1, '0.8 km', 'C=420',  COLOR_MAIN,   0.0,  (0,  0.55)),
        ('A', 'B', 2, '0.7 km', 'C=225~360', COLOR_MAIN, 0.0, (0,  0.55)),
        ('B', 'D', 3, '0.9 km', 'C=500',  COLOR_MAIN,   0.0,  (0,  0.55)),
        ('O', 'C', 4, '1.5 km', 'C=210',  COLOR_DETOUR, 0.0,  (0, -0.55)),
        ('C', 'D', 5, '1.4 km', 'C=260',  COLOR_DETOUR, 0.0,  (0, -0.55)),
        ('S', 'B', 6, '0.5 km', 'C=150~262', COLOR_SIDE, 0.0, (1.4,  0)),
    ]
    for start, end, num, length, cap, color, rad, (dx, dy) in edges:
        x1, y1 = nodes[start]
        x2, y2 = nodes[end]
        arrow = FancyArrowPatch((x1, y1), (x2, y2),
                                connectionstyle=f"arc3,rad={rad}",
                                arrowstyle='-|>', mutation_scale=22,
                                linewidth=2.6, color=color,
                                shrinkA=20, shrinkB=20, zorder=3)
        ax.add_patch(arrow)
        # 标签:路段编号 + 长度 + 容量
        midx, midy = (x1+x2)/2, (y1+y2)/2
        label = f"路段{num}  {length}\n容量 {cap}"
        bbox_props = dict(boxstyle="round,pad=0.3", fc='white',
                          ec=color, lw=1.5, alpha=0.95)
        ax.text(midx+dx, midy+dy, label, ha='center', va='center',
                fontsize=9.5, color=color, fontweight='bold',
                bbox=bbox_props, zorder=4)

    # 图例
    legend_items = [
        mpatches.Patch(color=COLOR_MAIN,   label='主通道  O→A→B→D'),
        mpatches.Patch(color=COLOR_DETOUR, label='绕行通道  O→C→D'),
        mpatches.Patch(color=COLOR_SIDE,   label='支路汇入  S→B'),
    ]
    ax.legend(handles=legend_items, loc='upper left',
              fontsize=11, frameon=True, framealpha=0.95,
              edgecolor='gray', bbox_to_anchor=(0.01, 0.98))

    # 关键说明框
    note = ("[关键]  B 点为核心瓶颈交叉口\n"
            "          路段 2 与 路段 6 共享信号灯资源\n"
            "          (绿灯时长此消彼长)")
    ax.text(0.99, 0.02, note, transform=ax.transAxes,
            ha='right', va='bottom', fontsize=10, color='#7B241C',
            bbox=dict(boxstyle="round,pad=0.5", fc='#FDEBD0',
                      ec='#7B241C', lw=1.2))

    ax.set_title('简化交通网络拓扑结构', fontsize=15,
                 fontweight='bold', pad=18)
    plt.savefig(os.path.join(SCRIPT_DIR, 'fig1_topology.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 图1 已生成")

# ====================================================================
# 图 2a: 各路段末段滞留车辆数 Ni(t) 随时间变化
# ====================================================================
def plot_fig2a_dynamics():
    fig, ax = plt.subplots(figsize=(11, 6.5))
    time_axis = [1, 2, 3, 4]
    markers = ['o', 's', '^', 'D', 'v', 'p']
    for i in range(1, 7):
        y = veh_count[i-1]
        lw = 3.2 if i == 2 else (2.4 if i == 6 else 1.8)
        ms = 11  if i == 2 else (9   if i == 6 else 7)
        ax.plot(time_axis, y, marker=markers[i-1], markersize=ms,
                linewidth=lw, color=SEG_COLORS[i],
                label=SEG_LABELS[i],
                markeredgecolor='white', markeredgewidth=1.2)
        if i in [2, 6]:
            for x, yi in zip(time_axis, y):
                ax.annotate(f'{yi:.0f}', (x, yi),
                            textcoords='offset points',
                            xytext=(0, 12 if i == 2 else -18),
                            ha='center', fontsize=9.5,
                            color=SEG_COLORS[i], fontweight='bold')

    ax.set_xlabel('时间段', fontsize=13)
    ax.set_ylabel('路段车辆数 / 辆', fontsize=13)
    ax.set_title('图 2a  各路段末段滞留车辆数随时间变化',
                 fontsize=14, fontweight='bold', pad=4)
    ax.text(0.5, 1.01, '反映拥堵累积程度', transform=ax.transAxes,
            ha='center', fontsize=10, color='#7F8C8D', style='italic')
    ax.set_xticks(time_axis)
    ax.set_xticklabels([f'时段{t}\n(5 min)' for t in time_axis])
    ax.grid(True, linestyle='--', alpha=0.45)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.95,
              edgecolor='gray', ncol=2)
    ymax = veh_count.max() * 1.30
    ax.set_ylim(0, ymax)

    peak_t = int(np.argmax(veh_count[1])) + 1
    peak_v = veh_count[1].max()
    ax.annotate('路段 2 持续高位\n→ 主瓶颈',
                xy=(peak_t, peak_v),
                xytext=(peak_t-0.7, peak_v+ymax*0.13),
                fontsize=11, color='#7B241C', fontweight='bold',
                ha='center',
                bbox=dict(boxstyle="round,pad=0.4", fc='#FADBD8',
                          ec='#7B241C', lw=1.2),
                arrowprops=dict(arrowstyle='->', color='#7B241C', lw=1.5))

    plt.savefig(os.path.join(SCRIPT_DIR, 'fig2a_dynamics.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 图2a 已生成")

# ====================================================================
# 图 2b: 各路段时段通行量 Vi(t) 随时间变化
# ====================================================================
def plot_fig2b_flow():
    fig, ax = plt.subplots(figsize=(11, 6.5))
    time_axis = [1, 2, 3, 4]
    markers = ['o', 's', '^', 'D', 'v', 'p']
    for i in range(1, 7):
        y = V_flow[i-1]
        lw = 3.2 if i == 2 else (2.4 if i == 3 else 1.8)
        ms = 11  if i == 2 else (9   if i == 3 else 7)
        ax.plot(time_axis, y, marker=markers[i-1], markersize=ms,
                linewidth=lw, color=SEG_COLORS[i],
                label=SEG_LABELS[i],
                markeredgecolor='white', markeredgewidth=1.2)
        if i in [2, 3]:
            for x, yi in zip(time_axis, y):
                ax.annotate(f'{yi:.0f}', (x, yi),
                            textcoords='offset points',
                            xytext=(0, 12 if i == 2 else -18),
                            ha='center', fontsize=9.5,
                            color=SEG_COLORS[i], fontweight='bold')

    ax.set_xlabel('时间段', fontsize=13)
    ax.set_ylabel('时段通行量 / 辆', fontsize=13)
    ax.set_title('图 2b  各路段时段通行量随时间变化',
                 fontsize=14, fontweight='bold', pad=4)
    ax.text(0.5, 1.01, '反映路段实际承担的车流强度', transform=ax.transAxes,
            ha='center', fontsize=10, color='#7F8C8D', style='italic')
    ax.set_xticks(time_axis)
    ax.set_xticklabels([f'时段{t}\n(5 min)' for t in time_axis])
    ax.grid(True, linestyle='--', alpha=0.45)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.95,
              edgecolor='gray', ncol=2)
    ymax = V_flow.max() * 1.20
    ax.set_ylim(0, ymax)

    plt.savefig(os.path.join(SCRIPT_DIR, 'fig2b_flow.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 图2b 已生成")

# ====================================================================
# 图 3a: 各路段末段滞留饱和度对比 (分组柱状)
# ====================================================================
def plot_fig3a_saturation_N():
    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    n_seg = 6
    n_time = 4
    x = np.arange(n_seg)
    width = 0.19
    time_colors = ['#85C1E2', '#5DADE2', '#2E86C1', '#1B4F72']

    for t in range(n_time):
        offset = (t - 1.5) * width
        bars = ax.bar(x + offset, saturation[:, t], width,
                      label=f'时段 {t+1}', color=time_colors[t],
                      edgecolor='white', linewidth=1)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015,
                    f'{h:.2f}', ha='center', va='bottom',
                    fontsize=8.5, color='#2C3E50')

    ax.axhline(y=1.0, color='#C0392B', linestyle='--',
               linewidth=2, label='拥堵阈值 V/C=1.0', zorder=0)
    ax.axhline(y=0.7, color='#E67E22', linestyle=':',
               linewidth=1.5, label='预警线 V/C=0.7', alpha=0.7, zorder=0)

    ax.set_xlabel('路段编号', fontsize=13)
    ax.set_ylabel('饱和度  V/C  =  车辆数 / 拥堵参考值', fontsize=13)
    ax.set_title('图 3a  各路段末段滞留饱和度对比  (基准方案)',
                 fontsize=14, fontweight='bold', pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'路段 {i+1}' for i in range(n_seg)])
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95,
              edgecolor='gray', ncol=2)
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)
    ax.set_ylim(0, max(1.4, saturation.max() * 1.18))

    plt.savefig(os.path.join(SCRIPT_DIR, 'fig3a_saturation_N.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 图3a 已生成")

# ====================================================================
# 图 3b: 各路段通行饱和度对比 (分组柱状)
# ====================================================================
def plot_fig3b_saturation_V():
    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    n_seg = 6
    n_time = 4
    x = np.arange(n_seg)
    width = 0.19
    time_colors = ['#85C1E2', '#5DADE2', '#2E86C1', '#1B4F72']

    for t in range(n_time):
        offset = (t - 1.5) * width
        bars = ax.bar(x + offset, saturation_V[:, t], width,
                      label=f'时段 {t+1}', color=time_colors[t],
                      edgecolor='white', linewidth=1)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.02,
                    f'{h:.2f}', ha='center', va='bottom',
                    fontsize=8.5, color='#2C3E50')

    ax.axhline(y=1.0, color='#C0392B', linestyle='--',
               linewidth=2, label='拥堵阈值 V/C=1.0', zorder=0)
    ax.axhline(y=0.7, color='#E67E22', linestyle=':',
               linewidth=1.5, label='预警线 V/C=0.7', alpha=0.7, zorder=0)

    ax.set_xlabel('路段编号', fontsize=13)
    ax.set_ylabel('通行饱和度  SiV  =  Vi / Ni_ref', fontsize=13)
    ax.set_title('图 3b  各路段通行饱和度对比  (基准方案)',
                 fontsize=14, fontweight='bold', pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'路段 {i+1}' for i in range(n_seg)])
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95,
              edgecolor='gray', ncol=2)
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)
    ax.set_ylim(0, max(2.0, saturation_V.max() * 1.12))

    plt.savefig(os.path.join(SCRIPT_DIR, 'fig3b_saturation_V.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 图3b 已生成")

# ====================================================================
# 图 4: B 点流量冲突示意图
# ====================================================================
def plot_fig4_conflict():
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 9)
    ax.axis('off')

    # B 点(中心交叉口)
    B_x, B_y = 6.5, 4.5
    intersection = FancyBboxPatch((B_x-0.85, B_y-0.85), 1.7, 1.7,
                                   boxstyle="round,pad=0.05",
                                   facecolor='#C0392B', edgecolor='black',
                                   linewidth=2, zorder=5)
    ax.add_patch(intersection)
    ax.text(B_x, B_y, 'B', ha='center', va='center',
            fontsize=28, fontweight='bold', color='white', zorder=6)
    # B 的说明放在左下角,避免和路段 6 重叠
    ax.text(B_x-1.5, B_y-1.4, '五一广场\n瓶颈交叉口',
            ha='center', va='top',
            fontsize=10.5, color='#7B241C', fontweight='bold')

    # 路段 2 (A→B):从左侧汇入
    arr2 = FancyArrowPatch((1.8, B_y), (B_x-1.0, B_y),
                           arrowstyle='-|>', mutation_scale=30,
                           linewidth=5, color=COLOR_MAIN, zorder=3)
    ax.add_patch(arr2)
    ax.text(0.9, B_y, '路段 2\n(A→B)', ha='center', va='center',
            fontsize=12, color=COLOR_MAIN, fontweight='bold')
    ax.text(3.6, B_y+0.4, '主通道车流', ha='center',
            fontsize=10.5, color=COLOR_MAIN, style='italic')

    # 路段 6 (S→B):从下方汇入
    arr6 = FancyArrowPatch((B_x, 1.8), (B_x, B_y-1.0),
                           arrowstyle='-|>', mutation_scale=30,
                           linewidth=4, color=COLOR_SIDE, zorder=3)
    ax.add_patch(arr6)
    ax.text(B_x, 1.0, '路段 6 (S→B)', ha='center', va='center',
            fontsize=12, color=COLOR_SIDE, fontweight='bold')
    ax.text(B_x+0.9, 2.9, '支路\n车流', ha='left', va='center',
            fontsize=10.5, color=COLOR_SIDE, style='italic')

    # 路段 3 (B→D):向右流出 (唯一出口)
    arr3 = FancyArrowPatch((B_x+1.0, B_y), (10.8, B_y),
                           arrowstyle='-|>', mutation_scale=30,
                           linewidth=5, color='#8E44AD', zorder=3)
    ax.add_patch(arr3)
    ax.text(11.7, B_y, '路段 3\n(B→D)', ha='center', va='center',
            fontsize=12, color='#8E44AD', fontweight='bold')
    ax.text(8.9, B_y+0.4, '唯一出口  C3=500', ha='center',
            fontsize=10.5, color='#8E44AD', style='italic')

    # 信号灯示意 (放在 B 的右上方,远离其他元素)
    sig_x, sig_y = B_x+0.2, B_y+1.85
    sig_box = FancyBboxPatch((sig_x-0.32, sig_y-0.7), 0.64, 1.4,
                             boxstyle="round,pad=0.05",
                             facecolor='#2C3E50', edgecolor='black',
                             linewidth=1.5, zorder=4)
    ax.add_patch(sig_box)
    ax.add_patch(Circle((sig_x, sig_y+0.42), 0.16,
                        facecolor='#E74C3C', edgecolor='black', zorder=5))
    ax.add_patch(Circle((sig_x, sig_y),       0.16,
                        facecolor='#F1C40F', edgecolor='black', zorder=5))
    ax.add_patch(Circle((sig_x, sig_y-0.42), 0.16,
                        facecolor='#27AE60', edgecolor='black', zorder=5))
    ax.text(sig_x+0.55, sig_y, 'B 点信号灯\n周期 60 s',
            ha='left', va='center', fontsize=10, color='#2C3E50')

    # 容量权衡表格 (左上角)
    table_x, table_y = 0.6, 8.4
    ax.text(table_x, table_y, '主通道绿灯 g',
            fontsize=11, fontweight='bold', color='#2C3E50')
    ax.text(table_x+2.0, table_y, '路段2 容量',
            fontsize=11, fontweight='bold', color=COLOR_MAIN)
    ax.text(table_x+4.0, table_y, '路段6 容量',
            fontsize=11, fontweight='bold', color=COLOR_SIDE)
    g_data = [(25, 225, 262), (30, 270, 225), (35, 315, 187), (40, 360, 150)]
    for k, (g, c2, c6) in enumerate(g_data):
        y_row = table_y - 0.32 * (k+1)
        ax.text(table_x,     y_row, f'{g} s',  fontsize=10, color='#2C3E50')
        ax.text(table_x+2.0, y_row, f'{c2}',   fontsize=10, color=COLOR_MAIN)
        ax.text(table_x+4.0, y_row, f'{c6}',   fontsize=10, color=COLOR_SIDE)
    table_box = Rectangle((table_x-0.2, table_y-1.5), 5.4, 1.8,
                          facecolor='#FBFCFC', edgecolor='gray',
                          linewidth=1, zorder=1)
    ax.add_patch(table_box)
    ax.text(table_x-0.15, table_y-1.85,
            '↑ 绿灯越长,路段2 容量↑,路段6 容量↓',
            fontsize=9.5, color='#7B241C', style='italic')

    # 冲突说明(放在右下角,远离路段 6 标签)
    conflict_text = ("[!] 冲突机理:\n"
                     "路段 2 与路段 6 同时请求通过 B,\n"
                     "若  q2_out + q6_out > C3 = 500,\n"
                     "按比例缩减:  q* = q · C3 / (q2 + q6)")
    ax.text(11.5, 1.5, conflict_text,
            fontsize=10, color='#1B4F72',
            ha='right', va='center',
            bbox=dict(boxstyle="round,pad=0.5", fc='#EAF2F8',
                      ec='#1B4F72', lw=1.2))

    ax.set_title('B 点交叉口流量冲突示意图',
                 fontsize=15, fontweight='bold', pad=12)
    plt.savefig(os.path.join(SCRIPT_DIR, 'fig4_conflict.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 图4 已生成")

# ====================================================================
# 图 5a: 末段滞留饱和度热力图 (原图)
# ====================================================================
def plot_fig5a_heatmap_N():
    fig, ax = plt.subplots(figsize=(9.5, 6))
    data = saturation

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        'congestion',
        ['#27AE60', '#F1C40F', '#E67E22', '#C0392B', '#641E16'])

    vmax = max(1.2, data.max())
    im = ax.imshow(data, cmap=cmap, aspect='auto',
                   vmin=0, vmax=vmax)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            txt_color = 'white' if v > 0.65*vmax else '#1B2631'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=12, color=txt_color, fontweight='bold')

    ax.set_xticks(range(4))
    ax.set_xticklabels([f'时段 {t+1}' for t in range(4)], fontsize=11)
    ax.set_yticks(range(6))
    ax.set_yticklabels([f'路段 {i+1}' for i in range(6)], fontsize=11)
    ax.set_xlabel('时间段', fontsize=12)
    ax.set_ylabel('路段编号', fontsize=12)
    ax.set_title('图 5a  末段滞留饱和度热力图  (颜色越深 = 饱和度越高)',
                 fontsize=14, fontweight='bold', pad=14)

    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)

    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.04)
    cbar.set_label('饱和度  V/C', fontsize=11)
    cbar.ax.axhline(y=1.0, color='black', linewidth=2.0, linestyle='--')
    cbar.ax.annotate('拥堵阈值',
                     xy=(1.0, 1.0), xycoords=cbar.ax.transAxes,
                     xytext=(15, 0), textcoords='offset points',
                     fontsize=9.5, color='black', fontweight='bold',
                     va='center', ha='left',
                     arrowprops=dict(arrowstyle='-', color='black', lw=1))

    plt.savefig(os.path.join(SCRIPT_DIR, 'fig5a_heatmap_N.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 图5a 已生成")

# ====================================================================
# 图 5b: 通行饱和度热力图 (新增)
# ====================================================================
def plot_fig5b_heatmap_V():
    fig, ax = plt.subplots(figsize=(9.5, 6))
    data = saturation_V

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        'congestion_V',
        ['#27AE60', '#AED6F1', '#F1C40F', '#E67E22', '#C0392B', '#641E16'])

    vmax = 3.0
    im = ax.imshow(data, cmap=cmap, aspect='auto',
                   vmin=0, vmax=vmax)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            txt_color = 'white' if v > 1.6 else '#1B2631'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=12, color=txt_color, fontweight='bold')

    ax.set_xticks(range(4))
    ax.set_xticklabels([f'时段 {t+1}' for t in range(4)], fontsize=11)
    ax.set_yticks(range(6))
    ax.set_yticklabels([f'路段 {i+1}' for i in range(6)], fontsize=11)
    ax.set_xlabel('时间段', fontsize=12)
    ax.set_ylabel('路段编号', fontsize=12)
    ax.set_title('图 5b  通行饱和度热力图  (颜色越深 = 车流强度越高)',
                 fontsize=14, fontweight='bold', pad=14)

    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)

    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.04)
    cbar.set_label('通行饱和度  SiV', fontsize=11)
    cbar.ax.axhline(y=1.0, color='black', linewidth=2.0, linestyle='--')
    cbar.ax.annotate('拥堵阈值',
                     xy=(1.0, 1.0), xycoords=cbar.ax.transAxes,
                     xytext=(15, 0), textcoords='offset points',
                     fontsize=9.5, color='black', fontweight='bold',
                     va='center', ha='left',
                     arrowprops=dict(arrowstyle='-', color='black', lw=1))

    plt.savefig(os.path.join(SCRIPT_DIR, 'fig5b_heatmap_V.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("✓ 图5b 已生成")

# ====================================================================
# 主程序
# ====================================================================
if __name__ == '__main__':
    plot_fig1_topology()
    plot_fig2a_dynamics()
    plot_fig2b_flow()
    plot_fig3a_saturation_N()
    plot_fig3b_saturation_V()
    plot_fig4_conflict()
    plot_fig5a_heatmap_N()
    plot_fig5b_heatmap_V()
    print("\n全部 8 张图生成完成!")
    print("  fig1_topology.png      图1  交通网络拓扑结构")
    print("  fig2a_dynamics.png     图2a 末段滞留车辆数")
    print("  fig2b_flow.png         图2b 时段通行量")
    print("  fig3a_saturation_N.png 图3a 末段滞留饱和度")
    print("  fig3b_saturation_V.png 图3b 通行饱和度")
    print("  fig4_conflict.png      图4  B点交叉口冲突")
    print("  fig5a_heatmap_N.png    图5a 末段滞留饱和度热力图")
    print("  fig5b_heatmap_V.png    图5b 通行饱和度热力图")
