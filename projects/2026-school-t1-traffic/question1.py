"""
长沙五一商圈交通疏导策略研究 — 问题一
离散时间交通流模型 (5min步长 × 4时段)
"""

import pandas as pd
import numpy as np

# ============================================================
# 一、基础数据定义
# ============================================================

TIME_PERIODS = 4
EDGES = ['E1', 'E2', 'E3', 'E4', 'E5', 'E6']

# 表3: 交通需求 (每5分钟进入车辆数)
O_ENTRY = [520, 640, 610, 500]
S_ENTRY = [180, 220, 210, 170]

# 表4: 路段基础参数
ROAD_INFO = {
    'E1': {'name': 'O→A', 'length_km': 0.8, 'congestion_ref': 300, 'free_speed': 55, 'min_speed': 10},
    'E2': {'name': 'A→B', 'length_km': 0.7, 'congestion_ref': 280, 'free_speed': 50, 'min_speed': 10},
    'E3': {'name': 'B→D', 'length_km': 0.9, 'congestion_ref': 320, 'free_speed': 55, 'min_speed': 10},
    'E4': {'name': 'O→C', 'length_km': 1.5, 'congestion_ref': 220, 'free_speed': 45, 'min_speed': 8},
    'E5': {'name': 'C→D', 'length_km': 1.4, 'congestion_ref': 240, 'free_speed': 45, 'min_speed': 8},
    'E6': {'name': 'S→B', 'length_km': 0.5, 'congestion_ref': 180, 'free_speed': 40, 'min_speed': 8},
}

# 表5: 固定通行能力 (每5分钟最大通行车辆数)
FIXED_CAPACITY = {
    'E1': 420,
    'E3': 500,
    'E4': 210,
    'E5': 260,
}

# 表6: 初始滞留车辆数
INITIAL_VEHICLES = {
    'E1': 60, 'E2': 80, 'E3': 40,
    'E4': 20, 'E5': 30, 'E6': 30,
}

# 表7: B点信号配时 → (E2通行能力, E6通行能力)
GREEN_TABLE = {
    25: {'E2': 225, 'E6': 262},
    30: {'E2': 270, 'E6': 225},
    35: {'E2': 315, 'E6': 187},
    40: {'E2': 360, 'E6': 150},
}

# 绕行比例可选值
DETOUR_OPTIONS = [0.10, 0.20, 0.30, 0.40]
GREEN_OPTIONS = [25, 30, 35, 40]

# 路网拓扑: 前驱路段
PREDECESSORS = {
    'E1': [],            # 来自O点 (无前驱路段)
    'E2': ['E1'],        # 来自E1
    'E3': ['E2', 'E6'],  # 来自E2和E6
    'E4': [],            # 来自O点 (无前驱路段)
    'E5': ['E4'],        # 来自E4
    'E6': [],            # 来自S点 (无前驱路段)
}

# ============================================================
# 二、所有16种方案组合 (为问题三准备)
# ============================================================

ALL_SCHEMES = []
for dr in DETOUR_OPTIONS:
    for gt in GREEN_OPTIONS:
        ALL_SCHEMES.append({
            'detour_ratio': dr,
            'green_time': gt,
            'E2_cap': GREEN_TABLE[gt]['E2'],
            'E6_cap': GREEN_TABLE[gt]['E6'],
        })


def get_capacity(edge, green_time):
    """获取路段通行能力"""
    if edge in FIXED_CAPACITY:
        return FIXED_CAPACITY[edge]
    else:
        return GREEN_TABLE[green_time][edge]


# ============================================================
# 三、核心仿真函数
# ============================================================

def simulate(detour_ratio, green_time, verbose=False):
    """
    离散时间交通流仿真

    参数
    ----
    detour_ratio : float    绕行比例 (0.10~0.40)
    green_time   : int      主通道绿灯时间 (25/30/35/40)
    verbose      : bool     是否打印详细过程

    返回
    ----
    result : dict
        'in_flow'  : {edge: [v1,v2,v3,v4]}  各时段进入数
        'now_flow' : {edge: [v1,v2,v3,v4]}  各时段路上已有数
        'out_flow' : {edge: [v1,v2,v3,v4]}  各时段离开数
    """
    # 初始化存储
    in_flow = {e: [0] * TIME_PERIODS for e in EDGES}
    now_flow = {e: [0] * TIME_PERIODS for e in EDGES}
    out_flow = {e: [0] * TIME_PERIODS for e in EDGES}

    for t in range(TIME_PERIODS):
        # ---- Step 1: 确定当前时段初路上已有车辆数 ----
        if t == 0:
            for e in EDGES:
                now_flow[e][t] = INITIAL_VEHICLES[e]
        else:
            for e in EDGES:
                now_flow[e][t] = now_flow[e][t-1] + in_flow[e][t-1] - out_flow[e][t-1]

        # ---- Step 2: 计算进入各路段的车辆数 ----
        for e in EDGES:
            preds = PREDECESSORS[e]
            if t == 0 or not preds:
                # 首时段: 从O/S点直接注入, 无前驱路段的始终从O/S注入
                if e == 'E1':
                    in_flow[e][t] = O_ENTRY[t] * (1 - detour_ratio)
                elif e == 'E4':
                    in_flow[e][t] = O_ENTRY[t] * detour_ratio
                elif e == 'E6':
                    in_flow[e][t] = S_ENTRY[t]
                else:
                    in_flow[e][t] = 0
            else:
                # 后续时段: 从前驱路段上一时段的出口流量流入
                inbound = sum(out_flow[p][t-1] for p in preds)
                in_flow[e][t] = inbound

        # ---- Step 3: 计算离开各路段的车辆数 ----
        for e in EDGES:
            cap = get_capacity(e, green_time)
            total_on_road = now_flow[e][t] + in_flow[e][t]
            out_flow[e][t] = min(cap, total_on_road)

        # ---- 详细打印 ----
        if verbose:
            print(f"\n{'='*60}")
            print(f"  时段 {t+1}  —  绕行 {detour_ratio*100:.0f}%  |  绿灯 {green_time}s")
            print(f"{'='*60}")
            print(f"{'路段':>6} {'名称':>6} {'now':>8} {'in':>8} {'total':>8} "
                  f"{'cap':>8} {'out':>8} {'剩余':>8} {'拥堵参考':>10} {'状态':>6}")
            print(f"{'─'*60}")
            for e in EDGES:
                total = now_flow[e][t] + in_flow[e][t]
                cap = get_capacity(e, green_time)
                remain = total - out_flow[e][t]
                ref = ROAD_INFO[e]['congestion_ref']
                congested = "拥堵!" if total > ref else "畅通"
                print(f"{e:>6} {ROAD_INFO[e]['name']:>6} {now_flow[e][t]:>8.0f} "
                      f"{in_flow[e][t]:>8.0f} {total:>8.0f} {cap:>8} "
                      f"{out_flow[e][t]:>8.0f} {remain:>8.0f} {ref:>10} {congested:>6}")

    return {
        'in_flow': in_flow,
        'now_flow': now_flow,
        'out_flow': out_flow,
    }


# ============================================================
# 四、拥堵分析函数
# ============================================================

def analyze_congestion(in_flow, now_flow):
    """分析每个时段各路段的拥堵情况"""
    congestion = {}
    for e in EDGES:
        ref = ROAD_INFO[e]['congestion_ref']
        congestion[e] = []
        for t in range(TIME_PERIODS):
            total = now_flow[e][t] + in_flow[e][t]
            congestion[e].append({
                'period': t + 1,
                'total': total,
                'ref': ref,
                'congested': total > ref,
                'excess': max(0, total - ref),
            })
    return congestion


def print_congestion_summary(congestion):
    """打印拥堵汇总"""
    print(f"\n{'='*80}")
    print("拥堵分析汇总")
    print(f"{'='*80}")
    for t in range(TIME_PERIODS):
        congested = []
        for e in EDGES:
            if congestion[e][t]['congested']:
                c = congestion[e][t]
                congested.append(
                    f"{e}({ROAD_INFO[e]['name']}): 在路{c['total']:.0f}辆, "
                    f"阈值{c['ref']}, 超出{c['excess']:.0f}辆"
                )
        if congested:
            print(f"\n▶ 时段 {t+1} — 拥堵路段:")
            for item in congested:
                print(f"    {item}")
        else:
            print(f"\n▶ 时段 {t+1} — 所有路段畅通")


# ============================================================
# 五、问题一主程序: 20%绕行 + 35s绿灯
# ============================================================

def question1():
    print("╔" + "═" * 78 + "╗")
    print("║  问题一: 交通运行状态分析 (基准方案: 20%绕行 + 35s主通道绿灯)          ║")
    print("╚" + "═" * 78 + "╝")

    # 仿真
    result = simulate(detour_ratio=0.20, green_time=35, verbose=True)
    in_flow = result['in_flow']
    now_flow = result['now_flow']
    out_flow = result['out_flow']

    # 拥堵分析
    congestion = analyze_congestion(in_flow, now_flow)
    print_congestion_summary(congestion)

    # 汇总表: 每个路段4个时段的数据向量
    print(f"\n{'='*80}")
    print("各路段 E_i(t, in, now, out) 向量汇总")
    print(f"{'='*80}")
    for e in EDGES:
        name = ROAD_INFO[e]['name']
        print(f"\n路段 {e} ({name}):")
        print(f"  {'时段':<10} {'in(进入)':<12} {'now(在路)':<12} {'out(离开)':<12} "
              f"{'总在路':<10} {'拥堵参考':<10} {'状态':<8}")
        for t in range(TIME_PERIODS):
            total = now_flow[e][t] + in_flow[e][t]
            ref = ROAD_INFO[e]['congestion_ref']
            status = "⚠拥堵" if total > ref else "✓畅通"
            print(f"  t={t+1:<7} {in_flow[e][t]:<12.0f} {now_flow[e][t]:<12.0f} "
                  f"{out_flow[e][t]:<12.0f} {total:<10.0f} {ref:<10} {status:<8}")

    # 拥堵成因分析
    print(f"\n{'='*80}")
    print("拥堵成因分析")
    print(f"{'='*80}")
    print("""
    1. E2(A→B) 为五一广场瓶颈路段, 受B点信号灯限制(35s→通行能力315辆/5min),
       同时承载来自E1(O→A)的全部车流, 当O点进入量大时易拥堵.

    2. E6(S→B) 为支路汇入路段, 受B点信号灯限制(35s→通行能力187辆/5min),
       S点车辆与主通道车辆在B点竞争通行资源.

    3. E3(B→D) 通行能力高达500辆/5min, 正常情况下不易拥堵,
       但当E2和E6同时大量排入时可能出现压力.

    4. 绕行通道(E4→E5)通行能力较小(E4=210, E5=260),
       绕行比例过大时可能将拥堵转移到绕行通道.
    """)

    return result, congestion


# ============================================================
# 六、为问题三准备: 运行所有16种方案并存储结果
# ============================================================

def run_all_schemes():
    """运行所有16种(绕行比例×绿灯时间)方案, 存储结果供问题三使用"""
    print(f"\n{'='*80}")
    print("所有16种方案模拟结果 (供问题三调用)")
    print(f"{'='*80}")

    all_results = {}

    print(f"\n{'绕行%':>8} {'绿灯s':>6} ", end="")
    for e in EDGES:
        print(f"{e}拥堵次数", end="  ")
    print(f" {'总拥堵':>8}")
    print(f"{'─'*70}")

    for scheme in ALL_SCHEMES:
        dr = scheme['detour_ratio']
        gt = scheme['green_time']
        result = simulate(dr, gt, verbose=False)
        congestion = analyze_congestion(result['in_flow'], result['now_flow'])

        # 统计每个路段拥堵的时段数
        edge_congestion_counts = {}
        total_congested = 0
        for e in EDGES:
            cnt = sum(1 for t in range(TIME_PERIODS) if congestion[e][t]['congested'])
            edge_congestion_counts[e] = cnt
            total_congested += cnt

        # 存储
        all_results[(dr, gt)] = {
            'result': result,
            'congestion': congestion,
            'edge_congestion_counts': edge_congestion_counts,
            'total_congested': total_congested,
        }

        # 打印汇总行
        print(f"{dr*100:>7.0f}% {gt:>5}s  ", end=" ")
        for e in EDGES:
            print(f"{edge_congestion_counts[e]:>8}", end="  ")
        print(f"{total_congested:>8}")

    print(f"\n共 {len(all_results)} 种方案, 结果已存入 all_results 字典.")
    return all_results


# ============================================================
# 七、主入口
# ============================================================

if __name__ == '__main__':
    # 问题一
    q1_result, q1_congestion = question1()

    # 运行所有方案 (为问题三准备)
    all_scheme_results = run_all_schemes()

    print(f"\n{'='*80}")
    print("程序运行完毕.")
    print(f"  - question1() 返回问题一的结果和拥堵分析")
    print(f"  - run_all_schemes() 返回所有16种方案的完整数据")
    print(f"  - simulate(detour_ratio, green_time) 可仿真任意方案")
    print(f"{'='*80}")
