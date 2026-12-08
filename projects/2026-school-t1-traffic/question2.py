"""
长沙五一商圈交通疏导策略研究 — 问题二
碳排放评价模型
    行驶排放 = out_flow × emission_factor(v) × road_length
    排队排放 = max(0, now+in-out) × 2.5 × 5
    速度: 三段分段线性 (自由流→线性插值→最低速度)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from question1 import (
    simulate, analyze_congestion, EDGES, ROAD_INFO, TIME_PERIODS,
    FIXED_CAPACITY, GREEN_TABLE, DETOUR_OPTIONS, GREEN_OPTIONS,
    O_ENTRY, S_ENTRY, INITIAL_VEHICLES,
)
import numpy as np

# ── 表8 排放因子 ──
EMISSION_FACTOR_BINS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50)]
EMISSION_FACTOR_VALUES = [330, 260, 210, 180, 170]
EMISSION_FACTOR_ABOVE_50 = 185

# 排队怠速排放率
IDLE_EMISSION_RATE = 2.5      # g/(辆·分钟)
PERIOD_MINUTES = 5             # 每时段5分钟

# η: 自由流比例参数 (与道路类型相关)
# 快速路段(E1,E3: v_free=55) => η=0.45; 城市路段 => η=0.35
ETA = {
    'E1': 0.35, 'E2': 0.35, 'E3': 0.35,
    'E4': 0.35, 'E5': 0.35, 'E6': 0.35,
}


def get_critical_n(edge, green_time):
    """计算临界车辆数 N = min(通行能力, 拥堵参考车辆数)"""
    cap = FIXED_CAPACITY[edge] if edge in FIXED_CAPACITY else GREEN_TABLE[green_time][edge]
    ref = ROAD_INFO[edge]['congestion_ref']
    return min(cap, ref)


def compute_speed(edge, n, green_time):
    """三段分段线性速度模型"""
    N = get_critical_n(edge, green_time)
    eta = ETA[edge]
    n_free = eta * N
    v_free = ROAD_INFO[edge]['free_speed']
    v_min = ROAD_INFO[edge]['min_speed']

    if n <= n_free:
        return v_free
    elif n >= N:
        return v_min
    else:
        return v_free - (v_free - v_min) * (n - n_free) / (N - n_free)


def get_emission_factor(speed):
    """将速度映射到排放因子"""
    for (lo, hi), val in zip(EMISSION_FACTOR_BINS, EMISSION_FACTOR_VALUES):
        if lo <= speed < hi:
            return val
    if speed >= 50:
        return EMISSION_FACTOR_ABOVE_50
    return EMISSION_FACTOR_VALUES[0]


def compute_emissions(detour_ratio, green_time):
    """
    计算指定方案下4个时段的总碳排放

    返回
    ----
    {
        'total_emission': float,          总碳排放 (g)
        'travel_emission': float,         行驶排放 (g)
        'queue_emission': float,          排队排放 (g)
        'by_period': [float]*4,           各时段总排放
        'by_edge': {edge: float},         各路段累计排放
        'by_edge_period': {edge: [float]*4}, 各路段各时段排放
        'speeds': {edge: [float]*4},      各路段时间段平均速度
        'travel_by_edge': {edge: float},  各路段行驶排放
        'queue_by_edge': {edge: float},   各路段排队排放
    }
    """
    result = simulate(detour_ratio, green_time, verbose=False)
    in_flow = result['in_flow']
    now_flow = result['now_flow']
    out_flow = result['out_flow']

    travel_emission = 0.0
    queue_emission = 0.0
    by_period = [0.0] * TIME_PERIODS
    speeds = {e: [0.0] * TIME_PERIODS for e in EDGES}
    travel_by_edge = {e: 0.0 for e in EDGES}
    queue_by_edge = {e: 0.0 for e in EDGES}
    by_edge_period = {e: [0.0] * TIME_PERIODS for e in EDGES}

    for e in EDGES:
        length = ROAD_INFO[e]['length_km']
        for t in range(TIME_PERIODS):
            n = now_flow[e][t] + in_flow[e][t]
            out = out_flow[e][t]

            # 速度
            v = compute_speed(e, n, green_time)
            speeds[e][t] = v

            # 行驶排放
            factor = get_emission_factor(v)
            travel_e = out * factor * length
            travel_emission += travel_e
            travel_by_edge[e] += travel_e

            # 排队排放
            queued = max(0.0, n - out)
            queue_e = queued * IDLE_EMISSION_RATE * PERIOD_MINUTES
            queue_emission += queue_e
            queue_by_edge[e] += queue_e

            by_period[t] += travel_e + queue_e
            by_edge_period[e][t] = travel_e + queue_e

    total = travel_emission + queue_emission
    return {
        'total_emission': total,
        'travel_emission': travel_emission,
        'queue_emission': queue_emission,
        'travel_ratio': travel_emission / total if total > 0 else 0,
        'by_period': by_period,
        'speeds': speeds,
        'travel_by_edge': travel_by_edge,
        'queue_by_edge': queue_by_edge,
        'by_edge_period': by_edge_period,
    }


def run_all_schemes():
    """遍历16种方案, 计算碳排放"""
    all_emissions = {}
    for dr in DETOUR_OPTIONS:
        for gt in GREEN_OPTIONS:
            all_emissions[(dr, gt)] = compute_emissions(dr, gt)
    return all_emissions


def print_detailed_emission(em):
    """详细打印一个方案的排放构成"""
    print(f"\n{'─'*70}")
    print(f"总碳排放:         {em['total_emission']:.1f} g  "
          f"= {em['total_emission']/1000:.2f} kg")
    print(f"  行驶排放:       {em['travel_emission']:.1f} g  "
          f"({em['travel_ratio']*100:.1f}%)")
    print(f"  排队排放:       {em['queue_emission']:.1f} g  "
          f"({(1-em['travel_ratio'])*100:.1f}%)")
    print(f"\n各时段排放 (g):  T1={em['by_period'][0]:.1f}  "
          f"T2={em['by_period'][1]:.1f}  T3={em['by_period'][2]:.1f}  "
          f"T4={em['by_period'][3]:.1f}")
    print(f"\n{'路段':>6} {'名称':>8} {'行驶排放(g)':>14} {'排队排放(g)':>14} "
          f"{'合计(g)':>12} {'占比':>8}")
    for e in EDGES:
        t_e = em['travel_by_edge'][e]
        q_e = em['queue_by_edge'][e]
        total_e = t_e + q_e
        pct = total_e / em['total_emission'] * 100 if em['total_emission'] > 0 else 0
        print(f"{e:>6} {ROAD_INFO[e]['name']:>8} {t_e:>14.1f} {q_e:>14.1f} "
              f"{total_e:>12.1f} {pct:>7.1f}%")


def print_speed_table(em):
    """打印速度表"""
    print(f"\n{'路段':>6} {'名称':>8} ", end="")
    for t in range(TIME_PERIODS):
        print(f"{'时段'+str(t+1):>10}", end="  ")
    print(f"{'平均':>10} {'状态':>10}")
    for e in EDGES:
        sp = em['speeds'][e]
        avg = np.mean(sp)
        n_periods = len(sp)
        # 判断是否有时段减速
        v_free = ROAD_INFO[e]['free_speed']
        status = ''
        if all(abs(s - v_free) < 0.01 for s in sp):
            status = '全程自由流'
        elif any(s <= ROAD_INFO[e]['min_speed'] + 0.01 for s in sp):
            status = '出现拥堵速度'
        else:
            status = '部分减速'
        print(f"{e:>6} {ROAD_INFO[e]['name']:>8} ", end="")
        for s in sp:
            print(f"{s:>10.1f}", end="  ")
        print(f"{avg:>10.1f} {status:>10}")


# ══════════════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("╔" + "═" * 78 + "╗")
    print("║  问题二: 碳排放评价模型  —  不同疏导方案下的碳排放估算            ║")
    print("╚" + "═" * 78 + "╝")

    # ── 1. 基准方案详细分析 ──
    print("\n" + "=" * 70)
    print("  基准方案: 20%绕行 + 35s主通道绿灯")
    print("=" * 70)

    em_baseline = compute_emissions(detour_ratio=0.20, green_time=35)
    print_detailed_emission(em_baseline)
    print_speed_table(em_baseline)

    # ── 2. 全部16种方案对比 ──
    print("\n\n" + "=" * 70)
    print("  全部16种方案碳排放对比")
    print("=" * 70)

    all_em = run_all_schemes()

    print(f"\n{'绕行%':>8} {'绿灯s':>6} {'行驶排放(kg)':>14} {'排队排放(kg)':>14} "
          f"{'总排放(kg)':>12} {'排队占比':>10} {'vs基线':>10}")
    print(f"{'─'*80}")

    baseline_total = em_baseline['total_emission']
    for dr in DETOUR_OPTIONS:
        for gt in GREEN_OPTIONS:
            em = all_em[(dr, gt)]
            t_kg = em['total_emission'] / 1000
            travel_kg = em['travel_emission'] / 1000
            queue_kg = em['queue_emission'] / 1000
            q_ratio = (1 - em['travel_ratio']) * 100
            vs_baseline = (em['total_emission'] - baseline_total) / baseline_total * 100
            print(f"{dr*100:>7.0f}% {gt:>5}s  {travel_kg:>14.2f} {queue_kg:>14.2f} "
                  f"{t_kg:>12.2f} {q_ratio:>9.1f}% {vs_baseline:>+9.1f}%")

    # ── 3. 最优/最劣方案 ──
    best = min(all_em.items(), key=lambda x: x[1]['total_emission'])
    worst = max(all_em.items(), key=lambda x: x[1]['total_emission'])
    print(f"\n  最优方案: 绕行{best[0][0]*100:.0f}% + 绿灯{best[0][1]}s  "
          f"→ 总排放 {best[1]['total_emission']/1000:.2f} kg")
    print(f"  最劣方案: 绕行{worst[0][0]*100:.0f}% + 绿灯{worst[0][1]}s  "
          f"→ 总排放 {worst[1]['total_emission']/1000:.2f} kg")

    # ── 4. 敏感性分析 ──
    print(f"\n{'='*70}")
    print("  敏感性分析")
    print(f"{'='*70}")

    # 固定绕行20%, 变绿灯时间
    print(f"\n▶ 绕行率固定20%时绿灯时间对排放的影响:")
    for gt in GREEN_OPTIONS:
        em = all_em[(0.20, gt)]
        diff = (em['total_emission'] - baseline_total) / baseline_total * 100
        q_ratio = (1 - em['travel_ratio']) * 100
        print(f"    绿灯{gt}s → 总排放={em['total_emission']/1000:.2f}kg  "
              f"({diff:+.1f}%)  排队占比={q_ratio:.1f}%")

    # 固定绿灯35s, 变绕行比例
    print(f"\n▶ 绿灯时间固定35s时绕行比例对排放的影响:")
    for dr in DETOUR_OPTIONS:
        em = all_em[(dr, 35)]
        diff = (em['total_emission'] - baseline_total) / baseline_total * 100
        q_ratio = (1 - em['travel_ratio']) * 100
        print(f"    绕行{dr*100:.0f}% → 总排放={em['total_emission']/1000:.2f}kg  "
              f"({diff:+.1f}%)  排队占比={q_ratio:.1f}%")

    # ── 5. 碳排放与拥堵的关系 ──
    print(f"\n{'='*70}")
    print("  碳排放与拥堵的关系分析")
    print(f"{'='*70}")

    for dr in DETOUR_OPTIONS:
        for gt in GREEN_OPTIONS:
            em = all_em[(dr, gt)]
            result = simulate(dr, gt, verbose=False)
            cong = analyze_congestion(result['in_flow'], result['now_flow'])
            n_congested = sum(
                1 for e in EDGES for t in range(TIME_PERIODS)
                if cong[e][t]['congested']
            )
            print(f"  绕行{dr*100:.0f}% 绿灯{gt}s: "
                  f"拥堵时段={n_congested}/24  "
                  f"总排放={em['total_emission']/1000:.2f}kg  "
                  f"排队排放={(1-em['travel_ratio'])*100:.1f}%")

    # ── 6. 输出结论 ──
    print(f"\n{'='*70}")
    print("  碳排放评估结论")
    print(f"{'='*70}")
    print(f"""
    1. 基线方案(20%绕行+35s绿灯)总碳排放: {baseline_total/1000:.2f} kg
       行驶排放: {em_baseline['travel_emission']/1000:.2f} kg ({em_baseline['travel_ratio']*100:.1f}%)
       排队排放: {em_baseline['queue_emission']/1000:.2f} kg ({(1-em_baseline['travel_ratio'])*100:.1f}%)

    2. 绕行比例对碳排放的影响:
       - 提高绕行比例将车流从短路径主通道转移到长路径绕行通道,
         行驶距离增加导致行驶排放上升, 但拥堵缓解减少排队排放.
       - 需要权衡行驶排放增加和排队排放减少.

    3. 绿灯时间对碳排放的影响:
       - 增加主通道绿灯时间提高E2通行能力, 减少主通道排队,
         但减少E6通行能力, 增加支路排队.
       - 最优绿灯时间取决于主通道与支路的流量比.

    4. 碳排放与拥堵呈正相关: 拥堵时段越多, 排队排放占比越高.
    """)

    print("程序运行完毕.\n")
