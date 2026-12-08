"""
长沙五一商圈交通疏导策略研究 — 问题三
兼顾拥堵缓解与碳排放控制的交通疏导策略
    全枚举: 16^4 = 65536 条路径
    全局归一化: 65536条路径的碳排放和拥堵系数各自全局归一化(和为1)
    目标: min{ w = 0.5*排放_norm + 0.5*拥堵_norm }
"""

import sys, os, time, csv
sys.path.insert(0, os.path.dirname(__file__))

from question1 import (
    EDGES, ROAD_INFO, TIME_PERIODS,
    FIXED_CAPACITY, GREEN_TABLE, DETOUR_OPTIONS, GREEN_OPTIONS,
    O_ENTRY, S_ENTRY, INITIAL_VEHICLES, PREDECESSORS,
)
from question2 import (
    compute_speed, get_emission_factor, get_critical_n,
    IDLE_EMISSION_RATE, PERIOD_MINUTES,
)
from ahp_weights import AHP_ROAD_WEIGHTS
import numpy as np

SCHEMES = [(dr, gt) for dr in DETOUR_OPTIONS for gt in GREEN_OPTIONS]
N_SCHEMES = len(SCHEMES)  # 16


def simulate_one_period(on_road, prev_out, detour_ratio, green_time, period_idx):
    """单时段仿真，返回 (next_on_road, next_prev_out, emission, congestion_coef)"""
    in_flow = {}
    out_flow = {}

    for e in EDGES:
        preds = PREDECESSORS[e]
        if not preds:
            if e == 'E1':
                in_flow[e] = O_ENTRY[period_idx] * (1 - detour_ratio)
            elif e == 'E4':
                in_flow[e] = O_ENTRY[period_idx] * detour_ratio
            elif e == 'E6':
                in_flow[e] = S_ENTRY[period_idx]
            else:
                in_flow[e] = 0.0
        else:
            in_flow[e] = sum(prev_out[p] for p in preds)

        cap = FIXED_CAPACITY[e] if e in FIXED_CAPACITY else GREEN_TABLE[green_time][e]
        total_on = on_road[e] + in_flow[e]
        out_flow[e] = min(cap, total_on)

    emission = 0.0
    for e in EDGES:
        length = ROAD_INFO[e]['length_km']
        total_n = on_road[e] + in_flow[e]
        out = out_flow[e]
        v = compute_speed(e, total_n, green_time)
        factor = get_emission_factor(v)
        emission += out * factor * length
        queued = max(0.0, total_n - out)
        emission += queued * IDLE_EMISSION_RATE * PERIOD_MINUTES

    congestion_coef = 0.0
    for e in EDGES:
        total_n = on_road[e] + in_flow[e]
        ref = ROAD_INFO[e]['congestion_ref']
        congestion_coef += AHP_ROAD_WEIGHTS[e] * (total_n / ref)

    next_on_road = {}
    for e in EDGES:
        next_on_road[e] = on_road[e] + in_flow[e] - out_flow[e]

    return next_on_road, out_flow, emission, congestion_coef


def enumerate_all_paths():
    """
    全局归一化版本:
    1. 枚举全部 16^4 = 65536 条路径
    2. 对每条路径计算总碳排放和总拥堵系数
    3. 全局归一化 (65536个值各自和为1)
    4. w = 0.5 * em_norm + 0.5 * cg_norm
    5. 输出CSV
    """
    print(f"\n{'='*70}")
    print(f"  开始全枚举 {N_SCHEMES}^4 = {N_SCHEMES**4} 条路径 (全局归一化)...")
    print(f"{'='*70}")

    t0 = time.time()

    init_on_road = {e: float(INITIAL_VEHICLES[e]) for e in EDGES}
    init_prev_out = {e: 0.0 for e in EDGES}

    # ── 第1时段: 16个状态 ──
    stage1 = []  # (dr, gt, on_road, prev_out, emission, congestion, prev_idx)
    for dr, gt in SCHEMES:
        nx, nxp, em, cg = simulate_one_period(init_on_road, init_prev_out, dr, gt, 0)
        stage1.append((dr, gt, nx, nxp, em, cg, -1))
    print(f"  时段1: {len(stage1)} 状态 ({time.time()-t0:.1f}s)")

    # ── 第2时段: 256个状态 ──
    stage2 = []
    for idx1, s1 in enumerate(stage1):
        on1, prev1 = s1[2], s1[3]
        for dr, gt in SCHEMES:
            nx, nxp, em, cg = simulate_one_period(on1, prev1, dr, gt, 1)
            stage2.append((dr, gt, nx, nxp, em, cg, idx1))
    print(f"  时段2: {len(stage2)} 状态 ({time.time()-t0:.1f}s)")

    # ── 第3时段: 4096个状态 ──
    stage3 = []
    for idx2, s2 in enumerate(stage2):
        on2, prev2 = s2[2], s2[3]
        for dr, gt in SCHEMES:
            nx, nxp, em, cg = simulate_one_period(on2, prev2, dr, gt, 2)
            stage3.append((dr, gt, nx, nxp, em, cg, idx2))
    print(f"  时段3: {len(stage3)} 状态 ({time.time()-t0:.1f}s)")

    # ── 第4时段: 65536个状态, 同时汇总总碳排放/拥堵系数 ──
    all_emissions = np.zeros(N_SCHEMES ** 4, dtype=np.float64)
    all_congestions = np.zeros(N_SCHEMES ** 4, dtype=np.float64)
    path_info = []  # (idx4, s1_idx, s2_idx, s3_idx, s4_scheme_idx)

    for idx3, s3 in enumerate(stage3):
        on3, prev3 = s3[2], s3[3]
        em3 = s3[4]
        cg3 = s3[5]
        idx2_from_s3 = s3[6]
        s2_from = stage2[idx2_from_s3]
        em2 = s2_from[4]
        cg2 = s2_from[5]
        idx1_from_s2 = s2_from[6]
        s1_from = stage1[idx1_from_s2]
        em1 = s1_from[4]
        cg1 = s1_from[5]

        base_idx = idx3 * N_SCHEMES
        for i, (dr, gt) in enumerate(SCHEMES):
            nx, nxp, em4, cg4 = simulate_one_period(on3, prev3, dr, gt, 3)
            total_em = em1 + em2 + em3 + em4
            total_cg = cg1 + cg2 + cg3 + cg4
            all_emissions[base_idx + i] = total_em
            all_congestions[base_idx + i] = total_cg
            path_info.append((idx3, idx2_from_s3, idx1_from_s2, i))

    print(f"  时段4: {len(path_info)} 条完整路径 ({time.time()-t0:.1f}s)")

    # ── 全局归一化 ──
    print(f"  全局归一化中...")
    sum_em = all_emissions.sum()
    sum_cg = all_congestions.sum()

    if sum_em < 1e-12:
        em_norm = np.ones_like(all_emissions) / len(all_emissions)
    else:
        em_norm = all_emissions / sum_em

    if sum_cg < 1e-12:
        cg_norm = np.ones_like(all_congestions) / len(all_congestions)
    else:
        cg_norm = all_congestions / sum_cg

    w_values = 0.5 * em_norm + 0.5 * cg_norm

    # ── 最优路径 ──
    best_idx = int(np.argmin(w_values))
    best = {
        'index': best_idx,
        'total_emission': all_emissions[best_idx],
        'total_congestion': all_congestions[best_idx],
        'em_norm': em_norm[best_idx],
        'cg_norm': cg_norm[best_idx],
        'w': w_values[best_idx],
    }

    # 回溯: 翻译成各段的 (dr, gt, em, cg)
    idx3_opt, idx2_opt, idx1_opt, s4_opt_i = path_info[best_idx]

    s4 = stage3[idx3_opt]
    s4_dr, s4_gt = SCHEMES[s4_opt_i]
    # 重新算s4的em/cg
    _, _, em4, cg4 = simulate_one_period(s4[2], s4[3], s4_dr, s4_gt, 3)

    s3 = stage3[idx3_opt]
    s3_dr, s3_gt, em3, cg3 = s3[0], s3[1], s3[4], s3[5]

    s2 = stage2[idx2_opt]
    s2_dr, s2_gt, em2, cg2 = s2[0], s2[1], s2[4], s2[5]

    s1 = stage1[idx1_opt]
    s1_dr, s1_gt, em1, cg1 = s1[0], s1[1], s1[4], s1[5]

    best['periods'] = [
        {'dr': s1_dr, 'gt': s1_gt, 'em': em1, 'cg': cg1},
        {'dr': s2_dr, 'gt': s2_gt, 'em': em2, 'cg': cg2},
        {'dr': s3_dr, 'gt': s3_gt, 'em': em3, 'cg': cg3},
        {'dr': s4_dr, 'gt': s4_gt, 'em': em4, 'cg': cg4},
    ]

    print(f"  最优路径: idx={best_idx}  w={best['w']:.10f}  "
          f"总排放={best['total_emission']/1000:.2f}kg  "
          f"总拥堵={best['total_congestion']:.4f}")

    # ── 输出CSV ──
    csv_path = os.path.join(os.path.dirname(__file__), 'q3_all_strategies.csv')
    print(f"  写入CSV: {csv_path} ...")
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            '路径编号', '时段1方案', '时段2方案', '时段3方案', '时段4方案',
            '时段1绕行%', '时段1绿灯s', '时段2绕行%', '时段2绿灯s',
            '时段3绕行%', '时段3绿灯s', '时段4绕行%', '时段4绿灯s',
            '时段1排放_g', '时段2排放_g', '时段3排放_g', '时段4排放_g',
            '时段1拥堵系数', '时段2拥堵系数', '时段3拥堵系数', '时段4拥堵系数',
            '总排放_g', '总拥堵系数', '排放归一化值', '拥堵归一化值', 'w值',
        ])

        # 分批写入, 减少回溯计算
        for batch_start in range(0, len(path_info), 10000):
            batch_end = min(batch_start + 10000, len(path_info))
            rows = []
            for path_idx in range(batch_start, batch_end):
                idx3_p, idx2_p, idx1_p, s4_i = path_info[path_idx]
                s3_p = stage3[idx3_p]
                s2_p = stage2[idx2_p]
                s1_p = stage1[idx1_p]
                s4_dr_p, s4_gt_p = SCHEMES[s4_i]

                # 重算s4
                _, _, em4_p, cg4_p = simulate_one_period(s3_p[2], s3_p[3], s4_dr_p, s4_gt_p, 3)

                rows.append([
                    path_idx + 1,
                    f'{s1_p[0]*100:.0f}%+{s1_p[1]}s',
                    f'{s2_p[0]*100:.0f}%+{s2_p[1]}s',
                    f'{s3_p[0]*100:.0f}%+{s3_p[1]}s',
                    f'{s4_dr_p*100:.0f}%+{s4_gt_p}s',
                    s1_p[0]*100, s1_p[1], s2_p[0]*100, s2_p[1],
                    s3_p[0]*100, s3_p[1], s4_dr_p*100, s4_gt_p,
                    s1_p[4], s2_p[4], s3_p[4], em4_p,
                    s1_p[5], s2_p[5], s3_p[5], cg4_p,
                    all_emissions[path_idx],
                    all_congestions[path_idx],
                    em_norm[path_idx],
                    cg_norm[path_idx],
                    w_values[path_idx],
                ])
            writer.writerows(rows)
            print(f"    写入 {batch_start+1}~{batch_end} / {len(path_info)}")

    print(f"  CSV写入完成! ({time.time()-t0:.1f}s)")

    # 统计
    print(f"  归一化检查 — em_norm.sum() = {em_norm.sum():.15f}")
    print(f"  归一化检查 — cg_norm.sum() = {cg_norm.sum():.15f}")
    print(f"  w值范围: [{w_values.min():.10f}, {w_values.max():.10f}]")
    print(f"  w值均值: {w_values.mean():.10f}  std: {w_values.std():.10f}")

    return best, em_norm, cg_norm, w_values, all_emissions, all_congestions, csv_path


def simulate_baseline_sequence():
    """四个时段全用基线方案(20%绕行+35s绿灯)"""
    on_road = {e: float(INITIAL_VEHICLES[e]) for e in EDGES}
    prev_out = {e: 0.0 for e in EDGES}

    em_periods, cg_periods = [], []
    for t in range(TIME_PERIODS):
        on_road, prev_out, em, cg = simulate_one_period(on_road, prev_out, 0.20, 35, t)
        em_periods.append(em)
        cg_periods.append(cg)

    return {
        'total_emission': sum(em_periods),
        'total_congestion': sum(cg_periods),
        'em_per_period': em_periods,
        'cg_per_period': cg_periods,
    }


def print_results(best, baseline, em_norm, cg_norm, w_values, all_em, all_cg):
    """打印对比结果"""
    p = best['periods']

    print(f"\n{'='*80}")
    print(f"  最优策略  vs  基线策略  (全局归一化, 碳排放:拥堵 = 1:1)")
    print(f"{'='*80}")

    print(f"\n  {'方案':>12} {'时段1':>16} {'时段2':>16} {'时段3':>16} {'时段4':>16}")
    print(f"  {'─'*76}")
    opt_schemes = [f"绕行{p[t]['dr']*100:.0f}%+绿灯{p[t]['gt']}s" for t in range(4)]
    print(f"  {'最优策略':>12} {opt_schemes[0]:>16} {opt_schemes[1]:>16} "
          f"{opt_schemes[2]:>16} {opt_schemes[3]:>16}")
    print(f"  {'基线策略':>12} {'绕行20%+绿灯35s':>16} {'绕行20%+绿灯35s':>16} "
          f"{'绕行20%+绿灯35s':>16} {'绕行20%+绿灯35s':>16}")

    # 基线的归一化值
    sum_em = all_em.sum()
    sum_cg = all_cg.sum()
    baseline_em_norm = baseline['total_emission'] / sum_em
    baseline_cg_norm = baseline['total_congestion'] / sum_cg
    baseline_w = 0.5 * baseline_em_norm + 0.5 * baseline_cg_norm

    print(f"\n  {'指标':>16} {'最优策略':>18} {'基线策略':>18} {'变化':>12}")
    print(f"  {'─'*65}")
    print(f"  {'总碳排放(kg)':>16} {best['total_emission']/1000:>18.2f} "
          f"{baseline['total_emission']/1000:>18.2f} "
          f"{(best['total_emission']-baseline['total_emission'])/baseline['total_emission']*100:>+11.1f}%")
    print(f"  {'总拥堵系数':>16} {best['total_congestion']:>18.4f} "
          f"{baseline['total_congestion']:>18.4f} "
          f"{(best['total_congestion']-baseline['total_congestion'])/baseline['total_congestion']*100:>+11.1f}%")
    print(f"  {'碳排放归一化':>16} {best['em_norm']:>18.8f} "
          f"{baseline_em_norm:>18.8f} —")
    print(f"  {'拥堵归一化':>16} {best['cg_norm']:>18.8f} "
          f"{baseline_cg_norm:>18.8f} —")
    print(f"  {'w = 综合得分':>16} {best['w']:>18.8f} "
          f"{baseline_w:>18.8f} "
          f"{(best['w']-baseline_w)/baseline_w*100:>+11.1f}%")

    print(f"\n  各时段详细:")
    print(f"  {'时段':>6} {'绕行%':>8} {'绿灯s':>8} {'排放(kg)':>12} {'拥堵系数':>12}")
    for t in range(4):
        print(f"  T{t+1:>5} {p[t]['dr']*100:>7.0f}% {p[t]['gt']:>7}s "
              f"{p[t]['em']/1000:>12.2f} {p[t]['cg']:>12.4f}")

    print(f"\n  基线各时段:")
    for t in range(4):
        print(f"  T{t+1:>5} {'20%':>7} {'35s':>7} "
              f"{baseline['em_per_period'][t]/1000:>12.2f} "
              f"{baseline['cg_per_period'][t]:>12.4f}")


# ══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("╔" + "═" * 78 + "╗")
    print("║  问题三: 兼顾拥堵缓解与碳排放的疏导策略                            ║")
    print("║  全枚举 16⁴=65536路径 | 全局归一化 | 1:1加权                      ║")
    print("╚" + "═" * 78 + "╝")

    best, em_norm, cg_norm, w_values, all_em, all_cg, csv_path = enumerate_all_paths()
    baseline = simulate_baseline_sequence()
    print_results(best, baseline, em_norm, cg_norm, w_values, all_em, all_cg)

    # ── 结论 ──
    p = best['periods']
    em_change = (best['total_emission'] - baseline['total_emission']) / baseline['total_emission'] * 100
    cg_change = (best['total_congestion'] - baseline['total_congestion']) / baseline['total_congestion'] * 100
    sum_em = all_em.sum()
    sum_cg = all_cg.sum()
    bl_w = 0.5 * baseline['total_emission'] / sum_em + 0.5 * baseline['total_congestion'] / sum_cg

    print(f"\n{'='*80}")
    print(f"  策略评估结论")
    print(f"{'='*80}")
    print(f"""
    1. 最优策略序列:
       时段1: 绕行{p[0]['dr']*100:.0f}% + 绿灯{p[0]['gt']}s  (排放={p[0]['em']/1000:.1f}kg, 拥堵={p[0]['cg']:.4f})
       时段2: 绕行{p[1]['dr']*100:.0f}% + 绿灯{p[1]['gt']}s  (排放={p[1]['em']/1000:.1f}kg, 拥堵={p[1]['cg']:.4f})
       时段3: 绕行{p[2]['dr']*100:.0f}% + 绿灯{p[2]['gt']}s  (排放={p[2]['em']/1000:.1f}kg, 拥堵={p[2]['cg']:.4f})
       时段4: 绕行{p[3]['dr']*100:.0f}% + 绿灯{p[3]['gt']}s  (排放={p[3]['em']/1000:.1f}kg, 拥堵={p[3]['cg']:.4f})

    2. 与全基线(20%+35s×4)对比:
       - 总碳排放: {best['total_emission']/1000:.2f} kg vs {baseline['total_emission']/1000:.2f} kg ({em_change:+.1f}%)
       - 总拥堵系数: {best['total_congestion']:.4f} vs {baseline['total_congestion']:.4f} ({cg_change:+.1f}%)
       - 综合得分w: {best['w']:.8f} vs {bl_w:.8f} ({(best['w']-bl_w)/bl_w*100:+.1f}%)

    3. 全局归一化检验:
       - 碳排放归一化 sum = {em_norm.sum():.6f} (应=1)
       - 拥堵系数归一化 sum = {cg_norm.sum():.6f} (应=1)

    4. CSV文件: {csv_path}
       包含全部 65536 条策略的完整数据
    """)

    print("程序运行完毕.\n")
