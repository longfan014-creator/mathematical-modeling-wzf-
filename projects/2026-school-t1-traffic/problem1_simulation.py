# -*- coding: utf-8 -*-
"""
2026 湖南师大数学建模 A 题  ——  问题一实现
======================================================
任务: 建立路段车辆数演化模型, 在基准方案 (β=20%, g=35s) 下
      推演 4 个时段的交通运行状态, 识别主要拥堵路段及成因。

输出: 详细的逐路段、逐时段表格数据 (流入/流出/滞留/饱和度/平均速度等)
"""

import numpy as np
from collections import OrderedDict

# ============================================================
# 一、 题目数据
# ============================================================
# 表 3  交通需求 (4 个时段, 每段 5 min)
demand_O = [520, 640, 610, 500]   # O 点进入车辆数 (辆)
demand_S = [180, 220, 210, 170]   # S 点进入车辆数 (辆)

# 表 4  路段基础参数
# seg_length: 长度 km; seg_ref: 拥堵参考车辆数;
# v_free: 自由流速度 km/h; v_min: 最低运行速度 km/h
seg_length = {1: 0.8, 2: 0.7, 3: 0.9, 4: 1.5, 5: 1.4, 6: 0.5}
seg_ref    = {1: 300, 2: 280, 3: 320, 4: 220, 5: 240, 6: 180}
v_free     = {1: 55,  2: 50,  3: 55,  4: 45,  5: 45,  6: 40}
v_min      = {1: 10,  2: 10,  3: 10,  4: 8,   5: 8,   6: 8}

# 表 5  固定通行能力 (5 min 内最大通过车辆数)
seg_fixed_cap = {1: 420, 3: 500, 4: 210, 5: 260}

# 表 6  初始滞留车辆数
seg_init = {1: 60, 2: 80, 3: 40, 4: 20, 5: 30, 6: 30}

# 表 7  B 点信号配时 -> (路段2 容量, 路段6 容量)
signal_cap = {25: (225, 262), 30: (270, 225),
              35: (315, 187), 40: (360, 150)}

# 表 8  排放因子 (g/km), 按平均速度区间
def emission_factor(v):
    """v: km/h, 返回单位距离碳排放因子 g/km"""
    if v < 10:  return 330
    if v < 20:  return 260
    if v < 30:  return 210
    if v < 40:  return 180
    if v < 50:  return 170
    return 185

# ============================================================
# 二、 仿真核心 (守恒方程逐时段推演)
# ============================================================
def simulate(beta_list, g_list, verbose=True):
    """
    参数:
        beta_list: 4 个时段的 O 点绕行比例, 如 [0.20]*4
        g_list:    4 个时段的 B 点主通道绿灯时长, 如 [35]*4
        verbose:   是否打印详细过程
    返回:
        records: 字典, 包含每时段每路段的所有指标
    """
    T = len(beta_list)
    # 状态: 每路段每时段末车辆数 N[i][t]
    N = {i: [seg_init[i]] for i in range(1, 7)}
    # 流量记录
    flows = {i: {'in': [], 'out': [], 'req': []} for i in range(1, 7)}
    # 容量记录 (随时段变化)
    caps  = {i: [] for i in range(1, 7)}

    for t in range(T):
        beta = beta_list[t]
        g    = g_list[t]
        c2, c6 = signal_cap[g]
        # 当前时段各路段容量
        C = {1: seg_fixed_cap[1], 2: c2, 3: seg_fixed_cap[3],
             4: seg_fixed_cap[4], 5: seg_fixed_cap[5], 6: c6}
        for i in range(1, 7):
            caps[i].append(C[i])

        # ---------- O 点 / S 点 输入分流 ----------
        q1_in = (1 - beta) * demand_O[t]
        q4_in = beta       * demand_O[t]
        q6_in = demand_S[t]

        # ---------- 路段 1、4 (无信号灯, 容量固定) ----------
        q1_out = min(N[1][-1] + q1_in, C[1])
        q4_out = min(N[4][-1] + q4_in, C[4])

        # ---------- 路段 2、6 上游输入 ----------
        q2_in_actual = q1_out      # 路段 1 流出 = 路段 2 流入
        q6_in_actual = q6_in       # S 点 = 路段 6 流入

        # ---------- 路段 2、6 请求流出 (受 B 点信号容量限制) ----------
        q2_req = min(N[2][-1] + q2_in_actual, C[2])
        q6_req = min(N[6][-1] + q6_in_actual, C[6])

        # ---------- B 点冲突处理: 二路汇入 C_3 ----------
        total_req_to_B = q2_req + q6_req
        if total_req_to_B > C[3]:
            factor = C[3] / total_req_to_B
            q2_out = q2_req * factor
            q6_out = q6_req * factor
            conflict = True
        else:
            q2_out = q2_req
            q6_out = q6_req
            conflict = False

        # ---------- 路段 3、5 流出 (D 为吸收节点) ----------
        q3_in_actual = q2_out + q6_out
        q5_in_actual = q4_out
        q3_out = min(N[3][-1] + q3_in_actual, C[3])
        q5_out = min(N[5][-1] + q5_in_actual, C[5])

        # ---------- 更新各路段车辆数 ----------
        ins  = {1: q1_in, 2: q2_in_actual, 3: q3_in_actual,
                4: q4_in, 5: q5_in_actual, 6: q6_in_actual}
        outs = {1: q1_out, 2: q2_out, 3: q3_out,
                4: q4_out, 5: q5_out, 6: q6_out}
        reqs = {1: q1_out, 2: q2_req, 3: q3_out,
                4: q4_out, 5: q5_out, 6: q6_req}

        for i in range(1, 7):
            N[i].append(N[i][-1] + ins[i] - outs[i])
            flows[i]['in'].append(ins[i])
            flows[i]['out'].append(outs[i])
            flows[i]['req'].append(reqs[i])

    return {
        'N': N, 'flows': flows, 'caps': caps,
        'beta_list': beta_list, 'g_list': g_list,
    }

# ============================================================
# 三、 派生指标: 饱和度、速度、排放因子、排队
# ============================================================
def compute_derived(records):
    N = records['N']
    derived = {}
    T = len(records['beta_list'])
    for i in range(1, 7):
        sat   = []   # 饱和度 V/C = N / N_ref
        speed = []   # Greenshields 速度
        ef    = []   # 排放因子
        queue = []   # 排队车辆数 = max(0, N(t-1) + q_in - C)
        N_jam = seg_ref[i]   # 取拥堵参考值作为阻塞密度
        for t in range(T):
            n_t = N[i][t+1]
            sat.append(n_t / N_jam)
            # Greenshields: v = v_free * (1 - N / N_jam), 不低于 v_min
            v = v_free[i] * (1 - n_t / N_jam)
            v = max(v, v_min[i])
            speed.append(v)
            ef.append(emission_factor(v))
            # 排队 = 请求流出 - 实际流出 + 容量被卡的部分;
            # 简化为: 想走但没走掉的车
            n_prev = N[i][t]
            q_in   = records['flows'][i]['in'][t]
            cap    = records['caps'][i][t]
            q_blocked = max(0, n_prev + q_in - cap)
            queue.append(q_blocked)
        derived[i] = {'sat': sat, 'speed': speed,
                      'ef': ef, 'queue': queue}
    return derived

# ============================================================
# 四、 表格输出
# ============================================================
def hline(width=92, ch='='):
    print(ch * width)

def print_header(title):
    hline()
    print(f"  {title}")
    hline()

def fmt(x, w=8, p=1):
    """格式化数字, 保留 p 位小数, 宽度 w"""
    if isinstance(x, bool):
        return f"{'是' if x else '否':>{w}}"
    if isinstance(x, str):
        return f"{x:>{w}}"
    return f"{x:>{w}.{p}f}"

def print_inputs(beta_list, g_list):
    print_header("【表 0】 仿真输入: 基准方案参数")
    print(f"{'时段':>6} {'O点需求':>10} {'S点需求':>10} "
          f"{'绕行比例β':>12} {'主通道绿灯g':>14} "
          f"{'路段2容量':>12} {'路段6容量':>12}")
    print('-' * 92)
    for t in range(len(beta_list)):
        c2, c6 = signal_cap[g_list[t]]
        print(f"{t+1:>6d} {demand_O[t]:>10d} {demand_S[t]:>10d} "
              f"{beta_list[t]*100:>10.0f} % "
              f"{g_list[t]:>10d} s   "
              f"{c2:>12d} {c6:>12d}")
    print()

def print_flows_per_segment(records):
    """逐路段输出 4 个时段的流入、流出、滞留"""
    print_header("【表 1】 各路段流量与车辆数演化  (单位: 辆)")
    print(f"{'路段':>4} {'时段':>4} {'初始/上段末':>12} "
          f"{'本段流入':>10} {'请求流出':>10} {'实际流出':>10} "
          f"{'容量':>8} {'本段末滞留':>12} "
          f"{'是否受限':>10}")
    print('-' * 92)
    for i in range(1, 7):
        for t in range(4):
            n_prev  = records['N'][i][t]
            n_now   = records['N'][i][t+1]
            q_in    = records['flows'][i]['in'][t]
            q_req   = records['flows'][i]['req'][t]
            q_out   = records['flows'][i]['out'][t]
            cap     = records['caps'][i][t]
            limited = abs(q_req - q_out) > 1e-3 or q_req >= cap - 1e-3
            tag = '★容量受限' if limited else '畅通'
            print(f"{i:>4d} {t+1:>4d} {n_prev:>12.1f} "
                  f"{q_in:>10.1f} {q_req:>10.1f} {q_out:>10.1f} "
                  f"{cap:>8d} {n_now:>12.1f} "
                  f"{tag:>10}")
        print('-' * 92)
    print()

def print_state_matrix(records, derived):
    """打印车辆数、饱和度、速度的矩阵视图 (路段 × 时段)"""
    print_header("【表 2】 各路段车辆数 N(t)  (行 = 路段, 列 = 时段末)")
    print(f"{'路段':>6}", end='')
    for t in range(4):
        print(f"{'时段'+str(t+1):>12}", end='')
    print(f"{'平均':>12}")
    print('-' * 92)
    for i in range(1, 7):
        print(f"{i:>6d}", end='')
        vals = [records['N'][i][t+1] for t in range(4)]
        for v in vals:
            print(f"{v:>12.1f}", end='')
        print(f"{np.mean(vals):>12.1f}")
    print()

    print_header("【表 3】 各路段饱和度 V/C = N(t) / 拥堵参考值")
    print(f"{'路段':>6}{'参考值':>10}", end='')
    for t in range(4):
        print(f"{'时段'+str(t+1):>12}", end='')
    print(f"{'最大值':>12}{'状态':>10}")
    print('-' * 92)
    for i in range(1, 7):
        sats = derived[i]['sat']
        max_sat = max(sats)
        if max_sat >= 1.0:
            status = '严重拥堵'
        elif max_sat >= 0.7:
            status = '中度拥堵'
        else:
            status = '畅通'
        print(f"{i:>6d}{seg_ref[i]:>10d}", end='')
        for s in sats:
            mark = '*' if s >= 1.0 else ('.' if s >= 0.7 else ' ')
            print(f"{s:>11.2f}{mark}", end='')
        print(f"{max_sat:>12.2f}{status:>10}")
    print()
    print("  注: * 标记 V/C ≥ 1.0 (超过拥堵参考值);  . 标记 V/C ≥ 0.7 (预警)")
    print()

def print_speed_emission(derived):
    """打印速度和排放因子"""
    print_header("【表 4】 各路段平均速度 (km/h)  —  Greenshields 模型")
    print(f"{'路段':>6}{'自由流速':>10}", end='')
    for t in range(4):
        print(f"{'时段'+str(t+1):>12}", end='')
    print()
    print('-' * 92)
    for i in range(1, 7):
        print(f"{i:>6d}{v_free[i]:>10d}", end='')
        for v in derived[i]['speed']:
            print(f"{v:>12.1f}", end='')
        print()
    print()

    print_header("【表 5】 各路段对应排放因子 (g/km)")
    print(f"{'路段':>6}", end='')
    for t in range(4):
        print(f"{'时段'+str(t+1):>12}", end='')
    print()
    print('-' * 92)
    for i in range(1, 7):
        print(f"{i:>6d}", end='')
        for ef in derived[i]['ef']:
            print(f"{ef:>12d}", end='')
        print()
    print()

def print_bottleneck_analysis(records, derived):
    """瓶颈识别与成因分析"""
    print_header("【表 6】 瓶颈识别与成因诊断")
    print()
    print("  ◆ 评估指标: (1) 最大 V/C  (2) 容量受限次数  (3) 末段滞留量")
    print()
    print(f"{'路段':>4}{'路径':>12}{'最大V/C':>10}"
          f"{'受限时段数':>12}{'末段滞留':>12}"
          f"{'排队峰值':>12}{'诊断结论':>16}")
    print('-' * 92)
    paths = {1: 'O→A', 2: 'A→B(主)', 3: 'B→D',
             4: 'O→C(绕)', 5: 'C→D', 6: 'S→B(支)'}
    diagnoses = []
    for i in range(1, 7):
        max_sat = max(derived[i]['sat'])
        # 受限时段数: 请求 > 实际 的次数 (或请求 = 容量)
        n_limited = 0
        for t in range(4):
            req = records['flows'][i]['req'][t]
            out = records['flows'][i]['out'][t]
            cap = records['caps'][i][t]
            if abs(req - out) > 1e-3 or req >= cap - 1e-3:
                n_limited += 1
        last_N = records['N'][i][-1]
        max_queue = max(derived[i]['queue'])

        if max_sat >= 1.0:
            diag = '★ 主要瓶颈'
        elif max_sat >= 0.7:
            diag = '次级瓶颈'
        elif n_limited > 0:
            diag = '容量临界'
        else:
            diag = '运行畅通'
        diagnoses.append((i, max_sat, n_limited, last_N, max_queue, diag))

        print(f"{i:>4d}{paths[i]:>12}{max_sat:>10.2f}"
              f"{n_limited:>12d}{last_N:>12.1f}"
              f"{max_queue:>12.1f}{diag:>16}")
    print()
    return diagnoses

def print_summary(records, derived, diagnoses):
    """总结性结论"""
    print_header("【结论】 问题一  ——  拥堵路段识别与成因分析")
    print()

    # 1. 主瓶颈
    bottlenecks = [d for d in diagnoses if d[1] >= 1.0]
    if bottlenecks:
        print("  1. 主要拥堵路段:")
        for i, sat, lim, lastN, q, _ in bottlenecks:
            print(f"     ★ 路段 {i}: 最大 V/C = {sat:.2f}, "
                  f"末段滞留 {lastN:.0f} 辆, 排队峰值 {q:.0f} 辆")
        print()

    # 2. 路段 2 与路段 6 的耦合
    print("  2. 瓶颈成因 (定量分析):")
    print()
    print("     (a) 路段 2 (A→B) 是首要瓶颈:")
    print(f"         · 主通道唯一通路, 承接 80% 的 O 点车辆 (基准 β=20%);")
    print(f"         · 受信号灯压制, g=35s 时容量仅 315 辆/5min;")
    print(f"         · 初始已滞留 80 辆, 各时段需求逐步累积。")
    sat2 = derived[2]['sat']
    print(f"         · V/C 由时段 1 的 {sat2[0]:.2f} 攀升至时段 4 的 {sat2[3]:.2f},")
    print(f"           最后两时段持续超载, 形成严重排队。")
    print()

    print("     (b) 路段 6 (S→B) 是次级瓶颈:")
    sat6 = derived[6]['sat']
    print(f"         · S 点支路单一进入通道;")
    print(f"         · 与路段 2 共享 B 点信号灯, 主通道 g=35s 时支路容量降至 187 辆/5min;")
    print(f"         · V/C 由时段 1 的 {sat6[0]:.2f} 升至时段 3 的峰值 {max(sat6):.2f},")
    print(f"           信号配时是路段 2 与 6 之间的零和分配。")
    print()

    print("     (c) 路段 1 (O→A) 为传导瓶颈:")
    sat1 = derived[1]['sat']
    print(f"         · 容量充足 (420 辆/5min), 本身不堵;")
    print(f"         · 但因路段 2 容量受限, 上游车辆在路段 1 累积,")
    print(f"           V/C 由 {sat1[0]:.2f} 升至 {max(sat1):.2f}, 呈现传导拥堵。")
    print()

    print("     (d) 绕行通道 (路段 4、5) 利用不足:")
    print(f"         · 基准 β=20%, 仅 {0.20*np.mean(demand_O):.0f} 辆/时段进入绕行;")
    print(f"         · 容量 210、260 辆/5min, 全程畅通 V/C 约 0;")
    print(f"         · 提示: 加大 β 有空间, 是问题三优化的关键方向。")
    print()

    # 3. 时段维度结论
    print("  3. 时段演化特征:")
    n2 = records['N'][2]
    print(f"     · 路段 2 滞留: 初始 {n2[0]:.0f} → "
          f"{n2[1]:.0f} → {n2[2]:.0f} → {n2[3]:.0f} → {n2[4]:.0f} 辆;")
    print(f"     · 拥堵单调累积, 时段 2 (需求 640 辆) 开始破阈, 时段 4 达峰;")
    print(f"     · 初始滞留 260 辆对后续累积有不可忽略的放大作用。")
    print()
    hline()

# ============================================================
# 五、 守恒性自检 (调试用, 验证模型正确性)
# ============================================================
def verify_conservation(records):
    print_header("【自检】 全网车辆守恒验证")
    print()
    total_inflow  = sum(demand_O) + sum(demand_S)
    total_init    = sum(seg_init.values())
    total_outflow = 0
    final_N       = 0
    # 离开系统的车辆 = 路段 3 流出 + 路段 5 流出
    for t in range(4):
        total_outflow += records['flows'][3]['out'][t]
        total_outflow += records['flows'][5]['out'][t]
    for i in range(1, 7):
        final_N += records['N'][i][-1]

    print(f"  初始滞留总车辆数         : {total_init:>10.1f} 辆")
    print(f"  4 时段总输入             : {total_inflow:>10.1f} 辆")
    print(f"  4 时段总输出 (离开系统)  : {total_outflow:>10.1f} 辆")
    print(f"  4 时段末路网总滞留       : {final_N:>10.1f} 辆")
    print(f"  守恒等式 (左) 输入+初始  : {total_init + total_inflow:>10.1f} 辆")
    print(f"  守恒等式 (右) 输出+滞留  : {total_outflow + final_N:>10.1f} 辆")
    err = (total_init + total_inflow) - (total_outflow + final_N)
    print(f"  偏差                     : {err:>10.4f} 辆  "
          f"({'✓ 守恒成立' if abs(err) < 0.01 else '✗ 守恒失败'})")
    print()

# ============================================================
# 六、 主程序
# ============================================================
if __name__ == '__main__':
    print()
    hline(92, '#')
    print("#  2026 数学建模 A 题  ——  问题一  交通流动过程仿真与拥堵分析")
    print("#  基准方案: β = 20%, g = 35 秒  (每时段相同)")
    hline(92, '#')
    print()

    beta_list = [0.20] * 4
    g_list    = [35]   * 4

    records = simulate(beta_list, g_list)
    derived = compute_derived(records)

    print_inputs(beta_list, g_list)
    print_flows_per_segment(records)
    print_state_matrix(records, derived)
    print_speed_emission(derived)
    diagnoses = print_bottleneck_analysis(records, derived)
    verify_conservation(records)
    print_summary(records, derived, diagnoses)
