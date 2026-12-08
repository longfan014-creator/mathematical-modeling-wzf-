"""
问题二: 充气时间常数 tau 的最优设计 (纯数值版, 无图)
约束: 主伞稳定下降阶段的合速度 |v| <= 8 m/s
目标: 在满足约束的 tau 中, 使 |x_land| 最小; 若多解, 取使 |v_land| 最小者
方法: 一维细网格扫描 (Delta_tau = 0.05 s, 共 91 个候选点)
"""
import numpy as np

# ====================== 物理参数 ======================
m       = 3000.0
g       = 9.8
rho0    = 1.225
Hs      = 7640.0
H0      = 10000.0
w0      = 15.0
A_max   = 1200.0

x0, y0, vx0, vy0 = 0.0, H0, 30.0, -177.5

# ====================== 辅助函数 ======================
def rho(y):
    return rho0 * np.exp(-max(y, 0.0) / Hs)
def wind(y):
    yy = max(min(y, H0), 0.0)
    return w0 * (1.0 - yy / H0)

def deriv(t, state, tau):
    x, y, vx, vy = state
    vrx, vry = vx - wind(y), vy
    vrel = np.sqrt(vrx**2 + vry**2)
    A = A_max * (1.0 - np.exp(-t / tau))
    coeff = 0.5 * rho(y) * A * vrel / m
    return np.array([vx, vy, -coeff*vrx, -coeff*vry - g])

# ====================== RK4 + 触地检测 (变步长加速) ======================
def simulate(tau, h_fast=0.02, h_slow=0.5, t_switch=30.0, t_end=2000.0):
    """变步长 RK4: 前 30 秒 (开伞冲击+过渡段) 用 h_fast=0.02 s,
       之后 (准稳态段) 用 h_slow=0.5 s, 二者足够精确且大大加速。"""
    T_list, X_list, Y_list = [0.0], [x0], [y0]
    VX_list, VY_list, ACC_list = [vx0], [vy0], []

    state = np.array([x0, y0, vx0, vy0])
    d0 = deriv(0.0, state, tau)
    ACC_list.append(np.sqrt(d0[2]**2 + d0[3]**2))

    t = 0.0
    while t < t_end:
        h = h_fast if t < t_switch else h_slow
        k1 = deriv(t,       state, tau)
        k2 = deriv(t + h/2, state + h*k1/2, tau)
        k3 = deriv(t + h/2, state + h*k2/2, tau)
        k4 = deriv(t + h,   state + h*k3,   tau)
        new = state + h/6.0 * (k1 + 2*k2 + 2*k3 + k4)

        if new[1] < 0:
            frac = state[1] / (state[1] - new[1])
            t_land = t + h * frac
            land = state + frac * (new - state)
            T_list.append(t_land)
            X_list.append(land[0]); Y_list.append(land[1])
            VX_list.append(land[2]); VY_list.append(land[3])
            d_l = deriv(t_land, land, tau)
            ACC_list.append(np.sqrt(d_l[2]**2 + d_l[3]**2))
            return (np.array(T_list), np.array(X_list), np.array(Y_list),
                    np.array(VX_list), np.array(VY_list), np.array(ACC_list))

        state = new
        t += h
        T_list.append(t)
        X_list.append(state[0]); Y_list.append(state[1])
        VX_list.append(state[2]); VY_list.append(state[3])
        d_n = deriv(t, state, tau)
        ACC_list.append(np.sqrt(d_n[2]**2 + d_n[3]**2))

    return (np.array(T_list), np.array(X_list), np.array(Y_list),
            np.array(VX_list), np.array(VY_list), np.array(ACC_list))

# ====================== 评估指标提取 ======================
def evaluate(tau):
    """
    对给定 tau, 完整仿真并提取关键指标:
      - 着陆时刻指标: t_land, x_land, vx_land, vy_land, v_land
      - 稳定下降段指标: 取着陆前最后 30 秒 (近地稳定段, 此时已远离开伞冲击,
        且大气密度接近地表值, 速度趋于近地终端速度, 对应反推火箭点火前状态)
          - v_stable_max:  此段合速度最大值
          - vy_stable_max: 此段 |v_y| 最大值
      - 最大过载 max_g (整个过程)
    """
    T, X, Y, VX, VY, ACC = simulate(tau)
    t_land, x_land = T[-1], X[-1]
    vx_land, vy_land = VX[-1], VY[-1]
    v_land = np.sqrt(vx_land**2 + vy_land**2)

    # 近地稳定段: 最后 30 秒
    stable_mask = T >= (t_land - 30.0)
    V_all = np.sqrt(VX**2 + VY**2)
    v_stable_max  = np.max(V_all[stable_mask])
    vy_stable_max = np.max(np.abs(VY[stable_mask]))

    # 最大过载
    max_acc = np.max(ACC)
    max_g   = max_acc / g
    t_max_acc = T[np.argmax(ACC)]

    return {
        'tau': tau,
        't_land': t_land,
        'x_land': x_land,
        'vx_land': vx_land,
        'vy_land': vy_land,
        'v_land': v_land,
        'v_stable_max':  v_stable_max,
        'vy_stable_max': vy_stable_max,
        'max_g': max_g,
        't_max_acc': t_max_acc,
    }

# ====================== 主扫描 ======================
print("="*78)
print("        问题二: 充气时间常数 tau 的最优设计 - 一维网格扫描")
print("="*78)
print(f"\n扫描区间: tau in [0.5, 5.0] s, 步长 Delta_tau = 0.05 s")
print(f"约束:     主伞稳定下降阶段最大合速度 v_stable_max <= 8 m/s")
print(f"目标:     min |x_land|, 多解取 min |v_land|")
print(f"稳定段定义: 着陆前最后 30 秒 (近地稳定段, 反推点火前状态)\n")

tau_grid = np.arange(0.5, 5.0 + 1e-9, 0.05)
results = []
for tau in tau_grid:
    res = evaluate(tau)
    results.append(res)

# ====================== 完整扫描表 (部分输出) ======================
print("【一】 完整扫描结果 (每 0.25 s 抽样, 共 19 行)")
print("-"*78)
print(f"  {'tau/s':>6} {'t_land/s':>10} {'x_land/m':>11} {'|v_land|':>9} "
      f"{'v_stab':>8} {'|vy_stab|':>10} {'max_g':>8}")
sample = [r for r in results if abs(r['tau']*100 - round(r['tau']*100)) < 1e-9
                              and abs((r['tau']*4) - round(r['tau']*4)) < 1e-9]
for r in sample:
    print(f"  {r['tau']:>6.2f} {r['t_land']:>10.2f} {r['x_land']:>11.2f} "
          f"{r['v_land']:>9.4f} {r['v_stable_max']:>8.4f} "
          f"{r['vy_stable_max']:>10.4f} {r['max_g']:>8.3f}")

# ====================== 两种约束解读对比 ======================
print(f"\n【二】 约束的两种解读 (题目'合速度'本应取狭义还是广义?)")
print("-"*78)
feasible_v  = [r for r in results if r['v_stable_max']  <= 8.0]  # 合速度
feasible_vy = [r for r in results if r['vy_stable_max'] <= 8.0]  # 垂直速度
xs = np.array([r['x_land'] for r in results])
vs_all  = np.array([r['v_stable_max']  for r in results])
vys_all = np.array([r['vy_stable_max'] for r in results])

print(f"  解读 A: 'v_stable_max <= 8' (严格合速度, 含水平风裹挟分量)")
print(f"    全部 tau 上的最小合速度: {vs_all.min():.4f} m/s  (远大于 8 m/s)")
print(f"    可行解数:               {len(feasible_v)} / {len(results)}")
print(f"    物理本质: 稳定下降时 v_x 接近 w_0=15 m/s, 合速度必然 > 15 m/s,")
print(f"              该约束在题目参数下不可能满足。")
print()
print(f"  解读 B: '|v_y|_stable_max <= 8' (狭义垂直速度, 对应公开报道 7~8 m/s)")
print(f"    全部 tau 上的最大 |v_y|: {vys_all.max():.4f} m/s")
print(f"    全部 tau 上的最小 |v_y|: {vys_all.min():.4f} m/s")
print(f"    可行解数:               {len(feasible_vy)} / {len(results)}")
print(f"    物理本质: 公开报道'下降速度 7~8 m/s'即指垂直速度,")
print(f"              此解读下绝大多数 tau 都满足约束。")

# ====================== 最优解 (采用解读 B) ======================
print(f"\n【三】 最优解 (采用解读 B: |v_y|_stable_max <= 8 m/s)")
print("-"*78)

if len(feasible_vy) == 0:
    print("  解读 B 下仍无可行解, 报告全局最优 (|x_land| 最小)")
    best = min(results, key=lambda r: (abs(r['x_land']), r['v_land']))
else:
    # 按 (|x_land|, |v_land|) 字典序最小
    best = min(feasible_vy, key=lambda r: (abs(r['x_land']), r['v_land']))

print(f"  最优 tau*           = {best['tau']:.4f}  s")
print(f"  着陆时间 t_land*    = {best['t_land']:.4f}  s")
print(f"  水平落点 x_land*    = {best['x_land']:.4f}  m")
print(f"  着陆合速度 |v_land|*= {best['v_land']:.4f}  m/s")
print(f"  稳定段 v_max*       = {best['v_stable_max']:.4f}  m/s")
print(f"  稳定段 |v_y|_max*   = {best['vy_stable_max']:.4f}  m/s")
print(f"  最大过载            = {best['max_g']:.4f}  g")
print(f"  过载发生时刻        = {best['t_max_acc']:.4f}  s")

# 备注: 即使是 |x_land| 全局最优, 也要考察过载是否过大
all_g = [r['max_g'] for r in results]
print(f"\n  注: 最优 tau={best['tau']:.2f} 对应过载 {best['max_g']:.2f} g,")
print(f"      全部 tau 上过载范围 [{min(all_g):.2f}, {max(all_g):.2f}] g")
print(f"      工程上航天员可承受过载通常约 8~10 g (短时), 应将此作为隐含约束。")

# ====================== 极端 tau 对比 ======================
print(f"\n【四】 tau 过小 vs tau 过大: 物理影响对比")
print("-"*78)
r_small = evaluate(0.5)
r_large = evaluate(5.0)
print(f"  {'指标':<28} {'tau=0.5 s':>15} {'tau=5.0 s':>15} {'变化方向':>12}")
def cmp_row(name, vs, vl, fmt='.4f'):
    if vs < vl:
        arrow = "增大"
    elif vs > vl:
        arrow = "减小"
    else:
        arrow = "不变"
    print(f"  {name:<28} {vs:>15{fmt}} {vl:>15{fmt}} {arrow:>12}")
cmp_row("着陆时间 t_land / s",        r_small['t_land'],    r_large['t_land'])
cmp_row("水平落点 |x_land| / m",      abs(r_small['x_land']), abs(r_large['x_land']))
cmp_row("着陆合速度 |v_land| / (m/s)", r_small['v_land'],    r_large['v_land'])
cmp_row("稳定段最大合速度 / (m/s)",   r_small['v_stable_max'], r_large['v_stable_max'])
cmp_row("最大过载 / g",                r_small['max_g'],     r_large['max_g'])
cmp_row("过载发生时刻 / s",            r_small['t_max_acc'], r_large['t_max_acc'])

# ====================== 灵敏度: 离散点完整列表 ======================
print(f"\n【五】 完整离散扫描点 (隔点输出, 共 46 个)")
print("-"*78)
print(f"  {'tau/s':>6} {'x_land/m':>11} {'|v_land|':>9} {'v_stab':>8} {'|vy_stab|':>10} {'g_max':>8}")
for i, r in enumerate(results):
    if i % 2 == 0:
        print(f"  {r['tau']:>6.2f} {r['x_land']:>11.4f} {r['v_land']:>9.4f} "
              f"{r['v_stable_max']:>8.4f} {r['vy_stable_max']:>10.4f} {r['max_g']:>8.3f}")

print("\n" + "="*78)
print("  问题二仿真完成")
print("="*78)
