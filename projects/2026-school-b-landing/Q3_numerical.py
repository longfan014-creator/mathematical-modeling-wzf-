"""
问题三: 不确定性下降落伞参数与搜救部署的联合优化 (纯数值版, 无图)
========================================================
不确定性: 开伞点位置(正态 σ=200m)、地表风速(均匀 12~18 m/s)、主伞面积(±5% 均匀)
决策变量: A_max ∈ [800,1600] m², τ ∈ [0.5,5] s; 3 个搜救点坐标 ∈ [-15,15]×[-15,15] km
目标:    主目标 min P(min{T1,T2,T3} > 300s); 次目标 min 平均到达时间
搜救速度: 30 m/s

算法: 外层网格扫描 + 内层蒙特卡洛仿真 + K-means 聚类确定搜救点
"""
import numpy as np
from sklearn.cluster import KMeans
import time

# ====================== 物理参数 ======================
m, g = 3000.0, 9.8
rho0, Hs, H0 = 1.225, 7640.0, 10000.0
vx0_, vy0_ = 30.0, -177.5

# ====================== 任务参数 ======================
RESCUE_SPEED = 30.0    # 搜救单位移动速度 m/s
T_THRESHOLD  = 300.0   # 搜救时间阈值 s
COVERAGE_R   = T_THRESHOLD * RESCUE_SPEED   # 9000 m
T_LAND_NOM   = 1149.0  # 标称着陆时间 s (用于动态部署)

# ====================== 辅助函数 ======================
def rho(y):
    return rho0 * np.exp(-max(y, 0.0) / Hs)

def wind(y, w0):
    yy = max(min(y, H0), 0.0)
    return w0 * (1.0 - yy / H0)

def deriv(t, state, tau, A_max, w0):
    x, y, vx, vy = state
    vrx = vx - wind(y, w0)
    vry = vy
    vrel = np.sqrt(vrx**2 + vry**2)
    A = A_max * (1.0 - np.exp(-t / tau))
    coeff = 0.5 * rho(y) * A * vrel / m
    return np.array([vx, vy, -coeff*vrx, -coeff*vry - g])

# ====================== 单次仿真 ======================
def simulate_landing(tau, A_max, w0, x0_init=0.0):
    """变步长 RK4: 前 10s h=0.05, 后段 h=0.5. 返回 x_land(m)"""
    state = np.array([x0_init, H0, vx0_, vy0_])
    t = 0.0
    while t < 2000.0:
        h = 0.05 if t < 10 else 0.5
        k1 = deriv(t,       state, tau, A_max, w0)
        k2 = deriv(t + h/2, state + h*k1/2, tau, A_max, w0)
        k3 = deriv(t + h/2, state + h*k2/2, tau, A_max, w0)
        k4 = deriv(t + h,   state + h*k3,   tau, A_max, w0)
        new = state + h/6.0 * (k1 + 2*k2 + 2*k3 + k4)
        if new[1] < 0:
            frac = state[1] / (state[1] - new[1])
            land = state + frac * (new - state)
            return land[0]
        state = new
        t += h
    return state[0]

# ====================== 蒙特卡洛抽样 ======================
def monte_carlo(A_max, tau, N=200, seed=42):
    """对给定 (A_max, tau) 抽 N 次, 返回 N 个二维落点 (xs, ys), 单位 m"""
    rng = np.random.default_rng(seed)
    # 三类不确定性独立抽样
    dx0  = rng.normal(0.0, 200.0, N)         # 开伞点 x 偏差 (正态 σ=200m)
    dy0  = rng.normal(0.0, 200.0, N)         # 开伞点 y 偏差 (横向)
    w0_s = rng.uniform(12.0, 18.0, N)        # 地表风速 (均匀分布)
    A_s  = A_max * rng.uniform(0.95, 1.05, N) # 主伞面积 (±5% 均匀)

    xs = np.zeros(N)
    ys = np.zeros(N)
    for i in range(N):
        # 飞行模型是二维(x-z 铅垂面), y 方向(横向)无激励
        x_flight = simulate_landing(tau, A_s[i], w0_s[i], x0_init=0.0)
        xs[i] = x_flight + dx0[i]   # 落点 x = 飞行漂移 + 开伞 x 偏差
        ys[i] = dy0[i]              # 落点 y = 开伞 y 偏差
    return xs, ys

# ====================== 搜救点优化 (K-means) ======================
def optimize_rescue_points(xs, ys, k=3):
    """K-means 聚类: 用 k 个聚类中心作为搜救点位置.
    这是关键加速技巧, 把 6 维搜救点优化降为聚类问题."""
    points = np.column_stack([xs, ys])
    km = KMeans(n_clusters=k, random_state=0, n_init=10).fit(points)
    return km.cluster_centers_   # shape (k, 2)

# ====================== 性能评估 ======================
def evaluate(xs, ys, rescue_pts, t_th=T_THRESHOLD, v=RESCUE_SPEED):
    """对每个落点, 算 min{T_j} (最快到达者).
    返回 (P_fail, T_avg, T_min_array)"""
    N = len(xs)
    T_min = np.zeros(N)
    for i in range(N):
        dists = np.sqrt((rescue_pts[:,0]-xs[i])**2 + (rescue_pts[:,1]-ys[i])**2)
        T_min[i] = np.min(dists) / v
    return np.mean(T_min > t_th), np.mean(T_min), T_min

# ====================== 动态部署评估 ======================
def evaluate_dynamic(xs, ys, A_max, tau, static_rp, t_land_nom=T_LAND_NOM):
    """动态部署: 利用下降时间(~1149s)让搜救单位提前移动.
    单位在 t=0 (开伞时刻) 即收到实测开伞位置, 立刻向预测落点出发.
    若 t_to_pred < t_land, 单位已到达预测点, 着陆后到达时间 = residual/v
    若 t_to_pred > t_land, 单位仍在赶路, 着陆后剩余时间 = t_to_pred - t_land + residual/v
    """
    N = len(xs)
    rng = np.random.default_rng(seed=42)
    dx0 = rng.normal(0.0, 200.0, N)
    dy0 = rng.normal(0.0, 200.0, N)

    x_pred_nom = simulate_landing(tau, A_max, 15.0, x0_init=0.0)
    T_arrive = np.zeros(N)

    for i in range(N):
        x_pred = x_pred_nom + dx0[i]
        y_pred = dy0[i]
        d_to_pred = np.sqrt((static_rp[:,0]-x_pred)**2 + (static_rp[:,1]-y_pred)**2)
        t_to_pred = d_to_pred / RESCUE_SPEED
        residual = np.sqrt((x_pred - xs[i])**2 + (y_pred - ys[i])**2)
        # 着陆后到达时间
        t_after_land = np.maximum(0.0, t_to_pred - t_land_nom) + residual / RESCUE_SPEED
        T_arrive[i] = np.min(t_after_land)

    return np.mean(T_arrive > T_THRESHOLD), np.mean(T_arrive), T_arrive

# ====================== 主程序 ======================
print("="*78)
print("              问题三: 联合优化与搜救部署 - 完整数值求解")
print("="*78)
print(f"\n任务参数:")
print(f"  搜救单位速度     = {RESCUE_SPEED} m/s")
print(f"  搜救时间阈值     = {T_THRESHOLD} s  ⇒ 覆盖半径 = {COVERAGE_R/1000:.1f} km")
print(f"  失败定义         = min{{T1,T2,T3}} > {T_THRESHOLD} s")

# ============ 【一】 外层网格扫描 ============
print(f"\n【一】 外层网格扫描")
print("-"*78)
print(f"  扫描区间: A_max ∈ [800, 1600] m², τ ∈ [0.5, 5] s")
print(f"  策略:     A_max 取 {{800,1000,1200,1400,1600}} (5 点),")
print(f"           τ 固定 2.0 s (基于问题二: τ 对 x_land 影响仅 0.2%)")
print(f"  内层:     每组参数 MC 抽样 N=200, K-means 聚类得搜救点")

A_grid   = np.array([800, 1000, 1200, 1400, 1600])
tau_fix  = 2.0
N_inner  = 200

results = []
t_start = time.time()
print(f"\n  {'A_max':>7} {'τ':>5} {'P_fail':>9} {'T_avg/s':>9} "
      f"{'σ_x/m':>8} {'σ_y/m':>8} {'mean_x/m':>10} {'耗时/s':>7}")

for A_m in A_grid:
    t0 = time.time()
    xs, ys = monte_carlo(A_m, tau_fix, N=N_inner, seed=42)
    rp = optimize_rescue_points(xs, ys)
    pf, ta, _ = evaluate(xs, ys, rp)
    dt = time.time() - t0
    results.append({
        'A_max': A_m, 'tau': tau_fix,
        'pfail': pf, 'tavg': ta,
        'rescue_pts': rp,
        'mean_x': xs.mean(), 'mean_y': ys.mean(),
        'std_x':  xs.std(),  'std_y':  ys.std(),
        'min_x':  xs.min(),  'max_x':  xs.max(),
        'min_y':  ys.min(),  'max_y':  ys.max(),
    })
    print(f"  {A_m:>7} {tau_fix:>5.1f} {pf:>9.4f} {ta:>9.3f} "
          f"{xs.std():>8.1f} {ys.std():>8.1f} {xs.mean():>10.2f} {dt:>7.2f}")

print(f"  --- 总耗时: {time.time()-t_start:.1f} s")

# 找最优 (按 P_fail 主目标, T_avg 次目标)
best = min(results, key=lambda r: (r['pfail'], r['tavg']))
print(f"\n  *** 最优方案 ***")
print(f"      A_max* = {best['A_max']} m²,  τ* = {best['tau']} s")
print(f"      P_fail = {best['pfail']:.4f}  (= {best['pfail']*100:.2f}%)")
print(f"      T_avg  = {best['tavg']:.3f} s")

# ============ 【二】 最优方案的落点云统计 ============
print(f"\n【二】 最优方案下的落点云完整统计 (用大样本 N=1500 验证)")
print("-"*78)
xs_b, ys_b = monte_carlo(best['A_max'], best['tau'], N=1500, seed=123)
print(f"  样本数: {len(xs_b)}")
print(f"  x 方向 (沿风向):")
print(f"    均值         = {xs_b.mean():.3f} m  ({xs_b.mean()/1000:.3f} km)")
print(f"    标准差       = {xs_b.std():.3f} m")
print(f"    最小值       = {xs_b.min():.3f} m")
print(f"    最大值       = {xs_b.max():.3f} m")
print(f"    极差         = {xs_b.max()-xs_b.min():.3f} m")
print(f"    25/50/75 分位 = {np.percentile(xs_b,25):.2f}, "
      f"{np.percentile(xs_b,50):.2f}, {np.percentile(xs_b,75):.2f} m")
print(f"  y 方向 (横向):")
print(f"    均值         = {ys_b.mean():.3f} m")
print(f"    标准差       = {ys_b.std():.3f} m")
print(f"    最小值       = {ys_b.min():.3f} m")
print(f"    最大值       = {ys_b.max():.3f} m")
print(f"    极差         = {ys_b.max()-ys_b.min():.3f} m")

# ============ 【三】 搜救点 K-means 聚类结果 ============
rp_b = optimize_rescue_points(xs_b, ys_b)
pf_b, ta_b, Tmin_b = evaluate(xs_b, ys_b, rp_b)
print(f"\n【三】 最优搜救点部署 (K-means 聚类, k=3)")
print("-"*78)
# 按 x 坐标排序输出
sorted_rp = rp_b[np.argsort(rp_b[:, 0])]
print(f"  {'编号':>5} {'X / m':>12} {'Y / m':>10} {'X / km':>9} {'Y / km':>9}")
for i, (rx, ry) in enumerate(sorted_rp):
    print(f"  {f'R{i+1}':>5} {rx:>12.2f} {ry:>10.2f} {rx/1000:>9.3f} {ry/1000:>9.3f}")

# 搜救点间距离统计
print(f"\n  搜救点间相互距离:")
n = len(sorted_rp)
for i in range(n):
    for j in range(i+1, n):
        d = np.sqrt((sorted_rp[i,0]-sorted_rp[j,0])**2 +
                    (sorted_rp[i,1]-sorted_rp[j,1])**2)
        print(f"    R{i+1} -- R{j+1}: {d:.2f} m  ({d/1000:.3f} km)")

# ============ 【四】 大样本下的最优方案性能 ============
print(f"\n【四】 最优方案性能验证 (N=1500)")
print("-"*78)
print(f"  失败概率 P_fail        = {pf_b:.6f}  ({pf_b*100:.4f}%)")
print(f"  平均到达时间 T_avg     = {ta_b:.4f} s")
print(f"  最大到达时间 T_max     = {Tmin_b.max():.4f} s")
print(f"  最小到达时间 T_min     = {Tmin_b.min():.4f} s")
print(f"  到达时间标准差         = {Tmin_b.std():.4f} s")
print(f"  到达时间 25/50/75 分位 = "
      f"{np.percentile(Tmin_b,25):.3f}, {np.percentile(Tmin_b,50):.3f}, "
      f"{np.percentile(Tmin_b,75):.3f} s")
print(f"  T_min > 300s 样本数    = {np.sum(Tmin_b > T_THRESHOLD)} / {len(Tmin_b)}")

# ============ 【五】 与未优化基线对比 ============
print(f"\n【五】 与未优化基线的对比")
print("-"*78)
# 未优化基线: 搜救点固定在区域角点 (不做 K-means)
rp_naive_km = np.array([[-10.0, -10.0], [-10.0, 10.0], [10.0, 0.0]])
rp_naive = rp_naive_km * 1000.0
pf_naive, ta_naive, Tmin_naive = evaluate(xs_b, ys_b, rp_naive)

print(f"  未优化基线: 搜救点固定在 (-10,-10), (-10,10), (10,0) km 角点位置")
print(f"  {'方案':<20} {'P_fail':>10} {'T_avg/s':>10} {'T_max/s':>10}")
print(f"  {'未优化静态':<20} {pf_naive:>10.4f} {ta_naive:>10.3f} {Tmin_naive.max():>10.3f}")
print(f"  {'K-means 优化静态':<20} {pf_b:>10.4f} {ta_b:>10.3f} {Tmin_b.max():>10.3f}")
print(f"\n  改善幅度:")
print(f"    T_avg 改善: {ta_naive-ta_b:.3f} s "
      f"(下降 {(ta_naive-ta_b)/ta_naive*100:.1f}%)")
print(f"    T_max 改善: {Tmin_naive.max()-Tmin_b.max():.3f} s")

# ============ 【六】 动态部署评估 ============
print(f"\n【六】 动态部署策略评估")
print("-"*78)
print(f"  原理: 搜救单位收到开伞实测位置后, 利用 ~{T_LAND_NOM:.0f}s 下降时间")
print(f"        提前向预测落点移动, 着陆瞬间已接近目标")

# 动态: 从未优化静态位置出发(展示动态对未优化部署的提升)
pf_dyn1, ta_dyn1, Tmin_dyn1 = evaluate_dynamic(xs_b, ys_b,
                              best['A_max'], best['tau'], rp_naive)
# 动态: 从 K-means 静态位置出发(展示动态对优化部署的进一步提升)
pf_dyn2, ta_dyn2, Tmin_dyn2 = evaluate_dynamic(xs_b, ys_b,
                              best['A_max'], best['tau'], rp_b)

print(f"\n  四种方案对比:")
print(f"  {'方案':<28} {'P_fail':>10} {'T_avg/s':>10} {'T_max/s':>10}")
print(f"  {'未优化静态':<28} {pf_naive:>10.4f} {ta_naive:>10.3f} {Tmin_naive.max():>10.3f}")
print(f"  {'未优化静态 + 动态调度':<28} {pf_dyn1:>10.4f} {ta_dyn1:>10.3f} {Tmin_dyn1.max():>10.3f}")
print(f"  {'K-means 优化静态':<28} {pf_b:>10.4f} {ta_b:>10.3f} {Tmin_b.max():>10.3f}")
print(f"  {'K-means 优化 + 动态调度':<28} {pf_dyn2:>10.4f} {ta_dyn2:>10.3f} {Tmin_dyn2.max():>10.3f}")

print(f"\n  动态相对静态的改善 (从未优化角点出发):")
print(f"    T_avg: {ta_naive:.2f} → {ta_dyn1:.2f} s "
      f"(节省 {ta_naive-ta_dyn1:.2f} s, 下降 {(ta_naive-ta_dyn1)/ta_naive*100:.1f}%)")
print(f"\n  动态相对静态的改善 (从 K-means 位置出发):")
print(f"    T_avg: {ta_b:.2f} → {ta_dyn2:.2f} s "
      f"(节省 {ta_b-ta_dyn2:.2f} s, 下降 {(ta_b-ta_dyn2)/ta_b*100:.1f}%)")

# ============ 【七】 A_max 灵敏度分析 ============
print(f"\n【七】 设计参数 A_max 灵敏度分析 (基于外层扫描结果)")
print("-"*78)
print(f"  {'A_max/m²':>10} {'P_fail':>9} {'T_avg/s':>9} {'σ_x/m':>8} "
      f"{'σ_y/m':>8} {'mean_x/m':>10} {'相对最优 ΔT/s':>15}")
for r in results:
    delta = r['tavg'] - best['tavg']
    print(f"  {r['A_max']:>10} {r['pfail']:>9.4f} {r['tavg']:>9.3f} "
          f"{r['std_x']:>8.1f} {r['std_y']:>8.1f} {r['mean_x']:>10.2f} {delta:>+15.3f}")

print(f"\n  规律: A_max 越大 ⇒ 终端速度越小 ⇒ 下降时间越长 ⇒ 风裹挟漂移更多")
print(f"        ⇒ 落点云 σ_x 增大 ⇒ T_avg 增大")
print(f"  最优 A_max* = {best['A_max']} m² (区间下限), "
      f"对应 T_avg = {best['tavg']:.3f} s")

# ============ 【八】 总结输出 ============
print(f"\n【八】 最终方案总结")
print("="*78)
print(f"  最优降落伞参数:")
print(f"    A_max* = {best['A_max']:.1f} m²")
print(f"    τ*     = {best['tau']:.1f} s")
print(f"\n  最优搜救部署 (K-means 聚类):")
for i, (rx, ry) in enumerate(sorted_rp):
    print(f"    R{i+1}: ({rx:.2f}, {ry:.2f}) m  =  "
          f"({rx/1000:.3f}, {ry/1000:.3f}) km")
print(f"\n  最优性能指标:")
print(f"    失败概率 P_fail   = {pf_b*100:.4f}%")
print(f"    平均到达时间 T_avg = {ta_b:.3f} s")
print(f"    最大到达时间 T_max = {Tmin_b.max():.3f} s")
print(f"\n  动态部署增益:")
print(f"    静态(K-means) T_avg = {ta_b:.3f} s")
print(f"    动态调度    T_avg   = {ta_dyn2:.3f} s")
print(f"    改善                = {ta_b-ta_dyn2:.3f} s "
      f"({(ta_b-ta_dyn2)/ta_b*100:.1f}%)")
print("="*78)
print("  问题三求解完成")
print("="*78)
