"""
问题三: 不确定性下降落伞参数与搜救部署的联合优化
========================================================
不确定性: 开伞点位置(正态 σ=200m)、地表风速(均匀 12~18 m/s)、主伞面积(±5% 均匀)
决策变量: A_max ∈ [800,1600], τ ∈ [0.5,5];  3 个搜救点坐标 ∈ [-15,15]×[-15,15] km
目标: min 失败概率 P(min{T1,T2,T3} > 300s);  失败概率相近时 min 平均到达时间
搜救速度: 30 m/s

输出: 6 张分析图
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse, Circle
import matplotlib.font_manager as fm
import os
from sklearn.cluster import KMeans

# ============ 中文字体 ============
_zh = [f.name for f in fm.fontManager.ttflist]
_pick = next((f for f in ['SimHei','Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP'] if f in _zh),
             'DejaVu Sans')
plt.rcParams['font.sans-serif'] = [_pick, 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11
print(f'字体: {_pick}')

# ============ 物理参数 ============
m, g = 3000.0, 9.8
rho0, Hs, H0 = 1.225, 7640.0, 10000.0
vx0_, vy0_ = 30.0, -177.5
RESCUE_SPEED = 30.0   # m/s
T_THRESHOLD  = 300.0  # s
A_NOMINAL    = 1200.0  # 仅用于初值参考

def rho(y):  return rho0 * np.exp(-max(y, 0.0) / Hs)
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

# ============ 变步长 RK4 ============
def simulate_landing(tau, A_max, w0, x0_init=0.0, y0_init=H0):
    """返回 (x_land, y_land) 落点二维坐标. y 方向落点假设为 0(随机扰动加到开伞点)"""
    state = np.array([x0_init, y0_init, vx0_, vy0_])
    t = 0.0
    while t < 2000.0:
        h = 0.05 if t < 20 else 1.0   # 加速: 前 20s 用 0.05, 后段用 1.0
        k1 = deriv(t,       state, tau, A_max, w0)
        k2 = deriv(t + h/2, state + h*k1/2, tau, A_max, w0)
        k3 = deriv(t + h/2, state + h*k2/2, tau, A_max, w0)
        k4 = deriv(t + h,   state + h*k3,   tau, A_max, w0)
        new = state + h/6.0 * (k1 + 2*k2 + 2*k3 + k4)
        if new[1] < 0:
            frac = state[1] / (state[1] - new[1])
            land = state + frac * (new - state)
            return land[0], 0.0   # 落地, y=0
        state = new
        t += h
    return state[0], state[1]

# ============ 蒙特卡洛: 给定 (A_max, tau) 抽 N 次 ============
def monte_carlo(A_max, tau, N=2000, seed=42):
    """返回 N 个落点 (x, y) - 注意 y 方向有开伞点偏差但飞行不改变 y 方向位置"""
    rng = np.random.default_rng(seed)
    # 三类不确定性
    dx0  = rng.normal(0.0, 200.0, N)         # 开伞点 x 偏差
    dy0  = rng.normal(0.0, 200.0, N)         # 开伞点 y 偏差 (横向)
    w0_s = rng.uniform(12.0, 18.0, N)        # 地表风速
    A_s  = A_max * rng.uniform(0.95, 1.05, N) # 主伞面积制造误差

    xs = np.zeros(N)
    ys = np.zeros(N)
    for i in range(N):
        # 飞行方向是 x; 开伞点偏差既影响起点 x 也影响起点 y(横向)
        # 飞行模型是二维(x-z 铅垂面), 所以 y 方向(横向) 在飞行中保持开伞点的初值
        x_land_rel, _ = simulate_landing(tau, A_s[i], w0_s[i], x0_init=0.0)
        xs[i] = x_land_rel + dx0[i]   # 落点 x = 飞行漂移 + 开伞 x 偏差
        ys[i] = dy0[i]                # 落点 y = 开伞 y 偏差(无横向力)
    return xs, ys

# ============ 给定落点云, K-means 优化 3 搜救点位置 ============
def optimize_rescue_points(xs, ys, k=3):
    """K-means 聚类: 用聚类中心作为搜救点位置"""
    points = np.column_stack([xs, ys])
    km = KMeans(n_clusters=k, random_state=0, n_init=10).fit(points)
    return km.cluster_centers_   # shape (k, 2)

# ============ 评估指标: 失败概率 + 平均到达时间 ============
def evaluate(xs, ys, rescue_pts, t_th=T_THRESHOLD, v=RESCUE_SPEED):
    """对每个落点, 算 min{T_j}, 然后统计 P_fail 和 T_avg"""
    N = len(xs)
    T_min = np.zeros(N)
    for i in range(N):
        dists = np.sqrt((rescue_pts[:,0]-xs[i])**2 + (rescue_pts[:,1]-ys[i])**2)
        T_min[i] = np.min(dists) / v
    p_fail = np.mean(T_min > t_th)
    t_avg  = np.mean(T_min)
    return p_fail, t_avg, T_min

# ============ 外层优化: 2D 扫描 (A_max, tau) ============
def joint_optimize():
    """对 (A_max, tau) 网格扫描, 每个组合内层做 MC 抽样 + K-means 聚类"""
    A_grid = np.array([800, 1000, 1200, 1400, 1600])
    tau_grid = np.array([0.5, 1.5, 2.5, 3.5, 5.0])
    print(f'\n外层扫描: A_max ∈ {A_grid.tolist()}, tau ∈ {tau_grid.tolist()}')

    results = []
    history = []   # 记录扫描过程 (用于收敛图)
    best_pfail = 1.0
    best_record = None
    iter_count = 0

    for A_m in A_grid:
        for tau_ in tau_grid:
            iter_count += 1
            xs, ys = monte_carlo(A_m, tau_, N=500, seed=42)
            rp = optimize_rescue_points(xs, ys)
            pf, ta, _ = evaluate(xs, ys, rp)
            results.append({
                'A_max': A_m, 'tau': tau_,
                'pfail': pf, 'tavg': ta,
                'rescue_pts': rp,
                'mean_x': xs.mean(), 'mean_y': ys.mean(),
                'std_x':  xs.std(),  'std_y':  ys.std(),
            })
            # 更新最优
            if pf < best_pfail - 1e-9 or (abs(pf - best_pfail) < 1e-9 and ta < (best_record['tavg'] if best_record else 1e9)):
                best_pfail = pf
                best_record = results[-1].copy()
            history.append({'iter': iter_count, 'pfail': pf, 'tavg': ta,
                            'best_pfail': best_pfail,
                            'best_tavg':  best_record['tavg']})
            print(f'  A={A_m}, tau={tau_}: P_fail={pf:.4f}, T_avg={ta:.2f} s')

    return results, history, best_record

# ============ 主程序 ============
print('='*70)
print('  问题三: 联合优化与搜救部署')
print('='*70)

results, history, best = joint_optimize()
print(f'\n*** 最优方案 ***')
print(f'  A_max* = {best["A_max"]} m^2,  tau* = {best["tau"]} s')
print(f'  失败概率 P_fail = {best["pfail"]:.4f}')
print(f'  平均到达时间 T_avg = {best["tavg"]:.2f} s')
print(f'  落点云均值: ({best["mean_x"]:.1f}, {best["mean_y"]:.1f}) m')
print(f'  落点云标准差: σ_x={best["std_x"]:.1f}, σ_y={best["std_y"]:.1f} m')
print(f'  搜救点位置 (m):')
for i, (rx, ry) in enumerate(best['rescue_pts']):
    print(f'    R{i+1}: ({rx:.1f}, {ry:.1f})')

# 用最优方案重新做大样本 MC, 用于绘图
print('\n用最优方案做大样本 MC (N=3000) 用于绘图...')
xs_best, ys_best = monte_carlo(best['A_max'], best['tau'], N=3000, seed=123)
rp_best = optimize_rescue_points(xs_best, ys_best)
pf_best, ta_best, Tmin_best = evaluate(xs_best, ys_best, rp_best)
print(f'  大样本 P_fail = {pf_best:.4f},  T_avg = {ta_best:.2f} s')

# ===== 动态策略评估 =====
# 动态策略: 拿到开伞点实测后, 用确定性 ODE 预测落点, 三个单位从静态位置出发去打围预测落点
# 简化: 三搜救单位从静态位置 rp_best 出发, 但终点是动态预测的落点(不是固定圆心)
print('\n评估动态部署策略...')
def evaluate_dynamic(xs, ys, A_max, tau, static_rp):
    """动态: 每次仿真先收到实测开伞位置 (dx0, dy0),
       用确定性 ODE 算预测落点 (x_hat, y_hat) (假设 w0=15 标称值, A=A_max 标称),
       搜救单位从静态位置出发去预测落点周围(简化为预测点本身)"""
    N = len(xs)
    # 静态预测落点(标称参数)
    x_pred_nominal, _ = simulate_landing(tau, A_max, 15.0, x0_init=0.0)
    # 每次实测开伞位置已知后的预测落点
    rng = np.random.default_rng(seed=42)
    dx0 = rng.normal(0.0, 200.0, N)
    dy0 = rng.normal(0.0, 200.0, N)
    # 预测落点 = 标称漂移 + 开伞点偏差(假设开伞点偏差直接平移到落点)
    x_pred = x_pred_nominal + dx0
    y_pred = dy0
    # 三个单位从静态位置出发奔向预测落点附近, 实际落点(xs, ys) 在预测点附近
    # 到达时间 = max(单位到预测点的时间, 实际落点到预测点的时间)
    # 简化: 让三个单位中"距实际落点最近的那个"去, 其他两个走向预测点
    T_min = np.zeros(N)
    for i in range(N):
        # 单位到预测点的时间
        t_to_pred = np.sqrt((static_rp[:,0]-x_pred[i])**2 + (static_rp[:,1]-y_pred[i])**2) / RESCUE_SPEED
        # 残余距离(预测点 vs 实际): 由风速误差和制造误差导致
        residual = np.sqrt((x_pred[i]-xs[i])**2 + (y_pred[i]-ys[i])**2)
        # 实际到达时间 ≈ 到预测点 + 残余距离/速度
        t_arrive = t_to_pred + residual / RESCUE_SPEED
        T_min[i] = np.min(t_arrive)
    return np.mean(T_min > T_THRESHOLD), np.mean(T_min), T_min

pf_dyn, ta_dyn, Tmin_dyn = evaluate_dynamic(xs_best, ys_best, best['A_max'], best['tau'], rp_best)
print(f'  静态: P_fail = {pf_best:.4f}, T_avg = {ta_best:.2f} s')
print(f'  动态: P_fail = {pf_dyn:.4f}, T_avg = {ta_dyn:.2f} s')

# ============================================================
# 输出目录
# ============================================================
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

C_LAND  = "#3498db"
C_FAIL  = "#e74c3c"
C_PASS  = "#27ae60"
C_RESC  = "#8e44ad"
C_MEAN  = "#f39c12"

# ============================================================
# 图1: 落点分布图 (核心图)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))

# 转换 m -> km 显示
xs_km = xs_best / 1000.0
ys_km = ys_best / 1000.0
rp_km = rp_best / 1000.0
mean_x_km = xs_km.mean()
mean_y_km = ys_km.mean()

# 落点散点
ax.scatter(xs_km, ys_km, s=5, color=C_LAND, alpha=0.4, label='落点 (N=3000)')

# 均值点
ax.scatter([mean_x_km], [mean_y_km], s=300, color=C_MEAN, marker='+',
           linewidths=3, zorder=10, label=f'落点均值 ({mean_x_km:.2f}, {mean_y_km:.2f}) km')

# 95% 置信椭圆 (基于样本协方差)
cov = np.cov(xs_km, ys_km)
eigvals, eigvecs = np.linalg.eigh(cov)
order = eigvals.argsort()[::-1]
eigvals, eigvecs = eigvals[order], eigvecs[:, order]
angle = np.degrees(np.arctan2(eigvecs[1,0], eigvecs[0,0]))
# 2.448 ≈ sqrt(chi2_2dof_0.95) for 2D 95% ellipse
width, height = 2 * 2.448 * np.sqrt(eigvals)
ellipse = Ellipse(xy=(mean_x_km, mean_y_km),
                  width=width, height=height, angle=angle,
                  edgecolor=C_MEAN, fc='none', linewidth=2.0,
                  linestyle='--', label='95% 置信椭圆')
ax.add_patch(ellipse)

# 3 个搜救点
for i, (rx, ry) in enumerate(rp_km):
    ax.scatter([rx], [ry], s=280, color=C_RESC, marker='s',
               edgecolors='white', linewidths=1.8, zorder=10)
    ax.annotate(f'R{i+1}\n({rx:.2f}, {ry:.2f})',
                xy=(rx, ry), xytext=(12, 12),
                textcoords='offset points', fontsize=10,
                color=C_RESC, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor=C_RESC, alpha=0.8))

# 搜救点图例 (额外加一个 dummy 点用于图例)
ax.scatter([], [], s=200, color=C_RESC, marker='s',
           edgecolors='white', linewidths=1.5, label='搜救点 R1~R3')

ax.set_xlabel('水平位置 $x$ / km', fontsize=12)
ax.set_ylabel('横向位置 $y$ / km', fontsize=12)
ax.set_title(f'返回舱落点分布与搜救部署示意图\n'
             f'($A_{{\\max}}^*={best["A_max"]}$ m², $\\tau^*={best["tau"]}$ s, '
             f'$P_{{\\mathrm{{fail}}}}={pf_best:.3f}$)',
             fontsize=13, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='upper left', fontsize=10, framealpha=0.95)
ax.set_aspect('equal', adjustable='datalim')
for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/q3_landing_dist.png', dpi=300, bbox_inches='tight')
plt.close()
print('图1: q3_landing_dist.png')

# ============================================================
# 图2: 搜救覆盖示意图 (圆形覆盖区)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))

# 落点(浅色背景)
ax.scatter(xs_km, ys_km, s=4, color='#bbbbbb', alpha=0.3, label='落点云')

# 三个搜救点 + 覆盖圆 (半径 = 300s * 30 m/s = 9 km)
coverage_radius = T_THRESHOLD * RESCUE_SPEED / 1000.0   # km
colors_cov = ['#e74c3c', '#3498db', '#27ae60']
for i, (rx, ry) in enumerate(rp_km):
    circ = Circle((rx, ry), coverage_radius,
                  edgecolor=colors_cov[i], fc=colors_cov[i],
                  alpha=0.15, linewidth=2.0, linestyle='-',
                  label=f'R{i+1} 覆盖范围 ($r=9$ km)')
    ax.add_patch(circ)
    ax.scatter([rx], [ry], s=300, color=colors_cov[i], marker='s',
               edgecolors='white', linewidths=1.8, zorder=10)
    ax.annotate(f'R{i+1}', xy=(rx, ry), xytext=(0, -25),
                textcoords='offset points', fontsize=11,
                color=colors_cov[i], fontweight='bold', ha='center')

# 均值
ax.scatter([mean_x_km], [mean_y_km], s=200, color=C_MEAN, marker='+',
           linewidths=3, zorder=10, label='落点均值')

ax.set_xlabel('水平位置 $x$ / km', fontsize=12)
ax.set_ylabel('横向位置 $y$ / km', fontsize=12)
ax.set_title(f'搜救单位覆盖范围示意图\n'
             f'(覆盖半径 = $300\\,\\mathrm{{s}} \\times 30\\,\\mathrm{{m/s}} = 9$ km)',
             fontsize=13, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='upper left', fontsize=9, framealpha=0.95)
ax.set_aspect('equal', adjustable='datalim')
for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/q3_coverage.png', dpi=300, bbox_inches='tight')
plt.close()
print('图2: q3_coverage.png')

# ============================================================
# 图3: 失败/成功区域标记图
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))

# 成功点(绿色) 与 失败点(红色)
fail_mask = Tmin_best > T_THRESHOLD
pass_mask = ~fail_mask
ax.scatter(xs_km[pass_mask], ys_km[pass_mask], s=8, color=C_PASS, alpha=0.55,
           label=f'成功 (T≤300s): {pass_mask.sum()} 点')
ax.scatter(xs_km[fail_mask], ys_km[fail_mask], s=12, color=C_FAIL, alpha=0.75,
           label=f'失败 (T>300s): {fail_mask.sum()} 点')

# 搜救点
for i, (rx, ry) in enumerate(rp_km):
    ax.scatter([rx], [ry], s=300, color=C_RESC, marker='s',
               edgecolors='white', linewidths=1.8, zorder=10)
    ax.annotate(f'R{i+1}', xy=(rx, ry), xytext=(0, -25),
                textcoords='offset points', fontsize=11,
                color=C_RESC, fontweight='bold', ha='center')
# 覆盖圆(细线轮廓)
for i, (rx, ry) in enumerate(rp_km):
    circ = Circle((rx, ry), coverage_radius,
                  edgecolor=C_RESC, fc='none',
                  linewidth=1.2, linestyle='--', alpha=0.6)
    ax.add_patch(circ)

# 统计信息框
info = (f'总样本数: {len(xs_km)}\n'
        f'失败点数: {fail_mask.sum()}\n'
        f'失败概率: {pf_best*100:.2f}%\n'
        f'平均到达时间: {ta_best:.1f} s\n'
        f'最大到达时间: {Tmin_best.max():.1f} s')
ax.text(0.02, 0.98, info, transform=ax.transAxes,
        fontsize=10, va='top',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7',
                  edgecolor='#b7950b', linewidth=1.0))

ax.set_xlabel('水平位置 $x$ / km', fontsize=12)
ax.set_ylabel('横向位置 $y$ / km', fontsize=12)
ax.set_title(f'落点成功/失败区域分布 (失败概率 $P_{{\\mathrm{{fail}}}}={pf_best:.3f}$)',
             fontsize=13, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='lower right', fontsize=10, framealpha=0.95)
ax.set_aspect('equal', adjustable='datalim')
for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/q3_fail_region.png', dpi=300, bbox_inches='tight')
plt.close()
print('图3: q3_fail_region.png')

# ============================================================
# 图4: 参数-性能关系图 (P_fail & T_avg vs A_max, tau)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# 子图1: A_max 变化时的 P_fail (固定 tau = tau*)
tau_fix = best['tau']
df_A = sorted([r for r in results if abs(r['tau']-tau_fix)<1e-9],
              key=lambda r: r['A_max'])
A_vals  = [r['A_max'] for r in df_A]
pf_vals = [r['pfail'] for r in df_A]
ta_vals = [r['tavg']  for r in df_A]

ax1 = axes[0]
ax1b = ax1.twinx()
l1, = ax1.plot(A_vals, pf_vals, 'o-', color=C_FAIL, linewidth=2.0,
               markersize=8, markerfacecolor='white', markeredgewidth=1.5,
               label='失败概率 $P_{\\mathrm{fail}}$')
l2, = ax1b.plot(A_vals, ta_vals, 's-', color=C_LAND, linewidth=2.0,
                markersize=8, markerfacecolor='white', markeredgewidth=1.5,
                label='平均到达时间 $T_{\\mathrm{avg}}$')
# 最优点
ax1.scatter([best['A_max']], [best['pfail']], s=220, color=C_FAIL,
            marker='*', edgecolors='white', linewidths=1.5, zorder=10)
ax1.set_xlabel('额定主伞面积 $A_{\\max}$ / m$^2$', fontsize=11)
ax1.set_ylabel('失败概率 $P_{\\mathrm{fail}}$', fontsize=11, color=C_FAIL)
ax1b.set_ylabel('平均到达时间 $T_{\\mathrm{avg}}$ / s', fontsize=11, color=C_LAND)
ax1.tick_params(axis='y', labelcolor=C_FAIL)
ax1b.tick_params(axis='y', labelcolor=C_LAND)
ax1.set_title(f'(a) $A_{{\\max}}$ 对性能的影响 (固定 $\\tau$={tau_fix} s)',
              fontsize=11, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.4)
ax1.legend(handles=[l1, l2], loc='upper left', fontsize=9)
for sp in ['top']: ax1.spines[sp].set_visible(False); ax1b.spines[sp].set_visible(False)

# 子图2: tau 变化时的 P_fail (固定 A_max = A_max*)
A_fix = best['A_max']
df_t = sorted([r for r in results if abs(r['A_max']-A_fix)<1e-9],
              key=lambda r: r['tau'])
t_vals  = [r['tau']   for r in df_t]
pf_vals2= [r['pfail'] for r in df_t]
ta_vals2= [r['tavg']  for r in df_t]

ax2 = axes[1]
ax2b = ax2.twinx()
l1, = ax2.plot(t_vals, pf_vals2, 'o-', color=C_FAIL, linewidth=2.0,
               markersize=8, markerfacecolor='white', markeredgewidth=1.5,
               label='失败概率 $P_{\\mathrm{fail}}$')
l2, = ax2b.plot(t_vals, ta_vals2, 's-', color=C_LAND, linewidth=2.0,
                markersize=8, markerfacecolor='white', markeredgewidth=1.5,
                label='平均到达时间 $T_{\\mathrm{avg}}$')
ax2.scatter([best['tau']], [best['pfail']], s=220, color=C_FAIL,
            marker='*', edgecolors='white', linewidths=1.5, zorder=10)
ax2.set_xlabel('充气时间常数 $\\tau$ / s', fontsize=11)
ax2.set_ylabel('失败概率 $P_{\\mathrm{fail}}$', fontsize=11, color=C_FAIL)
ax2b.set_ylabel('平均到达时间 $T_{\\mathrm{avg}}$ / s', fontsize=11, color=C_LAND)
ax2.tick_params(axis='y', labelcolor=C_FAIL)
ax2b.tick_params(axis='y', labelcolor=C_LAND)
ax2.set_title(f'(b) $\\tau$ 对性能的影响 (固定 $A_{{\\max}}$={A_fix} m²)',
              fontsize=11, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.legend(handles=[l1, l2], loc='upper right', fontsize=9)
for sp in ['top']: ax2.spines[sp].set_visible(False); ax2b.spines[sp].set_visible(False)

plt.suptitle('参数对系统性能的影响',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT}/q3_param_perf.png', dpi=300, bbox_inches='tight')
plt.close()
print('图4: q3_param_perf.png')

# ============================================================
# 图5: 收敛/优化过程图
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5.5))

iters    = [h['iter']       for h in history]
pfs      = [h['pfail']      for h in history]
best_pfs = [h['best_pfail'] for h in history]

ax.plot(iters, pfs, 'o-', color='#bbbbbb', linewidth=1.0, markersize=4,
        label='当前评估方案 $P_{\\mathrm{fail}}$', alpha=0.6)
ax.plot(iters, best_pfs, 'o-', color=C_FAIL, linewidth=2.2,
        markersize=6, markerfacecolor='white', markeredgewidth=1.5,
        label='历史最优 $P_{\\mathrm{fail}}^*$', zorder=5)

# 找到最优出现的迭代
best_iter = next(h['iter'] for h in history
                 if abs(h['best_pfail']-best['pfail'])<1e-9)
ax.axvline(best_iter, color=C_FAIL, linestyle='--', alpha=0.5)
ax.annotate(f'最优在第 {best_iter} 次评估\n$P_{{\\mathrm{{fail}}}}^*$ = {best["pfail"]:.4f}',
            xy=(best_iter, best['pfail']),
            xytext=(best_iter+1, max(pfs)*0.7),
            fontsize=10, color=C_FAIL,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#fef9e7',
                      edgecolor=C_FAIL, linewidth=1.0),
            arrowprops=dict(arrowstyle='->', color=C_FAIL, lw=1.2))

ax.set_xlabel('评估次数 (网格扫描索引)', fontsize=12)
ax.set_ylabel('失败概率 $P_{\\mathrm{fail}}$', fontsize=12)
ax.set_title('外层优化过程: $P_{\\mathrm{fail}}$ 随评估次数收敛曲线',
             fontsize=13, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='upper right', fontsize=10)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/q3_convergence.png', dpi=300, bbox_inches='tight')
plt.close()
print('图5: q3_convergence.png')

# ============================================================
# 图6: 动态 vs 静态部署对比图
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

# (a) 静态
ax = axes[0]
ax.scatter(xs_km[pass_mask], ys_km[pass_mask], s=6, color=C_PASS, alpha=0.45)
ax.scatter(xs_km[fail_mask], ys_km[fail_mask], s=10, color=C_FAIL, alpha=0.75)
for i, (rx, ry) in enumerate(rp_km):
    circ = Circle((rx, ry), coverage_radius,
                  edgecolor=C_RESC, fc='none', linewidth=1.5, linestyle='--')
    ax.add_patch(circ)
    ax.scatter([rx], [ry], s=280, color=C_RESC, marker='s',
               edgecolors='white', linewidths=1.8, zorder=10)
    ax.annotate(f'R{i+1}', xy=(rx, ry), xytext=(0, -25),
                textcoords='offset points', fontsize=10,
                color=C_RESC, fontweight='bold', ha='center')
ax.set_xlabel('$x$ / km', fontsize=11)
ax.set_ylabel('$y$ / km', fontsize=11)
ax.set_title(f'(a) 静态部署\n$P_{{\\mathrm{{fail}}}}={pf_best:.4f}$, $T_{{\\mathrm{{avg}}}}={ta_best:.1f}$ s',
             fontsize=12, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_aspect('equal', adjustable='datalim')

# (b) 动态(基于实测开伞位置调整)
ax = axes[1]
fail_mask_dyn = Tmin_dyn > T_THRESHOLD
pass_mask_dyn = ~fail_mask_dyn
ax.scatter(xs_km[pass_mask_dyn], ys_km[pass_mask_dyn], s=6, color=C_PASS, alpha=0.45)
ax.scatter(xs_km[fail_mask_dyn], ys_km[fail_mask_dyn], s=10, color=C_FAIL, alpha=0.75)

# 动态策略: 显示几条 "搜救单位移动轨迹" (静态位置 → 预测落点)
# 抽样几个示例
sample_idx = np.linspace(0, len(xs_km)-1, 8).astype(int)
for idx in sample_idx:
    target_x, target_y = xs_km[idx], ys_km[idx]
    nearest = np.argmin(np.sqrt((rp_km[:,0]-target_x)**2 + (rp_km[:,1]-target_y)**2))
    ax.plot([rp_km[nearest,0], target_x], [rp_km[nearest,1], target_y],
            '-', color='#7f8c8d', linewidth=0.6, alpha=0.5)

for i, (rx, ry) in enumerate(rp_km):
    ax.scatter([rx], [ry], s=280, color=C_RESC, marker='s',
               edgecolors='white', linewidths=1.8, zorder=10)
    ax.annotate(f'R{i+1}', xy=(rx, ry), xytext=(0, -25),
                textcoords='offset points', fontsize=10,
                color=C_RESC, fontweight='bold', ha='center')

ax.set_xlabel('$x$ / km', fontsize=11)
ax.set_ylabel('$y$ / km', fontsize=11)
ax.set_title(f'(b) 动态部署 (基于实测开伞位置)\n'
             f'$P_{{\\mathrm{{fail}}}}={pf_dyn:.4f}$, $T_{{\\mathrm{{avg}}}}={ta_dyn:.1f}$ s',
             fontsize=12, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_aspect('equal', adjustable='datalim')

# 对比信息
delta_pf = pf_best - pf_dyn
delta_ta = ta_best - ta_dyn
fig.suptitle(f'动态部署 vs 静态部署效果对比\n'
             f'失败概率改善: {delta_pf*100:+.2f}%,  平均到达时间改善: {delta_ta:+.2f} s',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT}/q3_dynamic_vs_static.png', dpi=300, bbox_inches='tight')
plt.close()
print('图6: q3_dynamic_vs_static.png')

print(f'\n全部 6 张图已生成到 {OUT}')