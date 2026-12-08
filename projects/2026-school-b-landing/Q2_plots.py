"""
问题二: 充气时间常数 tau 的三张分析图
图1: tau - 落点曲线 (优化目标)
图2: tau - 着陆速度曲线 (约束)
图3: tau - 着陆时间曲线 (扩展约束/趋势)
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

# ====== 中文字体 ======
_zh_candidates = [
    'SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC',
    'Noto Sans CJK JP', 'WenQuanYi Zen Hei', 'PingFang SC'
]
_available = {f.name for f in fm.fontManager.ttflist}
_zh_font = next((f for f in _zh_candidates if f in _available), 'DejaVu Sans')
plt.rcParams['font.sans-serif'] = [_zh_font, 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11
print(f'使用字体: {_zh_font}')

# ====== 物理参数 ======
m, g = 3000.0, 9.8
rho0, Hs, H0 = 1.225, 7640.0, 10000.0
w0, A_max = 15.0, 1200.0
x0, y0, vx0, vy0 = 0.0, H0, 30.0, -177.5

def rho(y):  return rho0 * np.exp(-max(y, 0.0) / Hs)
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

def simulate(tau, h_fast=0.02, h_slow=0.5, t_switch=30.0, t_end=2000.0):
    """变步长 RK4: 前 30s h=0.02, 后段 h=0.5"""
    state = np.array([x0, y0, vx0, vy0])
    T_list, VX_list, VY_list = [0.0], [vx0], [vy0]
    max_acc = np.sqrt(deriv(0, state, tau)[2]**2 + deriv(0, state, tau)[3]**2)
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
            VX_list.append(land[2]); VY_list.append(land[3])
            return t_land, land[0], land[2], land[3], max_acc, np.array(T_list), np.array(VX_list), np.array(VY_list)
        state = new
        t += h
        T_list.append(t)
        VX_list.append(state[2]); VY_list.append(state[3])
        d = deriv(t, state, tau)
        a = np.sqrt(d[2]**2 + d[3]**2)
        if a > max_acc: max_acc = a
    return None, None, None, None, None, None, None, None

def evaluate(tau):
    """返回 (tau, t_land, x_land, |v_land|, |v_y|_stable_max, max_g)"""
    t_land, x_land, vx_l, vy_l, max_acc, T, VX, VY = simulate(tau)
    v_land = np.sqrt(vx_l**2 + vy_l**2)
    # 稳定段: 着陆前最后 30s
    stable_mask = T >= (t_land - 30.0)
    vy_stable_max = np.max(np.abs(VY[stable_mask]))
    max_g = max_acc / g
    return {
        'tau': tau, 't_land': t_land, 'x_land': x_land,
        'v_land': v_land, 'vy_stable': vy_stable_max, 'max_g': max_g,
        'vy_land': vy_l,
    }

# ====== 扫描 ======
print('扫描 91 个 tau 点 ...')
tau_grid = np.arange(0.5, 5.0 + 1e-9, 0.05)
results = [evaluate(tau) for tau in tau_grid]
print('扫描完成')

taus      = np.array([r['tau']      for r in results])
x_lands   = np.array([r['x_land']   for r in results])
v_lands   = np.array([r['v_land']   for r in results])
vy_stables= np.array([r['vy_stable']for r in results])
t_lands   = np.array([r['t_land']   for r in results])
max_gs    = np.array([r['max_g']    for r in results])

# 最优解 (按 |x_land| 最小, 多解再按 v_land 最小)
best_idx = 0
best = results[best_idx]
for i, r in enumerate(results):
    if abs(r['x_land']) < abs(best['x_land']) - 1e-9:
        best, best_idx = r, i
    elif abs(abs(r['x_land']) - abs(best['x_land'])) < 1e-9 and r['v_land'] < best['v_land']:
        best, best_idx = r, i

tau_star = best['tau']
print(f'最优解: tau*={tau_star:.2f} s, |x_land|={abs(best["x_land"]):.2f} m')

# ====== 输出目录 ======
OUT = "/mnt/user-data/outputs"
os.makedirs(OUT, exist_ok=True)

C_MAIN, C_OPT, C_CONS, C_GRID = "#1f77b4", "#d62728", "#8e44ad", "#cccccc"

# ============================================================
# 图1: tau - 落点曲线
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(taus, x_lands, 'o-', color=C_MAIN, linewidth=2.0,
        markersize=4, markerfacecolor='white', markeredgewidth=1.2,
        label='水平落点 $x_{\\mathrm{land}}(\\tau)$')

# 最优点
ax.scatter([tau_star], [best['x_land']], s=180, color=C_OPT,
           marker='*', edgecolors='white', linewidths=1.5, zorder=10,
           label=f'最优解 $\\tau^*={tau_star:.2f}$ s')
ax.annotate(f'$\\tau^*={tau_star:.2f}$ s\n$x_{{\\mathrm{{land}}}}^*={best["x_land"]:.2f}$ m',
            xy=(tau_star, best['x_land']),
            xytext=(60, 25), textcoords='offset points',
            fontsize=10, color=C_OPT,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#fef9e7',
                      edgecolor=C_OPT, linewidth=1.0),
            arrowprops=dict(arrowstyle='->', color=C_OPT, lw=1.2))

# 统计信息框
delta = x_lands.max() - x_lands.min()
info = (f'扫描区间: $\\tau\\in[0.5,~5.0]$ s, $\\Delta\\tau=0.05$ s\n'
        f'$|x_{{\\mathrm{{land}}}}|$ 极差: {delta:.2f} m\n'
        f'相对变化: {delta/x_lands.mean()*100:.3f}%')
ax.text(0.98, 0.95, info, transform=ax.transAxes,
        fontsize=9.5, ha='right', va='top',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                  edgecolor='#cccccc', linewidth=1.0))

ax.set_xlabel('充气时间常数 $\\tau$ / s', fontsize=12)
ax.set_ylabel('水平落点 $x_{\\mathrm{land}}$ / m', fontsize=12)
ax.set_title('图: 充气时间常数 $\\tau$ 对水平落点的影响',
             fontsize=13, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4, color=C_GRID)
ax.legend(loc='lower right', fontsize=10, framealpha=0.95)
ax.set_xlim(0.3, 5.2)
# y 轴范围放大显示变化
ax.set_ylim(x_lands.min() - 3, x_lands.max() + 5)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/q2_tau_xland.png', dpi=300, bbox_inches='tight')
plt.close()
print('图1 已生成: q2_tau_xland.png')

# ============================================================
# 图2: tau - 着陆速度曲线 (画 |v_land| 与 |v_y|_stable 两条)
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5.5))

# 主线1: 稳定段最大 |v_y|
line1, = ax.plot(taus, vy_stables, 'o-', color=C_MAIN, linewidth=2.0,
                 markersize=4, markerfacecolor='white', markeredgewidth=1.2,
                 label='稳定段最大 $|v_y|_{\\mathrm{stab,max}}(\\tau)$')

# 主线2: 着陆合速度 |v_land|
line2, = ax.plot(taus, v_lands, 's-', color='#ff7f0e', linewidth=2.0,
                 markersize=4, markerfacecolor='white', markeredgewidth=1.2,
                 label='着陆合速度 $|v_{\\mathrm{land}}|(\\tau)$')

# 约束线: 8 m/s
ax.axhline(8.0, color=C_CONS, linestyle='--', linewidth=1.6, alpha=0.85,
           label='任务约束阈值 $8$ m/s')
ax.fill_between(taus, 0, 8.0, color=C_CONS, alpha=0.08)

# 文本标注
ax.text(4.5, 8.6, '约束: $\\leq 8$ m/s', fontsize=10, color=C_CONS,
        ha='center', fontweight='bold')
ax.text(2.75, 13.5,
        '$|v_{\\mathrm{land}}|$ 含水平风裹挟分量 ($v_x\\approx w_0=15$ m/s),\n'
        '故合速度 $\\approx 16.3$ m/s, 严格意义下不满足约束',
        fontsize=9, color='#ff7f0e', ha='center',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  edgecolor='#ff7f0e', alpha=0.85))
ax.text(2.75, 5.0,
        '$|v_y|_{\\mathrm{stab,max}}\\approx 6.40$ m/s,\n稳定满足 $\\leq 8$ m/s 约束',
        fontsize=9, color=C_MAIN, ha='center',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  edgecolor=C_MAIN, alpha=0.85))

# 最优点标记
ax.scatter([tau_star], [best['vy_stable']], s=160, color=C_OPT,
           marker='*', edgecolors='white', linewidths=1.5, zorder=10)

ax.set_xlabel('充气时间常数 $\\tau$ / s', fontsize=12)
ax.set_ylabel('速度 / (m/s)', fontsize=12)
ax.set_title('图: 充气时间常数 $\\tau$ 对着陆速度的影响',
             fontsize=13, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4, color=C_GRID)
ax.legend(loc='center right', fontsize=10, framealpha=0.95)
ax.set_xlim(0.3, 5.2)
ax.set_ylim(0, 20)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/q2_tau_vland.png', dpi=300, bbox_inches='tight')
plt.close()
print('图2 已生成: q2_tau_vland.png')

# ============================================================
# 图3: tau - 着陆时间曲线
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(taus, t_lands, 'o-', color=C_MAIN, linewidth=2.0,
        markersize=4, markerfacecolor='white', markeredgewidth=1.2,
        label='着陆时间 $t_{\\mathrm{land}}(\\tau)$')

# 最优点
ax.scatter([tau_star], [best['t_land']], s=180, color=C_OPT,
           marker='*', edgecolors='white', linewidths=1.5, zorder=10,
           label=f'最优解 $\\tau^*={tau_star:.2f}$ s')

# 趋势文字
delta_t = t_lands.max() - t_lands.min()
info = (f'扫描区间: $\\tau\\in[0.5,~5.0]$ s\n'
        f'$t_{{\\mathrm{{land}}}}$ 极差: {delta_t:.2f} s\n'
        f'$\\tau$ 越小, $t_{{\\mathrm{{land}}}}$ 越大\n'
        f'(开伞越快, 下降过程动量损失越多,\n'
        f'近地终端速度近似不变, 故总时间略增)')
ax.text(0.98, 0.95, info, transform=ax.transAxes,
        fontsize=9.5, ha='right', va='top',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                  edgecolor='#cccccc', linewidth=1.0))

ax.set_xlabel('充气时间常数 $\\tau$ / s', fontsize=12)
ax.set_ylabel('着陆时间 $t_{\\mathrm{land}}$ / s', fontsize=12)
ax.set_title('图: 充气时间常数 $\\tau$ 对着陆时间的影响',
             fontsize=13, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4, color=C_GRID)
ax.legend(loc='lower left', fontsize=10, framealpha=0.95)
ax.set_xlim(0.3, 5.2)
ax.set_ylim(t_lands.min() - 2, t_lands.max() + 3)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/q2_tau_tland.png', dpi=300, bbox_inches='tight')
plt.close()
print('图3 已生成: q2_tau_tland.png')

print(f'\n全部 3 张图已保存到: {OUT}')
