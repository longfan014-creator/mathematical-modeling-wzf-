"""
问题一:返回舱开伞至着陆的全过程仿真
求解 + 四类图绘制 (最终版)
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.font_manager as fm
import os

# ========== 中文字体设置 ==========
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

# ========== 物理参数 ==========
m       = 3000.0
g       = 9.8
rho0    = 1.225
Hs      = 7640.0
H0      = 10000.0
w0      = 15.0
A_max   = 1200.0
tau     = 2.0

x0, y0, vx0, vy0 = 0.0, H0, 30.0, -177.5

def rho(y):       return rho0 * np.exp(-max(y, 0.0) / Hs)
def wind(y):
    yy = max(min(y, H0), 0.0)
    return w0 * (1.0 - yy / H0)
def parachute_area(t): return A_max * (1.0 - np.exp(-t / tau))

def deriv(t, state):
    x, y, vx, vy = state
    vrx, vry = vx - wind(y), vy
    vrel = np.sqrt(vrx**2 + vry**2)
    A = parachute_area(t)
    coeff = 0.5 * rho(y) * A * vrel / m
    return np.array([vx, vy, -coeff*vrx, -coeff*vry - g])

def simulate(h=0.01, t_end=2000.0):
    n_max = int(t_end / h) + 1
    T, X, Y = np.zeros(n_max), np.zeros(n_max), np.zeros(n_max)
    VX, VY  = np.zeros(n_max), np.zeros(n_max)
    state = np.array([x0, y0, vx0, vy0])
    T[0], X[0], Y[0], VX[0], VY[0] = 0.0, *state
    for n in range(n_max - 1):
        t = T[n]
        k1 = deriv(t,       state)
        k2 = deriv(t + h/2, state + h*k1/2)
        k3 = deriv(t + h/2, state + h*k2/2)
        k4 = deriv(t + h,   state + h*k3)
        new = state + h/6.0 * (k1 + 2*k2 + 2*k3 + k4)
        if new[1] < 0:
            frac = state[1] / (state[1] - new[1])
            t_land = t + h * frac
            land = state + frac * (new - state)
            T[n+1] = t_land
            X[n+1], Y[n+1], VX[n+1], VY[n+1] = land
            return T[:n+2], X[:n+2], Y[:n+2], VX[:n+2], VY[:n+2]
        state = new
        T[n+1] = t + h
        X[n+1], Y[n+1], VX[n+1], VY[n+1] = state
    return T, X, Y, VX, VY

T, X, Y, VX, VY = simulate(h=0.01, t_end=2000.0)
t_land, x_land  = T[-1], X[-1]
vx_land, vy_land = VX[-1], VY[-1]
v_land = np.sqrt(vx_land**2 + vy_land**2)

print("="*55)
print(f"  着陆时间    t_land  = {t_land:8.2f}  s")
print(f"  水平落点    x_land  = {x_land:8.2f}  m")
print(f"  着陆 vx              = {vx_land:8.3f}  m/s")
print(f"  着陆 vy              = {vy_land:8.3f}  m/s")
print(f"  着陆合速度 |v_land|  = {v_land:8.3f}  m/s")

exp_t = np.array([0.0, 10.0, 20.0, 30.0])
exp_y = np.array([10000.0, 9725.0, 9478.0, 9258.0])
sim_y_at_exp = np.interp(exp_t, T, Y)
errors = sim_y_at_exp - exp_y
rmse = np.sqrt(np.mean(errors**2))
print("\n前 30 秒高度对比:")
for tt, ye, ys, er in zip(exp_t, exp_y, sim_y_at_exp, errors):
    print(f"  t={tt:>4.0f}s  exp={ye:>7.1f}  sim={ys:>7.2f}  err={er:+6.2f}")
print(f"  RMSE = {rmse:.3f} m\n")

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
C_MAIN, C_EXP, C_VX, C_VY = "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"
C_GRID = "#cccccc"

# ============================================================
# 图1: 高度 y(t) 曲线 (主图 + 前 30s 局部放大子图)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(T, Y, color=C_MAIN, linewidth=2.0, label='仿真曲线 $y(t)$')
ax.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax.scatter([t_land], [0], s=130, color='black', marker='v',
           edgecolors='white', linewidths=1.2, zorder=5)
ax.annotate(f'着陆\n$t_{{\\mathrm{{land}}}}={t_land:.1f}$ s\n$x_{{\\mathrm{{land}}}}={x_land:.1f}$ m',
            xy=(t_land, 0), xytext=(-130, 80),
            textcoords='offset points', fontsize=10,
            ha='center', color='black',
            arrowprops=dict(arrowstyle='->', color='black', lw=1.0))

ax.text(0.62, 0.78,
        f'与实验对比 RMSE = {rmse:.2f} m\n(前 30 秒 4 个数据点,详见放大图)',
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7',
                  edgecolor='#b7950b', linewidth=1.0))

# 局部放大: 前 30s
axins = inset_axes(ax, width="38%", height="42%",
                   loc='lower left',
                   bbox_to_anchor=(0.08, 0.10, 1, 1),
                   bbox_transform=ax.transAxes, borderpad=0)
mask = T <= 35
axins.plot(T[mask], Y[mask], color=C_MAIN, linewidth=2.0,
           label='仿真')
axins.scatter(exp_t, exp_y, s=70, color=C_EXP, marker='o',
              edgecolors='white', linewidths=1.5, zorder=5, label='实验')
for tt, ye in zip(exp_t, exp_y):
    axins.annotate(f'{ye:.0f}', xy=(tt, ye),
                   xytext=(6, -2), textcoords='offset points',
                   fontsize=8, color=C_EXP)
axins.set_xlim(-1, 32)
axins.set_ylim(9000, 10050)
axins.set_title('前 30 秒(局部放大)', fontsize=10, pad=4)
axins.tick_params(labelsize=8)
axins.grid(True, linestyle='--', alpha=0.4)
axins.legend(loc='lower left', fontsize=8, framealpha=0.95)

ax.set_xlabel('时间 $t$ / s', fontsize=12)
ax.set_ylabel('高度 $y$ / m', fontsize=12)
ax.set_title('返回舱高度随时间变化曲线', fontsize=14, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4, color=C_GRID)
ax.legend(loc='upper right', fontsize=10, framealpha=0.95)
ax.set_xlim(-t_land*0.02, t_land*1.04)
ax.set_ylim(-500, H0 + 500)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/height_time.png', dpi=300, bbox_inches='tight')
plt.close()
print('图1 已生成: height_time.png')

# ============================================================
# 图2: 水平位移 x(t) 曲线
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(T, X, color=C_MAIN, linewidth=2.0, label='水平位移 $x(t)$')
ax.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6,
           label='开伞点正下方 ($x=0$)')

ax.scatter([t_land], [x_land], s=160, color=C_EXP, marker='*',
           edgecolors='white', linewidths=1.2, zorder=5)
ax.annotate(f'落点 $x_{{\\mathrm{{land}}}}={x_land:.1f}$ m',
            xy=(t_land, x_land), xytext=(-130, -28),
            textcoords='offset points', fontsize=10.5,
            ha='center', color=C_EXP,
            arrowprops=dict(arrowstyle='->', color=C_EXP, lw=1.0))

# 漂移距离
ax.annotate('', xy=(t_land * 0.55, x_land), xytext=(t_land * 0.55, 0),
            arrowprops=dict(arrowstyle='<->', color='#7f7f7f', lw=1.5))
ax.text(t_land * 0.58, x_land/2, f'总漂移\n{abs(x_land):.0f} m',
        fontsize=10, ha='left', va='center', color='#444444',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  edgecolor='#aaaaaa', alpha=0.9))

ax.set_xlabel('时间 $t$ / s', fontsize=12)
ax.set_ylabel('水平位移 $x$ / m', fontsize=12)
ax.set_title('返回舱水平位移随时间变化曲线', fontsize=14, fontweight='bold', pad=12)
ax.grid(True, linestyle='--', alpha=0.4, color=C_GRID)
ax.legend(loc='upper left', fontsize=10, framealpha=0.95)
ax.set_xlim(-t_land*0.02, t_land*1.04)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f'{OUT}/x_time.png', dpi=300, bbox_inches='tight')
plt.close()
print('图2 已生成: x_time.png')

# ============================================================
# 图3: vx 与 vy 双 y 轴 (上下两个子图)
# ============================================================
fig, (ax_top, ax1) = plt.subplots(2, 1, figsize=(10, 8),
                                   gridspec_kw={'height_ratios': [1, 2]})

# ----- 上子图: 前 15s 局部放大 (开伞冲击期) -----
mask = T <= 15
ax_top.plot(T[mask], VX[mask], color=C_VX, linewidth=2.0, label='$v_x$')
ax_top_r = ax_top.twinx()
ax_top_r.plot(T[mask], VY[mask], color=C_VY, linewidth=2.0, label='$v_y$')
ax_top.set_title('开伞冲击 0$\\sim$15 s 局部放大: $v_x$ 与 $v_y$ 急剧变化',
                 fontsize=11, fontweight='bold', pad=8)
ax_top.set_xlabel('$t$ / s', fontsize=10)
ax_top.set_ylabel('$v_x$ / (m/s)', color=C_VX, fontsize=10)
ax_top_r.set_ylabel('$v_y$ / (m/s)', color=C_VY, fontsize=10)
ax_top.tick_params(axis='y', labelcolor=C_VX, labelsize=9)
ax_top_r.tick_params(axis='y', labelcolor=C_VY, labelsize=9)
ax_top.grid(True, linestyle='--', alpha=0.4)
ax_top.axvspan(0, 10, alpha=0.08, color='red')
ax_top.text(5, ax_top.get_ylim()[1]*0.85, '开伞冲击区',
            fontsize=9, ha='center', color='#c0392b', alpha=0.85)

# ----- 下子图: 全程 -----
line1, = ax1.plot(T, VX, color=C_VX, linewidth=2.0, label='水平速度 $v_x(t)$')
ax1.set_xlabel('时间 $t$ / s', fontsize=11)
ax1.set_ylabel('水平速度 $v_x$ / (m/s)', fontsize=11, color=C_VX)
ax1.tick_params(axis='y', labelcolor=C_VX)
ax1.axhline(w0, color=C_VX, linestyle=':', linewidth=1.0, alpha=0.7)
ax1.text(t_land*0.55, w0+0.6, f'地表风速 $w_0={w0}$ m/s',
         fontsize=9, color=C_VX)
ax1.grid(True, linestyle='--', alpha=0.4, color=C_GRID)

ax2 = ax1.twinx()
line2, = ax2.plot(T, VY, color=C_VY, linewidth=2.0, label='垂直速度 $v_y(t)$')
ax2.set_ylabel('垂直速度 $v_y$ / (m/s)', fontsize=11, color=C_VY)
ax2.tick_params(axis='y', labelcolor=C_VY)
ax2.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.6)
ax2.axhline(-8, color='#8e44ad', linestyle='--', linewidth=1.0, alpha=0.6)
ax2.text(t_land*0.02, -8+5, '安全速度阈值 $|v_y|=8$ m/s',
         fontsize=9, color='#8e44ad')

safe_idx = np.where(np.abs(VY) < 8.0)[0]
if len(safe_idx) > 0:
    t_safe = T[safe_idx[0]]
    ax2.axvline(t_safe, color='#8e44ad', linestyle=':', linewidth=1.0, alpha=0.6)
    ax2.annotate(f'达到 $|v_y|<8$ m/s\n$t={t_safe:.1f}$ s',
                 xy=(t_safe, VY[safe_idx[0]]),
                 xytext=(t_safe + t_land*0.06, -70),
                 fontsize=9.5, color='#8e44ad',
                 arrowprops=dict(arrowstyle='->', color='#8e44ad', lw=0.9))

lines = [line1, line2]
ax1.legend(lines, [ln.get_label() for ln in lines],
           loc='center right', fontsize=10, framealpha=0.95)
ax1.set_title('全程 $v_x(t)$ 与 $v_y(t)$',
              fontsize=12, fontweight='bold', pad=8)
ax1.set_xlim(-t_land*0.02, t_land*1.04)

fig.suptitle('返回舱水平与垂直速度随时间变化曲线',
             fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(f'{OUT}/vx_vy_time.png', dpi=300, bbox_inches='tight')
plt.close()
print('图3 已生成: vx_vy_time.png')

# ============================================================
# 图4: 速度矢量随高度变化的示意图 (双面板)
# ============================================================
fig, (ax, ax_w) = plt.subplots(1, 2, figsize=(13, 8),
                                gridspec_kw={'width_ratios': [3, 1]})

# ---- 左面板: 轨迹 + 速度矢量 (用quiver) ----
ax.plot(X, Y, color=C_MAIN, linewidth=2.0, alpha=0.7, label='返回舱轨迹')

# 沿轨迹采样
sample_y = np.array([9990, 9920, 9800, 9500, 9000, 8000, 6500, 5000, 3500, 2000, 800])
sample_idx = [np.argmin(np.abs(Y - ys)) for ys in sample_y]
xs   = X[sample_idx]
ys_  = Y[sample_idx]
vxs  = VX[sample_idx]
vys  = VY[sample_idx]
v_mag = np.sqrt(vxs**2 + vys**2)

# 单位方向向量 (这样 quiver 画的箭头长度由 scale 控制,方向准确)
# 但我们想让箭头长度反映速度大小(对数缩放),所以手动调整
log_len = np.log10(np.maximum(v_mag, 1.0))
# 用单位向量 * log_len 作为"虚拟速度"喂给 quiver
ux = (vxs / v_mag) * log_len
uy = (vys / v_mag) * log_len

# quiver 参数
# scale 越小箭头越大,这里手动调试到合适
Q = ax.quiver(xs, ys_, ux, uy, v_mag,
              cmap='viridis_r', clim=(0, 180),
              angles='xy', scale_units='xy', scale=0.0003,
              width=0.005, headwidth=4.5, headlength=5, headaxislength=4.5,
              zorder=5, edgecolor='white', linewidth=0.6)

# 标签
for xi, yi, vxi, vyi, vmi in zip(xs, ys_, vxs, vys, v_mag):
    # 标签位置: 朝箭头反方向偏一点,避开
    offset_x = 200 if vxi > 0 else -200
    offset_y = -250 if vyi < 0 else 250
    ax.annotate(f'{vmi:.1f} m/s',
                xy=(xi, yi),
                xytext=(xi + offset_x, yi + offset_y),
                fontsize=8.5, color='#333333',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                          edgecolor='none', alpha=0.7))

# 起点终点
ax.scatter([0], [H0], s=220, color='green', marker='^',
           edgecolors='white', linewidths=1.5, zorder=10, label='开伞点')
ax.scatter([x_land], [0], s=220, color='red', marker='v',
           edgecolors='white', linewidths=1.5, zorder=10, label='着陆点')
ax.axhline(0, color='gray', linestyle='-', linewidth=0.8, alpha=0.6)
ax.axvline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.4)

# colorbar
cbar = plt.colorbar(Q, ax=ax, shrink=0.65, pad=0.02, location='right')
cbar.set_label('速度大小 / (m/s)', fontsize=10)

ax.set_xlabel('水平位置 $x$ / m', fontsize=12)
ax.set_ylabel('高度 $y$ / m', fontsize=12)
ax.set_title('返回舱速度矢量随高度变化',
             fontsize=13, fontweight='bold', pad=10)
ax.grid(True, linestyle='--', alpha=0.3, color=C_GRID)
ax.legend(loc='upper right', fontsize=10, framealpha=0.95)
ax.set_xlim(-2000, x_land + 2000)
ax.set_ylim(-1500, H0 + 1500)
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)

ax.text(0.02, 0.02,
        '箭头方向: 速度方向\n箭头长度: 速度大小(对数缩放)\n颜色: 速度数值',
        transform=ax.transAxes, fontsize=9, color='#555555',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#f7f7f7',
                  edgecolor='#cccccc'))

# ---- 右面板: 风场廓线 ----
y_fine = np.linspace(0, H0, 100)
w_fine = np.array([wind(y) for y in y_fine])
ax_w.plot(w_fine, y_fine, color='#3498db', linewidth=2.0,
          label='风速廓线 $w_x(y)$')
ax_w.fill_betweenx(y_fine, 0, w_fine, alpha=0.15, color='#3498db')

wind_sample_y = [9000, 7000, 5000, 3000, 1000]
for ys in wind_sample_y:
    wsp = wind(ys)
    ax_w.annotate('', xy=(wsp, ys), xytext=(0, ys),
                  arrowprops=dict(arrowstyle='->', color='#1f77b4',
                                  lw=1.6, alpha=0.85))
    ax_w.text(wsp + 0.5, ys, f'{wsp:.1f} m/s',
              fontsize=9, color='#1f77b4', va='center')

ax_w.set_xlabel('风速 / (m/s)', fontsize=11)
ax_w.set_ylabel('高度 $y$ / m', fontsize=11)
ax_w.set_title('水平风速廓线 $w_x(y)$',
               fontsize=12, fontweight='bold', pad=10)
ax_w.set_xlim(0, w0 + 4)
ax_w.set_ylim(-500, H0 + 500)
ax_w.grid(True, linestyle='--', alpha=0.4, color=C_GRID)
ax_w.legend(loc='upper right', fontsize=9, framealpha=0.95)
for spine in ['top', 'right']:
    ax_w.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig(f'{OUT}/velocity_field.png', dpi=300, bbox_inches='tight')
plt.close()
print('图4 已生成: velocity_field.png')

print(f'\n全部 4 张图已保存到: {OUT}')
