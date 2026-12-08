"""
问题一: 返回舱开伞至着陆的全过程仿真 (纯数值版, 无绘图)
输出: 关键节点数据 + 试验对比 + RMSE
"""
import numpy as np

# ====================== 物理参数 ======================
m       = 3000.0          # 返回舱质量 (kg)
g       = 9.8             # 重力加速度 (m/s^2)
rho0    = 1.225           # 海平面大气密度 (kg/m^3)
Hs      = 7640.0          # 大气标高 (m)
H0      = 10000.0         # 开伞高度 (m)
w0      = 15.0            # 地表风速 (m/s)
A_max   = 1200.0          # 主伞额定有效阻力面积 (m^2)
tau     = 2.0             # 充气时间常数 (s)

# 初值
x0, y0, vx0, vy0 = 0.0, H0, 30.0, -177.5

# ====================== 辅助函数 ======================
def rho(y):
    """大气密度, 高度低于地面按地表值"""
    return rho0 * np.exp(-max(y, 0.0) / Hs)

def wind(y):
    """水平风速, 高度限制在 [0, H0]"""
    yy = max(min(y, H0), 0.0)
    return w0 * (1.0 - yy / H0)

def parachute_area(t):
    """降落伞有效阻力面积 (充气模型)"""
    return A_max * (1.0 - np.exp(-t / tau))

# ====================== ODE 右端 ======================
def deriv(t, state):
    x, y, vx, vy = state
    vrx = vx - wind(y)
    vry = vy
    vrel = np.sqrt(vrx**2 + vry**2)
    A = parachute_area(t)
    Fd = 0.5 * rho(y) * A * vrel**2
    # 单位向量 * Fd / m, 等价于 (Fd/m) * (vrel_vec/|vrel|)
    ax = -Fd / m * (vrx / vrel)
    ay = -Fd / m * (vry / vrel) - g
    return np.array([vx, vy, ax, ay])

# ====================== RK4 + 触地事件检测 ======================
def simulate(h=0.01, t_end=2000.0):
    n_max = int(t_end / h) + 1
    T  = np.zeros(n_max)
    X  = np.zeros(n_max)
    Y  = np.zeros(n_max)
    VX = np.zeros(n_max)
    VY = np.zeros(n_max)

    state = np.array([x0, y0, vx0, vy0])
    T[0], X[0], Y[0], VX[0], VY[0] = 0.0, *state

    for n in range(n_max - 1):
        t = T[n]
        k1 = deriv(t,         state)
        k2 = deriv(t + h/2,   state + h*k1/2)
        k3 = deriv(t + h/2,   state + h*k2/2)
        k4 = deriv(t + h,     state + h*k3)
        new_state = state + h/6.0 * (k1 + 2*k2 + 2*k3 + k4)

        if new_state[1] < 0:
            # 线性插值定位触地时刻
            frac = state[1] / (state[1] - new_state[1])
            t_land = t + h * frac
            land_state = state + frac * (new_state - state)
            T[n+1] = t_land
            X[n+1], Y[n+1], VX[n+1], VY[n+1] = land_state
            return T[:n+2], X[:n+2], Y[:n+2], VX[:n+2], VY[:n+2]

        state = new_state
        T[n+1] = t + h
        X[n+1], Y[n+1], VX[n+1], VY[n+1] = state

    print("警告: 未在 t_end 内触地")
    return T, X, Y, VX, VY

# ====================== 主程序 ======================
T, X, Y, VX, VY = simulate(h=0.01, t_end=2000.0)

t_land  = T[-1]
x_land  = X[-1]
vx_land = VX[-1]
vy_land = VY[-1]
v_land  = np.sqrt(vx_land**2 + vy_land**2)

# 加速度 (用于过载分析)
ACC = np.zeros_like(T)
for i in range(len(T)):
    d = deriv(T[i], np.array([X[i], Y[i], VX[i], VY[i]]))
    ACC[i] = np.sqrt(d[2]**2 + d[3]**2)
max_acc_idx = np.argmax(ACC)
max_acc     = ACC[max_acc_idx]
t_max_acc   = T[max_acc_idx]
max_g       = max_acc / g

print("="*70)
print("                问题一: 返回舱开伞至着陆全过程仿真结果")
print("="*70)

print("\n【一】 最终着陆指标")
print("-"*70)
print(f"  着陆时间          t_land   = {t_land:10.4f}  s   (约 {t_land/60:.2f} 分钟)")
print(f"  水平落点          x_land   = {x_land:10.4f}  m")
print(f"  着陆水平速度      vx       = {vx_land:10.4f}  m/s")
print(f"  着陆垂直速度      vy       = {vy_land:10.4f}  m/s")
print(f"  着陆合速度       |v_land|  = {v_land:10.4f}  m/s")
print(f"  公开报道下降速度参考:                7-8 m/s (垂直方向)")
print(f"  本模型垂直速度: |vy_land| = {abs(vy_land):.3f} m/s  ", end='')
if 5.0 <= abs(vy_land) <= 10.0:
    print("【与报道吻合】")
else:
    print(f"【偏差较大,需检视】")

print("\n【二】 开伞冲击阶段最大过载")
print("-"*70)
print(f"  最大合加速度      a_max    = {max_acc:10.4f}  m/s²")
print(f"  对应过载                   = {max_g:10.4f}  g")
print(f"  发生时刻                   = {t_max_acc:10.4f}  s")

print("\n【三】 关键时间节点的状态量")
print("-"*70)
print(f"  {'t/s':>8} {'y/m':>10} {'x/m':>10} {'vx/(m/s)':>10} {'vy/(m/s)':>11} {'|v|/(m/s)':>11}")
key_times = [0, 1, 2, 3, 5, 10, 15, 20, 30, 50, 100, 200, 500, 800, 1000, t_land]
for tk in key_times:
    if tk <= T[-1]:
        idx = np.argmin(np.abs(T - tk))
        v_mag = np.sqrt(VX[idx]**2 + VY[idx]**2)
        label = f"{T[idx]:8.2f}"
        if tk == t_land:
            label = f"{T[idx]:8.2f}*"
        print(f"  {label} {Y[idx]:10.2f} {X[idx]:10.2f} {VX[idx]:10.4f} {VY[idx]:11.4f} {v_mag:11.4f}")
print("  注: * 标记为着陆时刻")

print("\n【四】 前 30 秒高度对比与 RMSE")
print("-"*70)
exp_t = np.array([0.0, 10.0, 20.0, 30.0])
exp_y = np.array([10000.0, 9725.0, 9478.0, 9258.0])
sim_y_at_exp = np.interp(exp_t, T, Y)
errors = sim_y_at_exp - exp_y
rmse = np.sqrt(np.mean(errors**2))
print(f"  {'t/s':>6} {'试验值/m':>12} {'仿真值/m':>12} {'偏差/m':>10} {'相对偏差/%':>12}")
for tt, ye, ys, er in zip(exp_t, exp_y, sim_y_at_exp, errors):
    rel = (er / ye * 100) if ye > 0 else 0
    print(f"  {tt:>6.0f} {ye:>12.2f} {ys:>12.2f} {er:>+10.2f} {rel:>+12.4f}")
print(f"\n  均方根误差 RMSE = {rmse:.4f}  m")
print(f"  最大偏差        = {np.max(np.abs(errors)):.4f}  m  (在 t = {exp_t[np.argmax(np.abs(errors))]:.0f} s)")
print(f"  平均偏差        = {np.mean(errors):+.4f}  m  (>0 表示仿真高度系统性偏高)")

print("\n【五】 三阶段特征时间节点")
print("-"*70)
# 终端速度阶段判定: 垂直加速度 < 2 m/s² (即接近重力-阻力平衡)
# 找出 |vy| 首次小于 50 m/s 的时刻 (急剧减速阶段结束)
idx_50 = np.where(np.abs(VY) < 50.0)[0]
if len(idx_50) > 0:
    t_to_50 = T[idx_50[0]]
    y_at_50 = Y[idx_50[0]]
    print(f"  |vy| 首次降至 50 m/s    t = {t_to_50:8.4f} s,  y = {y_at_50:8.2f} m")

idx_20 = np.where(np.abs(VY) < 20.0)[0]
if len(idx_20) > 0:
    t_to_20 = T[idx_20[0]]
    y_at_20 = Y[idx_20[0]]
    print(f"  |vy| 首次降至 20 m/s    t = {t_to_20:8.4f} s,  y = {y_at_20:8.2f} m")

idx_8 = np.where(np.abs(VY) < 8.0)[0]
if len(idx_8) > 0:
    t_to_8 = T[idx_8[0]]
    y_at_8 = Y[idx_8[0]]
    print(f"  |vy| 首次降至 8  m/s    t = {t_to_8:8.4f} s,  y = {y_at_8:8.2f} m")

# 水平速度被风裹挟到接近风速
idx_vx99 = np.where(VX >= 0.99 * w0)[0]
if len(idx_vx99) > 0:
    t_vx99 = T[idx_vx99[0]]
    y_vx99 = Y[idx_vx99[0]]
    print(f"  vx 首次达到 0.99*w0    t = {t_vx99:8.4f} s,  y = {y_vx99:8.2f} m")

print("\n【六】 不同高度处的终端速度参考值")
print("-"*70)
print(f"  终端速度公式: v_ter(y) = sqrt(2mg / [ρ(y) · A_max])")
print(f"  {'高度 y/m':>10} {'ρ(y)/(kg/m³)':>15} {'v_ter/(m/s)':>15}")
for y_test in [10000, 8000, 6000, 4000, 2000, 0]:
    rho_y = rho(y_test)
    v_ter = np.sqrt(2 * m * g / (rho_y * A_max))
    print(f"  {y_test:>10} {rho_y:>15.5f} {v_ter:>15.4f}")

print("\n" + "="*70)
print("  仿真完成。结果可直接用于论文 ‘问题一’ 部分。")
print("="*70)
