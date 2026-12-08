"""
Q1 求解 - 对应论文 §5.1
考虑无症状传播与分级隔离的扩展 SEIR-AQHD 动力学模型
- 用长沙真实日增确诊(data/changsha_covid.csv)拟合 β0 与分段隔离强度 k
- 输出 R0、有效再生数 Rt、压制阈值 k*、各仓室轨迹
- 派生下游输入: H(t)住院需求, p(t)阳性率, Q(t)隔离户数  → Q2/Q3/Q4/Q5
"""
import os, json
import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
from common import DATA, RESULTS, FIGS, N_CHANGSHA

# ---------- 固定流行病学参数(文献先验) ----------
SIGMA = 1/5.2     # 潜伏->感染 转化率 (潜伏期5.2天)
GAMMA = 1/10.0    # 移出(康复/隔离)率 (传染期10天)
RHO   = 0.4       # 无症状比例
ETA_H = 0.18      # 有症状者住院比例
DELTA = 0.008     # 住院病死率(日)
# 政策断点 t_policy 由拟合确定(不再固定); 湖南2020-01-23启动一级响应为先验

# ---------- 加载真实数据 ----------
df = pd.read_csv(os.path.join(DATA, 'changsha_covid.csv'))
df['date'] = pd.to_datetime(df['date'])
# 截取疫情活跃窗口: 首例(2020-01-21)到无新增稳定
mask = (df['date'] >= '2020-01-18') & (df['date'] <= '2020-03-10')
d = df[mask].reset_index(drop=True)
cum_obs = d['total_confirmed'].values.astype(float)
new_obs = d['new_confirmed'].values.astype(float)
T = len(cum_obs)
t = np.arange(T)
print(f"[数据] 窗口 {d['date'].iloc[0].date()} ~ {d['date'].iloc[-1].date()}, {T}天, 累计确诊={cum_obs[-1]:.0f}")


def seir_aqhd(y, tt, beta0, k):
    """扩展SEIR-AQHD; 常数隔离强度 k, 有效接触率 β=β0(1-k)。下游与单段仿真直接调用。"""
    S, E, I, A, H, R, D, C = y
    b = beta0 * (1 - k)
    inf = b * S * (I + 0.5 * A) / N_CHANGSHA      # 无症状传染力按0.5折算
    newE = inf
    leaveE = SIGMA * E
    dS = -newE
    dE = newE - leaveE
    dI = (1 - RHO) * leaveE - GAMMA * I
    dA = RHO * leaveE - GAMMA * A
    dH = ETA_H * GAMMA * I - (DELTA + 1/14) * H    # 住院14天出院
    dR = GAMMA * (A + (1 - ETA_H) * I) + (1/14) * H
    dD = DELTA * H
    dC = (1 - RHO) * leaveE                        # 累计确诊≈有症状新发(被检出)
    return [dS, dE, dI, dA, dH, dR, dD, dC]


T_IMPORT_END = 14         # 武汉封城(2020-01-23)后输入基本停止


def seir_fit_ode(y, tt, beta0, k, imp):
    """Q1拟合专用: 在 seir_aqhd 基础上叠加早期武汉输入项(注入E与C)。
    输入只在 [0,T_IMPORT_END] 起作用, 不进入下游/情景。"""
    dy = list(seir_aqhd(y, tt, beta0, k))
    if tt <= T_IMPORT_END:
        dy[1] += imp          # 输入进入潜伏仓 E
        dy[0] -= imp          # 从易感扣除(可忽略量级)
    return dy


def simulate_fit(params, tt):
    """分段积分 + 早期输入。params=(beta0, k_post, E0, t_policy, imp)。"""
    beta0, k_post, E0, t_pol, imp = params
    y0 = [N_CHANGSHA - E0 - 1, E0, 1, 0, 0, 0, 0, 1]
    tt = np.asarray(tt, dtype=float)
    seg1 = tt[tt < t_pol]
    grid1 = np.concatenate([seg1, [t_pol]]) if len(seg1) else np.array([0.0, t_pol])
    s1 = odeint(seir_fit_ode, y0, grid1, args=(beta0, 0.0, imp), mxstep=5000)
    y_mid = s1[-1]
    grid2 = np.concatenate([[t_pol], tt[tt >= t_pol]])
    s2 = odeint(seir_fit_ode, y_mid, grid2, args=(beta0, k_post, imp), mxstep=5000)
    out = np.zeros((len(tt), 8))
    out[tt < t_pol] = s1[:len(seg1)]
    out[tt >= t_pol] = s2[1:]
    return out


def simulate(params, tt):
    """下游/反事实用: 无输入项的纯SEIR分段积分。params=(beta0,k_post,E0,t_policy)。"""
    beta0, k_post, E0, t_pol = params
    return simulate_fit([beta0, k_post, E0, t_pol, 0.0], tt)


def residuals(params):
    sol = simulate_fit(params, t)
    cum_model = sol[:, 7]
    new_model = np.diff(cum_model, prepend=cum_model[0])
    return np.concatenate([(cum_model - cum_obs),
                           2.5 * (new_model - new_obs)])   # 日增加权强调曲线形状


# ---------- 参数辨识(最小二乘) ----------
#            β0,   k_post, E0,  t_policy, imp(输入/天)
p0 = [0.35, 0.80, 5.0, 13.0, 3.0]
lb = [0.25, 0.0, 1.0, 8.0, 0.0]
ub = [0.45, 0.98, 30.0, 20.0, 15.0]          # β0上界0.45 -> 本地R0<=4.5(贴合文献); 输入项吸收早期爆发
res = least_squares(residuals, p0, bounds=(lb, ub), max_nfev=6000)
beta0, k_post, E0, t_pol, imp = res.x
sol = simulate_fit(res.x, t)
cum_model = sol[:, 7]

# 拟合优度 R²
ss_res = np.sum((cum_model - cum_obs) ** 2)
ss_tot = np.sum((cum_obs - cum_obs.mean()) ** 2)
R2 = 1 - ss_res / ss_tot

R0 = beta0 / GAMMA
Rt_post = beta0 * (1 - k_post) / GAMMA       # 政策后(S≈N)
k_star = 1 - 1 / R0                           # 使 Rt<1 的最小隔离强度阈值

print(f"[拟合] β0={beta0:.4f}, k_post={k_post:.4f}, E0={E0:.1f}, 断点t_policy={t_pol:.1f}天, 输入imp={imp:.2f}/天")
print(f"[结果] R0={R0:.3f}, 政策后Rt={Rt_post:.3f}, 压制阈值 k*={k_star:.4f}, R²={R2:.4f}")

# ---------- 长程仿真(90天)得到完整轨迹 + 反事实 ----------
t_long = np.arange(90)
sol_long = simulate(res.x[:4], t_long)   # 长程基线不含早期输入项
S, E, I, A, H, R, Dd, C = sol_long.T
active = I + A
peak_idx = int(np.argmax(active)); peak_val = active[peak_idx]
print(f"[峰值] 现存感染峰值={peak_val:.0f} 人, 达峰第{peak_idx}天")

# 反事实: 不同 k 下的峰值与累计(用于 k 影响分析)
ks = np.linspace(0, 0.95, 20)
peaks, cums = [], []
for kk in ks:
    s = simulate([beta0, kk, E0, t_pol], t_long)
    peaks.append((s[:, 2] + s[:, 3]).max())
    cums.append(s[-1, 7])

# ---------- 派生下游输入(基线: 真实校准情景) ----------
Ht = H                       # 住院需求 -> Q2
pt = active / N_CHANGSHA     # 阳性率(现存感染占比) -> Q3
pt = np.clip(pt, 1e-6, None)
Qt = C * 3.0                 # 隔离户数≈确诊x密接系数 -> Q4
downstream = pd.DataFrame({'day': t_long, 'S': S, 'E': E, 'I': I, 'A': A,
                           'H': Ht, 'R': R, 'D': Dd, 'C': C,
                           'active': active, 'p_t': pt, 'Q_t': Qt})
downstream.to_csv(os.path.join(RESULTS, 'Q1_trajectory.csv'), index=False)

# ---------- 压力情景: 高传播变异株(R0=5)+两阶段管控 ----------
# 用真实数据校准的模型结构, 推演更严峻疫情供 Q2-Q5 资源/检测/物流决策
# 阶段1(0-25天)弱管控k=0.45(Reff=2.75)激增; 阶段2(>25天)强管控k=0.80(Reff<1)压制
BETA_S = 0.60                 # R0=6.0 (高传播变异株)
T_SURGE = 45                  # 加强管控生效日(监测到激增后)
K_WEAK, K_STRONG = 0.30, 0.82  # 初期弱管控->强管控(Reff: 4.2->0.76)


def seir_scenario(y, tt):
    k = K_WEAK if tt < T_SURGE else K_STRONG
    return seir_aqhd(y, tt, BETA_S, k)


t_sc = np.arange(180)
y0_s = [N_CHANGSHA - 200, 200, 5, 0, 0, 0, 0, 5]
sol_s = odeint(seir_scenario, y0_s, t_sc, mxstep=5000)
Ss, Es, Is, As_, Hs, Rs, Ds, Cs = sol_s.T
active_s = Is + As_
ps = np.clip(active_s / N_CHANGSHA, 1e-6, None)
Qs = np.minimum(active_s * 4.0, N_CHANGSHA)   # 隔离户≈现存感染x(本人+密接), 现存口径
scen = pd.DataFrame({'day': t_sc, 'S': Ss, 'E': Es, 'I': Is, 'A': As_,
                     'H': Hs, 'R': Rs, 'D': Ds, 'C': Cs,
                     'active': active_s, 'p_t': ps, 'Q_t': Qs})
scen.to_csv(os.path.join(RESULTS, 'Q1_scenario.csv'), index=False)
print(f"[情景] R0={BETA_S/GAMMA:.1f} 高传播: 住院峰值={Hs.max():.0f}床 day={int(np.argmax(Hs))}, "
      f"阳性率峰值={ps.max():.3f}, 隔离户峰值={Qs.max():.0f}")

metrics = {'beta0': beta0, 'k_post': k_post, 'E0': E0, 't_policy': float(t_pol), 'import_rate': float(imp), 'R0': R0,
           'Rt_post': Rt_post, 'k_star': k_star, 'R2': R2,
           'peak_active': float(peak_val), 'peak_day': peak_idx,
           'cum_confirmed_obs': float(cum_obs[-1]),
           'sigma': SIGMA, 'gamma': GAMMA, 'rho': RHO}
with open(os.path.join(RESULTS, 'Q1_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

# ---------- 图1: 拟合 ----------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(t, cum_obs, 'o', ms=4, label='实测累计确诊', color='#d62728')
ax[0].plot(t, cum_model, '-', lw=2, label=f'模型拟合 ($R^2$={R2:.3f})', color='#1f77b4')
ax[0].set_xlabel('疫情天数 (自2020-01-18)'); ax[0].set_ylabel('累计确诊 (人)')
ax[0].set_title('图5-1(a) 扩展SEIR对长沙累计确诊的拟合'); ax[0].legend()
new_model = np.diff(cum_model, prepend=cum_model[0])
ax[1].bar(t, new_obs, alpha=0.5, label='实测日增', color='#ff7f0e')
ax[1].plot(t, new_model, '-', lw=2, label='模型日增', color='#2ca02c')
ax[1].axvline(t_pol, ls='--', color='gray', label=f'政策断点({t_pol:.0f}天)')
ax[1].set_xlabel('疫情天数'); ax[1].set_ylabel('日增确诊 (人)')
ax[1].set_title('图5-1(b) 日增确诊拟合'); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'Q1_fit.png')); plt.close()

# ---------- 图2: 仓室轨迹 ----------
fig, ax = plt.subplots(figsize=(8, 5))
for name, series, c in [('潜伏E', E, '#9467bd'), ('有症状I', I, '#d62728'),
                        ('无症状A', A, '#ff7f0e'), ('住院H', H, '#1f77b4')]:
    ax.plot(t_long, series, lw=2, label=name, color=c)
ax.axvline(peak_idx, ls='--', color='gray', label=f'达峰第{peak_idx}天')
ax.set_xlabel('天数'); ax.set_ylabel('人数'); ax.set_title('图5-2 各仓室人数演化')
ax.legend(); plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'Q1_compartments.png')); plt.close()

# ---------- 图3: 隔离强度k对峰值与累计的影响 + k* ----------
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(ks, peaks, 'o-', color='#d62728', label='现存感染峰值')
ax1.set_xlabel('隔离强度 k'); ax1.set_ylabel('现存感染峰值 (人)', color='#d62728')
ax1.axvline(k_star, ls='--', color='green', lw=2, label=f'压制阈值 k*={k_star:.3f}')
ax2 = ax1.twinx()
ax2.plot(ks, cums, 's--', color='#1f77b4', label='累计确诊(90天)')
ax2.set_ylabel('累计确诊 (人)', color='#1f77b4')
ax1.set_title('图5-3 隔离强度k对疫情峰值与累计的影响')
ax1.legend(loc='upper right'); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q1_k_effect.png')); plt.close()

# ---------- 图4: 压力情景轨迹(供下游) ----------
fig, ax1 = plt.subplots(figsize=(8.5, 5))
ax1.plot(t_sc, active_s, lw=2, color='#d62728', label='现存感染(I+A)')
ax1.plot(t_sc, Hs, lw=2, color='#1f77b4', label='住院需求 H(t)')
ax1.axvline(T_SURGE, ls='--', color='green', lw=2, label=f'强化管控(第{T_SURGE}天)')
peak_s = int(np.argmax(active_s))
ax1.annotate(f'峰值{active_s.max():.0f}人(第{peak_s}天)', xy=(peak_s, active_s.max()),
             xytext=(peak_s+18, active_s.max()*0.78),
             arrowprops=dict(arrowstyle='->'))
ax1.set_xlabel('天数'); ax1.set_ylabel('人数')
ax1.set_title('图5-4 压力情景(R0=6两阶段管控)疫情轨迹 —— Q2-Q5决策输入')
ax1.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'Q1_scenario.png')); plt.close()

print("[完成] Q1 图表(4张)已保存; 基线轨迹+压力情景 -> results/Q1_*.csv")
